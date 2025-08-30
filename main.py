from fastapi import FastAPI, HTTPException, Depends
from pydantic import BaseModel
import uvicorn
import asyncio
import logging
from contextlib import asynccontextmanager
from database import save_ai_response, create_db_pool
from langgraph_processor import (
    initialize_embedding_model, 
    initialize_vectorstore, 
    initialize_cross_encoder,
    generate_ai_response,
    preload_models 
)
from fastapi.middleware.cors import CORSMiddleware
from logging.handlers import RotatingFileHandler
import os

# 로그 디렉토리 생성
os.makedirs("logs", exist_ok=True)

# 로깅 설정
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),  # 터미널 출력용
        RotatingFileHandler(
            'logs/app.log',        # 로그 파일 경로
            maxBytes=10*1024*1024,  # 10MB
            backupCount=5,          # 백업 파일 5개 유지
            encoding='utf-8'
        )
    ]
)
logger = logging.getLogger(__name__)

# 시작 시 비동기 초기화 실행
@asynccontextmanager
async def lifespan(app: FastAPI):
    # 시작 시 초기화 코드
    logger.info("애플리케이션 시작 중...")
    
    # preload_models 함수를 사용하여 모든 모델 리소스 미리 로드
    if not preload_models():
        logger.error("모델 리소스 초기화 실패. 애플리케이션이 제대로 작동하지 않을 수 있습니다.")
        # 초기화에 실패해도 애플리케이션은 계속 실행 - 에러 로깅만 수행
    
    # 데이터베이스 풀 초기화 및 app.state에 저장
    app.state.db_pool = await create_db_pool()
    logger.info("애플리케이션 초기화 완료")
    
    yield  # 앱 실행 중
    
    # 종료 시 정리 코드
    logger.info("애플리케이션 종료 중...")
    if hasattr(app.state, "db_pool") and app.state.db_pool is not None:
        await app.state.db_pool.close()
    logger.info("리소스 정리 완료")

# FastAPI 앱 초기화 (lifespan 관리자 포함)
app = FastAPI(
    title="AI 어시스턴트 API",
    description="질문 ID를 받아 랭그래프 시스템을 통해 답변을 생성하는 API",
    version="1.0.0",
    lifespan=lifespan
)

# 요청 모델
class QuestionRequest(BaseModel):
    question_id: int
    title: str
    content: str

# 응답 모델
class AIResponseResult(BaseModel):
    question_id: int
    response_id: int
    success: bool
    message: str = "AI 응답이 성공적으로 생성되었습니다"

# DB 풀 의존성
async def get_db_pool():
    return app.state.db_pool

@app.post("/ai-answer", response_model=AIResponseResult)
async def generate_response_endpoint(request: QuestionRequest, db_pool = Depends(get_db_pool)):
    try:
        logger.info(f"질문 ID {request.question_id}에 대한 응답 생성 시작")
        
        # 질문 객체 구성
        question = {
            "id": request.question_id,
            "title": request.title,
            "content": request.content
        }
        
        # AI 응답 생성 (비동기 처리)
        logger.info(f"질문 ID {request.question_id}에 대한 AI 응답 생성 중")
        ai_response_content = await generate_ai_response(request.title, request.content)

        # GPU 메모리 정리
        try:
            import torch
            torch.cuda.empty_cache()
        except:
            pass
        
        # 응답 저장 (비동기 함수 호출)
        response_id = await save_ai_response(request.question_id, ai_response_content, db_pool)
        logger.info(f"질문 ID {request.question_id}에 대한 응답 ID {response_id} 저장 완료")
        
        return {
            "question_id": request.question_id,
            "response_id": response_id,
            "success": True,
            "message": "AI 응답이 성공적으로 생성되었습니다"
        }
    except HTTPException as he:
        # 이미 적절한 HTTP 예외는 그대로 전달
        raise he
    except Exception as e:
        # GPU 메모리 정리 시도
        try:
            import torch
            torch.cuda.empty_cache()
        except:
            pass

        # 예외 상세정보 로깅
        logger.error(f"응답 생성 중 오류 발생: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"응답 생성 중 오류 발생: {str(e)}")

@app.get("/health")
async def health_check(db_pool = Depends(get_db_pool)):
    """애플리케이션 상태 확인 엔드포인트"""
    try:
        # DB 연결 확인
        async with db_pool.acquire() as conn:
            await conn.fetchval("SELECT 1")

        # 모델 상태 확인 추가 - 이미 initialize_ 함수들은 @lru_cache로 캐싱되어 있으므로
        # 실제 초기화는 다시 발생하지 않고 상태만 확인됨
        model_loaded = initialize_embedding_model() is not None
        vector_store_loaded = initialize_vectorstore() is not None
        cross_encoder_loaded = initialize_cross_encoder() is not None
        
        return {
            "status": "healthy",
            "database": "connected",
            "embedding_model": "loaded" if model_loaded else "not_loaded",
            "vector_store": "loaded" if vector_store_loaded else "not_loaded",
            "cross_encoder": "loaded" if cross_encoder_loaded else "not_loaded"
        }
    except Exception as e:
        logger.error(f"헬스 체크 중 오류 발생: {str(e)}", exc_info=True)
        return {
            "status": "unhealthy",
            "error": str(e)
        }

# 직접 실행될 때 서버 시작
if __name__ == "__main__":
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, log_level="info")