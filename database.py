import os
import asyncpg
import logging
from typing import Optional, Dict, Any
from dotenv import load_dotenv
import datetime
import pytz

# 로깅 설정
logger = logging.getLogger(__name__)

# 환경 변수 로드
load_dotenv()

# 데이터베이스 연결 설정
DB_HOST = os.getenv("DB_HOST")
DB_PORT = os.getenv("DB_PORT")
DB_USER = os.getenv("DB_USER")
DB_PASSWORD = os.getenv("DB_PASSWORD")
DB_NAME = "was" 

async def create_db_pool():
    """
    데이터베이스 연결 풀을 생성합니다.
    애플리케이션 시작 시 한 번만 호출됩니다.
    """
    try:
        pool = await asyncpg.create_pool(
            host=DB_HOST,
            port=DB_PORT,
            database=DB_NAME,
            user=DB_USER,
            password=DB_PASSWORD,
            min_size=5,     # 최소 연결 수
            max_size=20,    # 최대 연결 수
            command_timeout=60  # 명령 타임아웃(초)
        )
        logger.info("데이터베이스 연결 풀이 생성되었습니다.")
        return pool
    except Exception as e:
        logger.error(f"데이터베이스 연결 풀 생성 중 오류: {str(e)}", exc_info=True)
        raise

async def save_ai_response(question_id: int, content: str, pool) -> int:
    """
    AI 응답을 비동기적으로 저장합니다.
    
    Args:
        question_id: 질문 ID
        content: 응답 내용
        pool: 연결 풀 (의존성 주입을 통해 제공)
        
    Returns:
        생성된 응답 ID
    """
    try:
        # 한국 시간대 설정
        korea_timezone = pytz.timezone('Asia/Seoul')
        current_time = datetime.datetime.now(korea_timezone)
        current_time = current_time.replace(tzinfo=None)#offset-naive 시간으로 변환
        
        async with pool.acquire() as conn:
            return await conn.fetchval(
                """
                INSERT INTO answer (question_id, content, author_id, created_at) 
                VALUES ($1, $2, $3, $4) 
                RETURNING id
                """,
                question_id, content, 2, current_time
            )
    except Exception as e:
        logger.error(f"응답 저장 중 오류 (질문 ID: {question_id}): {str(e)}", exc_info=True)
        raise