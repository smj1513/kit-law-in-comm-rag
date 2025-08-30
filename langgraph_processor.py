from typing import Annotated, Literal, List, Optional, Dict, Any
from typing_extensions import TypedDict
from pydantic import BaseModel, Field
import faiss
import asyncpg
import os
import logging
from functools import lru_cache
import asyncio
import uuid

from langchain import hub
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.vectorstores import FAISS
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langgraph.graph import add_messages, StateGraph, START, END
from langchain.prompts import PromptTemplate
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import CrossEncoder
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.runnables import RunnableConfig

# 환경 변수 로드
load_dotenv()

# 경고 필터링
import warnings
warnings.filterwarnings("ignore", message=".*API key must be provided when using hosted LangSmith API.*")

# 전역 공유 리소스 변수
_embedding_model = None
_vector_store = None
_cross_encoder = None
_db_pool = None
_compiled_graph = None
_model_semaphore = asyncio.Semaphore(2) #세마포어

# 로깅 설정
from logging.handlers import RotatingFileHandler
os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        RotatingFileHandler(
            'logs/langgraph.log',  # 별도 파일에 저장할 수도 있음
            maxBytes=10*1024*1024,
            backupCount=5,
            encoding='utf-8'
        )
    ]
)
logger = logging.getLogger(__name__)
# HTTP 요청 로그 억제
logging.getLogger("httpx").setLevel(logging.WARNING)

# # 로깅 설정
# logging.basicConfig(
#     level=logging.INFO,
#     format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
#     handlers=[logging.StreamHandler()]
# )
# logger = logging.getLogger(__name__)
# # HTTP 요청 로그 억제
# logging.getLogger("httpx").setLevel(logging.WARNING)

# TypedDict 정의
class GraphState(TypedDict):
    messages: Annotated[list, add_messages]
    cod_step: int
    input_init_query: str
    summarized_query: str
    retrieved_docs: list[tuple[Document, float]]
    db_docs: list[Document]
    summarized_docs: list[Document]
    reranked_docs: list[Document]
    result: str

# 환경 설정 변수
SUMMARIZATION_THRESHOLD = 700
MAX_RETRIEVAL_SOURCES = 10
THRESHOLD_SCORE = 0.4
MAX_FETCHER_IDS = 3

# DB 정보
DB_HOST = os.getenv("DB_HOST")
DB_PORT = os.getenv("DB_PORT")
DB_NAME = os.getenv("DB_NAME")
DB_USER = os.getenv("DB_USER")
DB_PASSWORD = os.getenv("DB_PASSWORD")

# 공유 리소스 초기화 및 캐싱 함수
@lru_cache(maxsize=1)
def initialize_embedding_model():
    """임베딩 모델을 초기화하고 캐싱합니다."""
    global _embedding_model
    if _embedding_model is None:
        logger.info("임베딩 모델 초기화 중...")
        try:
            # CUDA 메모리 정리 추가
            import torch
            torch.cuda.empty_cache()
            
            os.environ["CUDA_VISIBLE_DEVICES"] = "0"
            model_kwargs = {'device': 'cuda'}
            encode_kwargs = {'normalize_embeddings': True}
            _embedding_model = HuggingFaceEmbeddings(
                model_name='./2025-04-06',
                model_kwargs=model_kwargs,
                encode_kwargs=encode_kwargs,
                multi_process=False
            )
            logger.info("임베딩 모델 초기화 완료")
        except Exception as e:
            logger.error(f"임베딩 모델 초기화 오류: {str(e)}", exc_info=True)
            raise
    return _embedding_model

@lru_cache(maxsize=1)
def initialize_vectorstore():
    """벡터 스토어를 초기화하고 캐싱합니다."""
    global _vector_store
    if _vector_store is None:
        logger.info("FAISS 벡터 스토어 로딩 중...")
        try:
            embeddings_model = initialize_embedding_model()
            _vector_store = FAISS.load_local(
                "faiss_after_2010_01", 
                embeddings_model, 
                allow_dangerous_deserialization=True
            )
            logger.info("FAISS 벡터 스토어 로딩 완료")
        except Exception as e:
            logger.error(f"FAISS 벡터 스토어 로딩 오류: {str(e)}", exc_info=True)
            raise
    return _vector_store

@lru_cache(maxsize=1)
def initialize_cross_encoder(model_name="dragonkue/bge-reranker-v2-m3-ko"):
    """Cross-Encoder 모델을 초기화하고 캐싱합니다."""
    global _cross_encoder
    if _cross_encoder is None:
        logger.info(f"Cross-Encoder 모델 ({model_name}) 초기화 중...")
        try:
            _cross_encoder = CrossEncoder(model_name)
            logger.info("Cross-Encoder 모델 초기화 완료")
        except Exception as e:
            logger.error(f"Cross-Encoder 모델 초기화 오류: {str(e)}", exc_info=True)
            raise
    return _cross_encoder

def initialize_llm(model_name="gpt-4o-mini", temperature=0):
    #LLM(ChatOpenAI) 초기화 함수
    return ChatOpenAI(
        model_name=model_name,
        temperature=temperature,                 
    )

def initialize_search_tool():
    """Tavily 검색 도구를 초기화합니다."""
    search_tool = TavilySearchResults(
        max_results=3,                     # ✅ 결과 수 감소 (10 → 3)
        search_depth="basic",              # ✅ 검색 깊이 감소 (advanced → basic)
        topic="general",
        include_answer=True,
        include_domains=["lawtalk.co.kr","law.go.kr","bigcase.ai", "casenote.kr", "legalengine.co.kr", "a-ha.io", "lawandgood.com"],
        exclude_domains=["dcinside.com", "ilbe.com","fmkorea.com", "theqoo.net", "inven.co.kr", "mlbpark.donga.com", "ruliweb.com", "pann.nate.com", "arca.live", "clien.net", "cafe.daum.net"],
        include_images=False,
        include_raw_content=False,         # ✅ 원문 포함 비활성화 (True → False)
        include_metadata=True
    )
    return search_tool

async def connect_postgres():
    """PostgreSQL 연결 풀을 생성하고 반환합니다."""
    global _db_pool
    if _db_pool is None:
        try:
            logger.info("PostgreSQL 연결 풀 생성 중...")
            _db_pool = await asyncpg.create_pool(
                host=DB_HOST,
                port=DB_PORT,
                database=DB_NAME,
                user=DB_USER,
                password=DB_PASSWORD,
                min_size=5,
                max_size=20,
                command_timeout=60
            )
            logger.info("PostgreSQL 연결 풀 생성 완료")
        except Exception as e:
            logger.error(f"PostgreSQL 연결 풀 생성 오류: {str(e)}", exc_info=True)
            raise
    return _db_pool
    
def extract_ids(retrieved_docs: list[tuple[Document, float]]) -> list[str]:
    """검색된 문서에서 판례정보일련번호를 추출합니다."""
    docs = sorted(retrieved_docs, key=lambda x: x[1], reverse=True) 
    unique_sources = []
    seen_sources = set()

    for doc, score in docs:
        if score >= THRESHOLD_SCORE:  
            source = doc.metadata.get("source")
            if source and source not in seen_sources:
                unique_sources.append(source)
                seen_sources.add(source)

    return unique_sources

def format_date(date_obj):
    """날짜를 포맷팅합니다."""
    if date_obj:
        return date_obj.strftime('%Y. %-m. %-d.')
    return None

def get_next_step(state: dict) -> int:
    """다음 단계 번호를 반환합니다."""
    if "cod_step" in state and state["cod_step"]:
        return state["cod_step"] + 1
    else:
        return 1
    
def get_effective_query(state: dict) -> str:
    """실질적으로 사용할 쿼리를 반환합니다."""
    if "summarized_query" in state and state["summarized_query"]:
        return state["summarized_query"]
    else:
        return state["input_init_query"]
    
def get_effective_docs(state: dict) -> list:
    """실질적으로 사용할 문서를 반환합니다."""
    if "reranked_docs" in state and state["reranked_docs"]:
        return state["reranked_docs"]
    else:
        return state["summarized_docs"]
    
def is_summarization_needed(state: GraphState) -> Literal["summarize", "skip_summarize"]:
    """질의 요약 필요 여부를 판단합니다."""
    try:
        query = state["input_init_query"]
        if len(query) > SUMMARIZATION_THRESHOLD:
            return "summarize"
        else:
            return "skip_summarize"
    except Exception as e:
        logger.error(f"요약 필요 판단 중 오류: {str(e)}", exc_info=True)
        raise Exception(f"요약 필요 판단 중 오류 발생: {e}")
    
def stuff_summarization(state: GraphState) -> GraphState:
    """사용자 질의를 요약합니다."""
    try:
        query = state["input_init_query"]
        doc = [Document(page_content=query)]
        prompt = hub.pull("teddynote/summary-stuff-documents-korean")
        llm = initialize_llm(model_name="gpt-4o")
        stuff_chain = create_stuff_documents_chain(llm, prompt)
        answer = stuff_chain.invoke({"context": doc})

        new_state = GraphState(summarized_query=answer, cod_step=get_next_step(state))
        logger.info("stuff_summarization: 완료")
        return new_state
    except Exception as e:
        logger.error(f"stuff_summarization 실행 오류: {str(e)}", exc_info=True)
        raise Exception(f"stuff_summarization 실행 중 오류 발생: {e}")

def retrieval(state: GraphState) -> GraphState:
    """사용자 질의에 대한 문서를 검색합니다."""
    global _vector_store
    retry_count = 0
    max_retries = 2
    
    while retry_count <= max_retries:
        try:
            faiss_db = initialize_vectorstore()
            query = get_effective_query(state)
            
            results = faiss_db.similarity_search_with_score(query, k=MAX_RETRIEVAL_SOURCES)
            converted_results = [(doc, float(score)) for doc, score in results]
            
            new_state = GraphState(retrieved_docs=converted_results, cod_step=get_next_step(state))
            logger.info("retrieval: 완료")
            return new_state
            
        except Exception as e:
            logger.error(f"retrieval 시도 {retry_count+1}/{max_retries+1} 실패: {str(e)}", exc_info=True)
            
            if retry_count < max_retries:
                # 캐시 무효화 및 벡터스토어 재초기화
                _vector_store = None
                # 초기화 함수 내부 캐시 지우기
                initialize_vectorstore.cache_clear()
                logger.info("벡터스토어 캐시를 초기화하고 재시도합니다...")
                retry_count += 1
            else:
                raise Exception(f"retrieval 실행 중 오류 발생 (최대 재시도 횟수 초과): {e}")

# def retrieval(state: GraphState) -> GraphState:
#     """사용자 질의에 대한 문서를 검색합니다."""
#     try:
#         faiss_db = initialize_vectorstore()
#         query = get_effective_query(state)

#         results = faiss_db.similarity_search_with_score(query, k=MAX_RETRIEVAL_SOURCES)
#         # float32를 float로 변환하여 직렬화 문제 해결
#         converted_results = [(doc, float(score)) for doc, score in results]

#         new_state = GraphState(retrieved_docs=converted_results, cod_step=get_next_step(state))
#         logger.info("retrieval: 완료")
#         return new_state
#     except Exception as e:
#         logger.error(f"retrieval 실행 오류: {str(e)}", exc_info=True)
#         raise Exception(f"retrieval 실행 중 오류 발생: {e}")
    
def is_success_by_retrieval(state: GraphState) -> Literal["success", "fail"]:
    """검색 성공 여부를 판단합니다."""
    try:
        for _, score in state["retrieved_docs"]:
            if score >= THRESHOLD_SCORE:
                return "success"
        return "fail"
    except Exception as e:
        logger.error(f"retrieval 성공 여부 판단 오류: {str(e)}", exc_info=True)
        raise Exception(f"retrieval 성공 여부 판단 중 오류 발생: {e}")
    
async def db_fetcher(state: GraphState) -> GraphState:
    """판례일련정보를 바탕으로 전문을 불러옵니다."""
    try:
        documents = []
        ids = extract_ids(state["retrieved_docs"])
        
        # if not ids:
        #     logger.warning("db_fetcher: 추출된 판례정보일련번호가 없습니다")
        #     return GraphState(db_docs=documents, cod_step=get_next_step(state))
        
        # 데이터베이스 연결 풀 획득
        pool = await connect_postgres()
        
        # 여러 판례 한 번에 조회
        async with pool.acquire() as conn:
            query = """
                SELECT 판례정보일련번호, 사건명, 사건번호, 선고일자, 선고, 법원명, 사건종류명, 판결유형, 전문 
                FROM precedents 
                WHERE 판례정보일련번호 = ANY($1)
            """
            rows = await conn.fetch(query, ids)
            
            for row in rows:
                document = Document(
                    page_content=row['전문'],
                    metadata={
                        "source": row['판례정보일련번호'],
                        "법원명": row['법원명'],
                        "선고일자": format_date(row['선고일자']),
                        "선고": row['선고'],
                        "사건번호": row['사건번호'],
                        "사건명": row['사건명'],
                        "사건종류명": row['사건종류명'],
                        "판결유형": row['판결유형'],
                    }
                )
                documents.append(document)
        
        new_state = GraphState(db_docs=documents, cod_step=get_next_step(state))
        logger.info(f"db_fetcher: 완료 (판례 {len(documents)}개 로드)")
        return new_state
    except Exception as e:
        logger.error(f"db_fetcher 실행 오류: {str(e)}", exc_info=True)
        raise Exception(f"db_fetcher 실행 중 오류 발생: {e}")

async def map_reduce_summarization(state: GraphState) -> GraphState:
    """DB에서 가져온 문서들을 요약합니다."""
    try:
        summaries_results = []
        documents = state["db_docs"]
        
        # if not documents:
        #     logger.warning("map_reduce_summarization: 요약할 문서가 없습니다")
        #     return GraphState(summarized_docs=summaries_results, cod_step=get_next_step(state))
        
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
        
        map_llm = initialize_llm()
        reduce_llm = initialize_llm(model_name="gpt-4o")
        map_prompt = hub.pull("teddynote/map-prompt")
        reduce_prompt = hub.pull("teddynote/reduce-prompt")

        map_chain = map_prompt | map_llm | StrOutputParser()
        reduce_chain = reduce_prompt | reduce_llm | StrOutputParser()

        # 병렬 처리를 위한 작업 목록 생성
        tasks = []
        for doc in documents:
            chunks = text_splitter.split_text(doc.page_content)
            
            # 청크 맵 작업을 비동기로 생성
            task = asyncio.create_task(
                process_document(chunks, doc, map_chain, reduce_chain)
            )
            tasks.append(task)
        
        # 모든 작업이 완료될 때까지 대기
        results = await asyncio.gather(*tasks)
        summaries_results = results
        
        new_state = GraphState(summarized_docs=summaries_results, cod_step=get_next_step(state))
        logger.info(f"map_reduce_summarization: 완료 (문서 {len(summaries_results)}개 요약)")
        return new_state
    except Exception as e:
        logger.error(f"map_reduce_summarization 실행 오류: {str(e)}", exc_info=True)
        raise Exception(f"map_reduce_summarization 실행 중 오류 발생: {e}")
    
async def process_document(chunks, doc, map_chain, reduce_chain):
    """개별 문서를 처리합니다 (map_reduce_summarization의 헬퍼 함수)."""
    mapped_chunks = await map_chain.abatch(chunks)
    reduced_result = await reduce_chain.ainvoke({
        "doc_summaries": mapped_chunks, 
        "language": "Korean"
    })
    
    return Document(
        page_content=reduced_result,
        metadata=doc.metadata
    )
    
def is_rerank_needed(state: GraphState) -> Literal["rerank", "skip_rerank"]:
    """rerank 필요 여부를 판단합니다."""
    try:
        docs = state["summarized_docs"]
        if len(docs) > MAX_FETCHER_IDS:
            return "rerank"
        else:
            return "skip_rerank"
    except Exception as e:
        logger.error(f"rerank 필요 여부 판단 오류: {str(e)}", exc_info=True)
        raise Exception(f"rerank 필요 여부 판단 중 오류 발생: {e}")
    
def reranker(state: GraphState) -> GraphState:
    """요약된 문서들을 rerank합니다."""
    try:
        # tqdm 완전 비활성화
        import os
        os.environ['TQDM_DISABLE'] = '1'

        model = initialize_cross_encoder()
        query = state["input_init_query"]
        docs = state["summarized_docs"]
            
        pairs = [(query, doc.page_content) for doc in docs]
        scores = model.predict(pairs, show_progress_bar=False)

        reranked_docs = sorted(
            zip(docs, scores),
            key=lambda x: x[1],  # score를 기준으로 docs 정렬
            reverse=True
        )

        top_docs = [doc for doc, _ in reranked_docs[:MAX_FETCHER_IDS]]
        
        new_state = GraphState(reranked_docs=top_docs, cod_step=get_next_step(state))
        logger.info(f"reranker: 완료 (상위 {len(top_docs)}개 문서 선택)")
        return new_state
    except Exception as e:
        logger.error(f"reranker 실행 오류: {str(e)}", exc_info=True)
        raise Exception(f"reranker 실행 중 오류 발생: {e}")
    
async def generation(state: GraphState) -> GraphState:
    """최종 응답을 생성합니다."""
    try:
        prompt_template = """
        ================ System Message ================

        당신은 법률 전문가 AI 어시스턴트입니다.
        아래 Summaries는 실제 법원 판결 요약입니다.
        사용자 질문과 관련된 판례들을 간결하게 축약하지 말고, 사건의 흐름이 자연스럽게 드러나도록 자세히 서술하십시오.

        ================ 출력 형식 안내 =================

        📜 관련 판례 요약  
        Summaries의 각 항목은 반드시 하나의 번호(1., 2., 3., ...)로 대응하여 출력하십시오.  
        판례는 절대로 생략하지 말고 모두 작성해야 합니다.  
        사용자 질문과 관련된 요소(예: 폭행, 위협, 증언, 피해자 진술의 신빙성 등)는 강조하십시오.
        판례 설명 후 "연관성 해설"을 작성하십시오.
        연관성 해설: 해당 판례가 사용자 질문과 어떤 법적 유사점 또는 차이점을 가지며, 어떤 시사점을 주는지를 설명하십시오.

        💬 사용자 질문에 대한 답변  
        위 요약 내용을 바탕으로, 사용자 질문에 대해 법적 관점에서 실질적인 조언을 제공하십시오.  
        (예: 증언의 법적 효력, 반복된 위협에 대한 추가 고소 가능성, 피해자 보호조치 등)  

        ※ 전체 내용은 반드시 한국어로 작성하십시오.  
        ※ 판례 요약을 축약하거나 형식적으로 반복하지 마십시오.  
        ※ 판례는 개별 문단으로 구성하며, 질문과의 연관성을 드러내십시오.
        ※ "연관성 해설"은 각 판례 요약과 함께 반드시 작성하십시오.

        ================ Summaries =====================
        {summaries}

        ================ Question ======================
        {question}

        ================ Answer ========================
        """

        llm = initialize_llm(model_name="gpt-4o")
        prompt = PromptTemplate(
            input_variables=["summaries", "question"],
            template=prompt_template,
        )
        
        chain = prompt | llm | StrOutputParser()
        summaries = get_effective_docs(state)
        question = get_effective_query(state)
        
        # 요약 또는 문서가 없는 경우 처리
        if not summaries:
            logger.warning("generation: 처리할 문서가 없습니다")
            result = "죄송합니다. 귀하의 질문과 관련된 판례를 찾을 수 없습니다. 다른 방식으로 질문을 표현해 보시거나, 더 구체적인 정보를 제공해 주시면 도움이 될 수 있습니다."
        else:
            result = await chain.ainvoke({"summaries": summaries, "question": question})

            # 참고판례 정보 덧붙이기
            reference_cases = "\n\n참고판례:"
            for doc in summaries:
                metadata = doc.metadata
                court_name = metadata.get("법원명", "")
                decision_date = metadata.get("선고일자", "")
                decision = metadata.get("선고", "")
                case_number = metadata.get("사건번호", "")
                case_name = metadata.get("사건명", "")
                reference_cases += f"\n- {court_name} {decision_date} {decision} {case_number} {case_name}"

            result += reference_cases

        # 면책 조항 추가
        result += "\n\n※위 AI답변은 법률 자문을 대체할 수 없습니다. 구체적인 법률 자문은 반드시 변호사와 상담하시기 바랍니다."

        new_state = GraphState(result=result, cod_step=get_next_step(state))
        logger.info("generation: 완료")
        return new_state
    except Exception as e:
        logger.error(f"generation 실행 오류: {str(e)}", exc_info=True)
        raise Exception(f"generation 실행 중 오류 발생: {e}")

async def web_search_agent(state: GraphState) -> GraphState:
    """웹 검색을 사용하여 응답을 생성합니다."""
    try:
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system", 
                    "You are a helpful legal assistant specializing in providing accurate and reliable information, with access to a tool called 'search_tool' for finding legal information."
                    "당신은 정확하고 신뢰할 수 있는 정보를 제공하는 법률 전문가입니다"
                    "'search_tool'이라는 도구를 사용하여 법률 정보를 찾을 수 있습니다."
                    "반드시 한글로 작성해주세요"
                    "작성방법: \n"
                    "1. 답변의 맨 아래쪽에 참고url를 적을 수 있는 항목란을 만들어주세요.\n"
                    "2. 참고url 항목에 답변에 대한 모든 정보들의 출처 url을 정리해서 기입해주세요\n"
                    "3. 출처url은 최대한 자세하게 기입해주세요\n"
                ),
                ("human", "{input}"),
                ("placeholder", "{agent_scratchpad}"),
            ]
        )
        search_tool = initialize_search_tool()
        tools = [search_tool]
        llm = initialize_llm()

        agent = create_tool_calling_agent(llm, tools, prompt)
        agent_executor = AgentExecutor(
            agent=agent,
            tools=tools,
            verbose=True,
            handle_parsing_errors=True,
        )

        question = get_effective_query(state)
        logger.info(f"web_search_agent: 검색 시작 - 쿼리: '{question}'")
        
        agent_answer = await agent_executor.ainvoke({"input": question})
        result = agent_answer["output"]
        result += "\n\n※위 AI답변은 법률 자문을 대체할 수 없습니다. 구체적인 법률 자문은 반드시 변호사와 상담하시기 바랍니다."

        new_state = GraphState(result=result, cod_step=get_next_step(state))
        logger.info("web_search_agent: 완료")
        return new_state
    except Exception as e:
        logger.error(f"web_search_agent 실행 오류: {str(e)}", exc_info=True)
        raise Exception(f"web_search_agent 실행 중 오류 발생: {e}")

def get_compiled_graph():
    """
    컴파일된 그래프를 반환합니다. 싱글톤 패턴을 적용하여
    한 번만 컴파일되도록 합니다.
    """
    global _compiled_graph

    if _compiled_graph is None:
        logger.info("LangGraph 워크플로우 컴파일 시작")
        
        # 체크포인터 생성
        memory = MemorySaver()
        
        # 그래프 초기화
        workflow = StateGraph(GraphState)

        # 노드 추가
        workflow.add_node("stuff_summarization", stuff_summarization)
        workflow.add_node("retrieval", retrieval)
        workflow.add_node("db_fetcher", db_fetcher)
        workflow.add_node("map_reduce_summarization", map_reduce_summarization)
        workflow.add_node("reranker", reranker)
        workflow.add_node("generation", generation)
        workflow.add_node("web_search_agent", web_search_agent)

        # 엣지 및 조건부 엣지 추가
        workflow.add_conditional_edges(START, is_summarization_needed, {
            "summarize": "stuff_summarization",
            "skip_summarize": "retrieval"
        })
        workflow.add_edge("stuff_summarization", "retrieval")

        workflow.add_conditional_edges("retrieval", is_success_by_retrieval, {
            "success": "db_fetcher",
            "fail": "web_search_agent"
        })

        # retrieval: SUCCESS
        workflow.add_edge("db_fetcher", "map_reduce_summarization")
        workflow.add_conditional_edges("map_reduce_summarization", is_rerank_needed, {
            "rerank": "reranker",
            "skip_rerank": "generation"
        })
        workflow.add_edge("reranker", "generation")
        workflow.add_edge("generation", END)

        # retrieval: FAIL
        workflow.add_edge("web_search_agent", END)

        # 그래프 컴파일 (체크포인터와 함께)
        _compiled_graph = workflow.compile(checkpointer=memory)
        logger.info("LangGraph 워크플로우 컴파일 완료")
    
    return _compiled_graph

async def generate_ai_response(question_title: str, question_content: str) -> str:
    """
    질문 내용을 바탕으로 AI 응답을 비동기적으로 생성합니다.
    
    Args:
        question_content: 사용자 질문 내용
    
    Returns:
        생성된 AI 응답 문자열
    """
    try:
        # 세마포어를 사용하여 동시 접근 제어
        async with _model_semaphore:
            # 사전 초기화: 무거운 리소스는 미리 로드
            initialize_embedding_model()
            
            # 컴파일된 그래프 가져오기
            app = get_compiled_graph()
            
            # 요청별 고유 ID 생성
            request_id = str(uuid.uuid4())
            logger.info(f"응답 생성 시작 [요청 ID: {request_id}]")
            
            # 구성 설정 - thread_id만 전달
            config = RunnableConfig(
                recursion_limit=10, 
                configurable={"thread_id": request_id}
            )

            # 제목과 내용을 결합
            combined_query = f"{question_title}\n{question_content}"
            logger.info(f"결합된 질의: {combined_query[:100]}...")
            
            # 입력 상태 생성
            inputs = GraphState(input_init_query=question_content)
            
            # 그래프 실행 (비동기)
            outputs = await app.ainvoke(inputs, config=config)
            
            logger.info(f"응답 생성 완료 [요청 ID: {request_id}]")
            
            # 결과 반환
            if "result" in outputs and outputs["result"]:
                return outputs["result"]
            else:
                return "죄송합니다. 응답을 생성하는 중 오류가 발생했습니다."
        
    except Exception as e:
        error_msg = f"응답 생성 중 오류 발생: {str(e)}"
        logger.error(error_msg, exc_info=True)
        return f"죄송합니다. 질문 처리 중 오류가 발생했습니다: {str(e)}"

# 프로그램 시작 시 모델 사전 로드
def preload_models():
    """주요 모델을 미리 로드하여 첫 요청 지연 시간을 줄입니다."""
    try:        
        logger.info("모델 사전 로드 시작")
        
        # 모델 로드
        embedding_model = initialize_embedding_model()
        vector_store = initialize_vectorstore()
        cross_encoder = initialize_cross_encoder()
        
        # 모델 테스트 (간단한 입력으로 실제 작동 확인)
        test_text = "모델 초기화 테스트용 텍스트"
        try:
            _ = embedding_model.embed_query(test_text)
            logger.info("임베딩 모델 테스트 성공")
            
            test_pairs = [(test_text, "테스트 문서입니다.")]
            _ = cross_encoder.predict(test_pairs)
            logger.info("크로스 인코더 테스트 성공")

        except Exception as e:
            logger.error(f"모델 테스트 실패: {str(e)}")
            raise
        
        logger.info("모델 사전 로드 완료")
        return True
    except Exception as e:
        logger.error(f"모델 사전 로드 실패: {str(e)}", exc_info=True)
        return False

# ======================================================================================
# 파일 하단에 추가 - 테스트 코드
# async def test_response():
#     """간단한 테스트 쿼리로 전체 파이프라인을 테스트합니다."""
    
#     # 전역 변수 정의 (파일 시작 부분에 이 변수들이 없는 경우)
#     global _embedding_model, _vector_store, _cross_encoder, _db_pool, _compiled_graph
#     _embedding_model = None
#     _vector_store = None
#     _cross_encoder = None
#     _db_pool = None
#     _compiled_graph = None
    
#     test_query = """
#     친한 친구가 연루된 사건에서 제가 참고인으로 조사를 받았는데, 같은 사건의 또 다른 참고인이 사실과 전혀 다른 말을 해서 제가 오히려 불리한 입장에 처하게 됐습니다. 조사 후 알게 된 건데, 그 참고인은 가해자 측과 평소에 매우 친한 사이였습니다. 제게 불리하게 진술한 내용 중 몇 가지는 명백한 허위고, 이를 반박할 자료도 확보해두었습니다. 이런 식으로 수사기관에서 일부러 거짓말을 하여 사건에 영향을 끼치는 경우, 위증죄로 처벌을 받을 수 있을까요?
#     """
    
#     logger.info("테스트 시작 - 쿼리: %s", test_query[:50] + "...")
    
#     # 모델 미리 로드
#     preload_models()
    
#     # 응답 생성
#     response = await generate_ai_response(test_query)
    
#     logger.info("테스트 응답 생성 완료")
#     logger.info("응답 길이: %d 자", len(response))
#     logger.info("응답 일부: %s", response[:200] + "...")
    
#     return response

# # 여러 요청을 테스트하는 함수
# async def test_multiple_queries():
#     """여러 질문을 연속으로 처리하여 전역 리소스 공유를 테스트합니다."""
    
#     # 전역 리소스가 초기화 되었는지 확인하는 플래그
#     resource_initialized = False
    
#     # 테스트할 여러 질문
#     test_queries = [
#         {
#             "content": "부모님이 재혼하시면서 배우자 쪽 자녀들과 함께 살게 됐습니다. 그런데 아버지가 돌아가신 후, 새어머니와 그 자녀들이 유산 전부를 가져가려고 합니다. 저는 법적인 자녀인데도 상속받을 수 없다는 식으로 나오고 있습니다. 재혼 가정에서는 상속이 어떻게 진행되는지, 저도 권리를 주장할 수 있는지 알고 싶습니다."
#         },
#         {
#             "content": "횡단보도를 건너다 무단횡단 차량에 부딪혀 다쳤는데, 나중에 알고 보니 그 차량이 자동차 보험에 가입되어 있지 않았습니다. 상대방은 병원비도 못 주겠다며 나몰라라 하고 있는데, 이런 경우 어디에 도움을 요청하고 어떤 절차로 보상받을 수 있을까요?"
#         },
#         {
#             "content": "직접 그린 그림을 인스타그램에 올렸는데, 어느 쇼핑몰에서 똑같은 디자인을 티셔츠에 인쇄해 판매하고 있는 걸 발견했습니다. 연락했더니 “참고만 했다”고 부인하는데, 원본과 비교해도 거의 동일합니다. 이런 경우 저작권 침해로 법적 조치를 취할 수 있을까요?"
#         }
#     ]
    
#     print("\n" + "=" * 80)
#     print("여러 요청 연속 처리 테스트 시작")
#     print("=" * 80)
    
#     # 모델 사전 로드 (첫 요청 전 한 번만 수행)
#     print("\n모델 초기화 중...\n")
#     preload_models()
    
#     # 요청별 처리 시간 및 전역 리소스 상태 확인
#     for i, query in enumerate(test_queries, 1):
#         start_time = time.time()
        
#         print(f"\n[요청 {i}/{len(test_queries)}] 처리 중...")
        
#         # 첫 요청 이후에는 전역 리소스가 초기화되어 있어야 함
#         if i > 1:
#             if _embedding_model is not None and _vector_store is not None and _cross_encoder is not None:
#                 resource_initialized = True
#                 print("✅ 전역 리소스가 이미 초기화되어 있습니다.")
#             else:
#                 resource_initialized = False
#                 print("❌ 전역 리소스가 초기화되지 않았습니다!")
        
#         # 응답 생성
#         response = await generate_ai_response(query["content"])
        
#         # 처리 시간 계산
#         elapsed_time = time.time() - start_time
        
#         print(f"\n[요청 {i}/{len(test_queries)}] 처리 완료 (소요 시간: {elapsed_time:.2f}초)")
#         print(f"응답 길이: {len(response)} 자")
#         print(f"응답: {response}")
        
#         # 메모리 사용량 출력 (선택 사항)
#         try:
#             import psutil
#             process = psutil.Process()
#             memory_mb = process.memory_info().rss / 1024 / 1024
#             print(f"현재 메모리 사용량: {memory_mb:.2f} MB")
#         except ImportError:
#             print("psutil 라이브러리가 설치되지 않아 메모리 사용량을 표시할 수 없습니다.")
    
#     print("\n" + "=" * 80)
#     print("모든 요청 처리 완료")
#     print("=" * 80)
    
#     # 리소스 공유 결과 요약
#     print(f"\n리소스 공유 상태: {'성공' if resource_initialized else '실패'}")
#     print(f"임베딩 모델: {'초기화됨' if _embedding_model is not None else '초기화되지 않음'}")
#     print(f"벡터 스토어: {'초기화됨' if _vector_store is not None else '초기화되지 않음'}")
#     print(f"크로스 인코더: {'초기화됨' if _cross_encoder is not None else '초기화되지 않음'}")
#     print(f"DB 풀: {'초기화됨' if _db_pool is not None else '초기화되지 않음'}")
#     print(f"컴파일된 그래프: {'초기화됨' if _compiled_graph is not None else '초기화되지 않음'}")
    
#     return "여러 요청 연속 처리 테스트 완료"

# 스크립트가 직접 실행될 때 테스트 코드 실행
# if __name__ == "__main__":
#     import asyncio
#     import time  # 시간 측정을 위해 추가
    
#     # 경고 필터링 (메시지 기반)
#     import warnings
#     warnings.filterwarnings("ignore", message=".*API key must be provided when using hosted LangSmith API.*")
    
#     # 로그 레벨 조정
#     logging.getLogger("httpx").setLevel(logging.WARNING)
#     logging.getLogger("langchain").setLevel(logging.WARNING)
    
#     # 테스트 실행
#     print("=" * 80)
#     print("LangGraph 프로세서 테스트 시작")
#     print("=" * 80)
    
#     # 단일 테스트 또는 다중 테스트 선택
#     test_single_query = True  # 단일 쿼리 테스트 여부
    
#     if test_single_query:
#         # 단일 쿼리 테스트
#         response = asyncio.run(test_response())
        
#         print("\n" + "=" * 40 + " 응답 결과 " + "=" * 40)
#         print(response)
#         print("=" * 80)
#     else:
#         # 여러 쿼리 연속 테스트
#         asyncio.run(test_multiple_queries())