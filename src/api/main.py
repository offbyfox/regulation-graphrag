"""
FastAPI 메인 애플리케이션
"""
import logging
import sys
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles

# 프로젝트 루트를 sys.path에 추가
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.api.endpoints import router, initialize_workflow
from src.workflow.graph_builder import RAGWorkflowBuilder
from src.workflow.nodes import WorkflowNodes
from src.workflow.state_manager import get_default_config
from src.generation.exaone_generator import ExaoneGenerator
from src.generation.query_classifier import QueryClassifier
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.faiss_retriever import FAISSRetriever
from src.retrieval.embedding_generator import EmbeddingGenerator
from src.knowledge_graph.neo4j_connector import Neo4jConnector
from src.knowledge_graph.graph_query_engine import GraphQueryEngine
from src.generation.response_formatter import ResponseFormatter

# 로깅 설정
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# ============================================================
# 글로벌 변수
# ============================================================
workflow_instance = None
nodes_instance = None
neo4j_connector = None


# ============================================================
# Lifespan Context Manager
# ============================================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    """애플리케이션 시작/종료 처리"""
    global workflow_instance, nodes_instance, neo4j_connector

    # Startup
    logger.info("=" * 80)
    logger.info("학칙 RAG API 시작")
    logger.info("=" * 80)

    try:
        # 1. EXAONE Generator 초기화
        logger.info("[1/6] EXAONE 4.0 32B 로딩...")
        generator = ExaoneGenerator(
            model_name="LGAI-EXAONE/EXAONE-4.0-32B-AWQ",
            device="cuda:1",
            max_new_tokens=512,
            temperature=0.4,
            top_p=0.95
        )
        logger.info("  ✓ EXAONE 로딩 완료")

        # 2. Embedding Generator 초기화
        logger.info("[2/6] BGE-M3 임베딩 모델 로딩...")
        embedding_gen = EmbeddingGenerator(
            model_name="BAAI/bge-m3",
            device="cuda:0"
        )
        logger.info("  ✓ 임베딩 모델 로딩 완료")

        # 3. FAISS Retriever 초기화 및 인덱스 로드
        logger.info("[3/6] FAISS 인덱스 로딩...")
        faiss_retriever = FAISSRetriever(
            dimension=1024,
            index_type="Flat",
            use_gpu=True,
            gpu_id=0
        )
        faiss_retriever.load_index("data/indexes/faiss_flat")

        # 조문 데이터 로드
        import json
        with open("data/processed/articles.json", "r", encoding="utf-8") as f:
            articles = json.load(f)
        faiss_retriever.articles_data = {a["article_id"]: a for a in articles}
        logger.info("  ✓ FAISS 인덱스 로딩 완료")

        # 4. Neo4j 연결
        logger.info("[4/6] Neo4j 연결...")
        neo4j_connector = Neo4jConnector(
            uri="bolt://localhost:7687",
            user="neo4j",
            password="hakchick_password"
        )
        graph_query = GraphQueryEngine(neo4j_connector)
        logger.info("  ✓ Neo4j 연결 완료")

        # 5. Hybrid Retriever 초기화
        logger.info("[5/6] Hybrid Retriever 초기화...")
        hybrid_retriever = HybridRetriever(
            faiss_retriever=faiss_retriever,
            graph_engine=graph_query,
            vector_weight=0.7,
            graph_weight=0.3
        )
        logger.info("  ✓ Hybrid Retriever 초기화 완료")

        # 6. QueryClassifier 초기화
        logger.info("[6/8] QueryClassifier 초기화...")
        classifier = QueryClassifier(llm_generator=generator, use_llm=True)
        logger.info("  ✓ QueryClassifier 초기화 완료")

        # 7. Response Formatter 초기화
        formatter = ResponseFormatter()

        # 8. Workflow Config 및 Nodes 초기화
        logger.info("[7/8] LangGraph 워크플로우 빌드...")
        config = get_default_config()
        nodes_instance = WorkflowNodes(
            classifier=classifier,
            retriever=hybrid_retriever,
            generator=generator,
            formatter=formatter,
            config=config,
            embedding_generator=embedding_gen
        )

        # 8. Workflow Builder
        builder = RAGWorkflowBuilder(
            nodes=nodes_instance,
            enable_retry=True,
            max_retries=2
        )
        workflow_instance = builder.build()
        logger.info("  ✓ LangGraph 워크플로우 빌드 완료")

        # 9. Endpoints에 워크플로우 전달
        initialize_workflow(workflow_instance, nodes_instance)
        logger.info("  ✓ Endpoints 초기화 완료")

        logger.info("=" * 80)
        logger.info("✅ 모든 컴포넌트 초기화 완료!")
        logger.info("=" * 80)

    except Exception as e:
        logger.error(f"❌ 초기화 실패: {e}", exc_info=True)
        raise

    yield  # 여기서 애플리케이션 실행

    # Shutdown
    logger.info("=" * 80)
    logger.info("시스템 종료 중...")
    logger.info("=" * 80)

    # vLLM 엔진 명시적 종료 및 GPU 메모리 해제
    try:
        if generator and hasattr(generator, 'llm'):
            logger.info("  - vLLM 엔진 종료 중...")
            del generator.llm
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            logger.info("  ✓ vLLM GPU 메모리 해제 완료")
    except Exception as e:
        logger.warning(f"  ⚠️ vLLM 종료 중 오류 (무시): {e}")

    if neo4j_connector:
        neo4j_connector.close()
        logger.info("  ✓ Neo4j 연결 종료")

    logger.info("  ✓ 시스템 종료 완료")


# ============================================================
# FastAPI 앱 생성
# ============================================================
app = FastAPI(
    title="학칙 RAG API",
    description="""
    # 학칙 질의응답 시스템
    
    **기술 스택**:
    - LLM: EXAONE 4.0 32B (vLLM + AWQ Marlin)
    - Embedding: BGE-M3 (1024 dim)
    - Vector DB: FAISS-GPU
    - Graph DB: Neo4j (GraphRAG)
    - Orchestration: LangGraph
    
    **성능**:
    - 평균 응답 시간: ~9.7초
    - 질문 분류 정확도: 100%
    - 성공률: 100%
    """,
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# CORS 설정
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 프로덕션에서는 특정 도메인만 허용
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 정적 파일 서빙 (캐시 방지)
static_path = Path(__file__).parent / "static"

class NoCacheStaticFiles(StaticFiles):
    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
        return response

app.mount("/static", NoCacheStaticFiles(directory=str(static_path)), name="static")

# Router 등록
app.include_router(router, prefix="/api/v1", tags=["API v1"])


# ============================================================
# 라우트
# ============================================================
@app.get("/")
async def root():
    """루트 경로 - 웹 UI 반환"""
    return FileResponse(str(static_path / "index.html"))


# ============================================================
# 에러 핸들러
# ============================================================
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """전역 에러 핸들러"""
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "success": False,
            "error": "Internal server error",
            "detail": str(exc)
        }
    )


# ============================================================
# 메인 실행
# ============================================================
if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=False,  # vLLM 사용시 reload=False 권장
        log_level="info"
    )
