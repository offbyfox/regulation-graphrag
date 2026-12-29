"""
FastAPI 엔드포인트
"""
import logging
from fastapi import APIRouter, HTTPException, status
from fastapi.responses import JSONResponse

from .schemas import (
    QueryRequest,
    QueryResponse,
    HealthResponse,
    ErrorResponse,
    ArticleInfo,
    ClassificationInfo,
    GenerationInfo,
    MetricsInfo
)

logger = logging.getLogger(__name__)

# APIRouter 생성
router = APIRouter()


# ============================================================
# Global Workflow Instance (main.py에서 초기화)
# ============================================================
workflow = None
workflow_nodes = None


def initialize_workflow(workflow_instance, nodes_instance):
    """워크플로우 인스턴스 초기화"""
    global workflow, workflow_nodes
    workflow = workflow_instance
    workflow_nodes = nodes_instance
    logger.info("Workflow instances initialized in endpoints")


# ============================================================
# API Endpoints
# ============================================================

@router.post(
    "/query",
    response_model=QueryResponse,
    summary="학칙 질의응답",
    description="학칙에 대한 질문을 처리하고 답변을 생성합니다",
    response_description="질문에 대한 답변과 관련 정보",
    tags=["Query"]
)
async def process_query(request: QueryRequest):
    """
    학칙 질의응답 엔드포인트
    
    - **query**: 사용자 질문 (필수)
    - **output_format**: 응답 형식 (markdown 또는 json, 기본값: markdown)
    - **max_articles**: 최대 검색 조문 수 (1-10, 기본값: 5)
    - **enable_validation**: 환각 검증 활성화 (기본값: True)
    """
    try:
        if workflow is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Workflow not initialized"
            )

        # 상태 생성
        from src.workflow.state_manager import create_initial_state, get_default_config

        config = get_default_config()
        config["retrieval_top_k"] = request.max_articles
        config["enable_validation"] = request.enable_validation
        config["output_format"] = request.output_format

        state = create_initial_state(request.query, config)

        # 워크플로우 실행
        logger.info(f"Processing query: {request.query[:50]}...")
        result = workflow.invoke(state, config={"recursion_limit": 100})

        # 에러 확인
        if result.get("error"):
            logger.error(f"Workflow error: {result['error']}")
            return QueryResponse(
                success=False,
                query=request.query,
                answer="",
                error=result["error"]
            )

        # 응답 생성
        classification = result.get("classification")
        retrieved_articles = result.get("retrieved_articles", [])
        generation = result.get("generation")
        metrics = result.get("metrics", {})

        # 답변 추출
        answer = ""
        if generation:
            if request.output_format == "json":
                answer = generation.get("formatted_response", generation.get("raw_response", ""))
            else:
                answer = generation.get("formatted_response", generation.get("raw_response", ""))

        # ArticleInfo 변환
        article_info_list = []
        for article in retrieved_articles:
            article_info_list.append(ArticleInfo(
                article_id=article.get("article_id", ""),
                article_number=article.get("article_number", 0),
                article_title=article.get("article_title", ""),
                content=article.get("content", ""),
                score=article.get("score", 0.0),
                keywords=article.get("keywords", [])
            ))

        # ClassificationInfo 변환
        classification_info = None
        if classification:
            classification_info = ClassificationInfo(
                query_type=classification.get("query_type", "complex"),
                query_type_name=classification.get("query_type_name", "복합 질문"),
                confidence=classification.get("confidence", 0.0),
                classification_method=classification.get("classification_method", "llm")
            )

        # GenerationInfo 변환
        generation_info = None
        if generation:
            # cited_articles를 dict에서 string 리스트로 변환
            cited_articles_raw = generation.get("cited_articles", [])
            cited_articles = [
                art["article_id"] if isinstance(art, dict) else art
                for art in cited_articles_raw
            ]

            generation_info = GenerationInfo(
                raw_response=generation.get("raw_response", ""),
                formatted_response=generation.get("formatted_response", ""),
                cited_articles=cited_articles,
                validation_passed=generation.get("validation_passed", True),
                validation_warnings=generation.get("validation_warnings", [])
            )

        # MetricsInfo 변환
        metrics_info = MetricsInfo(
            total_time_ms=metrics.get("total_time", 0.0),
            query_analysis_ms=metrics.get("query_analysis", None),
            retrieval_ms=metrics.get("retrieval", None),
            generation_ms=metrics.get("generation", None),
            validation_ms=metrics.get("validation", None)
        )

        return QueryResponse(
            success=True,
            query=request.query,
            answer=answer,
            classification=classification_info,
            retrieved_articles=article_info_list,
            generation=generation_info,
            metrics=metrics_info
        )

    except Exception as e:
        logger.exception("Error processing query")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal server error: {str(e)}"
        )


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="헬스체크",
    description="시스템 상태 확인",
    tags=["System"]
)
async def health_check():
    """
    시스템 헬스체크
    
    각 컴포넌트의 상태를 확인합니다:
    - EXAONE 모델
    - FAISS 인덱스
    - Neo4j 데이터베이스
    """
    try:
        components = {
            "exaone": False,
            "faiss": False,
            "neo4j": False
        }

        # EXAONE 체크
        if workflow_nodes and hasattr(workflow_nodes, 'generator'):
            components["exaone"] = workflow_nodes.generator is not None

        # FAISS 체크
        if workflow_nodes and hasattr(workflow_nodes, 'retriever'):
            components["faiss"] = workflow_nodes.retriever is not None

        # Neo4j 체크
        if workflow_nodes and hasattr(workflow_nodes, 'retriever'):
            try:
                # HybridRetriever에 graph_query가 있는지 확인
                retriever = workflow_nodes.retriever
                if hasattr(retriever, 'graph_query'):
                    components["neo4j"] = retriever.graph_query is not None
            except:
                components["neo4j"] = False

        # 전체 상태 결정
        all_healthy = all(components.values())
        status_val = "healthy" if all_healthy else "unhealthy"
        message = "All systems operational" if all_healthy else "Some components are unavailable"

        return HealthResponse(
            status=status_val,
            version="1.0.0",
            components=components,
            message=message
        )

    except Exception as e:
        logger.exception("Health check failed")
        return HealthResponse(
            status="unhealthy",
            version="1.0.0",
            components={"exaone": False, "faiss": False, "neo4j": False},
            message=f"Health check failed: {str(e)}"
        )


@router.get(
    "/",
    summary="API 정보",
    description="API 기본 정보",
    tags=["System"]
)
async def root():
    """API 기본 정보"""
    return {
        "name": "학칙 RAG API",
        "version": "1.0.0",
        "description": "EXAONE 4.0 32B + GraphRAG + LangGraph 기반 학칙 질의응답 시스템",
        "endpoints": {
            "query": "/api/v1/query",
            "health": "/api/v1/health",
            "docs": "/docs",
            "redoc": "/redoc"
        }
    }
