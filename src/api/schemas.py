"""
FastAPI Request/Response 스키마
"""
from typing import List, Optional, Dict, Any, Literal
from pydantic import BaseModel, Field


# ============================================================
# Request Schemas
# ============================================================

class QueryRequest(BaseModel):
    """질문 요청"""
    query: str = Field(..., description="사용자 질문", min_length=1, max_length=500)
    output_format: Literal["markdown", "json"] = Field(
        default="markdown",
        description="응답 형식"
    )
    max_articles: Optional[int] = Field(
        default=5,
        description="최대 검색 조문 수",
        ge=1,
        le=10
    )
    enable_validation: Optional[bool] = Field(
        default=True,
        description="환각 검증 활성화"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "query": "휴학 신청 방법이 궁금합니다",
                "output_format": "markdown",
                "max_articles": 5,
                "enable_validation": True
            }
        }


# ============================================================
# Response Schemas
# ============================================================

class ArticleInfo(BaseModel):
    """조문 정보"""
    article_id: str = Field(..., description="조문 ID (예: 제15조)")
    article_number: int = Field(..., description="조문 번호")
    article_title: str = Field(..., description="조문 제목")
    content: str = Field(..., description="조문 내용")
    score: float = Field(..., description="유사도 점수", ge=0, le=1)
    keywords: List[str] = Field(default_factory=list, description="키워드")


class ClassificationInfo(BaseModel):
    """질문 분류 정보"""
    query_type: Literal["direct_article", "procedure", "qualification", "sanction", "facility", "complex"] = Field(
        ...,
        description="질문 타입"
    )
    query_type_name: str = Field(..., description="질문 타입 한글명")
    confidence: float = Field(..., description="신뢰도", ge=0, le=1)
    classification_method: Literal["llm", "keyword"] = Field(..., description="분류 방법")


class GenerationInfo(BaseModel):
    """생성 정보"""
    raw_response: str = Field(..., description="원본 응답")
    formatted_response: str = Field(..., description="포맷팅된 응답")
    cited_articles: List[str] = Field(default_factory=list, description="인용 조문 목록")
    validation_passed: bool = Field(..., description="검증 통과 여부")
    validation_warnings: List[str] = Field(default_factory=list, description="검증 경고")


class MetricsInfo(BaseModel):
    """성능 메트릭"""
    total_time_ms: float = Field(..., description="총 실행 시간 (ms)")
    query_analysis_ms: Optional[float] = Field(None, description="질문 분석 시간 (ms)")
    retrieval_ms: Optional[float] = Field(None, description="검색 시간 (ms)")
    generation_ms: Optional[float] = Field(None, description="생성 시간 (ms)")
    validation_ms: Optional[float] = Field(None, description="검증 시간 (ms)")


class QueryResponse(BaseModel):
    """질문 응답"""
    success: bool = Field(..., description="성공 여부")
    query: str = Field(..., description="원본 질문")
    answer: str = Field(..., description="답변")
    classification: Optional[ClassificationInfo] = Field(None, description="질문 분류 정보")
    retrieved_articles: List[ArticleInfo] = Field(default_factory=list, description="검색된 조문")
    generation: Optional[GenerationInfo] = Field(None, description="생성 정보")
    metrics: Optional[MetricsInfo] = Field(None, description="성능 메트릭")
    error: Optional[str] = Field(None, description="에러 메시지")

    class Config:
        json_schema_extra = {
            "example": {
                "success": True,
                "query": "휴학 신청 방법이 궁금합니다",
                "answer": "학칙에 따르면...",
                "classification": {
                    "query_type": "procedure",
                    "query_type_name": "절차 문의",
                    "confidence": 0.85,
                    "classification_method": "llm"
                },
                "retrieved_articles": [],
                "metrics": {
                    "total_time_ms": 9700.0,
                    "query_analysis_ms": 200.0,
                    "retrieval_ms": 100.0,
                    "generation_ms": 2300.0,
                    "validation_ms": 10.0
                }
            }
        }


class HealthResponse(BaseModel):
    """헬스체크 응답"""
    status: Literal["healthy", "unhealthy"] = Field(..., description="서비스 상태")
    version: str = Field(..., description="버전")
    components: Dict[str, bool] = Field(..., description="컴포넌트 상태")
    message: Optional[str] = Field(None, description="상태 메시지")

    class Config:
        json_schema_extra = {
            "example": {
                "status": "healthy",
                "version": "1.0.0",
                "components": {
                    "exaone": True,
                    "faiss": True,
                    "neo4j": True
                },
                "message": "All systems operational"
            }
        }


class ErrorResponse(BaseModel):
    """에러 응답"""
    success: bool = Field(default=False, description="성공 여부")
    error: str = Field(..., description="에러 메시지")
    error_code: Optional[str] = Field(None, description="에러 코드")
    detail: Optional[Dict[str, Any]] = Field(None, description="상세 정보")

    class Config:
        json_schema_extra = {
            "example": {
                "success": False,
                "error": "Invalid request parameters",
                "error_code": "VALIDATION_ERROR",
                "detail": {
                    "field": "query",
                    "message": "Query is required"
                }
            }
        }
