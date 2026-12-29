# -*- coding: utf-8 -*-
"""
LangGraph Workflow State Manager

학칙 RAG 시스템의 전체 실행 상태를 TypedDict로 정의
각 노드는 이 상태를 읽고 수정하며 다음 노드로 전달
"""

from typing import TypedDict, List, Dict, Optional, Literal, Any
from datetime import datetime


class ArticleMetadata(TypedDict):
    """검색된 조문 메타데이터"""
    article_id: str
    article_number: int
    article_title: str
    chapter: str
    section: Optional[str]
    content: str
    score: float
    keywords: List[str]
    responsible_dept: Optional[str]


class QueryClassification(TypedDict):
    """질문 분류 결과"""
    query_type: Literal["direct_article", "procedure", "qualification", "sanction", "facility", "complex"]
    query_type_name: str
    confidence: float
    use_reasoning: bool
    temperature: float
    top_p: float
    classification_method: Literal["llm", "keyword"]


class GenerationResult(TypedDict):
    """답변 생성 결과"""
    raw_response: str
    formatted_response: str
    cited_articles: List[str]
    validation_passed: bool
    validation_warnings: List[str]


class WorkflowMetrics(TypedDict):
    """워크플로우 실행 메트릭"""
    start_time: str
    end_time: Optional[str]
    total_duration_ms: Optional[float]
    query_analysis_ms: Optional[float]
    retrieval_ms: Optional[float]
    generation_ms: Optional[float]
    validation_ms: Optional[float]


class RAGWorkflowState(TypedDict, total=False):
    """LangGraph 워크플로우 전체 상태 (total=False: 모든 필드 선택적)"""
    
    # Input
    query: str
    session_id: Optional[str]
    user_id: Optional[str]
    
    # Stage 1: Classification
    classification: Optional[QueryClassification]
    
    # Stage 2: Retrieval
    retrieved_articles: Optional[List[ArticleMetadata]]
    retrieval_method: Optional[Literal["vector", "graph", "hybrid"]]
    
    # Stage 3: Generation
    generation: Optional[GenerationResult]
    
    # Stage 4: Validation
    validation_passed: Optional[bool]
    validation_errors: Optional[List[str]]
    
    # Metadata
    metrics: Optional[WorkflowMetrics]
    error: Optional[str]
    current_node: Optional[str]


class WorkflowConfig(TypedDict, total=False):
    """워크플로우 실행 설정"""
    retrieval_top_k: int
    retrieval_method: Literal["vector", "graph", "hybrid"]
    max_new_tokens: int
    enable_reasoning: Optional[bool]
    enable_validation: bool
    validation_strict: bool
    output_format: Literal["markdown", "json"]
    debug_mode: bool
    collect_metrics: bool


def create_initial_state(
    query: str,
    session_id: Optional[str] = None,
    user_id: Optional[str] = None,
) -> RAGWorkflowState:
    """초기 워크플로우 상태 생성"""
    return RAGWorkflowState(
        query=query,
        session_id=session_id,
        user_id=user_id,
        metrics=WorkflowMetrics(
            start_time=datetime.utcnow().isoformat(),
            end_time=None,
            total_duration_ms=None,
            query_analysis_ms=None,
            retrieval_ms=None,
            generation_ms=None,
            validation_ms=None,
        ),
        current_node="start",
    )


def get_default_config() -> WorkflowConfig:
    """기본 워크플로우 설정 반환"""
    return WorkflowConfig(
        retrieval_top_k=5,
        retrieval_method="hybrid",
        max_new_tokens=512,
        enable_reasoning=None,
        enable_validation=True,
        validation_strict=False,
        output_format="markdown",
        debug_mode=False,
        collect_metrics=True,
    )


def update_metrics(state: RAGWorkflowState, node_name: str, duration_ms: float) -> None:
    """메트릭 업데이트 (in-place)"""
    if state.get("metrics") is None:
        return
    
    metrics = state["metrics"]
    if node_name == "query_analysis":
        metrics["query_analysis_ms"] = duration_ms
    elif node_name == "retrieval":
        metrics["retrieval_ms"] = duration_ms
    elif node_name == "generation":
        metrics["generation_ms"] = duration_ms
    elif node_name == "validation":
        metrics["validation_ms"] = duration_ms


def finalize_metrics(state: RAGWorkflowState) -> None:
    """메트릭 최종화 (전체 시간 계산)"""
    if state.get("metrics") is None:
        return
    
    metrics = state["metrics"]
    metrics["end_time"] = datetime.utcnow().isoformat()
    
    start_time = datetime.fromisoformat(metrics["start_time"])
    end_time = datetime.fromisoformat(metrics["end_time"])
    metrics["total_duration_ms"] = (end_time - start_time).total_seconds() * 1000


def is_error_state(state: RAGWorkflowState) -> bool:
    """에러 상태 확인"""
    return state.get("error") is not None


def get_state_summary(state: RAGWorkflowState) -> Dict[str, Any]:
    """상태 요약 정보 반환 (디버깅/로깅용)"""
    summary = {
        "query": state.get("query", ""),
        "current_node": state.get("current_node", "unknown"),
        "has_classification": state.get("classification") is not None,
        "retrieved_count": len(state.get("retrieved_articles", [])) if state.get("retrieved_articles") else 0,
        "has_generation": state.get("generation") is not None,
        "validation_passed": state.get("validation_passed"),
        "has_error": is_error_state(state),
    }
    
    if state.get("metrics"):
        metrics = state["metrics"]
        summary["total_duration_ms"] = metrics.get("total_duration_ms")
    
    return summary
