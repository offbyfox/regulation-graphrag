# -*- coding: utf-8 -*-
"""
LangGraph Workflow Builder

LangGraph를 사용한 RAG 워크플로우 정의
- 노드 연결 및 실행 순서 정의
- 질문 타입별 조건 분기 로직
- 에러 처리 및 재시도 로직
"""

from langgraph.graph import StateGraph, END
import logging

from src.workflow.state_manager import RAGWorkflowState, finalize_metrics, is_error_state
from src.workflow.nodes import WorkflowNodes

logger = logging.getLogger(__name__)


class RAGWorkflowBuilder:
    """LangGraph 워크플로우 빌더 (Week 11: 고급 분기 로직 포함)"""

    def __init__(self, nodes: WorkflowNodes, enable_retry: bool = True, max_retries: int = 2):
        """
        Args:
            nodes: 워크플로우 노드 컬렉션
            enable_retry: 재시도 활성화 여부
            max_retries: 최대 재시도 횟수
        """
        self.nodes = nodes
        self.enable_retry = enable_retry
        self.max_retries = max_retries

    def build(self) -> StateGraph:
        """
        LangGraph 워크플로우 생성

        Returns:
            컴파일된 StateGraph
        """
        # StateGraph 초기화
        workflow = StateGraph(RAGWorkflowState)

        # 노드 추가
        workflow.add_node("query_analysis", self.nodes.query_analysis_node)
        workflow.add_node("retrieval", self.nodes.retrieval_node)
        workflow.add_node("generation", self.nodes.generation_node)
        workflow.add_node("validation", self.nodes.validation_node)

        # 시작 노드 설정
        workflow.set_entry_point("query_analysis")

        # 조건부 엣지: query_analysis -> retrieval or END
        workflow.add_conditional_edges(
            "query_analysis",
            self._should_continue_after_classification,
            {
                "continue": "retrieval",
                "error": END,
            },
        )

        # 조건부 엣지: retrieval -> generation or END
        workflow.add_conditional_edges(
            "retrieval",
            self._should_continue_after_retrieval,
            {
                "continue": "generation",
                "retry": "retrieval",  # 재시도 경로
                "error": END,
            },
        )

        # 조건부 엣지: generation -> validation or END
        workflow.add_conditional_edges(
            "generation",
            self._should_continue_after_generation,
            {
                "continue": "validation",
                "retry": "generation",  # 재시도 경로
                "error": END,
            },
        )

        # validation -> END
        workflow.add_edge("validation", END)

        # 그래프 컴파일 (recursion_limit 증가)
        compiled = workflow.compile(
            checkpointer=None,
            interrupt_before=None,
            interrupt_after=None,
            debug=False,
        )

        logger.info("LangGraph 워크플로우 빌드 완료 (재시도: %s)", self.enable_retry)
        return compiled

    def _should_continue_after_classification(self, state: RAGWorkflowState) -> str:
        """
        질문 분류 후 다음 단계 결정

        질문 타입별로 검색 전략을 동적 조정:
        - direct_article: 직접 조문 검색 (정확도 우선, k=3)
        - procedure: 절차 검색 (관련 조문 포함, k=5)
        - qualification: 자격 조건 검색 (제약 조건 중심, k=4)
        - sanction: 처분 기준 검색 (규정 조문 중심, k=4)
        - facility: 시설 이용 검색 (운영 규정 중심, k=5)
        - complex: 복합 검색 (다양한 조문, k=7)

        Args:
            state: 현재 상태

        Returns:
            "continue" or "error"
        """
        if is_error_state(state):
            logger.error("질문 분류 실패, 워크플로우 종료")
            finalize_metrics(state)
            return "error"

        classification = state.get("classification")
        if not classification:
            logger.error("분류 결과 없음, 워크플로우 종료")
            state["error"] = "No classification result"
            finalize_metrics(state)
            return "error"

        # 질문 타입별 검색 설정 조정
        question_type = classification.get("question_type", "complex")
        logger.info(f"질문 타입: {question_type} → 검색 전략 조정")

        # config가 없으면 초기화
        if "config" not in state:
            state["config"] = {}

        # 타입별 검색 파라미터 설정
        if question_type == "direct_article":
            # 직접 조문: 정확한 조문 번호 매칭 우선
            state["config"]["retrieval_k"] = 3
            state["config"]["retrieval_method"] = "vector"  # 벡터 검색만
            logger.info("  → 벡터 검색 (k=3), 정확도 우선")
        elif question_type == "procedure":
            # 절차: 연관 조문 포함 (참조 관계 활용)
            state["config"]["retrieval_k"] = 5
            state["config"]["retrieval_method"] = "hybrid"  # 하이브리드
            logger.info("  → 하이브리드 검색 (k=5), 참조 관계 활용")
        elif question_type in ["qualification", "sanction"]:
            # 자격/처분: 제약 조건 중심 (키워드 정확도)
            state["config"]["retrieval_k"] = 4
            state["config"]["retrieval_method"] = "hybrid"
            logger.info("  → 하이브리드 검색 (k=4), 제약 조건 중심")
        elif question_type == "complex":
            # 복합: 다양한 조문 검색
            state["config"]["retrieval_k"] = 7
            state["config"]["retrieval_method"] = "hybrid"
            logger.info("  → 하이브리드 검색 (k=7), 광범위 검색")
        else:
            # 기본값 (facility 등)
            state["config"]["retrieval_k"] = 5
            state["config"]["retrieval_method"] = "hybrid"
            logger.info("  → 하이브리드 검색 (k=5), 기본 설정")

        return "continue"

    def _should_continue_after_retrieval(self, state: RAGWorkflowState) -> str:
        """
        검색 후 다음 단계 결정 (재시도 로직 포함)

        Args:
            state: 현재 상태

        Returns:
            "continue", "retry", or "error"
        """
        if is_error_state(state):
            # 재시도 가능 여부 확인
            if self.enable_retry:
                retry_count = state.get("retrieval_retry_count", 0)
                if retry_count < self.max_retries:
                    # ✅ FIX: 재시도 횟수 증가 (이전에는 state 변경이 반영되지 않음)
                    state["retrieval_retry_count"] = retry_count + 1
                    logger.warning(f"검색 실패, 재시도 {retry_count + 1}/{self.max_retries}")

                    # Neo4j 오류인 경우 벡터 전용으로 전환
                    if "config" in state:
                        error_msg = state.get("error", "")
                        if "Neo4j" in error_msg or "graph" in error_msg.lower():
                            state["config"]["retrieval_method"] = "vector"
                            logger.warning("  → Neo4j 오류 감지, 벡터 전용 검색으로 전환")
                        else:
                            # 재시도시 검색 파라미터 조정 (더 넓은 범위)
                            current_k = state["config"].get("retrieval_k", 5)
                            state["config"]["retrieval_k"] = min(current_k + 2, 10)
                            logger.info(f"  → 검색 범위 확대: k={state['config']['retrieval_k']}")

                    # 에러 클리어하고 재시도
                    state["error"] = None
                    return "retry"

            logger.error("검색 실패, 워크플로우 종료")
            finalize_metrics(state)
            return "error"

        retrieved = state.get("retrieved_articles", [])
        if not retrieved or len(retrieved) == 0:
            # 검색 결과 없음 - 재시도 또는 종료
            if self.enable_retry:
                retry_count = state.get("retrieval_retry_count", 0)
                if retry_count < self.max_retries:
                    state["retrieval_retry_count"] = retry_count + 1
                    logger.warning(f"검색 결과 없음, 재시도 {retry_count + 1}/{self.max_retries}")

                    # 검색 방법 변경 (vector → hybrid)
                    if "config" in state:
                        if state["config"].get("retrieval_method") == "vector":
                            state["config"]["retrieval_method"] = "hybrid"
                            logger.info("  → 검색 방법 변경: vector → hybrid")
                        state["config"]["retrieval_k"] = min(state["config"].get("retrieval_k", 5) + 3, 10)

                    return "retry"

            logger.error("검색 결과 없음, 워크플로우 종료")
            state["error"] = "No retrieved articles"
            finalize_metrics(state)
            return "error"

        # 검색 성공
        logger.info(f"검색 성공: {len(retrieved)}개 조문")
        return "continue"

    def _should_continue_after_generation(self, state: RAGWorkflowState) -> str:
        """
        생성 후 다음 단계 결정 (재시도 로직 포함)

        Args:
            state: 현재 상태

        Returns:
            "continue", "retry", or "error"
        """
        if is_error_state(state):
            # 재시도 가능 여부 확인
            if self.enable_retry:
                retry_count = state.get("generation_retry_count", 0)
                if retry_count < self.max_retries:
                    # ✅ FIX: 재시도 횟수 증가
                    state["generation_retry_count"] = retry_count + 1
                    logger.warning(f"생성 실패, 재시도 {retry_count + 1}/{self.max_retries}")

                    # 재시도시 생성 파라미터 조정 (temperature 상승)
                    if "config" in state and "generation_params" in state["config"]:
                        params = state["config"]["generation_params"]
                        params["temperature"] = min(params.get("temperature", 0.3) + 0.1, 0.7)
                        logger.info(f"  → Temperature 조정: {params['temperature']:.2f}")

                    # 에러 클리어하고 재시도
                    state["error"] = None
                    return "retry"

            logger.error("답변 생성 실패, 워크플로우 종료")
            finalize_metrics(state)
            return "error"

        generation = state.get("generation")
        if not generation:
            # 생성 결과 없음
            if self.enable_retry:
                retry_count = state.get("generation_retry_count", 0)
                if retry_count < self.max_retries:
                    state["generation_retry_count"] = retry_count + 1
                    logger.warning(f"생성 결과 없음, 재시도 {retry_count + 1}/{self.max_retries}")
                    return "retry"

            logger.error("생성 결과 없음, 워크플로우 종료")
            state["error"] = "No generation result"
            finalize_metrics(state)
            return "error"

        # 생성 성공
        logger.info("생성 성공")
        return "continue"


def create_workflow(nodes: WorkflowNodes, enable_retry: bool = True, max_retries: int = 2) -> StateGraph:
    """
    RAG 워크플로우 생성 헬퍼 함수

    Args:
        nodes: 워크플로우 노드 컬렉션
        enable_retry: 재시도 활성화 여부
        max_retries: 최대 재시도 횟수

    Returns:
        컴파일된 LangGraph
    """
    builder = RAGWorkflowBuilder(nodes, enable_retry=enable_retry, max_retries=max_retries)
    return builder.build()
