# -*- coding: utf-8 -*-
"""
LangGraph Workflow Nodes

각 노드는 RAGWorkflowState를 입력받아 처리하고 업데이트된 상태 반환
"""

import time
import logging
from typing import Dict, Any

from src.workflow.state_manager import (
    RAGWorkflowState,
    WorkflowConfig,
    QueryClassification,
    ArticleMetadata,
    GenerationResult,
    update_metrics,
)
from src.generation.query_classifier import QueryClassifier
from src.generation.exaone_generator import ExaoneGenerator
from src.retrieval.embedding_generator import EmbeddingGenerator
from src.retrieval.hybrid_retriever import HybridRetriever
from src.generation.prompt_templates import PromptTemplates
from src.generation.response_formatter import ResponseFormatter

logger = logging.getLogger(__name__)


class WorkflowNodes:
    """LangGraph Workflow Nodes"""

    def __init__(
        self,
        classifier: QueryClassifier,
        retriever: HybridRetriever,
        generator: ExaoneGenerator,
        formatter: ResponseFormatter,
        config: WorkflowConfig,
        embedding_generator: EmbeddingGenerator,
    ):
        self.classifier = classifier
        self.retriever = retriever
        self.generator = generator
        self.formatter = formatter
        self.config = config
        self.embedding_generator = embedding_generator

    def query_analysis_node(self, state: RAGWorkflowState) -> RAGWorkflowState:
        """질문 분석 노드"""
        start_time = time.time()
        state["current_node"] = "query_analysis"

        try:
            query = state["query"]
            logger.info(f"질문 분석 시작: {query}")

            classification_result = self.classifier.classify_with_params(query)
            classification_method = "llm" if self.classifier.use_llm else "keyword"

            state["classification"] = QueryClassification(
                query_type=classification_result["query_type"],
                query_type_name=classification_result["query_type_name"],
                confidence=classification_result["confidence"],
                use_reasoning=classification_result["use_reasoning"],
                temperature=classification_result["temperature"],
                top_p=classification_result["top_p"],
                classification_method=classification_method,
            )

            logger.info(f"분류 결과: {state['classification']['query_type']}")

        except Exception as e:
            logger.error(f"질문 분석 중 오류: {e}")
            state["error"] = f"query_analysis_error: {str(e)}"

        update_metrics(state, "query_analysis", (time.time() - start_time) * 1000)
        return state

    def retrieval_node(self, state: RAGWorkflowState) -> RAGWorkflowState:
        """검색 노드"""
        start_time = time.time()
        state["current_node"] = "retrieval"

        try:
            query = state["query"]
            top_k = self.config.get("retrieval_top_k", 5)
            method = self.config.get("retrieval_method", "hybrid")

            logger.info(f"검색 시작 (method={method}, k={top_k})")

            # 임베딩 생성
            query_embedding = self.embedding_generator.encode_text(query)

            # 하이브리드 검색
            results = self.retriever.search(
                query_embedding=query_embedding,
                query_text=query,
                k=top_k,
                method="linear_combination",
            )

            state["retrieved_articles"] = [
                ArticleMetadata(
                    article_id=r["article_id"],
                    article_number=r.get("article_number", 0),
                    article_title=r.get("article_title", ""),
                    chapter=r.get("chapter", ""),
                    section=r.get("section"),
                    content=r.get("content", ""),
                    score=r.get("score", 0.0),
                    keywords=r.get("keywords", []),
                    responsible_dept=r.get("responsible_dept"),
                )
                for r in results
            ]

            state["retrieval_method"] = method
            logger.info(f"검색 완료: {len(results)}개 조문")

        except Exception as e:
            error_msg = str(e)
            logger.error(f"검색 중 오류: {error_msg}")

            # ✅ FIX: Neo4j 오류시 벡터 전용으로 자동 fallback
            if "Neo4j" in error_msg or "graph" in error_msg.lower():
                logger.warning("Neo4j 오류 감지, 벡터 전용 검색으로 전환")
                try:
                    # 벡터 전용 검색 재시도
                    query_embedding = self.embedding_generator.encode_text(query)
                    results = self.retriever.faiss_retriever.search(query_embedding, top_k)

                    state["retrieved_articles"] = [
                        ArticleMetadata(
                            article_id=r["article_id"],
                            article_number=r.get("article_number", 0),
                            article_title=r.get("article_title", ""),
                            chapter=r.get("chapter", ""),
                            section=r.get("section"),
                            content=r.get("content", ""),
                            score=r.get("score", 0.0),
                            keywords=r.get("keywords", []),
                            responsible_dept=r.get("responsible_dept"),
                        )
                        for r in results
                    ]
                    state["retrieval_method"] = "vector_only"
                    logger.info(f"벡터 전용 검색 완료: {len(results)}개 조문")
                    state["error"] = None  # Clear error after successful fallback
                except Exception as fallback_error:
                    logger.error(f"벡터 전용 검색도 실패: {fallback_error}")
                    state["error"] = f"retrieval_error: {error_msg}"
                    state["retrieved_articles"] = []
            else:
                state["error"] = f"retrieval_error: {error_msg}"
                state["retrieved_articles"] = []

        update_metrics(state, "retrieval", (time.time() - start_time) * 1000)
        return state

    def generation_node(self, state: RAGWorkflowState) -> RAGWorkflowState:
        """생성 노드"""
        start_time = time.time()
        state["current_node"] = "generation"

        try:
            query = state["query"]
            classification = state.get("classification")
            retrieved_articles = state.get("retrieved_articles", [])

            if not retrieved_articles:
                raise ValueError("검색된 조문이 없습니다")

            logger.info(f"답변 생성 시작 (조문 {len(retrieved_articles)}개)")

            query_type = classification["query_type"] if classification else "complex"
            temperature = classification["temperature"] if classification else 0.4

            prompt = PromptTemplates.build_prompt(
                query=query,
                articles=[dict(r) for r in retrieved_articles],
                query_type=query_type,
            )

            raw_response = self.generator.generate(
                prompt=prompt,
                temperature=temperature,
                max_new_tokens=self.config.get("max_new_tokens", 512),
            )

            enable_validation = self.config.get("enable_validation", True)
            formatted = self.formatter.format_response(
                raw_response=raw_response,
                retrieved_articles=[dict(r) for r in retrieved_articles],
                validate_hallucination=enable_validation,
            )

            state["generation"] = GenerationResult(
                raw_response=raw_response,
                formatted_response=formatted["formatted_text"],
                cited_articles=formatted.get("cited_articles", []),
                validation_passed=formatted.get("validation_passed", True),
                validation_warnings=formatted.get("validation_warnings", []),
            )

            logger.info("답변 생성 완료")

        except Exception as e:
            logger.error(f"답변 생성 중 오류: {e}")
            state["error"] = f"generation_error: {str(e)}"

        update_metrics(state, "generation", (time.time() - start_time) * 1000)
        return state

    def validation_node(self, state: RAGWorkflowState) -> RAGWorkflowState:
        """검증 노드"""
        start_time = time.time()
        state["current_node"] = "validation"

        try:
            generation = state.get("generation")

            if not generation:
                raise ValueError("생성된 답변이 없습니다")

            state["validation_passed"] = generation["validation_passed"]
            state["validation_errors"] = (
                generation["validation_warnings"]
                if not generation["validation_passed"]
                else []
            )

            if state["validation_passed"]:
                logger.info("검증 통과")
            else:
                logger.warning(f"검증 실패: {state['validation_errors']}")

        except Exception as e:
            logger.error(f"검증 중 오류: {e}")
            state["error"] = f"validation_error: {str(e)}"
            state["validation_passed"] = False
            state["validation_errors"] = [str(e)]

        update_metrics(state, "validation", (time.time() - start_time) * 1000)
        return state
