"""
EXAONE 전체 파이프라인

질문 분류 → 검색 → 생성 → 후처리를 통합한 엔드투엔드 파이프라인.
"""

from typing import List, Dict, Optional
import logging
import numpy as np

from .query_classifier import QueryClassifier
from .exaone_generator import ExaoneGenerator
from .prompt_templates import PromptTemplates
from .response_formatter import ResponseFormatter
from ..retrieval.embedding_generator import EmbeddingGenerator
from ..retrieval.hybrid_retriever import HybridRetriever


class ExaonePipeline:
    """EXAONE 기반 질의응답 전체 파이프라인"""

    def __init__(
        self,
        embedding_generator: EmbeddingGenerator,
        hybrid_retriever: HybridRetriever,
        exaone_generator: ExaoneGenerator,
    ):
        """
        초기화

        Args:
            embedding_generator: 임베딩 생성기
            hybrid_retriever: 하이브리드 검색기
            exaone_generator: EXAONE 생성기
        """
        self.embedding_generator = embedding_generator
        self.hybrid_retriever = hybrid_retriever
        self.exaone_generator = exaone_generator

        # 컴포넌트 초기화
        self.query_classifier = QueryClassifier()
        self.response_formatter = ResponseFormatter()
        self.logger = logging.getLogger(__name__)

    def run(
        self,
        query: str,
        top_k: int = 5,
        validate_hallucination: bool = True,
        return_debug_info: bool = False,
    ) -> Dict[str, any]:
        """
        질문 → 답변 전체 파이프라인 실행

        Args:
            query: 사용자 질문
            top_k: 검색할 조문 수
            validate_hallucination: 환각 검증 여부
            return_debug_info: 디버그 정보 포함 여부

        Returns:
            최종 답변 딕셔너리
        """
        debug_info = {}

        # 1. 질문 분류
        self.logger.info(f"질문 분류 시작: {query}")
        classification = self.query_classifier.classify_with_params(query)
        debug_info["classification"] = classification

        query_type = classification["query_type"]
        use_reasoning = classification["use_reasoning"]
        temperature = classification["temperature"]
        top_p = classification["top_p"]

        self.logger.info(
            f"분류 결과: {query_type} (신뢰도: {classification['confidence']:.2f})"
        )
        self.logger.info(
            f"생성 파라미터: reasoning={use_reasoning}, temp={temperature}, top_p={top_p}"
        )

        # 2. 쿼리 임베딩 생성
        self.logger.info("쿼리 임베딩 생성 중...")
        query_embedding = self.embedding_generator.encode_text(query)
        debug_info["query_embedding_shape"] = query_embedding.shape

        # 3. 하이브리드 검색
        self.logger.info(f"하이브리드 검색 (top_k={top_k})...")
        retrieved_articles = self.hybrid_retriever.search(
            query_embedding=query_embedding,
            query_text=query,
            k=top_k,
            method="linear_combination",
        )
        debug_info["retrieved_articles_count"] = len(retrieved_articles)

        self.logger.info(f"검색 완료: {len(retrieved_articles)}개 조문")

        # 4. 프롬프트 생성
        self.logger.info(f"프롬프트 생성 (타입: {query_type})...")
        prompt = PromptTemplates.build_prompt(
            query=query, articles=retrieved_articles, query_type=query_type
        )
        debug_info["prompt_length"] = len(prompt)

        # 5. EXAONE 생성
        self.logger.info(f"EXAONE 생성 시작 (추론 모드: {use_reasoning})...")

        if use_reasoning:
            # 추론 모드
            generation_result = self.exaone_generator.generate_with_reasoning(
                prompt=prompt, retrieved_articles=retrieved_articles
            )
            raw_response = generation_result["answer"]
            debug_info["reasoning"] = generation_result.get("reasoning", "")
        else:
            # 비추론 모드
            raw_response = self.exaone_generator.generate(
                prompt=prompt,
                retrieved_articles=retrieved_articles,
                temperature=temperature,
                top_p=top_p,
            )

        debug_info["raw_response_length"] = len(raw_response)
        self.logger.info(f"생성 완료: {len(raw_response)} chars")

        # 6. 답변 후처리
        self.logger.info("답변 후처리 중...")
        formatted_response = self.response_formatter.format_response(
            raw_response=raw_response,
            retrieved_articles=retrieved_articles,
            validate_hallucination=validate_hallucination,
        )

        # 7. 최종 답변 구성
        final_response = {
            "query": query,
            "answer": formatted_response["formatted_text"],
            "query_type": query_type,
            "query_type_name": classification["query_type_name"],
            "confidence": classification["confidence"],
            "use_reasoning": use_reasoning,
            "cited_articles": formatted_response.get("cited_articles", []),
            "validation": formatted_response.get("hallucination_check", {}),
            "sections": formatted_response.get("sections", {}),
        }

        # 디버그 정보 추가
        if return_debug_info:
            final_response["debug_info"] = debug_info

        # 경고 메시지
        validation = final_response.get("validation", {})
        if validation and not validation.get("is_valid", True):
            self.logger.warning(
                f"환각 검증 실패: {len(validation.get('warnings', []))}개 경고"
            )

        return final_response

    def run_batch(
        self, queries: List[str], top_k: int = 5, validate_hallucination: bool = True
    ) -> List[Dict]:
        """
        배치 질문 처리

        Args:
            queries: 질문 리스트
            top_k: 검색할 조문 수
            validate_hallucination: 환각 검증 여부

        Returns:
            답변 리스트
        """
        results = []

        for i, query in enumerate(queries, 1):
            self.logger.info(f"배치 처리 {i}/{len(queries)}: {query[:50]}...")

            result = self.run(
                query=query,
                top_k=top_k,
                validate_hallucination=validate_hallucination,
                return_debug_info=False,
            )

            results.append(result)

        return results

    def format_for_display(self, response: Dict, format: str = "markdown") -> str:
        """
        답변을 디스플레이 형식으로 변환

        Args:
            response: run() 결과
            format: 출력 형식 ("markdown", "json")

        Returns:
            포맷팅된 텍스트
        """
        if format == "markdown":
            # Markdown 형식
            formatted_response = {
                "formatted_text": response["answer"],
                "sections": response.get("sections", {}),
                "cited_articles": response.get("cited_articles", []),
                "hallucination_check": response.get("validation", {}),
            }
            return self.response_formatter.format_for_markdown(formatted_response)

        elif format == "json":
            # JSON 형식
            return self.response_formatter.format_for_json(
                {
                    "formatted_text": response["answer"],
                    "sections": response.get("sections", {}),
                    "cited_articles": response.get("cited_articles", []),
                    "hallucination_check": response.get("validation", {}),
                }
            )

        else:
            # 기본: 텍스트
            return response["answer"]

    def get_pipeline_info(self) -> Dict[str, any]:
        """파이프라인 정보 반환"""
        return {
            "embedding_model": self.embedding_generator.get_model_info(),
            "exaone_model": self.exaone_generator.get_model_info(),
            "hybrid_retriever_config": self.hybrid_retriever.get_config(),
            "query_types": self.query_classifier.QUERY_TYPES,
        }


if __name__ == "__main__":
    # 테스트는 scripts/test_exaone_pipeline.py에서 진행
    pass
