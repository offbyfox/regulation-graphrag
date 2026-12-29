"""
하이브리드 검색기

벡터 검색(FAISS)과 그래프 검색(Neo4j)을 결합한 하이브리드 검색 시스템.
- 벡터 유사도 기반 검색
- 그래프 구조 기반 검색
- 하이브리드 랭킹 (선형 결합, 상호 랭크 융합)
"""

from typing import List, Dict, Optional, Tuple
import numpy as np
import logging
from konlpy.tag import Okt
from .faiss_retriever import FAISSRetriever
from ..knowledge_graph.graph_query_engine import GraphQueryEngine
from ..knowledge_graph.neo4j_connector import Neo4jConnector


class HybridRetriever:
    """벡터 + 그래프 하이브리드 검색기"""

    def __init__(
        self,
        faiss_retriever: FAISSRetriever,
        graph_engine: GraphQueryEngine,
        vector_weight: float = 0.7,
        graph_weight: float = 0.3,
    ):
        """
        초기화

        Args:
            faiss_retriever: FAISS 검색기
            graph_engine: 그래프 쿼리 엔진
            vector_weight: 벡터 검색 가중치
            graph_weight: 그래프 검색 가중치
        """
        self.faiss_retriever = faiss_retriever
        self.graph_engine = graph_engine
        self.vector_weight = vector_weight
        self.graph_weight = graph_weight
        self.logger = logging.getLogger(__name__)

        # 한국어 형태소 분석기 (키워드 추출용) - JVM 에러 핸들링
        try:
            self.okt = Okt()
            self.logger.info("  - KoNLPy Okt 초기화 성공")
        except Exception as e:
            self.logger.warning(f"  ⚠️ KoNLPy 초기화 실패 (단순 공백 분리 사용): {e}")
            self.okt = None

        # 가중치 정규화
        total_weight = vector_weight + graph_weight
        self.vector_weight = vector_weight / total_weight
        self.graph_weight = graph_weight / total_weight

        self.logger.info(f"HybridRetriever initialized")
        self.logger.info(f"  - Vector weight: {self.vector_weight:.2f}")
        self.logger.info(f"  - Graph weight: {self.graph_weight:.2f}")

    def _extract_keywords(self, query_text: str, max_keywords: int = 3) -> List[str]:
        """
        쿼리에서 핵심 키워드(명사) 추출

        Args:
            query_text: 쿼리 텍스트
            max_keywords: 최대 키워드 수

        Returns:
            키워드 리스트
        """
        # KoNLPy 사용 가능시 형태소 분석
        if self.okt:
            try:
                nouns = self.okt.nouns(query_text)
            except Exception as e:
                self.logger.warning(f"형태소 분석 실패 (단순 분리 사용): {e}")
                # Fallback: 단순 공백 분리
                nouns = [word for word in query_text.split() if len(word) >= 2]
        else:
            # KoNLPy 없을 경우 단순 공백 분리
            nouns = [word for word in query_text.split() if len(word) >= 2]

        # 불용어 제거 및 필터링 (2글자 이상)
        stopwords = {"것", "등", "및", "수", "때", "년", "월", "일", "이", "가", "은", "는"}
        filtered_nouns = [
            noun for noun in nouns if noun not in stopwords and len(noun) >= 2
        ]

        # 빈도순 정렬 (긴 단어 우선)
        filtered_nouns.sort(key=lambda x: len(x), reverse=True)

        return filtered_nouns[:max_keywords]

    def search(
        self,
        query_embedding: np.ndarray,
        query_text: str,
        k: int = 5,
        method: str = "linear_combination",
        vector_k: int = None,
        graph_k: int = None,
    ) -> List[Dict]:
        """
        하이브리드 검색

        Args:
            query_embedding: 쿼리 임베딩
            query_text: 쿼리 텍스트
            k: 최종 반환 결과 수
            method: 융합 방법 ("linear_combination", "rrf", "rank_fusion")
            vector_k: 벡터 검색 결과 수 (None이면 k*2)
            graph_k: 그래프 검색 결과 수 (None이면 k*2)

        Returns:
            검색 결과 리스트
        """
        if vector_k is None:
            vector_k = k * 2
        if graph_k is None:
            graph_k = k * 2

        # 1. 벡터 검색
        vector_results = self.faiss_retriever.search(
            query_embedding, k=vector_k, return_scores=True
        )

        # 2. 그래프 검색 (키워드 추출 후 검색)
        keywords = self._extract_keywords(query_text, max_keywords=3)
        graph_results = []

        # 각 키워드로 검색하여 결합
        seen_ids = set()
        for keyword in keywords:
            keyword_results = self.graph_engine.search_articles_by_keyword(
                keyword, limit=graph_k
            )
            for result in keyword_results:
                if result["article_id"] not in seen_ids:
                    # title을 article_title로 매핑
                    if "title" in result and "article_title" not in result:
                        result["article_title"] = result["title"]
                    graph_results.append(result)
                    seen_ids.add(result["article_id"])

        # 최대 graph_k개로 제한
        graph_results = graph_results[:graph_k]

        # 3. 결과 융합
        if method == "linear_combination":
            final_results = self._linear_combination(
                vector_results, graph_results, k
            )
        elif method == "rrf":
            final_results = self._reciprocal_rank_fusion(
                vector_results, graph_results, k
            )
        elif method == "rank_fusion":
            final_results = self._rank_fusion(vector_results, graph_results, k)
        else:
            raise ValueError(f"Unknown fusion method: {method}")

        return final_results

    def search_with_references(
        self,
        query_embedding: np.ndarray,
        query_text: str,
        k: int = 5,
        include_references: bool = True,
        max_references: int = 3,
    ) -> List[Dict]:
        """
        참조 조문을 포함한 하이브리드 검색

        Args:
            query_embedding: 쿼리 임베딩
            query_text: 쿼리 텍스트
            k: 기본 검색 결과 수
            include_references: 참조 조문 포함 여부
            max_references: 각 조문당 최대 참조 조문 수

        Returns:
            검색 결과 리스트 (참조 조문 포함)
        """
        # 기본 검색
        results = self.search(query_embedding, query_text, k=k)

        if not include_references:
            return results

        # 각 결과에 참조 조문 추가
        for result in results:
            article_id = result["article_id"]

            # 이 조문이 참조하는 조문
            references = self.graph_engine.find_related_articles(article_id)
            result["references"] = references[:max_references]

            # 이 조문을 참조하는 조문
            referrers = self.graph_engine.find_articles_referring_to(article_id)
            result["referenced_by"] = referrers[:max_references]

        return results

    def search_by_chapter(
        self,
        query_embedding: np.ndarray,
        chapter_id: str,
        k: int = 5,
    ) -> List[Dict]:
        """
        특정 장 내에서 검색

        Args:
            query_embedding: 쿼리 임베딩
            chapter_id: 장 ID (예: "제3장")
            k: 반환 결과 수

        Returns:
            검색 결과 리스트
        """
        # 해당 장의 조문 목록 가져오기
        chapter_articles = self.graph_engine.get_articles_by_chapter(chapter_id)
        chapter_article_ids = {a["article_id"] for a in chapter_articles}

        # 전체 벡터 검색
        vector_results = self.faiss_retriever.search(
            query_embedding, k=k * 3, return_scores=True
        )

        # 해당 장에 속한 결과만 필터링
        filtered_results = [
            r for r in vector_results if r["article_id"] in chapter_article_ids
        ]

        return filtered_results[:k]

    def search_by_department(
        self,
        query_embedding: np.ndarray,
        dept_name: str,
        k: int = 5,
    ) -> List[Dict]:
        """
        특정 부서 담당 조문 내에서 검색

        Args:
            query_embedding: 쿼리 임베딩
            dept_name: 부서명 (예: "학사팀")
            k: 반환 결과 수

        Returns:
            검색 결과 리스트
        """
        # 해당 부서 조문 목록
        dept_articles = self.graph_engine.get_articles_by_department(dept_name)
        dept_article_ids = {a["article_id"] for a in dept_articles}

        # 전체 벡터 검색
        vector_results = self.faiss_retriever.search(
            query_embedding, k=k * 3, return_scores=True
        )

        # 필터링
        filtered_results = [
            r for r in vector_results if r["article_id"] in dept_article_ids
        ]

        return filtered_results[:k]

    def _linear_combination(
        self, vector_results: List[Dict], graph_results: List[Dict], k: int
    ) -> List[Dict]:
        """
        선형 결합 융합

        Args:
            vector_results: 벡터 검색 결과
            graph_results: 그래프 검색 결과
            k: 최종 결과 수

        Returns:
            융합된 결과
        """
        # article_id를 키로 하는 딕셔너리
        scores = {}

        # 벡터 검색 점수 (이미 정규화된 코사인 유사도)
        for result in vector_results:
            article_id = result["article_id"]
            scores[article_id] = {
                "vector_score": result.get("score", 0.0),
                "graph_score": 0.0,
                "data": result,
            }

        # 그래프 검색 점수 (순위 기반)
        for rank, result in enumerate(graph_results, 1):
            article_id = result["article_id"]
            # 순위를 점수로 변환 (1/rank)
            graph_score = 1.0 / rank

            if article_id in scores:
                scores[article_id]["graph_score"] = graph_score
            else:
                scores[article_id] = {
                    "vector_score": 0.0,
                    "graph_score": graph_score,
                    "data": result,
                }

        # 최종 점수 계산
        final_scores = []
        for article_id, data in scores.items():
            combined_score = (
                self.vector_weight * data["vector_score"]
                + self.graph_weight * data["graph_score"]
            )
            result = data["data"].copy()
            result["combined_score"] = combined_score
            result["vector_score"] = data["vector_score"]
            result["graph_score"] = data["graph_score"]
            final_scores.append(result)

        # 점수 순 정렬
        final_scores.sort(key=lambda x: x["combined_score"], reverse=True)

        return final_scores[:k]

    def _reciprocal_rank_fusion(
        self, vector_results: List[Dict], graph_results: List[Dict], k: int
    ) -> List[Dict]:
        """
        상호 랭크 융합 (Reciprocal Rank Fusion)

        Args:
            vector_results: 벡터 검색 결과
            graph_results: 그래프 검색 결과
            k: 최종 결과 수

        Returns:
            융합된 결과
        """
        RRF_K = 60  # RRF 상수

        scores = {}

        # 벡터 검색 순위
        for rank, result in enumerate(vector_results, 1):
            article_id = result["article_id"]
            rrf_score = 1.0 / (RRF_K + rank)
            scores[article_id] = {
                "rrf_score": rrf_score,
                "vector_rank": rank,
                "graph_rank": None,
                "data": result,
            }

        # 그래프 검색 순위
        for rank, result in enumerate(graph_results, 1):
            article_id = result["article_id"]
            rrf_score = 1.0 / (RRF_K + rank)

            if article_id in scores:
                scores[article_id]["rrf_score"] += rrf_score
                scores[article_id]["graph_rank"] = rank
            else:
                scores[article_id] = {
                    "rrf_score": rrf_score,
                    "vector_rank": None,
                    "graph_rank": rank,
                    "data": result,
                }

        # 점수 순 정렬
        final_scores = []
        for article_id, data in scores.items():
            result = data["data"].copy()
            result["rrf_score"] = data["rrf_score"]
            result["vector_rank"] = data["vector_rank"]
            result["graph_rank"] = data["graph_rank"]
            final_scores.append(result)

        final_scores.sort(key=lambda x: x["rrf_score"], reverse=True)

        return final_scores[:k]

    def _rank_fusion(
        self, vector_results: List[Dict], graph_results: List[Dict], k: int
    ) -> List[Dict]:
        """
        단순 랭크 융합

        Args:
            vector_results: 벡터 검색 결과
            graph_results: 그래프 검색 결과
            k: 최종 결과 수

        Returns:
            융합된 결과
        """
        scores = {}

        # 벡터 검색 순위
        for rank, result in enumerate(vector_results, 1):
            article_id = result["article_id"]
            scores[article_id] = {
                "rank_sum": rank,
                "vector_rank": rank,
                "graph_rank": None,
                "data": result,
            }

        # 그래프 검색 순위
        for rank, result in enumerate(graph_results, 1):
            article_id = result["article_id"]

            if article_id in scores:
                scores[article_id]["rank_sum"] += rank
                scores[article_id]["graph_rank"] = rank
            else:
                scores[article_id] = {
                    "rank_sum": rank + len(vector_results),  # 벡터에 없으면 페널티
                    "vector_rank": None,
                    "graph_rank": rank,
                    "data": result,
                }

        # 순위 합 오름차순 정렬
        final_scores = []
        for article_id, data in scores.items():
            result = data["data"].copy()
            result["rank_sum"] = data["rank_sum"]
            result["vector_rank"] = data["vector_rank"]
            result["graph_rank"] = data["graph_rank"]
            final_scores.append(result)

        final_scores.sort(key=lambda x: x["rank_sum"])

        return final_scores[:k]

    def get_config(self) -> Dict:
        """
        하이브리드 검색 설정 반환

        Returns:
            설정 딕셔너리
        """
        return {
            "vector_weight": self.vector_weight,
            "graph_weight": self.graph_weight,
            "faiss_index_type": self.faiss_retriever.index_type,
            "faiss_total_vectors": self.faiss_retriever.index.ntotal,
        }
