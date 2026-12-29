"""
Neo4j 기반 하이브리드 검색

Neo4j Vector Index와 Full-text Index를 결합한 하이브리드 검색 시스템.
2025년 최신 GraphRAG 기법 적용:
- HNSW 기반 Vector Search (의미적 검색)
- Full-text Index (키워드 검색)
- RRF (Reciprocal Rank Fusion) 융합
"""

from typing import List, Dict, Optional
import numpy as np
from ..knowledge_graph.neo4j_connector import Neo4jConnector
from konlpy.tag import Okt
import logging


class Neo4jHybridRetriever:
    """Neo4j Vector + Full-text 하이브리드 검색"""

    def __init__(
        self,
        connector: Neo4jConnector,
        vector_weight: float = 0.7,
        fulltext_weight: float = 0.3,
        k_constant: int = 60,
    ):
        """
        초기화

        Args:
            connector: Neo4j 연결 객체
            vector_weight: 벡터 검색 가중치 (0.0-1.0)
            fulltext_weight: Full-text 검색 가중치 (0.0-1.0)
            k_constant: RRF k 상수 (기본 60)
        """
        self.connector = connector
        self.vector_weight = vector_weight
        self.fulltext_weight = fulltext_weight
        self.k_constant = k_constant
        self.okt = Okt()  # 한국어 형태소 분석기
        self.logger = logging.getLogger(__name__)

    def search(
        self,
        query_embedding: np.ndarray,
        query_text: str,
        k: int = 5,
        vector_k: int = 10,
        fulltext_k: int = 10,
    ) -> List[Dict]:
        """
        하이브리드 검색 (Vector + Full-text + RRF)

        Args:
            query_embedding: 쿼리 임베딩 벡터 (1024차원)
            query_text: 쿼리 텍스트 (Full-text 검색용)
            k: 최종 반환 결과 수
            vector_k: 벡터 검색 결과 수
            fulltext_k: Full-text 검색 결과 수

        Returns:
            하이브리드 융합 결과 리스트
        """
        # 1. Vector 검색
        vector_results = self._vector_search(query_embedding, k=vector_k)

        # 2. Full-text 검색
        fulltext_results = self._fulltext_search(query_text, k=fulltext_k)

        # 3. RRF 융합
        fused_results = self._rrf_fusion(vector_results, fulltext_results, k=k)

        return fused_results

    def _vector_search(
        self, query_embedding: np.ndarray, k: int = 10
    ) -> List[Dict]:
        """
        Neo4j Vector Index를 사용한 의미적 검색

        Args:
            query_embedding: 쿼리 임베딩 (1024차원)
            k: 결과 수

        Returns:
            벡터 검색 결과
        """
        # numpy array → list 변환
        if isinstance(query_embedding, np.ndarray):
            if query_embedding.ndim == 2:
                query_embedding = query_embedding[0]
            query_embedding = query_embedding.tolist()

        query = """
        CALL db.index.vector.queryNodes('article_embeddings', $k, $query_embedding)
        YIELD node, score
        RETURN node.article_id AS article_id,
               node.article_number AS article_number,
               node.title AS title,
               node.content AS content,
               node.keywords AS keywords,
               score
        ORDER BY score DESC
        """

        results = self.connector.execute_query(
            query, {"k": k, "query_embedding": query_embedding}
        )

        return results if results else []

    def _extract_keywords(self, query_text: str, max_keywords: int = 3) -> List[str]:
        """
        쿼리에서 핵심 키워드(명사) 추출

        Args:
            query_text: 쿼리 텍스트
            max_keywords: 최대 키워드 수

        Returns:
            추출된 키워드 리스트
        """
        nouns = self.okt.nouns(query_text)
        stopwords = {"것", "등", "및", "수", "때", "년", "월", "일"}
        filtered_nouns = [
            noun for noun in nouns if noun not in stopwords and len(noun) >= 2
        ]
        filtered_nouns.sort(key=lambda x: len(x), reverse=True)
        return filtered_nouns[:max_keywords]

    def _fulltext_search(self, query_text: str, k: int = 10) -> List[Dict]:
        """
        Neo4j Full-text Index를 사용한 키워드 검색

        키워드 추출 후 개별 키워드로 검색하여 결합

        Args:
            query_text: 쿼리 텍스트
            k: 결과 수

        Returns:
            Full-text 검색 결과
        """
        # 키워드 추출
        keywords = self._extract_keywords(query_text, max_keywords=3)

        if not keywords:
            return []

        # 각 키워드로 검색
        all_results = {}
        for keyword in keywords:
            query = """
            MATCH (a:Article)
            WHERE a.title CONTAINS $keyword OR a.content CONTAINS $keyword
            WITH a,
                 CASE WHEN a.title CONTAINS $keyword THEN 2 ELSE 0 END +
                 CASE WHEN a.content CONTAINS $keyword THEN 1 ELSE 0 END AS relevance_score
            RETURN a.article_id AS article_id,
                   a.article_number AS article_number,
                   a.title AS title,
                   a.content AS content,
                   a.keywords AS keywords,
                   relevance_score AS score
            ORDER BY relevance_score DESC, a.article_number
            LIMIT $k
            """

            results = self.connector.execute_query(query, {"keyword": keyword, "k": k})

            # 결과 누적 (중복 제거, 점수 합산)
            for result in results:
                article_id = result["article_id"]
                if article_id in all_results:
                    all_results[article_id]["score"] += result["score"]
                else:
                    all_results[article_id] = result

        # 점수 순 정렬
        sorted_results = sorted(
            all_results.values(), key=lambda x: x["score"], reverse=True
        )

        return sorted_results[:k]

    def _rrf_fusion(
        self,
        vector_results: List[Dict],
        fulltext_results: List[Dict],
        k: int = 5,
    ) -> List[Dict]:
        """
        Reciprocal Rank Fusion (RRF) 융합

        RRF Score = Σ (1 / (k + rank_i))

        Args:
            vector_results: 벡터 검색 결과
            fulltext_results: Full-text 검색 결과
            k: 최종 결과 수

        Returns:
            융합된 결과
        """
        scores = {}

        # Vector 검색 점수
        for rank, result in enumerate(vector_results, 1):
            article_id = result["article_id"]
            rrf_score = 1.0 / (self.k_constant + rank)

            scores[article_id] = {
                "vector_rank": rank,
                "vector_score": result.get("score", 0.0),
                "vector_rrf": rrf_score,
                "fulltext_rank": None,
                "fulltext_score": 0.0,
                "fulltext_rrf": 0.0,
                "data": result,
            }

        # Full-text 검색 점수
        for rank, result in enumerate(fulltext_results, 1):
            article_id = result["article_id"]
            rrf_score = 1.0 / (self.k_constant + rank)

            if article_id in scores:
                scores[article_id]["fulltext_rank"] = rank
                scores[article_id]["fulltext_score"] = result.get("score", 0.0)
                scores[article_id]["fulltext_rrf"] = rrf_score
            else:
                scores[article_id] = {
                    "vector_rank": None,
                    "vector_score": 0.0,
                    "vector_rrf": 0.0,
                    "fulltext_rank": rank,
                    "fulltext_score": result.get("score", 0.0),
                    "fulltext_rrf": rrf_score,
                    "data": result,
                }

        # 최종 RRF 점수 계산 (가중치 적용)
        final_scores = []
        for article_id, data in scores.items():
            combined_rrf = (
                self.vector_weight * data["vector_rrf"]
                + self.fulltext_weight * data["fulltext_rrf"]
            )

            result = data["data"].copy()
            result["combined_score"] = combined_rrf
            result["vector_rank"] = data["vector_rank"]
            result["vector_score"] = data["vector_score"]
            result["fulltext_rank"] = data["fulltext_rank"]
            result["fulltext_score"] = data["fulltext_score"]
            final_scores.append(result)

        # RRF 점수 순 정렬
        final_scores.sort(key=lambda x: x["combined_score"], reverse=True)

        return final_scores[:k]

    def vector_only_search(
        self, query_embedding: np.ndarray, k: int = 5
    ) -> List[Dict]:
        """벡터 검색만 수행 (비교용)"""
        results = self._vector_search(query_embedding, k=k)

        # 점수 형식 통일
        for r in results:
            r["combined_score"] = r.get("score", 0.0)
            r["vector_score"] = r.get("score", 0.0)
            r["fulltext_score"] = 0.0

        return results

    def fulltext_only_search(self, query_text: str, k: int = 5) -> List[Dict]:
        """Full-text 검색만 수행 (비교용)"""
        results = self._fulltext_search(query_text, k=k)

        # 점수 형식 통일
        for r in results:
            r["combined_score"] = r.get("score", 0.0)
            r["vector_score"] = 0.0
            r["fulltext_score"] = r.get("score", 0.0)

        return results
