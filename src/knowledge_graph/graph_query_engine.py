"""
그래프 쿼리 엔진

Neo4j Cypher 쿼리를 추상화하여 자연어 질문에 대한 그래프 검색을 제공합니다.
- 조문 검색 (ID, 제목, 키워드)
- 관계 탐색 (참조, 소속)
- 통계 쿼리 (분포, 집계)
"""

from typing import List, Dict, Optional, Set
from .neo4j_connector import Neo4jConnector
import logging


class GraphQueryEngine:
    """학칙 지식그래프 쿼리 엔진"""

    def __init__(self, connector: Neo4jConnector):
        """
        초기화

        Args:
            connector: Neo4j 연결 객체
        """
        self.connector = connector
        self.logger = logging.getLogger(__name__)

    def find_article_by_id(self, article_id: str) -> Optional[Dict]:
        """
        조문 ID로 조문 검색

        Args:
            article_id: 조문 ID (예: "제15조")

        Returns:
            조문 정보 딕셔너리 또는 None
        """
        query = """
        MATCH (a:Article {article_id: $article_id})
        OPTIONAL MATCH (a)-[:BELONGS_TO_CHAPTER]->(c:Chapter)
        OPTIONAL MATCH (a)-[:BELONGS_TO_SECTION]->(s:Section)
        RETURN a, c, s
        """
        results = self.connector.execute_query(query, {"article_id": article_id})

        if not results:
            return None

        result = results[0]
        return self._format_article(result)

    def search_articles_by_keyword(
        self, keyword: str, limit: int = 10
    ) -> List[Dict]:
        """
        키워드로 조문 검색 (제목 및 내용)

        Args:
            keyword: 검색 키워드
            limit: 최대 결과 수

        Returns:
            조문 리스트
        """
        query = """
        MATCH (a:Article)
        WHERE a.title CONTAINS $keyword OR a.content CONTAINS $keyword
        OPTIONAL MATCH (a)-[:BELONGS_TO_CHAPTER]->(c:Chapter)
        OPTIONAL MATCH (a)-[:BELONGS_TO_SECTION]->(s:Section)
        WITH a, c, s,
             CASE WHEN a.title CONTAINS $keyword THEN 2 ELSE 0 END +
             CASE WHEN a.content CONTAINS $keyword THEN 1 ELSE 0 END AS relevance_score
        RETURN a, c, s
        ORDER BY relevance_score DESC, a.article_number
        LIMIT $limit
        """
        results = self.connector.execute_query(
            query, {"keyword": keyword, "limit": limit}
        )

        return [self._format_article(result) for result in results]

    def find_related_articles(self, article_id: str) -> List[Dict]:
        """
        특정 조문과 관련된 조문 찾기 (REFERS_TO 관계)

        Args:
            article_id: 조문 ID

        Returns:
            관련 조문 리스트
        """
        query = """
        MATCH (a:Article {article_id: $article_id})-[:REFERS_TO]->(related:Article)
        OPTIONAL MATCH (related)-[:BELONGS_TO_CHAPTER]->(c:Chapter)
        OPTIONAL MATCH (related)-[:BELONGS_TO_SECTION]->(s:Section)
        RETURN related AS a, c, s
        ORDER BY related.article_number
        """
        results = self.connector.execute_query(query, {"article_id": article_id})

        return [self._format_article(result) for result in results]

    def find_articles_referring_to(self, article_id: str) -> List[Dict]:
        """
        특정 조문을 참조하는 조문 찾기 (역방향 REFERS_TO)

        Args:
            article_id: 조문 ID

        Returns:
            참조하는 조문 리스트
        """
        query = """
        MATCH (referring:Article)-[:REFERS_TO]->(a:Article {article_id: $article_id})
        OPTIONAL MATCH (referring)-[:BELONGS_TO_CHAPTER]->(c:Chapter)
        OPTIONAL MATCH (referring)-[:BELONGS_TO_SECTION]->(s:Section)
        RETURN referring AS a, c, s
        ORDER BY referring.article_number
        """
        results = self.connector.execute_query(query, {"article_id": article_id})

        return [self._format_article(result) for result in results]

    def get_articles_by_chapter(self, chapter_id: str) -> List[Dict]:
        """
        특정 장에 속한 조문 검색

        Args:
            chapter_id: 장 ID (예: "제1장")

        Returns:
            조문 리스트
        """
        query = """
        MATCH (a:Article)-[:BELONGS_TO_CHAPTER]->(c:Chapter {chapter_id: $chapter_id})
        OPTIONAL MATCH (a)-[:BELONGS_TO_SECTION]->(s:Section)
        RETURN a, c, s
        ORDER BY a.article_number
        """
        results = self.connector.execute_query(query, {"chapter_id": chapter_id})

        return [self._format_article(result) for result in results]

    def get_articles_by_section(self, section_id: str) -> List[Dict]:
        """
        특정 절에 속한 조문 검색

        Args:
            section_id: 절 ID (예: "제1절")

        Returns:
            조문 리스트
        """
        query = """
        MATCH (a:Article)-[:BELONGS_TO_SECTION]->(s:Section {section_id: $section_id})
        OPTIONAL MATCH (a)-[:BELONGS_TO_CHAPTER]->(c:Chapter)
        RETURN a, c, s
        ORDER BY a.article_number
        """
        results = self.connector.execute_query(query, {"section_id": section_id})

        return [self._format_article(result) for result in results]

    def get_most_referenced_articles(self, limit: int = 10) -> List[Dict]:
        """
        가장 많이 참조되는 조문 검색

        Args:
            limit: 최대 결과 수

        Returns:
            조문 리스트 (참조 횟수 포함)
        """
        query = """
        MATCH (a:Article)<-[r:REFERS_TO]-(referring:Article)
        OPTIONAL MATCH (a)-[:BELONGS_TO_CHAPTER]->(c:Chapter)
        OPTIONAL MATCH (a)-[:BELONGS_TO_SECTION]->(s:Section)
        WITH a, c, s, count(r) AS ref_count
        RETURN a, c, s, ref_count
        ORDER BY ref_count DESC
        LIMIT $limit
        """
        results = self.connector.execute_query(query, {"limit": limit})

        articles = []
        for result in results:
            article = self._format_article(result)
            article["reference_count"] = result["ref_count"]
            articles.append(article)

        return articles

    def get_chapter_statistics(self) -> List[Dict]:
        """
        장별 조문 분포 통계

        Returns:
            장별 통계 리스트
        """
        query = """
        MATCH (c:Chapter)
        OPTIONAL MATCH (a:Article)-[:BELONGS_TO_CHAPTER]->(c)
        RETURN c.chapter_id AS chapter_id,
               c.title AS chapter_title,
               c.full_name AS chapter_full_name,
               count(a) AS article_count
        ORDER BY c.chapter_id
        """
        results = self.connector.execute_query(query)

        return [
            {
                "chapter_id": result["chapter_id"],
                "chapter_title": result["chapter_title"],
                "chapter_full_name": result["chapter_full_name"],
                "article_count": result["article_count"],
            }
            for result in results
        ]

    def get_section_statistics(self) -> List[Dict]:
        """
        절별 조문 분포 통계

        Returns:
            절별 통계 리스트
        """
        query = """
        MATCH (s:Section)
        OPTIONAL MATCH (a:Article)-[:BELONGS_TO_SECTION]->(s)
        RETURN s.section_id AS section_id,
               s.title AS section_title,
               s.full_name AS section_full_name,
               count(a) AS article_count
        ORDER BY s.section_id
        """
        results = self.connector.execute_query(query)

        return [
            {
                "section_id": result["section_id"],
                "section_title": result["section_title"],
                "section_full_name": result["section_full_name"],
                "article_count": result["article_count"],
            }
            for result in results
        ]

    def find_article_path(
        self, from_article_id: str, to_article_id: str, max_depth: int = 5
    ) -> Optional[List[str]]:
        """
        두 조문 간의 참조 경로 찾기

        Args:
            from_article_id: 시작 조문 ID
            to_article_id: 목표 조문 ID
            max_depth: 최대 탐색 깊이

        Returns:
            조문 ID 경로 리스트 또는 None
        """
        query = """
        MATCH path = shortestPath(
            (start:Article {{article_id: $from_id}})-[:REFERS_TO*..{max_depth}]->(end:Article {{article_id: $to_id}})
        )
        RETURN [node in nodes(path) | node.article_id] AS path
        """.format(
            max_depth=max_depth
        )

        results = self.connector.execute_query(
            query, {"from_id": from_article_id, "to_id": to_article_id}
        )

        if results:
            return results[0]["path"]

        return None

    def get_articles_by_department(self, dept_name: str) -> List[Dict]:
        """
        담당 부서별 조문 검색

        Args:
            dept_name: 부서명 (예: "학사팀")

        Returns:
            조문 리스트
        """
        query = """
        MATCH (a:Article)
        WHERE a.responsible_dept = $dept_name
        OPTIONAL MATCH (a)-[:BELONGS_TO_CHAPTER]->(c:Chapter)
        OPTIONAL MATCH (a)-[:BELONGS_TO_SECTION]->(s:Section)
        RETURN a, c, s
        ORDER BY a.article_number
        """
        results = self.connector.execute_query(query, {"dept_name": dept_name})

        return [self._format_article(result) for result in results]

    def _format_article(self, result: Dict) -> Dict:
        """
        Neo4j 쿼리 결과를 조문 딕셔너리로 포맷팅

        Args:
            result: Neo4j 쿼리 결과

        Returns:
            포맷팅된 조문 딕셔너리
        """
        article = result["a"]
        chapter = result.get("c")
        section = result.get("s")

        formatted = {
            "article_id": article["article_id"],
            "article_number": article["article_number"],
            "title": article["title"],
            "content": article["content"],
            "keywords": article.get("keywords", []),
            "responsible_dept": article.get("responsible_dept"),
            "effective_date": article.get("effective_date"),
        }

        if chapter:
            formatted["chapter"] = {
                "chapter_id": chapter["chapter_id"],
                "title": chapter["title"],
                "full_name": chapter["full_name"],
            }

        if section:
            formatted["section"] = {
                "section_id": section["section_id"],
                "title": section["title"],
                "full_name": section["full_name"],
            }

        return formatted
