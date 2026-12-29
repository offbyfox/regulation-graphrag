"""
지식그래프 구축 모듈

articles.json 데이터를 읽어서 Neo4j 그래프로 구축합니다.
- Article 노드 생성
- Chapter, Section 노드 생성
- 관계 생성 (BELONGS_TO, REFERS_TO)
"""

import json
import logging
from typing import List, Dict, Set
from .neo4j_connector import Neo4jConnector


class GraphBuilder:
    """학칙 지식그래프 구축 클래스"""

    def __init__(self, connector: Neo4jConnector):
        """
        초기화

        Args:
            connector: Neo4j 연결 객체
        """
        self.connector = connector
        self.logger = logging.getLogger(__name__)

    def load_articles(self, json_path: str) -> List[Dict]:
        """
        articles.json 파일 로드

        Args:
            json_path: JSON 파일 경로

        Returns:
            조문 리스트
        """
        with open(json_path, "r", encoding="utf-8") as f:
            articles = json.load(f)
        self.logger.info(f"조문 로드 완료: {len(articles)}개")
        return articles

    def build_graph(self, articles: List[Dict], limit: int = None) -> Dict[str, int]:
        """
        전체 그래프 구축

        Args:
            articles: 조문 리스트
            limit: 구축할 조문 수 제한 (None이면 전체)

        Returns:
            구축 통계 {"articles": N, "chapters": M, ...}
        """
        if limit:
            articles = articles[:limit]

        self.logger.info(f"그래프 구축 시작: {len(articles)}개 조문")

        # 1. Chapter 노드 생성
        chapters_created = self._create_chapters(articles)
        self.logger.info(f"Chapter 노드 생성: {chapters_created}개")

        # 2. Section 노드 생성
        sections_created = self._create_sections(articles)
        self.logger.info(f"Section 노드 생성: {sections_created}개")

        # 3. Article 노드 생성
        articles_created = self._create_articles(articles)
        self.logger.info(f"Article 노드 생성: {articles_created}개")

        # 4. 관계 생성
        relationships_created = self._create_relationships(articles)
        self.logger.info(f"관계 생성: {relationships_created}개")

        return {
            "articles": articles_created,
            "chapters": chapters_created,
            "sections": sections_created,
            "relationships": relationships_created,
        }

    def _create_chapters(self, articles: List[Dict]) -> int:
        """
        Chapter 노드 생성

        Args:
            articles: 조문 리스트

        Returns:
            생성된 Chapter 수
        """
        # 고유 장 추출
        chapters: Set[str] = set()
        for article in articles:
            if article.get("chapter"):
                chapters.add(article["chapter"])

        # Chapter 노드 생성
        created = 0
        for chapter in chapters:
            # "제1장 총칙" -> chapter_id="제1장", title="총칙"
            parts = chapter.split(" ", 1)
            chapter_id = parts[0]
            title = parts[1] if len(parts) > 1 else ""

            props = {"chapter_id": chapter_id, "title": title, "full_name": chapter}

            self.connector.create_node("Chapter", props)
            created += 1

        return created

    def _create_sections(self, articles: List[Dict]) -> int:
        """
        Section 노드 생성

        Args:
            articles: 조문 리스트

        Returns:
            생성된 Section 수
        """
        # 고유 절 추출
        sections: Set[str] = set()
        for article in articles:
            if article.get("section"):
                sections.add(article["section"])

        # Section 노드 생성
        created = 0
        for section in sections:
            # "제1절 총장ㆍ교직원 등" -> section_id="제1절", title="총장ㆍ교직원 등"
            parts = section.split(" ", 1)
            section_id = parts[0]
            title = parts[1] if len(parts) > 1 else ""

            props = {"section_id": section_id, "title": title, "full_name": section}

            self.connector.create_node("Section", props)
            created += 1

        return created

    def _create_articles(self, articles: List[Dict]) -> int:
        """
        Article 노드 생성

        Args:
            articles: 조문 리스트

        Returns:
            생성된 Article 수
        """
        created = 0
        for article in articles:
            props = {
                "article_id": article["article_id"],
                "article_number": article["article_number"],
                "title": article["article_title"],
                "content": article["content"][:1000],  # 내용은 처음 1000자만
                "keywords": article.get("keywords", []),
                "responsible_dept": article.get("responsible_dept"),
                "effective_date": article.get("effective_date"),
            }

            self.connector.create_node("Article", props)
            created += 1

        return created

    def _create_relationships(self, articles: List[Dict]) -> int:
        """
        관계 생성
        - Article -[BELONGS_TO]-> Chapter
        - Article -[BELONGS_TO]-> Section
        - Article -[REFERS_TO]-> Article (관련 조문)

        Args:
            articles: 조문 리스트

        Returns:
            생성된 관계 수
        """
        created = 0

        for article in articles:
            article_id = article["article_id"]

            # 1. Article -> Chapter 관계
            if article.get("chapter"):
                chapter_id = article["chapter"].split(" ")[0]
                success = self.connector.create_relationship(
                    from_label="Article",
                    from_property="article_id",
                    from_value=article_id,
                    to_label="Chapter",
                    to_property="chapter_id",
                    to_value=chapter_id,
                    rel_type="BELONGS_TO_CHAPTER",
                )
                if success:
                    created += 1

            # 2. Article -> Section 관계
            if article.get("section"):
                section_id = article["section"].split(" ")[0]
                success = self.connector.create_relationship(
                    from_label="Article",
                    from_property="article_id",
                    from_value=article_id,
                    to_label="Section",
                    to_property="section_id",
                    to_value=section_id,
                    rel_type="BELONGS_TO_SECTION",
                )
                if success:
                    created += 1

            # 3. Article -> Article 참조 관계
            related = article.get("related_articles", [])
            for related_id in related:
                # 자기 자신 제외
                if related_id == article_id:
                    continue

                # 관련 조문이 실제로 존재하는지 확인
                # (related_articles에는 본문에서 언급된 제X조가 모두 포함되어 있을 수 있음)
                target_article = next(
                    (a for a in articles if a["article_id"] == related_id), None
                )
                if target_article:
                    success = self.connector.create_relationship(
                        from_label="Article",
                        from_property="article_id",
                        from_value=article_id,
                        to_label="Article",
                        to_property="article_id",
                        to_value=related_id,
                        rel_type="REFERS_TO",
                    )
                    if success:
                        created += 1

        return created

    def get_graph_statistics(self) -> Dict[str, int]:
        """
        그래프 통계 조회

        Returns:
            통계 딕셔너리
        """
        stats = {
            "total_nodes": self.connector.get_node_count(),
            "articles": self.connector.get_node_count("Article"),
            "chapters": self.connector.get_node_count("Chapter"),
            "sections": self.connector.get_node_count("Section"),
            "total_relationships": self.connector.get_relationship_count(),
            "belongs_to_chapter": self.connector.get_relationship_count(
                "BELONGS_TO_CHAPTER"
            ),
            "belongs_to_section": self.connector.get_relationship_count(
                "BELONGS_TO_SECTION"
            ),
            "refers_to": self.connector.get_relationship_count("REFERS_TO"),
        }
        return stats
