"""
답변 후처리 모듈

생성된 답변을 사용자 친화적으로 포맷팅.
- 조문 번호 하이퍼링크 생성
- 답변 구조화 (섹션 분리)
- 인용 조문 강조 표시
- 환각 검증 로직
"""

import re
from typing import List, Dict, Optional, Tuple
import logging


class ResponseFormatter:
    """답변 포맷터"""

    def __init__(self):
        self.logger = logging.getLogger(__name__)

    def format_response(
        self,
        raw_response: str,
        retrieved_articles: List[Dict],
        validate_hallucination: bool = True,
    ) -> Dict[str, any]:
        """
        생성된 답변을 포맷팅

        Args:
            raw_response: 원본 생성 답변
            retrieved_articles: 검색된 조문 리스트
            validate_hallucination: 환각 검증 여부

        Returns:
            포맷팅된 답변 딕셔너리
        """
        # 1. 조문 링크 생성
        formatted_text = self._add_article_links(raw_response)

        # 2. 섹션 구조화
        sections = self._structure_sections(formatted_text)

        # 3. 인용 조문 추출
        cited_articles = self._extract_cited_articles(raw_response, retrieved_articles)

        # 4. 환각 검증
        hallucination_check = {}
        if validate_hallucination:
            hallucination_check = self._validate_hallucination(
                raw_response, retrieved_articles
            )

        return {
            "formatted_text": formatted_text,
            "sections": sections,
            "cited_articles": cited_articles,
            "hallucination_check": hallucination_check,
            "raw_response": raw_response,
        }

    def _add_article_links(self, text: str) -> str:
        """
        조문 번호를 하이퍼링크로 변환

        Args:
            text: 원본 텍스트

        Returns:
            링크가 추가된 텍스트
        """
        # 제X조 패턴 매칭
        pattern = r"(제\d+조(?:의\d+)?)"

        def replace_with_link(match):
            article_id = match.group(1)
            # Markdown 링크 형식
            return f"**[{article_id}](#article-{article_id})**"

        linked_text = re.sub(pattern, replace_with_link, text)
        return linked_text

    def _structure_sections(self, text: str) -> Dict[str, str]:
        """
        답변을 섹션별로 구조화

        Args:
            text: 답변 텍스트

        Returns:
            섹션 딕셔너리
        """
        sections = {}

        # 섹션 패턴들
        section_patterns = {
            "summary": r"(?:요약|개요|결론)[:\s]*(.+?)(?=\n\n|\n(?:\d+\.)|$)",
            "procedure": r"(?:절차|방법|단계)[:\s]*(.+?)(?=\n\n|\n(?:\d+\.)|$)",
            "requirements": r"(?:필요|요건|자격|조건)[:\s]*(.+?)(?=\n\n|\n(?:\d+\.)|$)",
            "documents": r"(?:서류|구비|준비)[:\s]*(.+?)(?=\n\n|\n(?:\d+\.)|$)",
            "deadline": r"(?:기한|기간|시기)[:\s]*(.+?)(?=\n\n|\n(?:\d+\.)|$)",
            "department": r"(?:담당|부서|문의)[:\s]*(.+?)(?=\n\n|\n(?:\d+\.)|$)",
            "notes": r"(?:유의|주의|참고|안내)[:\s]*(.+?)(?=\n\n|\n(?:\d+\.)|$)",
        }

        for section_name, pattern in section_patterns.items():
            match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
            if match:
                sections[section_name] = match.group(1).strip()

        # 기본 섹션이 없으면 전체 텍스트를 summary로
        if not sections:
            sections["summary"] = text.strip()

        return sections

    def _extract_cited_articles(
        self, text: str, retrieved_articles: List[Dict]
    ) -> List[Dict]:
        """
        답변에서 실제 인용된 조문 추출

        Args:
            text: 답변 텍스트
            retrieved_articles: 검색된 조문 리스트

        Returns:
            인용된 조문 리스트
        """
        cited = []

        # 제X조 패턴으로 인용 조문 찾기
        cited_ids = re.findall(r"제\d+조(?:의\d+)?", text)

        # 중복 제거
        cited_ids = list(set(cited_ids))

        # 검색된 조문 중에서 매칭
        for article in retrieved_articles:
            if article.get("article_id") in cited_ids:
                cited.append(
                    {
                        "article_id": article.get("article_id"),
                        "article_title": article.get("article_title", article.get("title", "")),
                        "chapter": article.get("chapter"),
                        "section": article.get("section"),
                    }
                )

        return cited

    def _validate_hallucination(
        self, response: str, retrieved_articles: List[Dict]
    ) -> Dict[str, any]:
        """
        환각(Hallucination) 검증

        Args:
            response: 생성된 답변
            retrieved_articles: 검색된 조문 리스트

        Returns:
            검증 결과
        """
        validation_result = {
            "is_valid": True,
            "warnings": [],
            "hallucinated_articles": [],
            "missing_articles": [],
        }

        # 1. 답변에 언급된 조문 ID 추출
        mentioned_article_ids = set(re.findall(r"제\d+조(?:의\d+)?", response))

        # 2. 검색된 조문 ID 집합
        retrieved_article_ids = {a.get("article_id") for a in retrieved_articles}

        # 3. 환각 조문 감지 (검색되지 않았는데 언급된 조문)
        hallucinated = mentioned_article_ids - retrieved_article_ids
        if hallucinated:
            validation_result["is_valid"] = False
            validation_result["hallucinated_articles"] = list(hallucinated)
            validation_result["warnings"].append(
                f"검색되지 않은 조문이 답변에 포함됨: {', '.join(hallucinated)}"
            )

        # 4. 검색된 조문 중 사용되지 않은 조문
        unused = retrieved_article_ids - mentioned_article_ids
        if len(unused) == len(retrieved_article_ids):
            # 모든 검색 결과가 사용되지 않음
            validation_result["warnings"].append(
                "검색된 조문이 답변에 전혀 사용되지 않음"
            )

        # 5. 숫자 일관성 검증 (예: "3개 이상" -> 실제로 3개인지)
        number_patterns = re.findall(r"(\d+)개", response)
        if number_patterns:
            for num_str in number_patterns:
                num = int(num_str)
                # 리스트 항목 수 확인
                list_items = re.findall(r"(?:^|\n)\s*\d+\.", response)
                if list_items and len(list_items) != num:
                    validation_result["warnings"].append(
                        f"숫자 불일치: {num}개라고 했지만 실제 {len(list_items)}개"
                    )

        # 6. 조문 내용 일치 검증 (핵심 키워드)
        for article in retrieved_articles:
            article_id = article.get("article_id")
            if article_id in mentioned_article_ids:
                # 조문 내용에서 핵심 키워드 추출
                content = article.get("content", "")
                keywords = article.get("keywords", [])

                # 답변에 해당 조문 관련 내용이 있는지 확인
                article_context = self._extract_article_context(response, article_id)
                if article_context and keywords:
                    # 최소 1개 이상의 키워드가 컨텍스트에 있어야 함
                    matched_keywords = [
                        kw for kw in keywords if kw in article_context
                    ]
                    if not matched_keywords:
                        validation_result["warnings"].append(
                            f"{article_id}: 조문 내용과 답변이 일치하지 않을 수 있음"
                        )

        return validation_result

    def _extract_article_context(self, text: str, article_id: str) -> str:
        """
        특정 조문 주변 컨텍스트 추출

        Args:
            text: 전체 텍스트
            article_id: 조문 ID

        Returns:
            조문 주변 컨텍스트 (100자 전후)
        """
        # 조문 ID 위치 찾기
        match = re.search(re.escape(article_id), text)
        if not match:
            return ""

        start = match.start()
        # 앞뒤 100자씩 추출
        context_start = max(0, start - 100)
        context_end = min(len(text), start + 100)

        return text[context_start:context_end]

    def highlight_keywords(self, text: str, keywords: List[str]) -> str:
        """
        키워드 강조 표시

        Args:
            text: 원본 텍스트
            keywords: 강조할 키워드 리스트

        Returns:
            강조 표시된 텍스트
        """
        highlighted = text

        for keyword in keywords:
            # 이미 강조된 텍스트는 건너뛰기
            if f"**{keyword}**" in highlighted:
                continue

            # Markdown 강조 (**키워드**)
            highlighted = re.sub(
                rf"\b({re.escape(keyword)})\b", r"**\1**", highlighted
            )

        return highlighted

    def add_reference_section(
        self, formatted_text: str, cited_articles: List[Dict]
    ) -> str:
        """
        참고 조문 섹션 추가

        Args:
            formatted_text: 포맷팅된 텍스트
            cited_articles: 인용된 조문 리스트

        Returns:
            참고 섹션이 추가된 텍스트
        """
        if not cited_articles:
            return formatted_text

        reference_section = "\n\n---\n### 📚 참고 조문\n\n"

        for article in cited_articles:
            article_id = article["article_id"]
            title = article.get("article_title", "")
            chapter = article.get("chapter", "")

            reference_line = f"- **{article_id}** {title}"
            if chapter:
                reference_line += f" ({chapter})"

            reference_section += reference_line + "\n"

        return formatted_text + reference_section

    def create_summary_card(self, sections: Dict[str, str]) -> str:
        """
        요약 카드 생성 (간결한 정보 제공)

        Args:
            sections: 섹션 딕셔너리

        Returns:
            요약 카드 텍스트
        """
        card = "## 📋 요약\n\n"

        # 주요 섹션만 카드에 포함
        key_sections = {
            "summary": "🔍 개요",
            "requirements": "✅ 요건",
            "deadline": "⏰ 기한",
            "department": "🏢 담당부서",
        }

        for section_key, section_title in key_sections.items():
            if section_key in sections:
                content = sections[section_key]
                # 간결하게 (최대 200자)
                if len(content) > 200:
                    content = content[:200] + "..."

                card += f"**{section_title}**: {content}\n\n"

        return card

    def format_for_markdown(self, formatted_response: Dict) -> str:
        """
        Markdown 형식으로 최종 변환

        Args:
            formatted_response: format_response() 결과

        Returns:
            Markdown 텍스트
        """
        markdown = ""

        # 1. 요약 카드
        sections = formatted_response.get("sections", {})
        if sections:
            markdown += self.create_summary_card(sections) + "\n"

        # 2. 본문
        markdown += "## 💬 상세 답변\n\n"
        markdown += formatted_response["formatted_text"] + "\n"

        # 3. 참고 조문
        cited_articles = formatted_response.get("cited_articles", [])
        if cited_articles:
            markdown = self.add_reference_section(markdown, cited_articles)

        # 4. 경고 메시지 (환각 검증 실패시)
        hallucination_check = formatted_response.get("hallucination_check", {})
        if hallucination_check and not hallucination_check.get("is_valid", True):
            markdown += "\n\n---\n### ⚠️ 검증 경고\n\n"
            for warning in hallucination_check.get("warnings", []):
                markdown += f"- {warning}\n"

        return markdown

    def format_for_json(self, formatted_response: Dict) -> Dict:
        """
        JSON API 응답 형식으로 변환

        Args:
            formatted_response: format_response() 결과

        Returns:
            JSON 응답 딕셔너리
        """
        return {
            "answer": formatted_response["formatted_text"],
            "sections": formatted_response.get("sections", {}),
            "cited_articles": formatted_response.get("cited_articles", []),
            "validation": formatted_response.get("hallucination_check", {}),
            "metadata": {
                "total_cited": len(formatted_response.get("cited_articles", [])),
                "has_warnings": not formatted_response.get("hallucination_check", {}).get(
                    "is_valid", True
                ),
            },
        }


if __name__ == "__main__":
    # 테스트는 scripts/test_response_formatter.py에서 진행
    pass
