"""
조문 파싱 모듈
- 정규식 기반 조문 추출
- 장/절/조/항 구조 파싱
- 메타데이터 추출
"""

import re
from typing import Dict, List, Optional
from pathlib import Path

from .text_processor import TextProcessor


class Article:
    """조문 데이터 클래스"""

    def __init__(
        self,
        article_id: str,
        article_number: int,
        article_title: str,
        content: str,
        chapter: Optional[str] = None,
        section: Optional[str] = None,
        clauses: Optional[List[Dict]] = None,
        amendment_dates: Optional[List[str]] = None
    ):
        self.article_id = article_id
        self.article_number = article_number
        self.article_title = article_title
        self.content = content
        self.chapter = chapter
        self.section = section
        self.clauses = clauses or []
        self.amendment_dates = amendment_dates or []

    def to_dict(self) -> Dict:
        """딕셔너리 변환"""
        return {
            'article_id': self.article_id,
            'article_number': self.article_number,
            'article_title': self.article_title,
            'chapter': self.chapter,
            'section': self.section,
            'content': self.content,
            'clauses': self.clauses,
            'amendment_dates': self.amendment_dates,
            'keywords': self._extract_keywords()
        }

    def _extract_keywords(self) -> List[str]:
        """키워드 추출 (간단한 버전)"""
        # 조문 제목에서 키워드 추출
        keywords = []
        if self.article_title:
            # 괄호 안 키워드
            keywords.extend(re.findall(r'\(([^\)]+)\)', self.article_title))
        return keywords


class ArticleParser:
    """조문 파서 클래스"""

    def __init__(self):
        self.text_processor = TextProcessor()
        self.articles = []
        self.chapters = {}
        self.sections = {}

    def parse_file(self, file_path: str) -> List[Article]:
        """
        파일에서 조문 파싱

        Args:
            file_path: 학칙 파일 경로

        Returns:
            Article 객체 리스트
        """
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()

        # 텍스트 정리
        text = self.text_processor.clean_text(text)

        # 부칙(附則) 이전까지만 파싱 (부칙에는 조문 참조가 많아 중복 발생)
        appendix_match = re.search(r'^부칙\s*\(', text, re.MULTILINE)
        if appendix_match:
            text = text[:appendix_match.start()]

        # 장 파싱
        self._parse_chapters(text)

        # 절 파싱
        self._parse_sections(text)

        # 조문 파싱
        self.articles = self._parse_articles(text)

        return self.articles

    def _parse_chapters(self, text: str):
        """
        장 파싱
        예: 제1장 총칙
        """
        pattern = r'제(\d+)장\s+([^\n]+)'
        matches = re.finditer(pattern, text)

        for match in matches:
            chapter_num = int(match.group(1))
            chapter_title = match.group(2).strip()
            self.chapters[chapter_num] = f"제{chapter_num}장 {chapter_title}"

    def _parse_sections(self, text: str):
        """
        절 파싱
        예: 제1절 학칙 및 학사운영
        """
        pattern = r'제(\d+)절\s+([^\n]+)'
        matches = re.finditer(pattern, text)

        for match in matches:
            section_num = int(match.group(1))
            section_title = match.group(2).strip()
            self.sections[section_num] = f"제{section_num}절 {section_title}"

    def _parse_articles(self, text: str) -> List[Article]:
        """
        조문 파싱

        Args:
            text: 전체 텍스트

        Returns:
            Article 객체 리스트
        """
        articles = []

        # 조문 패턴: 제XX조(제목) 또는 제XX조의Y(제목) 모두 포함
        # MULTILINE 모드로 줄 시작(^)에서만 매칭
        # 그룹1: 기본 조문 번호, 그룹2: 하위 번호(의Y), 그룹3: 제목
        article_pattern = r'^제(\d+)조(?:의(\d+))?\s*\(([^\)]+)\)'

        # 조문 경계 패턴: 제XX조 또는 제XX조의Y 형식
        # (다음 조문 시작점을 찾기 위해 사용)
        boundary_pattern = r'^제\d+조(?:의\d+)?'

        # 모든 조문 위치 찾기
        article_matches = list(re.finditer(article_pattern, text, re.MULTILINE))

        # 모든 조문 경계 위치 찾기 (제XX조, 제XX조의Y 모두 포함)
        boundary_matches = list(re.finditer(boundary_pattern, text, re.MULTILINE))

        for match in article_matches:
            article_num = int(match.group(1))
            sub_num = match.group(2)  # 제X조의Y에서 Y (없으면 None)
            article_title = match.group(3).strip()

            # 조문 시작 위치
            start_pos = match.start()

            # 조문 종료 위치: 다음 조문 경계(제XX조 또는 제XX조의Y) 또는 문서 끝
            # boundary_matches에서 현재 위치 이후의 첫 번째 경계 찾기
            end_pos = len(text)
            for boundary in boundary_matches:
                if boundary.start() > start_pos:
                    end_pos = boundary.start()
                    break

            # 조문 전체 내용
            article_text = text[start_pos:end_pos].strip()

            # 조문 ID (제X조 또는 제X조의Y)
            if sub_num:
                article_id = f"제{article_num}조의{sub_num}"
            else:
                article_id = f"제{article_num}조"

            # 조문이 속한 장/절 찾기
            chapter = self._find_chapter(text, start_pos)
            section = self._find_section(text, start_pos)

            # 항 파싱
            clauses = self._parse_clauses(article_text)

            # 개정 날짜 추출
            amendment_dates = self.text_processor.extract_amendment_dates(article_text)

            # Article 객체 생성
            article = Article(
                article_id=article_id,
                article_number=article_num,
                article_title=article_title,
                content=article_text,
                chapter=chapter,
                section=section,
                clauses=clauses,
                amendment_dates=amendment_dates
            )

            articles.append(article)

        return articles

    def _find_chapter(self, text: str, position: int) -> Optional[str]:
        """
        주어진 위치의 조문이 속한 장 찾기

        Args:
            text: 전체 텍스트
            position: 조문 위치

        Returns:
            장 정보 (없으면 None)
        """
        # 현재 위치 이전의 모든 장 찾기
        chapter_pattern = r'제(\d+)장\s+([^\n]+)'
        matches = list(re.finditer(chapter_pattern, text[:position]))

        if matches:
            # 가장 가까운 장 (마지막 매치)
            last_match = matches[-1]
            chapter_num = int(last_match.group(1))
            return self.chapters.get(chapter_num)

        return None

    def _find_section(self, text: str, position: int) -> Optional[str]:
        """
        주어진 위치의 조문이 속한 절 찾기

        Args:
            text: 전체 텍스트
            position: 조문 위치

        Returns:
            절 정보 (없으면 None)
        """
        # 현재 위치 이전의 모든 절 찾기
        section_pattern = r'제(\d+)절\s+([^\n]+)'
        matches = list(re.finditer(section_pattern, text[:position]))

        if matches:
            # 가장 가까운 절 (마지막 매치)
            last_match = matches[-1]
            section_num = int(last_match.group(1))
            return self.sections.get(section_num)

        return None

    def _parse_clauses(self, article_text: str) -> List[Dict]:
        """
        조문 내 항 파싱

        Args:
            article_text: 조문 전체 텍스트

        Returns:
            항 정보 리스트
        """
        clauses = []

        # 항별로 분리
        clause_texts = self.text_processor.split_by_clauses(article_text)

        for clause_text in clause_texts:
            # 항 번호 추출
            clause_number = self.text_processor.extract_clause_number(clause_text)

            if clause_number > 0:
                # 항 번호 제거
                clause_content = self.text_processor.remove_clause_number(clause_text)

                clauses.append({
                    'clause_number': clause_number,
                    'text': clause_content
                })

        return clauses

    def get_statistics(self) -> Dict:
        """
        파싱 통계

        Returns:
            통계 정보
        """
        total_articles = len(self.articles)
        total_chapters = len(self.chapters)
        total_sections = len(self.sections)
        total_clauses = sum(len(a.clauses) for a in self.articles)

        # 항이 있는 조문 수
        articles_with_clauses = sum(1 for a in self.articles if len(a.clauses) > 0)

        # 개정 날짜가 있는 조문 수
        articles_with_amendments = sum(1 for a in self.articles if len(a.amendment_dates) > 0)

        return {
            'total_chapters': total_chapters,
            'total_sections': total_sections,
            'total_articles': total_articles,
            'total_clauses': total_clauses,
            'articles_with_clauses': articles_with_clauses,
            'articles_with_amendments': articles_with_amendments,
            'avg_clauses_per_article': total_clauses / total_articles if total_articles > 0 else 0
        }


if __name__ == "__main__":
    # 테스트 코드는 scripts/test_article_parser.py로 이동
    pass
