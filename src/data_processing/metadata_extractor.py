"""
메타데이터 추출 모듈

파싱된 조문에서 메타데이터를 자동으로 추출합니다.
- 키워드 추출 (명사 기반)
- 관련 조문 추출 (제X조 참조 패턴)
- 담당 부서 추론
- 시행일 추출
"""

import re
from typing import List, Dict, Optional, Set
from konlpy.tag import Okt


class MetadataExtractor:
    """메타데이터 자동 추출 클래스"""

    def __init__(self):
        """초기화"""
        # 형태소 분석기
        self.okt = Okt()

        # 담당 부서 매핑 (키워드 기반)
        self.dept_keywords = {
            "학사팀": ["입학", "전학", "편입학", "졸업", "학적", "휴학", "복학", "제적"],
            "교무팀": ["교육과정", "수업", "강의", "시험", "성적", "학점", "수강"],
            "학생지원팀": ["장학", "등록", "학생회", "동아리", "학생활동"],
            "시설팀": ["도서관", "기숙사", "생활관", "시설", "건물"],
            "행정팀": ["규정", "위원회", "평가", "학칙", "개정"],
            "연구지원팀": ["대학원", "연구", "학위", "논문"],
        }

        # 불용어 (키워드 제외 대상)
        self.stopwords = {
            "이", "그", "저", "것", "수", "등", "및", "또는", "에", "를", "을",
            "가", "이", "의", "에서", "으로", "와", "과", "도", "만", "에게",
            "한다", "있다", "없다", "된다", "한", "할", "하는", "하고", "하며",
            "있는", "없는", "되는", "되어", "되고", "되며",
        }

    def extract_metadata(self, article: Dict) -> Dict:
        """
        조문에서 메타데이터 추출

        Args:
            article: 파싱된 조문 딕셔너리

        Returns:
            메타데이터가 추가된 조문 딕셔너리
        """
        # 원본 조문 복사
        enriched = article.copy()

        # 키워드 추출
        enriched["keywords"] = self.extract_keywords(article["content"])

        # 관련 조문 추출
        enriched["related_articles"] = self.extract_related_articles(
            article["content"]
        )

        # 담당 부서 추론
        enriched["responsible_dept"] = self.infer_responsible_dept(
            article["article_title"], article["content"]
        )

        # 시행일 추출 (개정 날짜의 가장 최근 날짜)
        enriched["effective_date"] = self.extract_effective_date(
            article.get("amendment_dates", [])
        )

        return enriched

    def extract_keywords(self, text: str, max_keywords: int = 10) -> List[str]:
        """
        텍스트에서 핵심 키워드 추출 (명사 기반)

        Args:
            text: 조문 내용
            max_keywords: 최대 키워드 수

        Returns:
            키워드 리스트
        """
        # 명사 추출
        nouns = self.okt.nouns(text)

        # 불용어 제거 및 2글자 이상 필터링
        filtered_nouns = [
            noun for noun in nouns if noun not in self.stopwords and len(noun) >= 2
        ]

        # 빈도 계산
        from collections import Counter

        noun_counts = Counter(filtered_nouns)

        # 상위 N개 키워드 추출
        top_keywords = [word for word, count in noun_counts.most_common(max_keywords)]

        return top_keywords

    def extract_related_articles(self, text: str) -> List[str]:
        """
        텍스트에서 참조된 다른 조문 추출

        Args:
            text: 조문 내용

        Returns:
            관련 조문 ID 리스트 (예: ["제15조", "제16조"])
        """
        # 제X조 패턴 찾기 (제X조의Y 포함)
        pattern = r"제(\d+)조(?:의(\d+))?"
        matches = re.findall(pattern, text)

        # 중복 제거 및 조문 ID 생성
        related_articles: Set[str] = set()
        for base_num, sub_num in matches:
            if sub_num:
                article_id = f"제{base_num}조의{sub_num}"
            else:
                article_id = f"제{base_num}조"
            related_articles.add(article_id)

        return sorted(list(related_articles))

    def infer_responsible_dept(self, title: str, content: str) -> Optional[str]:
        """
        조문 제목과 내용에서 담당 부서 추론

        Args:
            title: 조문 제목
            content: 조문 내용

        Returns:
            담당 부서명 (추론 불가시 None)
        """
        combined_text = title + " " + content

        # 각 부서의 키워드 매칭 점수 계산
        dept_scores = {}
        for dept, keywords in self.dept_keywords.items():
            score = sum(1 for keyword in keywords if keyword in combined_text)
            if score > 0:
                dept_scores[dept] = score

        # 가장 높은 점수의 부서 반환
        if dept_scores:
            return max(dept_scores, key=dept_scores.get)

        return None

    def extract_effective_date(self, amendment_dates: List[str]) -> Optional[str]:
        """
        개정 날짜 중 가장 최근 날짜 추출 (시행일로 간주)

        Args:
            amendment_dates: 개정 날짜 리스트 (예: ["2015.9.1.", "2023.12.26."])

        Returns:
            시행일 (YYYY-MM-DD 형식) 또는 None
        """
        if not amendment_dates:
            return None

        # 날짜 형식 정규화 (YYYY.MM.DD. -> YYYY-MM-DD)
        normalized_dates = []
        for date_str in amendment_dates:
            # 점(.) 제거하고 하이픈(-) 형식으로 변환
            clean_date = date_str.strip().rstrip(".")
            parts = clean_date.split(".")
            if len(parts) == 3:
                year, month, day = parts
                # 월, 일이 한 자리면 0 패딩
                normalized = f"{year}-{month.zfill(2)}-{day.zfill(2)}"
                normalized_dates.append(normalized)

        if not normalized_dates:
            return None

        # 가장 최근 날짜 반환
        return max(normalized_dates)

    def enrich_articles(self, articles: List[Dict]) -> List[Dict]:
        """
        여러 조문에 대해 메타데이터 일괄 추출

        Args:
            articles: 파싱된 조문 리스트

        Returns:
            메타데이터가 추가된 조문 리스트
        """
        enriched_articles = []
        for article in articles:
            enriched = self.extract_metadata(article)
            enriched_articles.append(enriched)

        return enriched_articles

    def extract_article_dict(self, article_obj) -> Dict:
        """
        Article 객체를 딕셔너리로 변환

        Args:
            article_obj: Article 객체

        Returns:
            딕셔너리 형식의 조문 데이터
        """
        return {
            "article_id": article_obj.article_id,
            "article_number": article_obj.article_number,
            "article_title": article_obj.article_title,
            "chapter": article_obj.chapter,
            "section": article_obj.section,
            "content": article_obj.content,
            "clauses": article_obj.clauses,
            "amendment_dates": article_obj.amendment_dates,
        }
