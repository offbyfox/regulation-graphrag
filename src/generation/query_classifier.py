"""
질문 분류기

사용자 질문을 6가지 타입으로 자동 분류.
- 직접 조문 검색
- 절차 문의
- 자격/조건 확인
- 처분/제재 기준
- 시설/서비스 이용
- 복합 질문

LLM 기반 의도 파악 + 키워드 fallback 하이브리드 방식
"""

import re
from typing import Dict, List, Tuple, Optional
from konlpy.tag import Okt
import logging


class QueryClassifier:
    """질문 타입 분류기 (LLM + 키워드 하이브리드)"""

    # 질문 타입 정의
    QUERY_TYPES = {
        "direct_article": "직접 조문 검색",
        "procedure": "절차 문의",
        "qualification": "자격/조건 확인",
        "sanction": "처분/제재 기준",
        "facility": "시설/서비스 이용",
        "complex": "복합 질문",
    }

    def __init__(self, llm_generator=None, use_llm: bool = True):
        """
        Args:
            llm_generator: EXAONE 생성기 (선택)
            use_llm: LLM 기반 분류 사용 여부
        """
        self.okt = Okt()
        self.logger = logging.getLogger(__name__)
        self.llm_generator = llm_generator
        self.use_llm = use_llm and llm_generator is not None

        # 타입별 키워드 패턴
        self._initialize_patterns()

    def _initialize_patterns(self):
        """타입별 키워드 패턴 초기화"""

        # 1. 직접 조문 검색 패턴
        self.direct_article_patterns = [
            r"제\s*\d+\s*조",  # 제15조
            r"학칙\s*제\s*\d+\s*조",  # 학칙 제15조
            r"\d+\s*조",  # 15조
        ]

        # 2. 절차 문의 키워드
        self.procedure_keywords = {
            "신청": ["신청", "등록", "제출", "접수"],
            "방법": ["방법", "절차", "과정", "순서", "어떻게"],
            "기한": ["기한", "기간", "언제", "시기", "마감"],
            "서류": ["서류", "구비", "준비", "필요", "문서"],
        }

        # 3. 자격/조건 키워드
        self.qualification_keywords = {
            "자격": ["자격", "조건", "요건", "기준"],
            "대상": ["대상", "해당", "누가", "누구"],
            "가능": ["가능", "할 수 있", "되는지", "가능한지"],
            "제한": ["제한", "불가", "안 되", "금지"],
        }

        # 4. 처분/제재 키워드
        self.sanction_keywords = {
            "처분": ["처분", "제재", "징계", "처벌"],
            "위반": ["위반", "어기", "불응"],
            "경고": ["경고", "주의", "정학", "퇴학"],
            "벌점": ["벌점", "감점", "불이익"],
        }

        # 5. 시설/서비스 키워드
        self.facility_keywords = {
            "이용": ["이용", "사용", "활용"],
            "시설": ["시설", "장소", "건물", "도서관", "체육관"],
            "시간": ["시간", "운영", "개방", "이용시간"],
            "서비스": ["서비스", "지원", "제공"],
        }

    def classify(self, query: str) -> Tuple[str, float]:
        """
        질문 타입 분류 (LLM 기반 또는 키워드 fallback)

        Args:
            query: 사용자 질문

        Returns:
            (타입, 신뢰도) 튜플
        """
        # 1. 직접 조문 검색 체크 (정규식으로 확실함)
        if self._is_direct_article_query(query):
            return "direct_article", 0.95

        # 2. LLM 기반 의도 분류 시도
        if self.use_llm:
            try:
                llm_result = self._classify_with_llm(query)
                if llm_result and llm_result[1] >= 0.7:  # 신뢰도 0.7 이상
                    return llm_result
                else:
                    # LLM 신뢰도 낮으면 키워드로 fallback
                    self.logger.info(f"LLM 신뢰도 낮음 ({llm_result[1]:.2f}), 키워드 방식으로 전환")
            except Exception as e:
                self.logger.warning(f"LLM 분류 실패, 키워드 방식으로 전환: {e}")

        # 3. 키워드 기반 분류 (fallback)
        return self._classify_with_keywords(query)

    def _classify_with_llm(self, query: str) -> Optional[Tuple[str, float]]:
        """
        LLM 기반 의도 분류

        Args:
            query: 사용자 질문

        Returns:
            (타입, 신뢰도) 또는 None
        """
        if not self.llm_generator:
            return None

        # 의도 분류 전용 프롬프트 (초경량)
        intent_prompt = f"""사용자 질문의 진짜 의도를 파악하여 분류하세요.

질문 타입:
1. 직접_조문_검색 - 특정 조문 번호를 물어봄 (예: "제15조가 뭐야?")
2. 절차_문의 - 무언가를 하는 방법/순서 (예: "휴학 신청 어떻게 해?")
3. 자격_조건_확인 - 누가 할 수 있는지, 조건/제한 (예: "장학금 받을 수 있나?")
4. 처분_제재_기준 - 위반시 결과/처벌 (예: "결석하면 어떻게 돼?")
5. 시설_서비스_이용 - 장소/서비스 사용법 (예: "도서관 언제 열어?")
6. 복합_질문 - 2가지 이상 의도 혼재 (예: "휴학 신청 방법과 자격 조건은?")

질문: "{query}"

답변 형식 (정확히 이 형식으로):
타입: [1-6 중 하나의 숫자]
이유: [핵심 키워드 3개 이내]
"""

        try:
            # 초경량 생성 (max_tokens=30)
            response = self.llm_generator.generate(
                prompt=intent_prompt,
                max_new_tokens=30,
                temperature=0.1,  # 매우 보수적
            )

            # 응답 파싱
            type_match = re.search(r"타입:\s*(\d)", response)
            if not type_match:
                return None

            type_num = int(type_match.group(1))
            type_map = {
                1: "direct_article",
                2: "procedure",
                3: "qualification",
                4: "sanction",
                5: "facility",
                6: "complex",
            }

            if type_num not in type_map:
                return None

            # 신뢰도: LLM이 분류하면 0.85 (높은 신뢰도)
            # 복합 질문은 0.75 (약간 낮춤)
            confidence = 0.75 if type_num == 6 else 0.85

            classified_type = type_map[type_num]
            self.logger.info(
                f"LLM 분류 결과: {classified_type} (신뢰도: {confidence:.2f})"
            )

            return (classified_type, confidence)

        except Exception as e:
            self.logger.error(f"LLM 분류 중 오류: {e}")
            return None

    def _classify_with_keywords(self, query: str) -> Tuple[str, float]:
        """
        키워드 기반 분류 (기존 방식)

        Args:
            query: 사용자 질문

        Returns:
            (타입, 신뢰도) 튜플
        """
        scores = {}

        # 각 타입별 점수 계산
        scores["procedure"] = self._calculate_procedure_score(query)
        scores["qualification"] = self._calculate_qualification_score(query)
        scores["sanction"] = self._calculate_sanction_score(query)
        scores["facility"] = self._calculate_facility_score(query)

        # 최고 점수 타입 선택
        if scores:
            max_type = max(scores, key=scores.get)
            max_score = scores[max_type]

            # 점수가 너무 낮으면 복합 질문으로 분류
            if max_score < 0.3:
                return "complex", 0.6

            # 여러 타입이 비슷한 점수면 복합 질문
            high_score_types = [t for t, s in scores.items() if s >= max_score * 0.8]
            if len(high_score_types) > 1:
                return "complex", 0.7

            return max_type, max_score

        # 기본값: 복합 질문
        return "complex", 0.5

    def _is_direct_article_query(self, query: str) -> bool:
        """
        직접 조문 검색 질문인지 확인

        Args:
            query: 질문

        Returns:
            직접 조문 질문 여부
        """
        for pattern in self.direct_article_patterns:
            if re.search(pattern, query):
                return True
        return False

    def _calculate_procedure_score(self, query: str) -> float:
        """
        절차 문의 점수 계산

        Args:
            query: 질문

        Returns:
            점수 (0.0 ~ 1.0)
        """
        score = 0.0
        total_weight = 0.0

        for category, keywords in self.procedure_keywords.items():
            weight = {"신청": 0.3, "방법": 0.3, "기한": 0.2, "서류": 0.2}.get(
                category, 0.1
            )

            for keyword in keywords:
                if keyword in query:
                    score += weight
                    break  # 카테고리당 한 번만 점수

            total_weight += weight

        return min(score / total_weight if total_weight > 0 else 0.0, 1.0)

    def _calculate_qualification_score(self, query: str) -> float:
        """
        자격/조건 점수 계산

        Args:
            query: 질문

        Returns:
            점수 (0.0 ~ 1.0)
        """
        score = 0.0
        total_weight = 0.0

        for category, keywords in self.qualification_keywords.items():
            weight = {"자격": 0.4, "대상": 0.3, "가능": 0.2, "제한": 0.1}.get(
                category, 0.1
            )

            for keyword in keywords:
                if keyword in query:
                    score += weight
                    break

            total_weight += weight

        return min(score / total_weight if total_weight > 0 else 0.0, 1.0)

    def _calculate_sanction_score(self, query: str) -> float:
        """
        처분/제재 점수 계산

        Args:
            query: 질문

        Returns:
            점수 (0.0 ~ 1.0)
        """
        score = 0.0
        total_weight = 0.0

        for category, keywords in self.sanction_keywords.items():
            weight = {"처분": 0.4, "위반": 0.3, "경고": 0.2, "벌점": 0.1}.get(
                category, 0.1
            )

            for keyword in keywords:
                if keyword in query:
                    score += weight
                    break

            total_weight += weight

        return min(score / total_weight if total_weight > 0 else 0.0, 1.0)

    def _calculate_facility_score(self, query: str) -> float:
        """
        시설/서비스 점수 계산

        Args:
            query: 질문

        Returns:
            점수 (0.0 ~ 1.0)
        """
        score = 0.0
        total_weight = 0.0

        for category, keywords in self.facility_keywords.items():
            weight = {"이용": 0.3, "시설": 0.3, "시간": 0.2, "서비스": 0.2}.get(
                category, 0.1
            )

            for keyword in keywords:
                if keyword in query:
                    score += weight
                    break

            total_weight += weight

        return min(score / total_weight if total_weight > 0 else 0.0, 1.0)

    def get_reasoning_mode(self, query_type: str, confidence: float) -> bool:
        """
        추론 모드 사용 여부 결정

        Args:
            query_type: 질문 타입
            confidence: 분류 신뢰도

        Returns:
            추론 모드 사용 여부
        """
        # 추론 모드를 사용할 타입
        reasoning_types = ["procedure", "qualification", "complex"]

        # 타입이 추론 모드 대상이고, 신뢰도가 0.7 이상이면 추론 모드
        if query_type in reasoning_types and confidence >= 0.7:
            return True

        # 복합 질문은 항상 추론 모드
        if query_type == "complex":
            return True

        return False

    def get_temperature(self, query_type: str, use_reasoning: bool) -> float:
        """
        질문 타입에 따른 생성 온도 결정

        Args:
            query_type: 질문 타입
            use_reasoning: 추론 모드 사용 여부

        Returns:
            생성 온도 (0.0 ~ 1.0)
        """
        if use_reasoning:
            # 추론 모드: 높은 온도 (창의적 사고)
            return 0.6
        else:
            # 비추론 모드: 낮은 온도 (보수적 답변)
            if query_type == "direct_article":
                return 0.1  # 매우 보수적
            elif query_type in ["sanction", "qualification"]:
                return 0.3  # 보수적
            else:
                return 0.4  # 중간

    def get_top_p(self, use_reasoning: bool) -> float:
        """
        추론 모드에 따른 top_p 결정

        Args:
            use_reasoning: 추론 모드 사용 여부

        Returns:
            top_p 값
        """
        if use_reasoning:
            return 0.95  # 더 다양한 토큰 샘플링
        else:
            return 0.9  # 상대적으로 보수적

    def classify_with_params(self, query: str) -> Dict[str, any]:
        """
        질문 분류 + 생성 파라미터 반환

        Args:
            query: 사용자 질문

        Returns:
            분류 결과 및 생성 파라미터
        """
        query_type, confidence = self.classify(query)
        use_reasoning = self.get_reasoning_mode(query_type, confidence)
        temperature = self.get_temperature(query_type, use_reasoning)
        top_p = self.get_top_p(use_reasoning)

        return {
            "query_type": query_type,
            "query_type_name": self.QUERY_TYPES.get(query_type, "알 수 없음"),
            "confidence": confidence,
            "use_reasoning": use_reasoning,
            "temperature": temperature,
            "top_p": top_p,
        }

    def explain_classification(self, query: str) -> Dict[str, any]:
        """
        분류 근거 설명 (디버깅용)

        Args:
            query: 질문

        Returns:
            상세 분류 정보
        """
        classification = self.classify_with_params(query)

        # 각 타입별 점수
        type_scores = {
            "procedure": self._calculate_procedure_score(query),
            "qualification": self._calculate_qualification_score(query),
            "sanction": self._calculate_sanction_score(query),
            "facility": self._calculate_facility_score(query),
        }

        # 매칭된 키워드
        matched_keywords = []
        all_keywords = {
            **self.procedure_keywords,
            **self.qualification_keywords,
            **self.sanction_keywords,
            **self.facility_keywords,
        }

        for category, keywords in all_keywords.items():
            for keyword in keywords:
                if keyword in query:
                    matched_keywords.append(keyword)

        return {
            **classification,
            "type_scores": type_scores,
            "matched_keywords": matched_keywords,
            "is_direct_article": self._is_direct_article_query(query),
        }


if __name__ == "__main__":
    # 테스트는 scripts/test_query_classifier.py에서 진행
    pass
