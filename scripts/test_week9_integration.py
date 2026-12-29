"""
Week 9 통합 테스트

response_formatter, query_classifier, exaone_pipeline 테스트
"""

import sys
from pathlib import Path

# 프로젝트 루트를 경로에 추가
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.generation.query_classifier import QueryClassifier
from src.generation.response_formatter import ResponseFormatter
import logging

# 로깅 설정
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def test_query_classifier():
    """질문 분류기 테스트"""
    print("\n" + "=" * 60)
    print("1. 질문 분류기 테스트")
    print("=" * 60)

    classifier = QueryClassifier()

    test_queries = [
        "학칙 제48조가 궁금합니다",
        "휴학 신청 방법이 궁금합니다",
        "장학금 신청 자격이 어떻게 되나요?",
        "지각 3회하면 어떤 처분을 받나요?",
        "도서관 이용 시간이 언제인가요?",
        "휴학하려면 어떤 서류가 필요하고 언제까지 제출해야 하나요?",
    ]

    for i, query in enumerate(test_queries, 1):
        print(f"\n[테스트 {i}] 질문: {query}")

        # 분류
        result = classifier.classify_with_params(query)

        print(f"  타입: {result['query_type']} ({result['query_type_name']})")
        print(f"  신뢰도: {result['confidence']:.2f}")
        print(f"  추론 모드: {result['use_reasoning']}")
        print(f"  Temperature: {result['temperature']}")
        print(f"  Top-p: {result['top_p']}")

        # 상세 정보
        explain = classifier.explain_classification(query)
        if explain.get("matched_keywords"):
            print(f"  매칭 키워드: {', '.join(explain['matched_keywords'])}")


def test_response_formatter():
    """답변 후처리 테스트"""
    print("\n" + "=" * 60)
    print("2. 답변 후처리 테스트")
    print("=" * 60)

    formatter = ResponseFormatter()

    # 테스트 답변
    raw_response = """
    휴학 신청 방법은 다음과 같습니다.

    1. 필요 서류: 휴학원, 보호자 동의서
    2. 신청 방법: 학사팀 방문 또는 온라인 신청
    3. 신청 기한: 학기 시작 2주 전까지
    4. 담당 부서: 학사팀 (051-469-1234)

    위 내용은 제48조(휴학의 허가)와 제49조(휴학 기간)에 근거합니다.
    """

    # 검색된 조문 (가상)
    retrieved_articles = [
        {
            "article_id": "제48조",
            "article_title": "휴학의 허가",
            "chapter": "제2장 학사운영",
            "section": "제3절 휴학 및 복학",
            "content": "휴학은 학기 시작 2주 전까지 신청...",
            "keywords": ["휴학", "신청", "허가", "기간"],
        },
        {
            "article_id": "제49조",
            "article_title": "휴학 기간",
            "chapter": "제2장 학사운영",
            "section": "제3절 휴학 및 복학",
            "content": "휴학 기간은 연속 2년 이내...",
            "keywords": ["휴학", "기간", "연속"],
        },
        {
            "article_id": "제50조",
            "article_title": "복학",
            "chapter": "제2장 학사운영",
            "section": "제3절 휴학 및 복학",
            "content": "복학은 휴학 기간 만료 전에...",
            "keywords": ["복학", "신청"],
        },
    ]

    # 포맷팅
    result = formatter.format_response(
        raw_response=raw_response,
        retrieved_articles=retrieved_articles,
        validate_hallucination=True,
    )

    print("\n[원본 답변]")
    print(raw_response)

    print("\n[포맷팅된 답변]")
    print(result["formatted_text"][:200] + "...")

    print("\n[섹션 구조]")
    for section_name, section_content in result["sections"].items():
        print(f"  - {section_name}: {section_content[:50]}...")

    print("\n[인용 조문]")
    for article in result["cited_articles"]:
        print(f"  - {article['article_id']}: {article['article_title']}")

    print("\n[환각 검증]")
    validation = result["hallucination_check"]
    print(f"  - 유효성: {'✓' if validation['is_valid'] else '✗'}")
    if validation.get("warnings"):
        print(f"  - 경고: {len(validation['warnings'])}개")
        for warning in validation["warnings"]:
            print(f"    · {warning}")

    # Markdown 출력 테스트
    print("\n[Markdown 형식]")
    markdown = formatter.format_for_markdown(result)
    print(markdown[:300] + "...")


def test_integration():
    """통합 테스트 (간단한 시뮬레이션)"""
    print("\n" + "=" * 60)
    print("3. 통합 시뮬레이션")
    print("=" * 60)

    classifier = QueryClassifier()
    formatter = ResponseFormatter()

    query = "휴학 신청 방법이 궁금합니다"

    # 1. 분류
    classification = classifier.classify_with_params(query)
    print(f"\n질문: {query}")
    print(f"분류: {classification['query_type_name']} (신뢰도: {classification['confidence']:.2f})")
    print(f"추론 모드: {classification['use_reasoning']}, Temperature: {classification['temperature']}")

    # 2. 검색 (시뮬레이션)
    print("\n검색 시뮬레이션...")
    print("  → 제48조, 제49조, 제50조 검색 완료")

    # 3. 생성 (시뮬레이션)
    print("\n생성 시뮬레이션...")
    simulated_response = "제48조에 따라 휴학은 학기 시작 2주 전까지 학사팀에 신청해야 합니다."

    # 4. 포맷팅
    print("\n후처리 시뮬레이션...")
    retrieved_articles = [
        {
            "article_id": "제48조",
            "article_title": "휴학의 허가",
            "chapter": "제2장 학사운영",
            "keywords": ["휴학", "신청"],
        }
    ]

    result = formatter.format_response(
        raw_response=simulated_response,
        retrieved_articles=retrieved_articles,
        validate_hallucination=True,
    )

    print(f"\n최종 답변: {result['formatted_text']}")
    print(f"인용 조문: {', '.join([a['article_id'] for a in result['cited_articles']])}")
    print(f"검증 결과: {'✓ 통과' if result['hallucination_check']['is_valid'] else '✗ 실패'}")


if __name__ == "__main__":
    print("\n🧪 Week 9 통합 테스트 시작\n")

    try:
        test_query_classifier()
        test_response_formatter()
        test_integration()

        print("\n" + "=" * 60)
        print("✅ 모든 테스트 완료!")
        print("=" * 60)

    except Exception as e:
        logger.error(f"테스트 실패: {e}", exc_info=True)
        sys.exit(1)
