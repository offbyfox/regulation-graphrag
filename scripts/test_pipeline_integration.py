"""
전처리 파이프라인 통합 테스트
"""

import sys
import json
from pathlib import Path

# 프로젝트 루트를 Python 경로에 추가
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


def test_json_integrity():
    """JSON 파일 무결성 검증"""
    print("\n📋 Test 1: JSON 파일 무결성 검증")
    print("-" * 70)

    with open("data/processed/articles.json", "r", encoding="utf-8") as f:
        articles = json.load(f)

    print(f"  ✓ JSON 로드 성공: {len(articles)}개 조문")

    # 필수 필드 확인
    required_fields = [
        "article_id",
        "article_number",
        "article_title",
        "chapter",
        "section",
        "content",
        "clauses",
        "amendment_dates",
        "keywords",
        "related_articles",
        "responsible_dept",
        "effective_date",
    ]

    for i, article in enumerate(articles, 1):
        for field in required_fields:
            assert (
                field in article
            ), f"조문 {i}에 필드 '{field}'가 없습니다"

    print(f"  ✓ 모든 조문에 필수 필드 존재")

    return articles


def test_article_structure(articles):
    """조문 구조 검증"""
    print("\n📋 Test 2: 조문 구조 검증")
    print("-" * 70)

    # 조문 ID 중복 확인
    article_ids = [a["article_id"] for a in articles]
    assert len(article_ids) == len(set(article_ids)), "조문 ID 중복 발견"
    print(f"  ✓ 조문 ID 중복 없음: {len(article_ids)}개 고유 ID")

    # 제X조 110개, 제X조의Y 21개 확인
    regular = [a for a in articles if "의" not in a["article_id"]]
    sub = [a for a in articles if "의" in a["article_id"]]
    print(f"  ✓ 제X조 형식: {len(regular)}개")
    print(f"  ✓ 제X조의Y 형식: {len(sub)}개")

    assert len(regular) == 110, f"제X조 개수 오류: {len(regular)}개 (예상 110개)"
    assert len(sub) == 21, f"제X조의Y 개수 오류: {len(sub)}개 (예상 21개)"

    # 장/절 존재 확인
    chapters = set([a["chapter"] for a in articles if a["chapter"]])
    sections = set([a["section"] for a in articles if a["section"]])
    print(f"  ✓ 총 장: {len(chapters)}개")
    print(f"  ✓ 총 절: {len(sections)}개")


def test_metadata_quality(articles):
    """메타데이터 품질 검증"""
    print("\n📋 Test 3: 메타데이터 품질 검증")
    print("-" * 70)

    # 키워드 존재 확인
    articles_with_keywords = [a for a in articles if a["keywords"]]
    print(
        f"  ✓ 키워드 존재: {len(articles_with_keywords)}개 조문 ({len(articles_with_keywords)/len(articles)*100:.1f}%)"
    )

    # 평균 키워드 수
    avg_keywords = sum(len(a["keywords"]) for a in articles) / len(articles)
    print(f"  ✓ 평균 키워드/조문: {avg_keywords:.2f}개")

    # 담당 부서 매핑 확인
    articles_with_dept = [a for a in articles if a["responsible_dept"]]
    print(
        f"  ✓ 담당 부서 매핑: {len(articles_with_dept)}개 조문 ({len(articles_with_dept)/len(articles)*100:.1f}%)"
    )

    # 담당 부서 분포
    from collections import Counter

    dept_counts = Counter(
        [a["responsible_dept"] for a in articles if a["responsible_dept"]]
    )
    print(f"  ✓ 담당 부서 종류: {len(dept_counts)}개")
    for dept, count in dept_counts.most_common(3):
        print(f"      - {dept}: {count}개")

    # 시행일 존재 확인
    articles_with_date = [a for a in articles if a["effective_date"]]
    print(
        f"  ✓ 시행일 존재: {len(articles_with_date)}개 조문 ({len(articles_with_date)/len(articles)*100:.1f}%)"
    )


def test_clause_parsing(articles):
    """항 파싱 검증"""
    print("\n📋 Test 4: 항 파싱 검증")
    print("-" * 70)

    total_clauses = sum(len(a["clauses"]) for a in articles)
    articles_with_clauses = [a for a in articles if len(a["clauses"]) > 0]

    print(f"  ✓ 총 항: {total_clauses}개")
    print(f"  ✓ 항이 있는 조문: {len(articles_with_clauses)}개")
    print(f"  ✓ 평균 항/조문: {total_clauses/len(articles):.2f}개")

    # 항 번호 연속성 확인 (샘플)
    sample_article = [a for a in articles if len(a["clauses"]) >= 3][0]
    clause_numbers = [c["clause_number"] for c in sample_article["clauses"]]
    print(
        f"  ✓ 샘플 조문 ({sample_article['article_id']}): 항 번호 {clause_numbers}"
    )

    # 항 번호가 연속적인지 확인
    is_sequential = all(
        clause_numbers[i] + 1 == clause_numbers[i + 1]
        for i in range(len(clause_numbers) - 1)
    )
    if is_sequential:
        print(f"      → 항 번호 연속적 ✓")
    else:
        print(f"      → 항 번호 비연속적 (일부 항 삭제됨)")


def test_search_functionality(articles):
    """검색 기능 검증"""
    print("\n📋 Test 5: 검색 기능 검증")
    print("-" * 70)

    # 키워드로 검색
    keyword = "휴학"
    results = [
        a for a in articles if keyword in a.get("keywords", []) or keyword in a["article_title"]
    ]
    print(f"  ✓ '{keyword}' 검색 결과: {len(results)}개 조문")
    if results:
        for article in results[:3]:
            print(f"      - {article['article_id']} ({article['article_title']})")

    # 담당 부서로 검색
    dept = "학사팀"
    results = [a for a in articles if a.get("responsible_dept") == dept]
    print(f"  ✓ '{dept}' 담당 조문: {len(results)}개")


def main():
    print("=" * 70)
    print("전처리 파이프라인 통합 테스트")
    print("=" * 70)

    try:
        # Test 1: JSON 무결성
        articles = test_json_integrity()

        # Test 2: 조문 구조
        test_article_structure(articles)

        # Test 3: 메타데이터 품질
        test_metadata_quality(articles)

        # Test 4: 항 파싱
        test_clause_parsing(articles)

        # Test 5: 검색 기능
        test_search_functionality(articles)

        print(f"\n" + "=" * 70)
        print("✅ 모든 테스트 통과!")
        print("=" * 70)

    except AssertionError as e:
        print(f"\n❌ 테스트 실패: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ 오류 발생: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
