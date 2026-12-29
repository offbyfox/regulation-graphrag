"""
메타데이터 추출 테스트 스크립트
"""

import sys
from pathlib import Path

# 프로젝트 루트를 Python 경로에 추가
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.data_processing.article_parser import ArticleParser
from src.data_processing.metadata_extractor import MetadataExtractor


def main():
    print("=" * 70)
    print("메타데이터 추출 테스트 시작")
    print("=" * 70)

    # 1. 조문 파싱
    print("\n📂 파일 로딩 및 파싱...")
    parser = ArticleParser()
    articles = parser.parse_file("data/raw/sample_regulations.txt")
    print(f"  파싱 완료: {len(articles)}개 조문")

    # 2. Article 객체를 딕셔너리로 변환
    print("\n📝 딕셔너리 변환...")
    extractor = MetadataExtractor()
    article_dicts = [extractor.extract_article_dict(article) for article in articles]

    # 3. 메타데이터 추출
    print("\n🔍 메타데이터 추출 중...")
    enriched_articles = extractor.enrich_articles(article_dicts)
    print(f"  추출 완료: {len(enriched_articles)}개 조문")

    # 4. 통계 출력
    print("\n📊 메타데이터 통계:")

    keywords_count = sum(len(a.get("keywords", [])) for a in enriched_articles)
    related_count = sum(len(a.get("related_articles", [])) for a in enriched_articles)
    dept_count = sum(1 for a in enriched_articles if a.get("responsible_dept"))
    date_count = sum(1 for a in enriched_articles if a.get("effective_date"))

    print(f"  - 키워드 총 개수: {keywords_count}개")
    print(f"  - 관련 조문 총 개수: {related_count}개")
    print(f"  - 담당 부서 매핑: {dept_count}개 조문")
    print(f"  - 시행일 추출: {date_count}개 조문")
    print(f"  - 평균 키워드/조문: {keywords_count/len(enriched_articles):.2f}개")

    # 5. 담당 부서별 통계
    from collections import Counter

    dept_counts = Counter(
        [a.get("responsible_dept") for a in enriched_articles if a.get("responsible_dept")]
    )
    print(f"\n📋 담당 부서별 조문 수:")
    for dept, count in dept_counts.most_common():
        print(f"  - {dept}: {count}개")

    # 6. 샘플 출력
    print(f"\n📄 샘플 조문 (메타데이터 포함, 처음 3개):")
    print("-" * 70)
    for i, article in enumerate(enriched_articles[:3], 1):
        print(f"\n[{i}] {article['article_id']} ({article['article_title']})")
        print(f"    장: {article['chapter']}")
        print(f"    절: {article['section'] or '없음'}")
        print(f"    항 수: {len(article['clauses'])}개")

        keywords = article.get("keywords", [])
        print(f"    키워드: {', '.join(keywords[:5])}")

        related = article.get("related_articles", [])
        if related and related != [article["article_id"]]:
            # 자기 자신 제외
            related_filtered = [r for r in related if r != article["article_id"]]
            if related_filtered:
                print(f"    관련 조문: {', '.join(related_filtered[:3])}")

        dept = article.get("responsible_dept")
        if dept:
            print(f"    담당 부서: {dept}")

        date = article.get("effective_date")
        if date:
            print(f"    시행일: {date}")

    # 7. 특정 조문 상세 확인 (휴학 관련)
    print(f"\n\n📖 특정 조문 상세 (키워드에 '휴학' 포함):")
    print("-" * 70)
    휴학_articles = [
        a
        for a in enriched_articles
        if "휴학" in a.get("keywords", []) or "휴학" in a["article_title"]
    ]

    if 휴학_articles:
        for article in 휴학_articles[:3]:
            print(f"\n{article['article_id']} ({article['article_title']})")
            print(f"  키워드: {', '.join(article.get('keywords', []))}")
            print(f"  관련 조문: {', '.join(article.get('related_articles', [])[:5])}")
            print(f"  담당 부서: {article.get('responsible_dept', 'N/A')}")
            print(f"  시행일: {article.get('effective_date', 'N/A')}")
    else:
        print("  (휴학 관련 조문 없음)")

    print(f"\n" + "=" * 70)
    print("테스트 완료!")
    print("=" * 70)


if __name__ == "__main__":
    main()
