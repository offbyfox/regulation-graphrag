"""
그래프 쿼리 엔진 테스트
"""

import sys
from pathlib import Path
import json

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.knowledge_graph.neo4j_connector import Neo4jConnector
from src.knowledge_graph.graph_query_engine import GraphQueryEngine


def main():
    print("=" * 70)
    print("그래프 쿼리 엔진 테스트")
    print("=" * 70)

    # 1. Neo4j 연결
    print("\n📡 Test 1: Neo4j 연결")
    print("-" * 70)
    connector = Neo4jConnector()
    if not connector.connect():
        print("  ✗ 연결 실패")
        return
    print("  ✓ 연결 성공")

    try:
        # 2. 쿼리 엔진 초기화
        print("\n🔧 Test 2: 쿼리 엔진 초기화")
        print("-" * 70)
        engine = GraphQueryEngine(connector)
        print("  ✓ 초기화 완료")

        # 3. ID로 조문 검색
        print("\n🔍 Test 3: ID로 조문 검색 (제48조)")
        print("-" * 70)
        article = engine.find_article_by_id("제48조")
        if article:
            print(f"  ✓ 조문 검색 성공:")
            print(f"      ID: {article['article_id']}")
            print(f"      제목: {article['title']}")
            print(f"      장: {article.get('chapter', {}).get('full_name', 'N/A')}")
            print(f"      절: {article.get('section', {}).get('full_name', 'N/A')}")
            print(f"      담당부서: {article.get('responsible_dept', 'N/A')}")
        else:
            print("  ✗ 조문 검색 실패")

        # 4. 키워드로 조문 검색
        print("\n🔎 Test 4: 키워드로 조문 검색 (휴학)")
        print("-" * 70)
        articles = engine.search_articles_by_keyword("휴학", limit=5)
        print(f"  ✓ 검색 결과: {len(articles)}개")
        for article in articles:
            print(f"    - {article['article_id']} ({article['title']})")

        # 5. 관련 조문 찾기
        print("\n🔗 Test 5: 관련 조문 찾기 (제78조)")
        print("-" * 70)
        related = engine.find_related_articles("제78조")
        print(f"  ✓ 관련 조문: {len(related)}개")
        for article in related:
            print(f"    - {article['article_id']} ({article['title']})")

        # 6. 조문을 참조하는 조문 찾기
        print("\n⬅️  Test 6: 조문을 참조하는 조문 찾기 (제55조)")
        print("-" * 70)
        referring = engine.find_articles_referring_to("제55조")
        print(f"  ✓ 참조하는 조문: {len(referring)}개")
        for article in referring:
            print(f"    - {article['article_id']} ({article['title']})")

        # 7. 장별 조문 검색
        print("\n📚 Test 7: 장별 조문 검색 (제3장)")
        print("-" * 70)
        chapter_articles = engine.get_articles_by_chapter("제3장")
        print(f"  ✓ 제3장 조문: {len(chapter_articles)}개")
        print(f"    첫 5개:")
        for article in chapter_articles[:5]:
            print(f"      - {article['article_id']} ({article['title']})")

        # 8. 절별 조문 검색
        print("\n📑 Test 8: 절별 조문 검색 (제7절)")
        print("-" * 70)
        section_articles = engine.get_articles_by_section("제7절")
        print(f"  ✓ 제7절 조문: {len(section_articles)}개")
        for article in section_articles:
            print(f"    - {article['article_id']} ({article['title']})")

        # 9. 가장 많이 참조되는 조문
        print("\n⭐ Test 9: 가장 많이 참조되는 조문 Top 5")
        print("-" * 70)
        most_referenced = engine.get_most_referenced_articles(limit=5)
        print(f"  ✓ Top 5:")
        for article in most_referenced:
            print(
                f"    - {article['article_id']} ({article['title']}): {article['reference_count']}회 참조"
            )

        # 10. 장별 통계
        print("\n📊 Test 10: 장별 통계")
        print("-" * 70)
        chapter_stats = engine.get_chapter_statistics()
        print(f"  ✓ 장별 조문 분포:")
        for stat in chapter_stats:
            print(
                f"    - {stat['chapter_id']} ({stat['chapter_title']}): {stat['article_count']}개"
            )

        # 11. 절별 통계
        print("\n📊 Test 11: 절별 통계")
        print("-" * 70)
        section_stats = engine.get_section_statistics()
        print(f"  ✓ 절별 조문 분포 (첫 5개):")
        for stat in section_stats[:5]:
            print(
                f"    - {stat['section_id']} ({stat['section_title']}): {stat['article_count']}개"
            )

        # 12. 부서별 조문 검색
        print("\n🏢 Test 12: 부서별 조문 검색 (학사팀)")
        print("-" * 70)
        dept_articles = engine.get_articles_by_department("학사팀")
        print(f"  ✓ 학사팀 담당 조문: {len(dept_articles)}개")
        print(f"    첫 5개:")
        for article in dept_articles[:5]:
            print(f"      - {article['article_id']} ({article['title']})")

        print(f"\n" + "=" * 70)
        print("✅ 모든 테스트 통과!")
        print("=" * 70)

    except Exception as e:
        print(f"\n❌ 테스트 실패: {e}")
        import traceback

        traceback.print_exc()
    finally:
        connector.close()


if __name__ == "__main__":
    main()
