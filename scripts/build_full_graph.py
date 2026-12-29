"""
전체 그래프 구축
"""

import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.knowledge_graph.neo4j_connector import Neo4jConnector
from src.knowledge_graph.graph_builder import GraphBuilder


def main():
    print("=" * 70)
    print("전체 그래프 구축")
    print("=" * 70)

    # 1. Neo4j 연결
    print("\n📡 Step 1: Neo4j 연결...")
    connector = Neo4jConnector()
    if not connector.connect():
        print("  ✗ 연결 실패")
        return

    print("  ✓ 연결 성공")

    try:
        # 2. 기존 데이터 삭제
        print("\n🗑️  Step 2: 기존 데이터 삭제...")
        connector.clear_database()
        print("  ✓ 삭제 완료")

        # 3. 그래프 빌더 초기화
        print("\n🏗️  Step 3: 그래프 빌더 초기화...")
        builder = GraphBuilder(connector)
        print("  ✓ 초기화 완료")

        # 4. articles.json 로드
        print("\n📂 Step 4: articles.json 로드...")
        articles = builder.load_articles("data/processed/articles.json")
        print(f"  ✓ 로드 완료: {len(articles)}개 조문")

        # 5. 전체 그래프 구축 (limit 없음)
        print("\n🔨 Step 5: 전체 그래프 구축...")
        stats = builder.build_graph(articles)  # limit 없음
        print(f"  ✓ 구축 완료:")
        print(f"      - Article 노드: {stats['articles']}개")
        print(f"      - Chapter 노드: {stats['chapters']}개")
        print(f"      - Section 노드: {stats['sections']}개")
        print(f"      - 관계: {stats['relationships']}개")

        # 6. 그래프 통계 확인
        print("\n📊 Step 6: 그래프 통계 확인...")
        graph_stats = builder.get_graph_statistics()
        print(f"  전체 노드: {graph_stats['total_nodes']}개")
        print(f"    - Article: {graph_stats['articles']}개")
        print(f"    - Chapter: {graph_stats['chapters']}개")
        print(f"    - Section: {graph_stats['sections']}개")
        print(f"  전체 관계: {graph_stats['total_relationships']}개")
        print(f"    - BELONGS_TO_CHAPTER: {graph_stats['belongs_to_chapter']}개")
        print(f"    - BELONGS_TO_SECTION: {graph_stats['belongs_to_section']}개")
        print(f"    - REFERS_TO: {graph_stats['refers_to']}개")

        # 7. 샘플 쿼리 - 장별 조문 분포
        print("\n🔍 Step 7: 장별 조문 분포 확인...")
        query = """
        MATCH (c:Chapter)
        OPTIONAL MATCH (a:Article)-[:BELONGS_TO_CHAPTER]->(c)
        RETURN c.chapter_id AS chapter, c.title AS title, count(a) AS article_count
        ORDER BY c.chapter_id
        """
        results = connector.execute_query(query)
        print(f"  장별 조문 분포:")
        for result in results:
            print(f"    - {result['chapter']} ({result['title']}): {result['article_count']}개 조문")

        # 8. 샘플 쿼리 - 참조 관계가 가장 많은 조문
        print("\n🔗 Step 8: 참조 관계 분석...")
        query = """
        MATCH (a1:Article)-[r:REFERS_TO]->(a2:Article)
        RETURN a2.article_id AS target, a2.title AS title, count(r) AS incoming_refs
        ORDER BY incoming_refs DESC
        LIMIT 10
        """
        results = connector.execute_query(query)
        print(f"  가장 많이 참조되는 조문 Top 10:")
        for result in results:
            print(f"    - {result['target']} ({result['title']}): {result['incoming_refs']}회 참조됨")

        # 9. 샘플 쿼리 - 다른 조문을 많이 참조하는 조문
        print("\n📤 Step 9: 참조를 많이 하는 조문 분석...")
        query = """
        MATCH (a1:Article)-[r:REFERS_TO]->(a2:Article)
        RETURN a1.article_id AS source, a1.title AS title, count(r) AS outgoing_refs
        ORDER BY outgoing_refs DESC
        LIMIT 10
        """
        results = connector.execute_query(query)
        print(f"  다른 조문을 많이 참조하는 조문 Top 10:")
        for result in results:
            print(f"    - {result['source']} ({result['title']}): {result['outgoing_refs']}개 참조")

        print(f"\n" + "=" * 70)
        print("✅ 전체 그래프 구축 완료!")
        print("=" * 70)
        print("\n💡 Neo4j Browser에서 확인:")
        print("   URL: http://localhost:7474")
        print("   Username: neo4j")
        print("   Password: hakchick_password")
        print("\n   샘플 쿼리:")
        print("     MATCH (n) RETURN n LIMIT 50")
        print("     MATCH (a:Article)-[:BELONGS_TO_CHAPTER]->(c:Chapter) RETURN a, c LIMIT 25")
        print("=" * 70)

    except Exception as e:
        print(f"\n❌ 오류 발생: {e}")
        import traceback
        traceback.print_exc()
    finally:
        connector.close()


if __name__ == "__main__":
    main()
