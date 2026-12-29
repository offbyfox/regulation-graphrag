"""
샘플 그래프 구축 (50개 조문)
"""

import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.knowledge_graph.neo4j_connector import Neo4jConnector
from src.knowledge_graph.graph_builder import GraphBuilder


def main():
    print("=" * 70)
    print("샘플 그래프 구축 (50개 조문)")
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

        # 5. 샘플 그래프 구축 (첫 50개)
        print("\n🔨 Step 5: 샘플 그래프 구축 (50개 조문)...")
        stats = builder.build_graph(articles, limit=50)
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

        # 7. 샘플 쿼리
        print("\n🔍 Step 7: 샘플 쿼리 실행...")

        # 제1장에 속한 조문 조회
        query = """
        MATCH (a:Article)-[:BELONGS_TO_CHAPTER]->(c:Chapter {chapter_id: '제1장'})
        RETURN a.article_id, a.title
        ORDER BY a.article_number
        """
        results = connector.execute_query(query)
        print(f"  제1장 조문: {len(results)}개")
        for result in results:
            print(f"    - {result['a.article_id']} ({result['a.title']})")

        # 다른 조문을 참조하는 조문 조회
        query = """
        MATCH (a1:Article)-[r:REFERS_TO]->(a2:Article)
        RETURN a1.article_id, a1.title, count(r) AS ref_count
        ORDER BY ref_count DESC
        LIMIT 5
        """
        results = connector.execute_query(query)
        print(f"\n  참조가 많은 조문 Top 5:")
        for result in results:
            print(f"    - {result['a1.article_id']} ({result['a1.title']}): {result['ref_count']}개 참조")

        print(f"\n" + "=" * 70)
        print("✅ 샘플 그래프 구축 완료!")
        print("=" * 70)
        print("\n💡 Neo4j Browser에서 확인:")
        print("   URL: http://localhost:7474")
        print("   Username: neo4j")
        print("   Password: hakchick_password")
        print("\n   샘플 쿼리:")
        print("     MATCH (n) RETURN n LIMIT 25")
        print("=" * 70)

    except Exception as e:
        print(f"\n❌ 오류 발생: {e}")
        import traceback
        traceback.print_exc()
    finally:
        connector.close()


if __name__ == "__main__":
    main()
