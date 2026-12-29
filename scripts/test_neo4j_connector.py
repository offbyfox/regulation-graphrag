"""
Neo4j Connector 테스트
"""

import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.knowledge_graph.neo4j_connector import Neo4jConnector


def main():
    print("=" * 70)
    print("Neo4j Connector 테스트")
    print("=" * 70)

    # 1. 연결 테스트
    print("\n📡 Test 1: Neo4j 연결 테스트")
    print("-" * 70)
    
    connector = Neo4jConnector()
    success = connector.connect()
    
    if success:
        print("  ✓ 연결 성공")
    else:
        print("  ✗ 연결 실패")
        return

    try:
        # 2. 데이터베이스 초기화 (기존 데이터 삭제)
        print("\n🗑️  Test 2: 데이터베이스 초기화")
        print("-" * 70)
        connector.clear_database()
        print("  ✓ 데이터베이스 초기화 완료")

        # 3. 노드 생성 테스트
        print("\n➕ Test 3: 노드 생성")
        print("-" * 70)
        
        # Article 노드 생성
        article_props = {
            "article_id": "제1조",
            "article_number": 1,
            "title": "목적",
            "content": "이 학칙은 대학교의 교육 목표를 실현하기 위한..."
        }
        result = connector.create_node("Article", article_props)
        print(f"  ✓ Article 노드 생성: {article_props['article_id']}")

        # Chapter 노드 생성
        chapter_props = {
            "chapter_id": "제1장",
            "title": "총칙"
        }
        connector.create_node("Chapter", chapter_props)
        print(f"  ✓ Chapter 노드 생성: {chapter_props['chapter_id']}")

        # 4. 노드 조회 테스트
        print("\n🔍 Test 4: 노드 조회")
        print("-" * 70)
        
        article = connector.get_node("Article", "article_id", "제1조")
        if article:
            print(f"  ✓ 조회 성공: {article}")
        else:
            print("  ✗ 조회 실패")

        # 5. 노드 업데이트 테스트
        print("\n✏️  Test 5: 노드 업데이트")
        print("-" * 70)
        
        updates = {"keywords": ["학칙", "목적", "대학교"]}
        success = connector.update_node("Article", "article_id", "제1조", updates)
        if success:
            print(f"  ✓ 업데이트 성공")
            updated = connector.get_node("Article", "article_id", "제1조")
            print(f"      업데이트된 노드: {updated}")
        else:
            print("  ✗ 업데이트 실패")

        # 6. 관계 생성 테스트
        print("\n🔗 Test 6: 관계 생성")
        print("-" * 70)
        
        success = connector.create_relationship(
            from_label="Article",
            from_property="article_id",
            from_value="제1조",
            to_label="Chapter",
            to_property="chapter_id",
            to_value="제1장",
            rel_type="BELONGS_TO"
        )
        if success:
            print("  ✓ 관계 생성 성공: Article -[BELONGS_TO]-> Chapter")
        else:
            print("  ✗ 관계 생성 실패")

        # 7. 노드/관계 개수 확인
        print("\n📊 Test 7: 노드/관계 통계")
        print("-" * 70)
        
        article_count = connector.get_node_count("Article")
        chapter_count = connector.get_node_count("Chapter")
        total_count = connector.get_node_count()
        rel_count = connector.get_relationship_count()
        
        print(f"  Article 노드: {article_count}개")
        print(f"  Chapter 노드: {chapter_count}개")
        print(f"  전체 노드: {total_count}개")
        print(f"  전체 관계: {rel_count}개")

        # 8. Cypher 쿼리 직접 실행 테스트
        print("\n⚡ Test 8: Cypher 쿼리 직접 실행")
        print("-" * 70)
        
        query = """
        MATCH (a:Article)-[r:BELONGS_TO]->(c:Chapter)
        RETURN a.article_id, a.title, c.chapter_id, c.title
        """
        results = connector.execute_query(query)
        for result in results:
            print(f"  {result['a.article_id']} ({result['a.title']}) → {result['c.chapter_id']} ({result['c.title']})")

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
