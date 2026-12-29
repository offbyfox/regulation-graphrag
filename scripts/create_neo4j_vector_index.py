"""
Neo4j Vector Index 생성

Article 노드의 embedding 속성에 대한 Vector Index를 생성합니다.
- HNSW 알고리즘 기반 k-ANN 검색
- Quantization 활성화로 성능 최적화
"""

import sys
from pathlib import Path
import time

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.knowledge_graph.neo4j_connector import Neo4jConnector


def main():
    print("=" * 80)
    print("Neo4j Vector Index 생성")
    print("=" * 80)

    # Neo4j 연결
    print("\n🔌 Step 1: Neo4j 연결")
    connector = Neo4jConnector()
    if not connector.connect():
        print("  ✗ Neo4j 연결 실패")
        return

    print("  ✓ 연결 성공")

    # 기존 인덱스 확인
    print("\n🔍 Step 2: 기존 인덱스 확인")
    check_query = "SHOW INDEXES YIELD name, type WHERE type = 'VECTOR'"
    existing_indexes = connector.execute_query(check_query)

    if existing_indexes:
        print(f"  ⚠️  기존 Vector Index 발견:")
        for idx in existing_indexes:
            print(f"    - {idx['name']} ({idx['type']})")

        # 기존 인덱스 삭제
        for idx in existing_indexes:
            if "article" in idx["name"].lower():
                print(f"\n  🗑️  기존 인덱스 삭제: {idx['name']}")
                drop_query = f"DROP INDEX {idx['name']}"
                connector.execute_query(drop_query)
                print(f"    ✓ 삭제 완료")
    else:
        print("  ✓ 기존 Vector Index 없음")

    # Vector Index 생성
    print("\n🏗️  Step 3: Vector Index 생성")

    # 간단한 옵션으로 시작 (quantization은 별도 설정)
    create_query = """
    CREATE VECTOR INDEX article_embeddings IF NOT EXISTS
    FOR (a:Article)
    ON a.embedding
    OPTIONS {
      indexConfig: {
        `vector.dimensions`: 1024,
        `vector.similarity_function`: 'cosine'
      }
    }
    """

    print("  인덱스 생성 중...")
    start_time = time.time()

    try:
        connector.execute_query(create_query)
        create_time = time.time() - start_time
        print(f"  ✓ 생성 완료 ({create_time:.2f}초)")
    except Exception as e:
        print(f"  ✗ 생성 실패: {e}")
        connector.close()
        return

    # 인덱스 상태 확인 (POPULATING → ONLINE 대기)
    print("\n⏳ Step 4: 인덱스 상태 확인")
    max_wait = 60  # 최대 60초 대기
    wait_time = 0
    poll_interval = 2

    while wait_time < max_wait:
        status_query = """
        SHOW INDEXES YIELD name, state, populationPercent
        WHERE name = 'article_embeddings'
        """
        status = connector.execute_query(status_query)

        if status:
            state = status[0]["state"]
            percent = status[0]["populationPercent"]

            print(f"  상태: {state} ({percent:.1f}%)", end="\r")

            if state == "ONLINE":
                print(f"\n  ✓ 인덱스 준비 완료!")
                break

        time.sleep(poll_interval)
        wait_time += poll_interval

    if wait_time >= max_wait:
        print(f"\n  ⚠️  인덱스가 {max_wait}초 내에 준비되지 않았습니다")

    # 인덱스 정보 확인
    print("\n📊 Step 5: 인덱스 정보")
    info_query = """
    SHOW INDEXES YIELD name, type, entityType, labelsOrTypes, properties, options
    WHERE name = 'article_embeddings'
    """
    info = connector.execute_query(info_query)

    if info:
        idx = info[0]
        print(f"  이름: {idx['name']}")
        print(f"  타입: {idx['type']}")
        print(f"  대상: {idx['entityType']} - {idx['labelsOrTypes']}")
        print(f"  속성: {idx['properties']}")
        print(f"  옵션:")
        for key, value in idx["options"].items():
            print(f"    - {key}: {value}")

    # 검색 테스트
    print("\n🔬 Step 6: 검색 테스트")

    # 제48조(휴학) 임베딩 가져오기
    get_emb_query = """
    MATCH (a:Article {article_id: '제48조'})
    RETURN a.embedding AS embedding
    """
    result = connector.execute_query(get_emb_query)

    if result and result[0]["embedding"]:
        test_embedding = result[0]["embedding"]
        print(f"  테스트 쿼리: 제48조(휴학)와 유사한 조문")

        # Vector 검색
        search_query = """
        CALL db.index.vector.queryNodes('article_embeddings', 5, $query_embedding)
        YIELD node, score
        RETURN node.article_id AS article_id, node.title AS title, score
        """

        search_start = time.time()
        search_results = connector.execute_query(
            search_query, {"query_embedding": test_embedding}
        )
        search_time = (time.time() - search_start) * 1000  # ms

        print(f"\n  검색 결과 (소요 시간: {search_time:.2f}ms):")
        for rank, r in enumerate(search_results, 1):
            print(
                f"    {rank}. {r['article_id']}: {r['title']} (score={r['score']:.4f})"
            )

        if search_time < 15:
            print(f"\n  ✅ 검색 속도 목표 달성! ({search_time:.2f}ms < 15ms)")
        else:
            print(f"\n  ⚠️  검색 속도가 목표를 초과했습니다 ({search_time:.2f}ms > 15ms)")

    else:
        print("  ✗ 테스트 임베딩을 찾을 수 없습니다")

    # 연결 종료
    connector.close()

    print("\n" + "=" * 80)
    print("✅ Vector Index 생성 완료!")
    print("=" * 80)


if __name__ == "__main__":
    main()
