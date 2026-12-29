"""
Neo4j에 Article 임베딩 저장

BGE-M3 임베딩을 Neo4j Article 노드에 embedding 속성으로 추가합니다.
"""

import sys
from pathlib import Path
import json
import numpy as np
from tqdm import tqdm

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.knowledge_graph.neo4j_connector import Neo4jConnector


def main():
    print("=" * 80)
    print("Neo4j Article 임베딩 저장")
    print("=" * 80)

    # 1. 임베딩 로드
    print("\n📂 Step 1: 임베딩 로드")
    embeddings_path = project_root / "data" / "embeddings" / "articles_bge_m3.npz"
    print(f"  경로: {embeddings_path}")

    embeddings_data = np.load(embeddings_path, allow_pickle=True)
    embeddings = embeddings_data["embeddings"]
    article_ids = embeddings_data["article_ids"].tolist()

    print(f"  ✓ 로드 완료: {len(article_ids)}개 임베딩")
    print(f"  ✓ 차원: {embeddings.shape[1]}")

    # 2. Neo4j 연결
    print("\n🔌 Step 2: Neo4j 연결")
    connector = Neo4jConnector()
    if not connector.connect():
        print("  ✗ Neo4j 연결 실패")
        return

    print("  ✓ 연결 성공")

    # 3. 임베딩 저장
    print("\n💾 Step 3: 임베딩 저장")

    # 배치 업데이트 쿼리
    query = """
    UNWIND $batch AS item
    MATCH (a:Article {article_id: item.article_id})
    SET a.embedding = item.embedding
    RETURN count(a) AS updated_count
    """

    batch_size = 50
    total_updated = 0

    for i in tqdm(range(0, len(article_ids), batch_size), desc="  배치 처리"):
        batch_end = min(i + batch_size, len(article_ids))
        batch_data = [
            {
                "article_id": article_ids[j],
                "embedding": embeddings[j].tolist(),  # numpy array → list
            }
            for j in range(i, batch_end)
        ]

        result = connector.execute_query(query, {"batch": batch_data})
        if result:
            total_updated += result[0]["updated_count"]

    print(f"  ✓ 업데이트 완료: {total_updated}개 Article 노드")

    # 4. 검증
    print("\n✅ Step 4: 검증")

    verify_query = """
    MATCH (a:Article)
    WHERE a.embedding IS NOT NULL
    RETURN count(a) AS articles_with_embedding,
           size(a.embedding) AS embedding_dim
    LIMIT 1
    """

    result = connector.execute_query(verify_query)
    if result:
        count = result[0]["articles_with_embedding"]
        dim = result[0]["embedding_dim"]
        print(f"  ✓ 임베딩 저장된 Article: {count}개")
        print(f"  ✓ 임베딩 차원: {dim}")

        if count == len(article_ids):
            print(f"\n🎉 모든 Article에 임베딩이 성공적으로 저장되었습니다!")
        else:
            print(
                f"\n⚠️  일부 Article에 임베딩이 누락되었습니다 ({count}/{len(article_ids)})"
            )

    # 5. 샘플 확인
    print("\n📊 Step 5: 샘플 확인")

    sample_query = """
    MATCH (a:Article)
    WHERE a.embedding IS NOT NULL
    RETURN a.article_id, a.title, size(a.embedding) AS dim
    LIMIT 3
    """

    samples = connector.execute_query(sample_query)
    for s in samples:
        print(f"  - {s['a.article_id']}: {s['a.title']} (dim={s['dim']})")

    # 연결 종료
    connector.close()
    print("\n" + "=" * 80)
    print("✅ 완료!")
    print("=" * 80)


if __name__ == "__main__":
    main()
