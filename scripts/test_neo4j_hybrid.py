"""
Neo4j Hybrid Retriever 테스트

Vector + Full-text 하이브리드 검색 성능 검증
"""

import sys
from pathlib import Path
import time
import json

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.retrieval.embedding_generator import EmbeddingGenerator
from src.retrieval.neo4j_hybrid_retriever import Neo4jHybridRetriever
from src.knowledge_graph.neo4j_connector import Neo4jConnector


def main():
    print("=" * 80)
    print("Neo4j Hybrid Retriever 테스트")
    print("=" * 80)

    # 초기화
    print("\n🔧 초기화...")
    generator = EmbeddingGenerator()

    connector = Neo4jConnector()
    if not connector.connect():
        print("  ✗ Neo4j 연결 실패")
        return

    retriever = Neo4jHybridRetriever(
        connector=connector, vector_weight=0.7, fulltext_weight=0.3
    )

    print("  ✓ 초기화 완료")

    # 테스트 쿼리
    test_queries = [
        "휴학 신청 방법",
        "학점 인정 기준",
        "졸업 요건",
        "장학금 신청 자격",
    ]

    for query in test_queries:
        print(f"\n{'='*80}")
        print(f"쿼리: '{query}'")
        print("-" * 80)

        # 임베딩 생성
        query_emb = generator.encode_text(query)

        # 1. Vector Only
        print("\n[1] Vector Only 검색")
        vec_start = time.time()
        vec_results = retriever.vector_only_search(query_emb, k=5)
        vec_time = (time.time() - vec_start) * 1000

        print(f"  소요 시간: {vec_time:.2f}ms")
        print(f"  Top 3 결과:")
        for i, r in enumerate(vec_results[:3], 1):
            print(f"    {i}. {r['article_id']}: {r['title']} (score={r['vector_score']:.4f})")

        # 2. Full-text Only
        print("\n[2] Full-text Only 검색")
        ft_start = time.time()
        ft_results = retriever.fulltext_only_search(query, k=5)
        ft_time = (time.time() - ft_start) * 1000

        print(f"  소요 시간: {ft_time:.2f}ms")
        print(f"  Top 3 결과:")
        for i, r in enumerate(ft_results[:3], 1):
            print(f"    {i}. {r['article_id']}: {r['title']} (score={r['fulltext_score']:.1f})")

        # 3. Hybrid (RRF)
        print("\n[3] Hybrid (RRF) 검색")
        hybrid_start = time.time()
        hybrid_results = retriever.search(query_emb, query, k=5)
        hybrid_time = (time.time() - hybrid_start) * 1000

        print(f"  소요 시간: {hybrid_time:.2f}ms")
        print(f"  Top 5 결과:")
        for i, r in enumerate(hybrid_results, 1):
            vec_rank = r.get("vector_rank", "N/A")
            ft_rank = r.get("fulltext_rank", "N/A")
            combined = r["combined_score"]

            print(f"    {i}. {r['article_id']}: {r['title']}")
            print(f"       Combined={combined:.4f} (Vec Rank={vec_rank}, FT Rank={ft_rank})")

        # 성능 비교
        print(f"\n성능 비교:")
        print(f"  Vector:   {vec_time:.2f}ms")
        print(f"  Fulltext: {ft_time:.2f}ms")
        print(f"  Hybrid:   {hybrid_time:.2f}ms (목표: <15ms)")

        if hybrid_time < 15:
            print(f"  ✅ 하이브리드 검색 속도 목표 달성!")
        else:
            print(f"  ⚠️  하이브리드 검색 속도가 목표를 초과했습니다")

    # 연결 종료
    connector.close()

    print("\n" + "=" * 80)
    print("✅ 테스트 완료!")
    print("=" * 80)


if __name__ == "__main__":
    main()
