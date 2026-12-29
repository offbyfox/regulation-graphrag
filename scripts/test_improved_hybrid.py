"""
개선된 하이브리드 검색 테스트
"""

import sys
from pathlib import Path
import json

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.retrieval.embedding_generator import EmbeddingGenerator
from src.retrieval.faiss_retriever import FAISSRetriever
from src.retrieval.hybrid_retriever import HybridRetriever
from src.knowledge_graph.neo4j_connector import Neo4jConnector
from src.knowledge_graph.graph_query_engine import GraphQueryEngine


def main():
    print("=" * 80)
    print("개선된 하이브리드 검색 테스트")
    print("=" * 80)

    # 초기화
    print("\n🔧 초기화...")
    generator = EmbeddingGenerator()

    with open("data/processed/articles.json", "r", encoding="utf-8") as f:
        articles = json.load(f)

    faiss_retriever = FAISSRetriever(
        dimension=1024, index_type="Flat", use_gpu=True, gpu_id=0
    )
    faiss_retriever.load_index("data/indexes/faiss_flat")
    faiss_retriever.articles_data = {a["article_id"]: a for a in articles}

    connector = Neo4jConnector()
    if not connector.connect():
        print("  ✗ Neo4j 연결 실패")
        return

    graph_engine = GraphQueryEngine(connector)

    hybrid_retriever = HybridRetriever(
        faiss_retriever=faiss_retriever,
        graph_engine=graph_engine,
        vector_weight=0.7,
        graph_weight=0.3,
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

        query_emb = generator.encode_text(query)

        # 키워드 추출 확인
        keywords = hybrid_retriever._extract_keywords(query, max_keywords=3)
        print(f"추출된 키워드: {keywords}")

        # 하이브리드 검색
        results = hybrid_retriever.search(query_emb, query, k=5)

        print(f"\nTop 5 결과:")
        for rank, r in enumerate(results, 1):
            combined = r.get("combined_score", 0)
            vector = r.get("vector_score", 0)
            graph = r.get("graph_score", 0)

            print(f"  {rank}. {r['article_id']} ({r['article_title']})")
            print(
                f"     Combined: {combined:.4f} = Vector({vector:.4f}) + Graph({graph:.4f})"
            )

            # 그래프 점수가 0보다 크면 성공!
            if graph > 0:
                print(f"     ✓ 그래프 검색 기여!")

    # 성능 비교
    print(f"\n{'='*80}")
    print("성능 비교 요약")
    print("=" * 80)

    total_with_graph = 0
    for query in test_queries:
        query_emb = generator.encode_text(query)
        results = hybrid_retriever.search(query_emb, query, k=5)

        has_graph = any(r.get("graph_score", 0) > 0 for r in results)
        if has_graph:
            total_with_graph += 1
            print(f"  ✓ '{query}': 그래프 검색 활성화")
        else:
            print(f"  ✗ '{query}': 그래프 검색 미활성화")

    print(f"\n그래프 검색 활성화율: {total_with_graph}/{len(test_queries)} ({total_with_graph/len(test_queries)*100:.1f}%)")

    if total_with_graph == len(test_queries):
        print("\n🎉 모든 쿼리에서 그래프 검색이 정상 작동합니다!")
    else:
        print("\n⚠️  일부 쿼리에서 그래프 검색이 작동하지 않습니다.")

    print("=" * 80)

    connector.close()


if __name__ == "__main__":
    main()
