"""
그래프 검색 디버깅 스크립트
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
    print("그래프 검색 디버깅")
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

    # 문제의 쿼리
    query = "학점 인정 기준"
    print(f"\n{'='*80}")
    print(f"쿼리: '{query}'")
    print("-" * 80)

    query_emb = generator.encode_text(query)

    # 1. 키워드 추출
    keywords = hybrid_retriever._extract_keywords(query, max_keywords=3)
    print(f"\n추출된 키워드: {keywords}")

    # 2. 각 키워드별 그래프 검색 결과
    print(f"\n각 키워드별 그래프 검색 결과:")
    for keyword in keywords:
        results = graph_engine.search_articles_by_keyword(keyword, limit=5)
        print(f"\n  키워드 '{keyword}': {len(results)}개")
        for i, r in enumerate(results[:3], 1):
            print(f"    {i}. {r['article_id']}: {r.get('title', r.get('article_title', 'NO TITLE'))}")

    # 3. 하이브리드 검색 실행
    print(f"\n{'='*80}")
    print(f"하이브리드 검색 실행")
    print("-" * 80)

    results = hybrid_retriever.search(query_emb, query, k=5)

    print(f"\nTop 5 결과:")
    for rank, r in enumerate(results, 1):
        combined = r.get("combined_score", 0)
        vector = r.get("vector_score", 0)
        graph = r.get("graph_score", 0)

        print(f"  {rank}. {r['article_id']}")
        print(
            f"     Combined: {combined:.4f} = Vector({vector:.4f}) + Graph({graph:.4f})"
        )

    print("=" * 80)

    connector.close()


if __name__ == "__main__":
    main()
