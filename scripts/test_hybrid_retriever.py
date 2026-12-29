"""
하이브리드 검색 테스트

벡터 + 그래프 하이브리드 검색 시스템 테스트
"""

import sys
from pathlib import Path
import json
import time

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.retrieval.embedding_generator import EmbeddingGenerator
from src.retrieval.faiss_retriever import FAISSRetriever
from src.retrieval.hybrid_retriever import HybridRetriever
from src.knowledge_graph.neo4j_connector import Neo4jConnector
from src.knowledge_graph.graph_query_engine import GraphQueryEngine


def main():
    print("=" * 80)
    print("하이브리드 검색 시스템 테스트")
    print("=" * 80)

    # 1. 컴포넌트 초기화
    print("\n🔧 Step 1: 컴포넌트 초기화")
    print("-" * 80)

    # 임베딩 생성기
    print("  - 임베딩 생성기 로드...")
    generator = EmbeddingGenerator()

    # FAISS 검색기
    print("  - FAISS 인덱스 로드...")
    with open("data/processed/articles.json", "r", encoding="utf-8") as f:
        articles = json.load(f)

    faiss_retriever = FAISSRetriever(
        dimension=1024, index_type="Flat", use_gpu=True, gpu_id=0
    )
    faiss_retriever.load_index("data/indexes/faiss_flat")
    faiss_retriever.articles_data = {a["article_id"]: a for a in articles}

    # Neo4j 그래프 엔진
    print("  - Neo4j 연결...")
    connector = Neo4jConnector()
    if not connector.connect():
        print("  ✗ Neo4j 연결 실패")
        return
    graph_engine = GraphQueryEngine(connector)

    # 하이브리드 검색기
    print("  - 하이브리드 검색기 초기화...")
    hybrid_retriever = HybridRetriever(
        faiss_retriever=faiss_retriever,
        graph_engine=graph_engine,
        vector_weight=0.7,
        graph_weight=0.3,
    )

    print("  ✓ 모든 컴포넌트 초기화 완료")

    config = hybrid_retriever.get_config()
    print(f"\n  설정:")
    print(f"    - 벡터 가중치: {config['vector_weight']:.2f}")
    print(f"    - 그래프 가중치: {config['graph_weight']:.2f}")
    print(f"    - FAISS 인덱스: {config['faiss_index_type']}")
    print(f"    - 총 벡터: {config['faiss_total_vectors']}")

    # 2. 기본 하이브리드 검색 테스트
    print("\n🔍 Step 2: 기본 하이브리드 검색 테스트")
    print("-" * 80)

    test_queries = [
        "휴학 신청 방법",
        "학점 인정 기준",
        "졸업 요건",
        "장학금 신청 자격",
    ]

    for query in test_queries:
        print(f"\n  쿼리: '{query}'")
        query_emb = generator.encode_text(query)

        # 하이브리드 검색
        start = time.time()
        results = hybrid_retriever.search(
            query_emb, query, k=5, method="linear_combination"
        )
        search_time = (time.time() - start) * 1000

        print(f"  검색 시간: {search_time:.2f}ms")
        print(f"  Top 5 결과:")
        for rank, r in enumerate(results, 1):
            print(
                f"    {rank}. {r['article_id']} ({r['article_title']})"
            )
            print(
                f"       Combined: {r.get('combined_score', 0):.4f} = "
                f"Vector({r.get('vector_score', 0):.4f}) + "
                f"Graph({r.get('graph_score', 0):.4f})"
            )

    # 3. 융합 방법 비교
    print("\n⚖️  Step 3: 융합 방법 비교")
    print("-" * 80)

    query = "휴학 신청 절차"
    query_emb = generator.encode_text(query)

    methods = [
        ("linear_combination", "선형 결합"),
        ("rrf", "상호 랭크 융합"),
        ("rank_fusion", "단순 랭크 융합"),
    ]

    print(f"\n  쿼리: '{query}'")
    for method, name in methods:
        results = hybrid_retriever.search(query_emb, query, k=3, method=method)
        print(f"\n  {name} ({method}):")
        for rank, r in enumerate(results, 1):
            print(f"    {rank}. {r['article_id']} ({r['article_title']})")

    # 4. 참조 조문 포함 검색
    print("\n🔗 Step 4: 참조 조문 포함 검색")
    print("-" * 80)

    query = "학위수여 조건"
    query_emb = generator.encode_text(query)

    results = hybrid_retriever.search_with_references(
        query_emb, query, k=3, include_references=True, max_references=2
    )

    print(f"\n  쿼리: '{query}'")
    for rank, r in enumerate(results, 1):
        print(f"\n  {rank}. {r['article_id']} ({r['article_title']})")

        if r.get("references"):
            print(f"     참조하는 조문:")
            for ref in r["references"]:
                print(f"       → {ref['article_id']} ({ref['title']})")

        if r.get("referenced_by"):
            print(f"     이 조문을 참조하는 조문:")
            for ref in r["referenced_by"]:
                print(f"       ← {ref['article_id']} ({ref['title']})")

    # 5. 장별 검색
    print("\n📚 Step 5: 장별 검색")
    print("-" * 80)

    query = "입학"
    query_emb = generator.encode_text(query)

    results = hybrid_retriever.search_by_chapter(query_emb, "제3장", k=5)

    print(f"\n  쿼리: '{query}'")
    print(f"  범위: 제3장 (학사운영 일반)")
    print(f"  Top 5 결과:")
    for rank, r in enumerate(results, 1):
        print(
            f"    {rank}. {r['article_id']} ({r['article_title']}): {r['score']:.4f}"
        )

    # 6. 부서별 검색
    print("\n🏢 Step 6: 부서별 검색")
    print("-" * 80)

    query = "등록금 납부"
    query_emb = generator.encode_text(query)

    results = hybrid_retriever.search_by_department(query_emb, "학사팀", k=5)

    print(f"\n  쿼리: '{query}'")
    print(f"  범위: 학사팀 담당")
    print(f"  Top 5 결과:")
    for rank, r in enumerate(results, 1):
        print(
            f"    {rank}. {r['article_id']} ({r['article_title']}): {r['score']:.4f}"
        )

    # 최종 요약
    print("\n" + "=" * 80)
    print("✅ 하이브리드 검색 테스트 완료!")
    print("=" * 80)
    print(f"  - 벡터 검색: FAISS (GPU)")
    print(f"  - 그래프 검색: Neo4j")
    print(f"  - 융합 방법: 3가지")
    print(f"  - 특수 검색: 참조, 장별, 부서별")
    print("=" * 80)

    connector.close()


if __name__ == "__main__":
    main()
