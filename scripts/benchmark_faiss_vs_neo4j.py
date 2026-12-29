"""
FAISS vs Neo4j 성능 비교 벤치마크

두 벡터 검색 시스템의 속도와 정확도를 비교합니다.
"""

import sys
from pathlib import Path
import time
import json
import numpy as np

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.retrieval.embedding_generator import EmbeddingGenerator
from src.retrieval.faiss_retriever import FAISSRetriever
from src.retrieval.neo4j_hybrid_retriever import Neo4jHybridRetriever
from src.knowledge_graph.neo4j_connector import Neo4jConnector


def main():
    print("=" * 80)
    print("FAISS vs Neo4j 벤치마크")
    print("=" * 80)

    # 초기화
    print("\n🔧 초기화...")

    # 임베딩 생성기
    generator = EmbeddingGenerator()

    # Article 데이터 로드
    with open("data/processed/articles.json", "r", encoding="utf-8") as f:
        articles = json.load(f)

    # FAISS Retriever
    faiss_retriever = FAISSRetriever(dimension=1024, index_type="Flat", use_gpu=True, gpu_id=0)
    faiss_retriever.load_index("data/indexes/faiss_flat")
    faiss_retriever.articles_data = {a["article_id"]: a for a in articles}

    # Neo4j Retriever
    connector = Neo4jConnector()
    if not connector.connect():
        print("  ✗ Neo4j 연결 실패")
        return

    neo4j_retriever = Neo4jHybridRetriever(connector=connector, vector_weight=1.0, fulltext_weight=0.0)

    print("  ✓ 초기화 완료")

    # 테스트 쿼리
    test_queries = [
        {"query": "휴학 신청 방법", "expected": ["제48조", "제49조"]},
        {"query": "학점 인정 기준", "expected": ["제61조", "제84조", "제76조"]},
        {"query": "졸업 요건", "expected": ["제70조", "제78조", "제79조"]},
        {"query": "장학금 신청 자격", "expected": ["제108조"]},
        {"query": "전공 이수 학점", "expected": ["제74조", "제75조"]},
        {"query": "시험 성적 이의신청", "expected": ["제57조", "제59조"]},
        {"query": "복수전공 신청", "expected": ["제74조", "제74조의2"]},
        {"query": "재입학 절차", "expected": ["제42조"]},
    ]

    # 성능 측정
    faiss_times = []
    neo4j_times = []
    faiss_precision = []
    neo4j_precision = []

    print("\n📊 벤치마크 실행...")
    print("-" * 80)

    for i, test in enumerate(test_queries, 1):
        query = test["query"]
        expected = test["expected"]

        print(f"\n[{i}/8] '{query}'")
        print(f"  예상: {', '.join(expected)}")

        # 임베딩 생성
        query_emb = generator.encode_text(query)

        # FAISS 검색
        faiss_start = time.time()
        faiss_results = faiss_retriever.search(query_emb, k=5)
        faiss_time = (time.time() - faiss_start) * 1000

        faiss_ids = [r["article_id"] for r in faiss_results]
        faiss_hits = sum(1 for exp in expected if exp in faiss_ids)
        faiss_prec = faiss_hits / len(expected) if expected else 0

        faiss_times.append(faiss_time)
        faiss_precision.append(faiss_prec)

        print(f"  FAISS: {faiss_time:.2f}ms, Hits={faiss_hits}/{len(expected)}, P={faiss_prec:.2f}")
        print(f"    Top 3: {', '.join(faiss_ids[:3])}")

        # Neo4j 검색 (Vector Only)
        neo4j_start = time.time()
        neo4j_results = neo4j_retriever.vector_only_search(query_emb, k=5)
        neo4j_time = (time.time() - neo4j_start) * 1000

        neo4j_ids = [r["article_id"] for r in neo4j_results]
        neo4j_hits = sum(1 for exp in expected if exp in neo4j_ids)
        neo4j_prec = neo4j_hits / len(expected) if expected else 0

        neo4j_times.append(neo4j_time)
        neo4j_precision.append(neo4j_prec)

        print(f"  Neo4j: {neo4j_time:.2f}ms, Hits={neo4j_hits}/{len(expected)}, P={neo4j_prec:.2f}")
        print(f"    Top 3: {', '.join(neo4j_ids[:3])}")

    # 통계
    print("\n" + "=" * 80)
    print("📈 성능 통계")
    print("=" * 80)

    print("\n속도 (평균):")
    print(f"  FAISS:  {np.mean(faiss_times):.2f}ms (최소: {np.min(faiss_times):.2f}ms, 최대: {np.max(faiss_times):.2f}ms)")
    print(f"  Neo4j:  {np.mean(neo4j_times):.2f}ms (최소: {np.min(neo4j_times):.2f}ms, 최대: {np.max(neo4j_times):.2f}ms)")

    speedup = np.mean(neo4j_times) / np.mean(faiss_times)
    print(f"\n  ⚡ FAISS가 {speedup:.1f}배 빠릅니다")

    print("\n정확도 (평균 Precision):")
    print(f"  FAISS:  {np.mean(faiss_precision):.3f}")
    print(f"  Neo4j:  {np.mean(neo4j_precision):.3f}")

    if np.mean(faiss_precision) > np.mean(neo4j_precision):
        diff = (np.mean(faiss_precision) - np.mean(neo4j_precision)) * 100
        print(f"\n  ✓ FAISS가 {diff:.1f}%p 더 정확합니다")
    elif np.mean(neo4j_precision) > np.mean(faiss_precision):
        diff = (np.mean(neo4j_precision) - np.mean(faiss_precision)) * 100
        print(f"\n  ✓ Neo4j가 {diff:.1f}%p 더 정확합니다")
    else:
        print(f"\n  = 두 시스템의 정확도가 동일합니다")

    # 결론
    print("\n" + "=" * 80)
    print("💡 결론")
    print("=" * 80)

    if speedup > 2 and np.mean(faiss_precision) >= np.mean(neo4j_precision):
        print("\n✅ FAISS 추천:")
        print("  - 속도가 2배 이상 빠름")
        print("  - 정확도가 동등하거나 더 높음")
        print("  - GPU 가속 활용 가능")
    elif np.mean(neo4j_precision) > np.mean(faiss_precision) * 1.1:
        print("\n✅ Neo4j 추천:")
        print("  - 정확도가 10% 이상 높음")
        print("  - 그래프 기능 활용 가능")
        print("  - 하이브리드 검색 확장성")
    else:
        print("\n⚖️  상황에 따라 선택:")
        print("  - 속도 우선: FAISS")
        print("  - 그래프 기능 필요: Neo4j")
        print("  - 하이브리드 검색: Neo4j")

    # 연결 종료
    connector.close()

    print("\n" + "=" * 80)
    print("✅ 벤치마크 완료!")
    print("=" * 80)


if __name__ == "__main__":
    main()
