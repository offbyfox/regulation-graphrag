"""
검색 성능 벤치마크

벡터, 그래프, 하이브리드 검색의 속도와 정확도 비교
"""

import sys
from pathlib import Path
import json
import time
import numpy as np
from typing import List, Dict

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.retrieval.embedding_generator import EmbeddingGenerator
from src.retrieval.faiss_retriever import FAISSRetriever
from src.retrieval.hybrid_retriever import HybridRetriever
from src.knowledge_graph.neo4j_connector import Neo4jConnector
from src.knowledge_graph.graph_query_engine import GraphQueryEngine


def calculate_accuracy(results: List[Dict], expected: List[str], k: int = 5) -> Dict:
    """
    정확도 계산

    Args:
        results: 검색 결과
        expected: 예상 조문 ID 리스트
        k: 상위 K개 결과

    Returns:
        정확도 지표
    """
    results_k = results[:k]
    result_ids = [r["article_id"] for r in results_k]

    # Precision@K
    hits = len(set(result_ids) & set(expected))
    precision = hits / k if k > 0 else 0

    # Recall@K
    recall = hits / len(expected) if len(expected) > 0 else 0

    # MRR (Mean Reciprocal Rank)
    mrr = 0
    for expected_id in expected:
        if expected_id in result_ids:
            rank = result_ids.index(expected_id) + 1
            mrr = max(mrr, 1 / rank)

    return {
        "precision_at_k": precision,
        "recall_at_k": recall,
        "mrr": mrr,
        "hits": hits,
    }


def main():
    print("=" * 80)
    print("검색 성능 벤치마크")
    print("=" * 80)

    # 1. 초기화
    print("\n🔧 Step 1: 시스템 초기화")
    print("-" * 80)

    generator = EmbeddingGenerator()

    with open("data/processed/articles.json", "r", encoding="utf-8") as f:
        articles = json.load(f)

    # FAISS
    faiss_retriever = FAISSRetriever(
        dimension=1024, index_type="Flat", use_gpu=True, gpu_id=0
    )
    faiss_retriever.load_index("data/indexes/faiss_flat")
    faiss_retriever.articles_data = {a["article_id"]: a for a in articles}

    # Neo4j
    connector = Neo4jConnector()
    if not connector.connect():
        print("  ✗ Neo4j 연결 실패")
        return
    graph_engine = GraphQueryEngine(connector)

    # Hybrid
    hybrid_retriever = HybridRetriever(
        faiss_retriever=faiss_retriever,
        graph_engine=graph_engine,
        vector_weight=0.7,
        graph_weight=0.3,
    )

    print("  ✓ 초기화 완료")

    # 2. 테스트 쿼리 정의
    test_cases = [
        {
            "query": "휴학 신청 방법",
            "expected": ["제48조", "제49조"],
            "category": "절차 문의",
        },
        {
            "query": "학점 인정 기준",
            "expected": ["제61조", "제84조", "제76조"],
            "category": "자격/조건",
        },
        {
            "query": "졸업 요건",
            "expected": ["제70조", "제78조", "제79조"],
            "category": "자격/조건",
        },
        {
            "query": "장학금 신청 자격",
            "expected": ["제108조"],
            "category": "자격/조건",
        },
        {
            "query": "전공 이수 학점",
            "expected": ["제74조", "제75조"],
            "category": "절차 문의",
        },
        {
            "query": "시험 성적 이의신청",
            "expected": ["제57조", "제59조"],
            "category": "처분/제재",
        },
        {
            "query": "복수전공 신청",
            "expected": ["제74조", "제74조의2"],
            "category": "절차 문의",
        },
        {
            "query": "재입학 절차",
            "expected": ["제42조"],
            "category": "절차 문의",
        },
    ]

    # 3. 속도 벤치마크
    print("\n⚡ Step 2: 속도 벤치마크")
    print("-" * 80)

    vector_times = []
    hybrid_times = []

    for test in test_cases:
        query = test["query"]
        query_emb = generator.encode_text(query)

        # Vector search
        start = time.time()
        _ = faiss_retriever.search(query_emb, k=5)
        vector_time = (time.time() - start) * 1000
        vector_times.append(vector_time)

        # Hybrid search
        start = time.time()
        _ = hybrid_retriever.search(query_emb, query, k=5)
        hybrid_time = (time.time() - start) * 1000
        hybrid_times.append(hybrid_time)

    print(f"  벡터 검색:")
    print(f"    - 평균: {np.mean(vector_times):.2f}ms")
    print(f"    - 최소: {np.min(vector_times):.2f}ms")
    print(f"    - 최대: {np.max(vector_times):.2f}ms")
    print(f"    - 표준편차: {np.std(vector_times):.2f}ms")

    print(f"\n  하이브리드 검색:")
    print(f"    - 평균: {np.mean(hybrid_times):.2f}ms")
    print(f"    - 최소: {np.min(hybrid_times):.2f}ms")
    print(f"    - 최대: {np.max(hybrid_times):.2f}ms")
    print(f"    - 표준편차: {np.std(hybrid_times):.2f}ms")

    # 4. 정확도 벤치마크
    print("\n🎯 Step 3: 정확도 벤치마크")
    print("-" * 80)

    vector_metrics = []
    hybrid_metrics = []

    for test in test_cases:
        query = test["query"]
        expected = test["expected"]
        query_emb = generator.encode_text(query)

        # Vector search
        vector_results = faiss_retriever.search(query_emb, k=5)
        vector_acc = calculate_accuracy(vector_results, expected, k=5)
        vector_metrics.append(vector_acc)

        # Hybrid search
        hybrid_results = hybrid_retriever.search(query_emb, query, k=5)
        hybrid_acc = calculate_accuracy(hybrid_results, expected, k=5)
        hybrid_metrics.append(hybrid_acc)

    # 평균 지표
    vector_avg = {
        "precision": np.mean([m["precision_at_k"] for m in vector_metrics]),
        "recall": np.mean([m["recall_at_k"] for m in vector_metrics]),
        "mrr": np.mean([m["mrr"] for m in vector_metrics]),
    }

    hybrid_avg = {
        "precision": np.mean([m["precision_at_k"] for m in hybrid_metrics]),
        "recall": np.mean([m["recall_at_k"] for m in hybrid_metrics]),
        "mrr": np.mean([m["mrr"] for m in hybrid_metrics]),
    }

    print(f"  벡터 검색 (평균):")
    print(f"    - Precision@5: {vector_avg['precision']:.3f}")
    print(f"    - Recall@5: {vector_avg['recall']:.3f}")
    print(f"    - MRR: {vector_avg['mrr']:.3f}")

    print(f"\n  하이브리드 검색 (평균):")
    print(f"    - Precision@5: {hybrid_avg['precision']:.3f}")
    print(f"    - Recall@5: {hybrid_avg['recall']:.3f}")
    print(f"    - MRR: {hybrid_avg['mrr']:.3f}")

    # 5. 쿼리별 상세 결과
    print("\n📊 Step 4: 쿼리별 상세 분석")
    print("-" * 80)

    for i, test in enumerate(test_cases):
        query = test["query"]
        expected = test["expected"]
        category = test["category"]

        vector_metric = vector_metrics[i]
        hybrid_metric = hybrid_metrics[i]

        print(f"\n  쿼리 {i+1}: '{query}' ({category})")
        print(f"    예상 조문: {', '.join(expected)}")
        print(
            f"    벡터: P={vector_metric['precision_at_k']:.2f}, "
            f"R={vector_metric['recall_at_k']:.2f}, "
            f"MRR={vector_metric['mrr']:.2f}, "
            f"Hits={vector_metric['hits']}"
        )
        print(
            f"    하이브리드: P={hybrid_metric['precision_at_k']:.2f}, "
            f"R={hybrid_metric['recall_at_k']:.2f}, "
            f"MRR={hybrid_metric['mrr']:.2f}, "
            f"Hits={hybrid_metric['hits']}"
        )

    # 6. 카테고리별 분석
    print("\n📈 Step 5: 카테고리별 성능")
    print("-" * 80)

    categories = {}
    for i, test in enumerate(test_cases):
        cat = test["category"]
        if cat not in categories:
            categories[cat] = {"vector": [], "hybrid": []}

        categories[cat]["vector"].append(vector_metrics[i])
        categories[cat]["hybrid"].append(hybrid_metrics[i])

    for cat, metrics in categories.items():
        vector_cat_precision = np.mean(
            [m["precision_at_k"] for m in metrics["vector"]]
        )
        hybrid_cat_precision = np.mean(
            [m["precision_at_k"] for m in metrics["hybrid"]]
        )

        print(f"\n  {cat}:")
        print(f"    벡터: Precision@5 = {vector_cat_precision:.3f}")
        print(f"    하이브리드: Precision@5 = {hybrid_cat_precision:.3f}")

    # 최종 요약
    print("\n" + "=" * 80)
    print("✅ 벤치마크 완료!")
    print("=" * 80)

    print(f"\n📊 종합 결과:")
    print(f"  속도:")
    print(
        f"    - 벡터: {np.mean(vector_times):.2f}ms (목표 0.5초의 {np.mean(vector_times)/500*100:.1f}%)"
    )
    print(
        f"    - 하이브리드: {np.mean(hybrid_times):.2f}ms (목표 0.5초의 {np.mean(hybrid_times)/500*100:.1f}%)"
    )

    print(f"\n  정확도:")
    print(f"    - 벡터: Precision={vector_avg['precision']:.3f}")
    print(f"    - 하이브리드: Precision={hybrid_avg['precision']:.3f}")

    improvement = (
        (hybrid_avg["precision"] - vector_avg["precision"])
        / vector_avg["precision"]
        * 100
    )
    if improvement > 0:
        print(f"\n  🎯 하이브리드 검색이 {improvement:.1f}% 더 정확합니다!")
    else:
        print(f"\n  ℹ️  벡터 검색이 충분히 정확합니다 (개선: {improvement:.1f}%)")

    print("=" * 80)

    connector.close()


if __name__ == "__main__":
    main()
