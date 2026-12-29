#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Week 11: 100개 질문 End-to-End 테스트

질문 타입별 조건 분기 및 에러 핸들링 검증
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import json
import logging
from datetime import datetime
from typing import Dict, List
import time

logging.basicConfig(level=logging.WARNING, format='%(levelname)s:%(name)s:%(message)s')

def main():
    print("\n" + "="*80)
    print("Week 11: 100개 질문 End-to-End 테스트")
    print("="*80)

    # Import components
    print("\n[1] 컴포넌트 로딩...")
    from src.workflow.state_manager import create_initial_state, get_default_config
    from src.workflow.nodes import WorkflowNodes
    from src.workflow.graph_builder import create_workflow
    from src.generation.query_classifier import QueryClassifier
    from src.generation.exaone_generator import ExaoneGenerator
    from src.retrieval.embedding_generator import EmbeddingGenerator
    from src.retrieval.faiss_retriever import FAISSRetriever
    from src.retrieval.hybrid_retriever import HybridRetriever
    from src.knowledge_graph.neo4j_connector import Neo4jConnector
    from src.knowledge_graph.graph_query_engine import GraphQueryEngine
    from src.generation.response_formatter import ResponseFormatter

    print("  ✓ 모든 import 완료")

    # Load test queries
    print("\n[2] 테스트 질문 로딩...")
    with open("data/test_queries_100.json", "r", encoding="utf-8") as f:
        test_queries = json.load(f)
    print(f"  ✓ 100개 질문 로딩 완료")

    # Category distribution
    category_count = {}
    for q in test_queries:
        cat = q["category"]
        category_count[cat] = category_count.get(cat, 0) + 1

    print("\n  질문 분포:")
    for cat, count in sorted(category_count.items(), key=lambda x: -x[1]):
        print(f"    - {cat}: {count}개")

    # Initialize components (ONCE)
    print("\n[3] 시스템 초기화 (시간이 걸립니다)...")

    # EXAONE (GPU 1)
    print("  EXAONE 4.0 32B 로딩...")
    generator = ExaoneGenerator(device="cuda:1", temperature=0.4, max_new_tokens=384)

    # Query Classifier
    classifier = QueryClassifier(llm_generator=generator, use_llm=True)

    # Embeddings + FAISS (GPU 0)
    print("  임베딩 및 FAISS 로딩...")
    embedding_gen = EmbeddingGenerator(model_name="BAAI/bge-m3", device="cuda:0")
    faiss_retriever = FAISSRetriever()
    faiss_retriever.load_index("data/indexes/faiss_flat")
    with open("data/processed/articles.json", "r", encoding="utf-8") as f:
        articles = json.load(f)
    faiss_retriever.articles_data = {a["article_id"]: a for a in articles}

    # Neo4j + Graph
    print("  Neo4j 연결...")
    neo4j = Neo4jConnector(uri="bolt://localhost:7687", user="neo4j", password="hakchick_password")
    neo4j.connect()
    graph_engine = GraphQueryEngine(neo4j)

    # Hybrid Retriever
    retriever = HybridRetriever(
        faiss_retriever=faiss_retriever,
        graph_engine=graph_engine,
        vector_weight=0.7,
        graph_weight=0.3
    )

    # Response Formatter
    formatter = ResponseFormatter()

    # Workflow Nodes
    config = get_default_config()
    nodes = WorkflowNodes(
        classifier=classifier,
        retriever=retriever,
        generator=generator,
        formatter=formatter,
        config=config,
        embedding_generator=embedding_gen
    )

    # Build workflow (with retry enabled)
    print("  LangGraph 워크플로우 빌드...")
    workflow = create_workflow(nodes, enable_retry=True, max_retries=2)

    print("\n  ✓ 시스템 초기화 완료\n")

    # Run tests
    print("="*80)
    print("[4] 테스트 실행 중...")
    print("="*80)

    results = []
    total_time = 0
    success_count = 0
    error_count = 0

    # Test in batches (10 queries per batch for visibility)
    batch_size = 10
    num_batches = (len(test_queries) + batch_size - 1) // batch_size

    for batch_idx in range(num_batches):
        start_idx = batch_idx * batch_size
        end_idx = min(start_idx + batch_size, len(test_queries))
        batch = test_queries[start_idx:end_idx]

        print(f"\n배치 {batch_idx + 1}/{num_batches} ({start_idx + 1}-{end_idx}번 질문)")
        print("-" * 80)

        for query_data in batch:
            qid = query_data["id"]
            query = query_data["query"]
            expected_type = query_data["expected_type"]
            category = query_data["category"]

            # Run workflow
            start_time = time.time()
            state = create_initial_state(query, config)

            try:
                result = workflow.invoke(state)
                elapsed = time.time() - start_time
                total_time += elapsed

                # Check success
                if result.get("error"):
                    status = "ERROR"
                    error_count += 1
                    classified_type = None
                else:
                    status = "SUCCESS"
                    success_count += 1
                    classification = result.get("classification", {})
                    classified_type = classification.get("query_type", "unknown")

                # Type match
                type_match = (classified_type == expected_type) if classified_type else False

                # Collect results
                results.append({
                    "id": qid,
                    "query": query,
                    "expected_type": expected_type,
                    "classified_type": classified_type,
                    "type_match": type_match,
                    "category": category,
                    "status": status,
                    "time": elapsed,
                    "error": result.get("error"),
                    "retrieved_count": len(result.get("retrieved_articles", [])),
                    "cited_count": len(result.get("generation", {}).get("cited_articles", [])) if result.get("generation") else 0,
                })

                # Print progress
                match_icon = "✓" if type_match else "✗"
                print(f"  [{qid:3d}] {status:7s} {match_icon} {elapsed:5.1f}s | {query[:40]:40s} | {expected_type:15s} → {classified_type or 'N/A':15s}")

            except Exception as e:
                elapsed = time.time() - start_time
                total_time += elapsed
                error_count += 1

                results.append({
                    "id": qid,
                    "query": query,
                    "expected_type": expected_type,
                    "classified_type": None,
                    "type_match": False,
                    "category": category,
                    "status": "EXCEPTION",
                    "time": elapsed,
                    "error": str(e),
                    "retrieved_count": 0,
                    "cited_count": 0,
                })

                print(f"  [{qid:3d}] EXCEPTION ✗ {elapsed:5.1f}s | {query[:40]:40s} | ERROR: {str(e)[:30]}")

    # Save results
    print("\n" + "="*80)
    print("[5] 결과 저장...")
    print("="*80)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = f"data/test_results_100_{timestamp}.json"

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump({
            "timestamp": timestamp,
            "total_queries": len(test_queries),
            "success_count": success_count,
            "error_count": error_count,
            "total_time": total_time,
            "avg_time": total_time / len(test_queries),
            "results": results
        }, f, ensure_ascii=False, indent=2)

    print(f"  ✓ 결과 저장: {output_file}")

    # Summary statistics
    print("\n" + "="*80)
    print("[6] 결과 요약")
    print("="*80)

    print(f"\n전체 통계:")
    print(f"  - 총 질문: {len(test_queries)}개")
    print(f"  - 성공: {success_count}개 ({success_count/len(test_queries)*100:.1f}%)")
    print(f"  - 실패: {error_count}개 ({error_count/len(test_queries)*100:.1f}%)")
    print(f"  - 총 실행 시간: {total_time:.1f}초")
    print(f"  - 평균 응답 시간: {total_time/len(test_queries):.1f}초")

    # Type accuracy
    success_results = [r for r in results if r["status"] == "SUCCESS"]
    if success_results:
        type_matches = sum(1 for r in success_results if r["type_match"])
        print(f"\n질문 타입 분류 정확도:")
        print(f"  - 정확: {type_matches}/{len(success_results)} ({type_matches/len(success_results)*100:.1f}%)")

        # By category
        print(f"\n카테고리별 성공률:")
        for cat in sorted(set(r["category"] for r in results)):
            cat_results = [r for r in results if r["category"] == cat]
            cat_success = sum(1 for r in cat_results if r["status"] == "SUCCESS")
            cat_matches = sum(1 for r in cat_results if r["type_match"])
            print(f"  - {cat:15s}: {cat_success:2d}/{len(cat_results):2d} 성공 ({cat_success/len(cat_results)*100:5.1f}%), {cat_matches:2d}/{cat_success:2d} 타입 일치 ({cat_matches/cat_success*100 if cat_success > 0 else 0:5.1f}%)")

    # Retrieval stats
    avg_retrieved = sum(r["retrieved_count"] for r in success_results) / len(success_results) if success_results else 0
    avg_cited = sum(r["cited_count"] for r in success_results) / len(success_results) if success_results else 0

    print(f"\n검색 통계:")
    print(f"  - 평균 검색 조문: {avg_retrieved:.1f}개")
    print(f"  - 평균 인용 조문: {avg_cited:.1f}개")

    # Cleanup
    print("\n[7] 정리...")
    neo4j.close()
    print("  ✓ Neo4j 연결 종료")

    print("\n" + "="*80)
    print("테스트 완료!")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
