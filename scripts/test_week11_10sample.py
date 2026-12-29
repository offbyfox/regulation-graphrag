#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Week 11: 10개 샘플 질문 테스트

전체 100개 테스트 전 시스템 검증용
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import json
import logging
from datetime import datetime
import time

logging.basicConfig(level=logging.INFO, format='%(levelname)s:%(name)s:%(message)s')

def main():
    print("\n" + "="*80)
    print("Week 11: 10개 샘플 질문 테스트")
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

    # Load test queries (first 10)
    print("\n[2] 테스트 질문 로딩...")
    with open("data/test_queries_100.json", "r", encoding="utf-8") as f:
        all_queries = json.load(f)

    # Sample 10 queries (2 from each type)
    sample_queries = [
        all_queries[0],   # direct_article
        all_queries[4],   # direct_article
        all_queries[5],   # procedure
        all_queries[11],  # procedure
        all_queries[15],  # qualification
        all_queries[20],  # qualification
        all_queries[25],  # sanction
        all_queries[30],  # sanction
        all_queries[35],  # complex
        all_queries[39],  # complex
    ]

    print(f"  ✓ 10개 샘플 질문 선택 완료")

    # Initialize components
    print("\n[3] 시스템 초기화...")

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

    # Build workflow
    print("  LangGraph 워크플로우 빌드...")
    workflow = create_workflow(nodes, enable_retry=True, max_retries=2)

    print("\n  ✓ 시스템 초기화 완료\n")

    # Run tests
    print("="*80)
    print("[4] 테스트 실행 (10개 샘플)")
    print("="*80)

    results = []
    total_time = 0
    success_count = 0
    error_count = 0

    for query_data in sample_queries:
        qid = query_data["id"]
        query = query_data["query"]
        expected_type = query_data["expected_type"]
        category = query_data["category"]

        print(f"\n[{qid}] 질문: {query}")
        print(f"    기대 타입: {expected_type} ({category})")

        # Run workflow
        start_time = time.time()
        state = create_initial_state(query, config)

        try:
            result = workflow.invoke(state, config={"recursion_limit": 100})
            elapsed = time.time() - start_time
            total_time += elapsed

            # Check success
            if result.get("error"):
                status = "ERROR"
                error_count += 1
                classified_type = None
                print(f"    결과: {status} (에러: {result.get('error')})")
            else:
                status = "SUCCESS"
                success_count += 1
                classification = result.get("classification", {})
                classified_type = classification.get("query_type", "unknown")

                type_match = (classified_type == expected_type)
                match_icon = "✓" if type_match else "✗"

                retrieved = len(result.get("retrieved_articles", []))
                cited = len(result.get("generation", {}).get("cited_articles", [])) if result.get("generation") else 0

                print(f"    결과: {status}")
                print(f"    분류: {classified_type} {match_icon}")
                print(f"    검색: {retrieved}개 조문")
                print(f"    인용: {cited}개 조문")
                print(f"    시간: {elapsed:.1f}초")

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

        except Exception as e:
            elapsed = time.time() - start_time
            total_time += elapsed
            error_count += 1

            print(f"    결과: EXCEPTION")
            print(f"    에러: {str(e)}")
            print(f"    시간: {elapsed:.1f}초")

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

    # Summary
    print("\n" + "="*80)
    print("[5] 결과 요약")
    print("="*80)

    print(f"\n전체 통계:")
    print(f"  - 총 질문: {len(sample_queries)}개")
    print(f"  - 성공: {success_count}개 ({success_count/len(sample_queries)*100:.1f}%)")
    print(f"  - 실패: {error_count}개 ({error_count/len(sample_queries)*100:.1f}%)")
    print(f"  - 총 실행 시간: {total_time:.1f}초")
    print(f"  - 평균 응답 시간: {total_time/len(sample_queries):.1f}초")

    # Type accuracy
    success_results = [r for r in results if r["status"] == "SUCCESS"]
    if success_results:
        type_matches = sum(1 for r in success_results if r["type_match"])
        print(f"\n질문 타입 분류 정확도:")
        print(f"  - 정확: {type_matches}/{len(success_results)} ({type_matches/len(success_results)*100:.1f}%)")

    # Cleanup
    print("\n[6] 정리...")
    neo4j.close()
    print("  ✓ Neo4j 연결 종료")

    print("\n" + "="*80)
    print("샘플 테스트 완료!")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
