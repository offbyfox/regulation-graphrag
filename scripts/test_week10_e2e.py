#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Week 10 End-to-End Workflow Test

실제 모델을 로딩하여 전체 워크플로우 실행 테스트
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import json
import logging

logging.basicConfig(level=logging.INFO, format='%(levelname)s:%(name)s:%(message)s')

def main():
    print("\n" + "="*60)
    print("Week 10: End-to-End Workflow Test")
    print("="*60)
    
    # Import all components
    print("\n[1] Loading components...")
    from src.workflow.state_manager import create_initial_state, get_default_config, get_state_summary, finalize_metrics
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
    
    print("  All imports successful")
    
    # Initialize components
    print("\n[2] Initializing components (this may take a while)...")
    
    # EXAONE (GPU 1)
    print("  Loading EXAONE 4.0 32B...")
    generator = ExaoneGenerator(device="cuda:1", temperature=0.4, max_new_tokens=384)
    print("  EXAONE loaded")
    
    # Query Classifier (with EXAONE)
    print("  Initializing Query Classifier...")
    classifier = QueryClassifier(llm_generator=generator, use_llm=True)
    print("  Classifier ready")
    
    # Embeddings + FAISS (GPU 0)
    print("  Loading embeddings and FAISS...")
    embedding_gen = EmbeddingGenerator(model_name="BAAI/bge-m3", device="cuda:0")
    faiss_retriever = FAISSRetriever()
    faiss_retriever.load_index("data/indexes/faiss_flat")
    
    with open("data/processed/articles.json", "r", encoding="utf-8") as f:
        articles = json.load(f)
    faiss_retriever.articles_data = {a["article_id"]: a for a in articles}
    print(f"  FAISS loaded ({len(articles)} articles)")
    
    # Neo4j + Graph Query Engine
    print("  Connecting to Neo4j...")
    neo4j = Neo4jConnector(uri="bolt://localhost:7687", user="neo4j", password="hakchick_password")
    neo4j.connect()  # 명시적으로 연결
    graph_engine = GraphQueryEngine(neo4j)
    print("  Neo4j connected")
    
    # Hybrid Retriever
    print("  Initializing Hybrid Retriever...")
    retriever = HybridRetriever(
        faiss_retriever=faiss_retriever,
        graph_engine=graph_engine
    )
    print("  Retriever ready")
    
    # Response Formatter
    print("  Initializing Response Formatter...")
    formatter = ResponseFormatter()
    print("  Formatter ready")
    
    # Workflow Nodes
    print("  Creating Workflow Nodes...")
    config = get_default_config()
    nodes = WorkflowNodes(
        classifier=classifier,
        retriever=retriever,
        generator=generator,
        formatter=formatter,
        config=config,
        embedding_generator=embedding_gen,
    )
    print("  Nodes ready")
    
    # Build workflow
    print("  Building LangGraph workflow...")
    workflow = create_workflow(nodes)
    print("  Workflow compiled")
    
    # Test query
    print("\n[3] Running workflow with test query")
    test_query = "휴학 신청 방법이 궁금합니다"
    print(f"  Query: {test_query}")
    
    # Create initial state
    state = create_initial_state(query=test_query, session_id="test-e2e-001")
    
    # Run workflow
    print("\n  Executing workflow...")
    result = workflow.invoke(state)
    
    # Finalize metrics
    finalize_metrics(result)
    
    # Print results
    print("\n[4] Workflow Results")
    print("="*60)
    
    summary = get_state_summary(result)
    print(f"\nState Summary:")
    print(f"  Query: {summary['query']}")
    print(f"  Classification: {'Yes' if summary['has_classification'] else 'No'}")
    print(f"  Retrieved: {summary['retrieved_count']} articles")
    print(f"  Generation: {'Yes' if summary['has_generation'] else 'No'}")
    print(f"  Validation: {'Pass' if summary.get('validation_passed') else 'Fail'}")
    print(f"  Error: {'Yes' if summary['has_error'] else 'No'}")
    
    if result.get("metrics"):
        metrics = result["metrics"]
        print(f"\nMetrics:")
        print(f"  Total time: {metrics.get('total_duration_ms', 0):.1f} ms")
        print(f"    - Query analysis: {metrics.get('query_analysis_ms', 0):.1f} ms")
        print(f"    - Retrieval: {metrics.get('retrieval_ms', 0):.1f} ms")
        gen_ms = metrics.get("generation_ms") or 0
        print(f"    - Generation: {gen_ms:.1f} ms")
        val_ms = metrics.get("validation_ms") or 0
        print(f"    - Validation: {val_ms:.1f} ms")
    
    if result.get("classification"):
        cls = result["classification"]
        print(f"\nClassification:")
        print(f"  Type: {cls['query_type']} ({cls['query_type_name']})")
        print(f"  Confidence: {cls['confidence']:.2f}")
        print(f"  Method: {cls['classification_method']}")
        print(f"  Reasoning mode: {cls['use_reasoning']}")
    
    if result.get("generation"):
        gen = result["generation"]
        print(f"\nGeneration:")
        cited = gen['cited_articles']
        if cited and isinstance(cited[0], dict):
            cited_str = ', '.join([str(c.get('article_id', c)) for c in cited])
        else:
            cited_str = ', '.join(cited) if cited else "None"
        print(f"  Cited articles: {cited_str}")
        print(f"  Validation: {'Pass' if gen['validation_passed'] else 'Fail'}")
        print(f"\n  Response preview:")
        preview = gen["formatted_response"][:200]
        print(f"  {preview}...")
    
    # Cleanup
    print("\n[5] Cleanup")
    neo4j.close()
    print("  Neo4j connection closed")
    
    # Final result
    print("\n" + "="*60)
    if not summary['has_error'] and summary.get('validation_passed'):
        print("End-to-End Test: SUCCESS")
    else:
        print("End-to-End Test: FAILED")
        if result.get("error"):
            print(f"  Error: {result['error']}")
    print("="*60)

if __name__ == "__main__":
    main()
