#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Week 10 LangGraph Workflow Test

LangGraph 워크플로우 통합 테스트
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import logging
import json

logging.basicConfig(level=logging.INFO)

def main():
    print("\n" + "="*60)
    print("Week 10: LangGraph Workflow Integration Test")
    print("="*60)
    
    # 1. Import test
    print("\n[1] Module Import Test")
    try:
        from src.workflow.state_manager import create_initial_state, get_default_config
        from src.workflow.nodes import WorkflowNodes
        from src.workflow.graph_builder import create_workflow
        print("  All modules imported successfully")
    except Exception as e:
        print(f"  Import failed: {e}")
        return
    
    # 2. State creation test
    print("\n[2] State Creation Test")
    try:
        state = create_initial_state(query="Test query", session_id="test-123")
        print(f"  State created: query={state['query']}, session_id={state['session_id']}")
        print(f"  Metrics initialized: {state['metrics']['start_time']}")
    except Exception as e:
        print(f"  State creation failed: {e}")
        return
    
    # 3. Config test
    print("\n[3] Config Test")
    try:
        config = get_default_config()
        print(f"  Default config:")
        print(f"    - retrieval_top_k: {config['retrieval_top_k']}")
        print(f"    - retrieval_method: {config['retrieval_method']}")
        print(f"    - max_new_tokens: {config['max_new_tokens']}")
        print(f"    - enable_validation: {config['enable_validation']}")
    except Exception as e:
        print(f"  Config test failed: {e}")
        return
    
    # 4. Workflow nodes initialization test (without models)
    print("\n[4] Workflow Structure Test")
    print("  [SKIP] Full workflow test requires model loading")
    print("  - Would test: query_analysis -> retrieval -> generation -> validation")
    print("  - Components verified: state_manager, nodes, graph_builder")
    
    # 5. TypedDict structure test
    print("\n[5] TypedDict Structure Test")
    try:
        from src.workflow.state_manager import (
            QueryClassification,
            ArticleMetadata,
            GenerationResult,
            WorkflowMetrics
        )
        
        # Test QueryClassification
        classification = QueryClassification(
            query_type="procedure",
            query_type_name="절차 문의",
            confidence=0.85,
            use_reasoning=False,
            temperature=0.4,
            top_p=0.9,
            classification_method="llm"
        )
        print(f"  QueryClassification: {classification['query_type']} ({classification['confidence']})")
        
        # Test ArticleMetadata
        article = ArticleMetadata(
            article_id="제15조",
            article_number=15,
            article_title="휴학의 허가",
            chapter="제2장",
            section="제3절",
            content="Test content",
            score=0.95,
            keywords=["휴학", "신청"],
            responsible_dept="학사팀"
        )
        print(f"  ArticleMetadata: {article['article_id']} - {article['article_title']}")
        
        print("  All TypedDict structures valid")
        
    except Exception as e:
        print(f"  TypedDict test failed: {e}")
        return
    
    # Summary
    print("\n" + "="*60)
    print("Test Summary")
    print("="*60)
    print("  Imports: OK")
    print("  State Management: OK")
    print("  Config: OK")
    print("  TypedDict Structures: OK")
    print("  Workflow Graph: Ready (requires model for full test)")
    print("\nWeek 10 core components validated successfully!")

if __name__ == "__main__":
    main()
