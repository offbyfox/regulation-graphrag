#!/usr/bin/env python
# -*- coding: utf-8 -*-

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.generation.query_classifier import QueryClassifier
from src.generation.exaone_generator import ExaoneGenerator
import logging
import time

logging.basicConfig(level=logging.INFO)

def main():
    print("\nLLM vs Keyword Intent Classification Test\n")
    print("="*60)
    
    # Load EXAONE
    print("Loading EXAONE model...")
    generator = ExaoneGenerator(device="cuda:1", temperature=0.1, max_new_tokens=30)
    print("Model loaded!\n")
    
    # Create classifiers
    llm_clf = QueryClassifier(llm_generator=generator, use_llm=True)
    kw_clf = QueryClassifier(use_llm=False)
    
    # Test cases (edge cases)
    tests = [
        ("졸업한 선배가 도서관 이용할 수 있나요?", "facility"),
        ("휴학 신청 방법이 궁금한데 졸업 후에도 가능한가요?", "complex"),
        ("장학금 받으려면 서류를 어떻게 준비해야 하나요?", "procedure"),
        ("시험 부정행위하면 어떤 처분 받고 재신청 가능한가요?", "complex"),
        ("전과 신청 자격이 어떻게 되나요?", "qualification"),
        ("도서관에서 공부할 때 음식 먹으면 안 되나요?", "sanction"),
    ]
    
    kw_correct = 0
    llm_correct = 0
    
    for i, (query, expected) in enumerate(tests, 1):
        print(f"\n[{i}] {query}")
        print(f"Expected: {expected}")
        
        # Keyword
        kw_type, kw_conf = kw_clf.classify(query)
        kw_ok = "O" if kw_type == expected else "X"
        kw_correct += (kw_type == expected)
        
        # LLM
        llm_type, llm_conf = llm_clf.classify(query)
        llm_ok = "O" if llm_type == expected else "X"
        llm_correct += (llm_type == expected)
        
        print(f"Keyword: {kw_type} ({kw_conf:.2f}) [{kw_ok}]")
        print(f"LLM:     {llm_type} ({llm_conf:.2f}) [{llm_ok}]")
    
    print("\n" + "="*60)
    print("RESULTS")
    print("="*60)
    print(f"Keyword Accuracy: {kw_correct}/{len(tests)} = {kw_correct/len(tests)*100:.1f}%")
    print(f"LLM Accuracy:     {llm_correct}/{len(tests)} = {llm_correct/len(tests)*100:.1f}%")
    print(f"Improvement:      +{(llm_correct-kw_correct)/len(tests)*100:.1f}%p")

if __name__ == "__main__":
    main()
