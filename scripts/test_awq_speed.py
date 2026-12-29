#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""AWQ 4bit 로딩 및 속도 테스트"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import time
from src.generation.exaone_generator import ExaoneGenerator

print("="*60)
print("AWQ 4bit 로딩 및 생성 속도 테스트")
print("="*60)

print("\n[1] EXAONE 모델 로딩...")
start = time.time()
generator = ExaoneGenerator(device="cuda:1", max_new_tokens=256)
load_time = time.time() - start
print(f"  ✓ 로딩 완료: {load_time:.1f}초")

print("\n[2] 테스트 프롬프트 생성...")
test_prompt = """다음 질문에 대해 간결하게 답변하세요.

질문: 휴학 신청 방법이 궁금합니다.

답변:"""

start = time.time()
response = generator.generate(test_prompt, max_new_tokens=256, temperature=0.3)
gen_time = time.time() - start

print(f"  ✓ 생성 완료: {gen_time:.1f}초")
print(f"  ✓ 생성 토큰: {len(response.split())} 단어")
print(f"\n응답 미리보기:")
print(f"  {response[:200]}...")

print(f"\n[3] 성능 요약")
print(f"  - 로딩 시간: {load_time:.1f}초")
print(f"  - 생성 시간: {gen_time:.1f}초")
print(f"  - 토큰/초: {256/gen_time:.1f}")
print(f"\n목표 15초 달성 여부: {'✓ 성공' if gen_time < 10 else '✗ 실패 (추가 최적화 필요)'}")
print("="*60)
