#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""vLLM 기반 EXAONE 속도 테스트 - 목표: 15초 이내"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import time
from src.generation.exaone_generator import ExaoneGenerator

print("="*70)
print("vLLM 기반 EXAONE 속도 테스트 (목표: 생성 15초 이내)")
print("="*70)

print("\n[1] vLLM 엔진 로딩...")
start = time.time()
generator = ExaoneGenerator(device="cuda:1", max_new_tokens=256)
load_time = time.time() - start
print(f"  ✓ 로딩 완료: {load_time:.1f}초")

print("\n[2] 단일 질문 생성 테스트...")
test_prompt = """다음 질문에 대해 간결하게 답변하세요.

질문: 휴학 신청 방법이 궁금합니다.

답변:"""

start = time.time()
response = generator.generate(test_prompt, max_new_tokens=256)
gen_time = time.time() - start

print(f"  ✓ 생성 완료: {gen_time:.2f}초")
print(f"  ✓ 생성 길이: {len(response)} 글자")
print(f"\n응답 미리보기:")
print(f"  {response[:150]}...")

print(f"\n[3] 성능 평가")
print(f"  - 로딩 시간: {load_time:.1f}초 (최초 1회)")
print(f"  - 생성 시간: {gen_time:.2f}초")
print(f"  - 토큰/초: ~{256/gen_time:.0f} tokens/s")

if gen_time <= 15:
    print(f"\n  ✅ 목표 달성! (15초 이내)")
    speedup = 129 / gen_time
    print(f"  ✅ 기존 대비 {speedup:.1f}배 향상 (129초 → {gen_time:.1f}초)")
else:
    print(f"\n  ❌ 목표 미달 (15초 초과: +{gen_time-15:.1f}초)")

print("\n" + "="*70)
