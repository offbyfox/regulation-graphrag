"""
EXAONE 4.0 단일 질문 추론 테스트

FAISS 검색 → 프롬프트 생성 → EXAONE 생성 파이프라인 검증
"""

import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.retrieval.faiss_retriever import FAISSRetriever
from src.generation.prompt_templates import PromptTemplates
from src.generation.exaone_generator import ExaoneGenerator
import logging

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)


def test_single_query():
    """단일 질문 추론 테스트"""

    # 1. 테스트 질문
    test_query = "휴학 신청 방법이 궁금합니다"
    print(f"\n{'='*60}")
    print(f"질문: {test_query}")
    print(f"{'='*60}\n")

    # 2. FAISS 검색 (GPU 0)
    print("⏳ FAISS 검색 중...")
    from sentence_transformers import SentenceTransformer
    import json
    import numpy as np

    # BGE-M3 임베딩 모델 로드
    embedding_model = SentenceTransformer("BAAI/bge-m3", device="cuda:0")

    # 쿼리 임베딩 생성
    query_embedding = embedding_model.encode(
        [test_query], normalize_embeddings=True, show_progress_bar=False
    )[0]

    # FAISS 검색기 초기화
    retriever = FAISSRetriever(
        dimension=1024, index_type="Flat", use_gpu=True, gpu_id=0
    )

    # 인덱스 로드
    retriever.load_index("data/indexes/faiss_flat")

    # 조문 메타데이터 로드
    with open(
        "data/processed/articles.json", "r", encoding="utf-8"
    ) as f:
        articles = json.load(f)
    retriever.articles_data = {a["article_id"]: a for a in articles}

    # 검색 실행
    results = retriever.search(query_embedding, k=3)
    print(f"✓ 검색 완료: {len(results)}개 조문 검색됨\n")

    # 검색 결과 출력
    print("📋 검색된 조문:")
    for i, result in enumerate(results, 1):
        print(
            f"  {i}. [{result['article_id']}] {result.get('article_title', result.get('title', ''))} (유사도: {result['score']:.3f})"
        )
    print()

    # 3. 프롬프트 생성
    print("⏳ 프롬프트 생성 중...")
    prompt = PromptTemplates.build_prompt(
        query=test_query, articles=results, query_type="procedure"  # 절차 문의 타입
    )
    print(f"✓ 프롬프트 생성 완료 (길이: {len(prompt)} chars)\n")

    # 프롬프트 미리보기
    print("📄 프롬프트 미리보기:")
    print("-" * 60)
    print(prompt[:500] + "..." if len(prompt) > 500 else prompt)
    print("-" * 60)
    print()

    # 4. EXAONE 생성 (GPU 1)
    print("⏳ EXAONE 4.0 모델 로딩 중 (GPU 1)...")
    generator = ExaoneGenerator(
        device="cuda:1", temperature=0.3, max_new_tokens=512, use_reasoning=False
    )
    print(f"✓ 모델 로드 완료\n")

    # 모델 정보 출력
    model_info = generator.get_model_info()
    print("🤖 모델 정보:")
    print(f"  - 모델: {model_info['model_name']}")
    print(f"  - 디바이스: {model_info['device']}")
    print(f"  - 파라미터 수: {model_info['parameters']:,}")
    print(f"  - Temperature: {model_info['temperature']}")
    print(f"  - Top-P: {model_info['top_p']}")
    print(f"  - Max Tokens: {model_info['max_new_tokens']}")
    print()

    # 5. 답변 생성
    print("⏳ 답변 생성 중...")
    response = generator.generate(prompt=prompt, retrieved_articles=results)
    print(f"✓ 답변 생성 완료\n")

    # 6. 결과 출력
    print(f"{'='*60}")
    print("💬 EXAONE 4.0 답변:")
    print(f"{'='*60}")
    print(response)
    print(f"{'='*60}\n")

    # 7. 통계 출력
    print("📊 생성 통계:")
    print(f"  - 입력 프롬프트 길이: {len(prompt)} chars")
    print(f"  - 출력 답변 길이: {len(response)} chars")
    print(f"  - 검색된 조문 수: {len(results)}개")
    print()

    print("✅ 테스트 완료!")


if __name__ == "__main__":
    test_single_query()
