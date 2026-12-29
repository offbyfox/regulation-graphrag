"""
전체 학칙 임베딩 생성

BGE-M3 모델을 사용하여 조문의 임베딩을 생성하고 저장합니다.
"""

import sys
from pathlib import Path
import json
import time

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.retrieval.embedding_generator import EmbeddingGenerator


def main():
    print("=" * 80)
    print("학칙 조문 임베딩 생성 (BGE-M3)")
    print("=" * 80)

    # 1. articles.json 로드
    print("\n📂 Step 1: articles.json 로드")
    print("-" * 80)
    articles_path = "data/processed/articles.json"
    with open(articles_path, "r", encoding="utf-8") as f:
        articles = json.load(f)
    print(f"  ✓ 로드 완료: {len(articles)}개 조문")

    # 2. 임베딩 생성기 초기화
    print("\n🔧 Step 2: BGE-M3 모델 로드")
    print("-" * 80)
    start_time = time.time()
    generator = EmbeddingGenerator(
        model_name="BAAI/bge-m3", batch_size=16  # 배치 크기 조정 (GPU 메모리에 따라)
    )
    load_time = time.time() - start_time
    print(f"  ✓ 모델 로드 완료 ({load_time:.2f}초)")

    # 모델 정보 출력
    model_info = generator.get_model_info()
    print(f"  - 모델: {model_info['model_name']}")
    print(f"  - 디바이스: {model_info['device']}")
    print(f"  - 임베딩 차원: {model_info['embedding_dim']}")
    print(f"  - 최대 토큰 길이: {model_info['max_length']}")
    print(f"  - 배치 크기: {model_info['batch_size']}")

    # 3. 임베딩 생성
    print("\n🔨 Step 3: 임베딩 생성")
    print("-" * 80)
    start_time = time.time()
    embeddings = generator.generate_article_embeddings(
        articles, use_title=True, use_content=True
    )
    embed_time = time.time() - start_time
    print(f"  ✓ 임베딩 생성 완료 ({embed_time:.2f}초)")
    print(f"  - 평균 속도: {len(articles)/embed_time:.2f} 조문/초")

    # 4. 임베딩 통계
    print("\n📊 Step 4: 임베딩 통계")
    print("-" * 80)
    import numpy as np

    embedding_matrix = np.array(list(embeddings.values()))
    print(f"  - 조문 수: {len(embeddings)}")
    print(f"  - 임베딩 차원: {embedding_matrix.shape[1]}")
    print(f"  - 평균 노름: {np.mean(np.linalg.norm(embedding_matrix, axis=1)):.4f}")
    print(f"  - 표준편차: {np.std(np.linalg.norm(embedding_matrix, axis=1)):.4f}")

    # 5. 임베딩 저장
    print("\n💾 Step 5: 임베딩 저장")
    print("-" * 80)
    output_path = "data/embeddings/articles_bge_m3.npz"
    generator.save_embeddings(embeddings, output_path)
    print(f"  ✓ 저장 완료: {output_path}")

    # 6. 저장된 임베딩 검증
    print("\n🔍 Step 6: 저장된 임베딩 검증")
    print("-" * 80)
    loaded_embeddings = generator.load_embeddings(output_path)
    print(f"  ✓ 로드 완료: {len(loaded_embeddings)}개 임베딩")

    # 원본과 로드된 임베딩 비교
    sample_id = articles[0]["article_id"]
    original = embeddings[sample_id]
    loaded = loaded_embeddings[sample_id]
    diff = np.max(np.abs(original - loaded))
    print(f"  - 샘플 조문: {sample_id}")
    print(f"  - 원본 vs 로드 차이: {diff:.10f} (0이면 완벽)")

    # 7. 유사도 테스트
    print("\n🔬 Step 7: 유사도 테스트")
    print("-" * 80)

    # 테스트 쿼리
    test_queries = [
        ("휴학 신청 방법", ["제48조", "제49조"]),
        ("학점 인정", ["제61조", "제62조"]),
        ("졸업 요건", ["제70조", "제78조"]),
    ]

    for query, expected_articles in test_queries:
        print(f"\n  쿼리: '{query}'")

        # 쿼리 임베딩 생성
        query_embedding = generator.encode_text(query)

        # 유사도 계산
        article_ids = list(embeddings.keys())
        doc_embeddings = np.array([embeddings[aid] for aid in article_ids])
        similarities = generator.compute_similarity(query_embedding, doc_embeddings)

        # Top 5 결과
        top_indices = np.argsort(similarities)[::-1][:5]
        print(f"  Top 5 결과:")
        for rank, idx in enumerate(top_indices, 1):
            article_id = article_ids[idx]
            similarity = similarities[idx]
            article = next(a for a in articles if a["article_id"] == article_id)
            marker = "✓" if article_id in expected_articles else " "
            print(
                f"    {marker} {rank}. {article_id} ({article['article_title']}): {similarity:.4f}"
            )

    # 최종 요약
    print("\n" + "=" * 80)
    print("✅ 임베딩 생성 완료!")
    print("=" * 80)
    print(f"  - 총 조문: {len(embeddings)}개")
    print(f"  - 임베딩 차원: {model_info['embedding_dim']}")
    print(f"  - 생성 시간: {embed_time:.2f}초")
    print(f"  - 저장 경로: {output_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
