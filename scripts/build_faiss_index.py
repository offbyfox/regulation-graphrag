"""
FAISS 인덱스 구축

저장된 임베딩으로부터 FAISS 인덱스를 구축합니다.
"""

import sys
from pathlib import Path
import json
import time
import numpy as np

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.retrieval.embedding_generator import EmbeddingGenerator
from src.retrieval.faiss_retriever import FAISSRetriever


def main():
    print("=" * 80)
    print("FAISS 인덱스 구축")
    print("=" * 80)

    # 1. 임베딩 로드
    print("\n📂 Step 1: 임베딩 로드")
    print("-" * 80)
    embedding_path = "data/embeddings/articles_bge_m3.npz"
    generator = EmbeddingGenerator()
    embeddings = generator.load_embeddings(embedding_path)
    print(f"  ✓ 임베딩 로드 완료: {len(embeddings)}개")

    # 2. 조문 메타데이터 로드
    print("\n📂 Step 2: 조문 메타데이터 로드")
    print("-" * 80)
    articles_path = "data/processed/articles.json"
    with open(articles_path, "r", encoding="utf-8") as f:
        articles = json.load(f)
    print(f"  ✓ 조문 로드 완료: {len(articles)}개")

    # 3. FAISS 인덱스 구축 (여러 타입 테스트)
    index_configs = [
        {"type": "Flat", "nlist": None, "name": "Flat (정확)"},
        {"type": "IVFFlat", "nlist": 10, "name": "IVFFlat (균형)"},
    ]

    for config in index_configs:
        print(f"\n🔨 Step 3: {config['name']} 인덱스 구축")
        print("-" * 80)

        # 인덱스 생성
        retriever = FAISSRetriever(
            dimension=1024,
            index_type=config["type"],
            nlist=config["nlist"] if config["nlist"] else 10,
            use_gpu=True,
            gpu_id=0,
        )

        # 인덱스 구축
        start_time = time.time()
        retriever.build_index(embeddings, articles)
        build_time = time.time() - start_time

        print(f"  ✓ 인덱스 구축 완료 ({build_time:.4f}초)")

        # 인덱스 정보
        index_info = retriever.get_index_info()
        print(f"  - 인덱스 타입: {index_info['index_type']}")
        print(f"  - 총 벡터 수: {index_info['total_vectors']}")
        print(f"  - 학습 완료: {index_info['is_trained']}")
        print(f"  - GPU 사용: {index_info['use_gpu']}")

        # 4. 검색 성능 테스트
        print(f"\n🔍 Step 4: 검색 성능 테스트 ({config['name']})")
        print("-" * 80)

        test_queries = [
            "휴학 신청 방법은?",
            "학점 인정 기준",
            "졸업 요건을 알려주세요",
            "장학금 신청 자격",
        ]

        total_search_time = 0
        for query in test_queries:
            # 쿼리 임베딩
            query_embedding = generator.encode_text(query)

            # 검색
            start_time = time.time()
            results = retriever.search(query_embedding, k=3)
            search_time = time.time() - start_time
            total_search_time += search_time

            print(f"\n  쿼리: '{query}'")
            print(f"  검색 시간: {search_time*1000:.2f}ms")
            print(f"  Top 3 결과:")
            for rank, result in enumerate(results, 1):
                print(
                    f"    {rank}. {result['article_id']} ({result['article_title']}): {result['score']:.4f}"
                )

        avg_search_time = total_search_time / len(test_queries)
        print(f"\n  평균 검색 시간: {avg_search_time*1000:.2f}ms")

        # 5. 인덱스 저장
        print(f"\n💾 Step 5: 인덱스 저장 ({config['name']})")
        print("-" * 80)

        index_dir = f"data/indexes/faiss_{config['type'].lower()}"
        retriever.save_index(index_dir)
        print(f"  ✓ 저장 완료: {index_dir}")

        # 6. 저장된 인덱스 검증
        print(f"\n🔍 Step 6: 저장된 인덱스 검증 ({config['name']})")
        print("-" * 80)

        # 새 retriever로 로드
        retriever2 = FAISSRetriever(
            dimension=1024,
            index_type=config["type"],
            nlist=config["nlist"] if config["nlist"] else 10,
            use_gpu=True,
            gpu_id=0,
        )
        retriever2.load_index(index_dir)

        # articles_data 추가 (검색 결과에 메타데이터 포함하기 위해)
        retriever2.articles_data = {a["article_id"]: a for a in articles}

        # 검색 테스트
        query = "휴학 방법"
        query_embedding = generator.encode_text(query)
        results = retriever2.search(query_embedding, k=3)

        print(f"  ✓ 인덱스 로드 성공")
        print(f"  테스트 쿼리: '{query}'")
        print(f"  Top 3 결과:")
        for rank, result in enumerate(results, 1):
            print(
                f"    {rank}. {result['article_id']} ({result['article_title']}): {result['score']:.4f}"
            )

        print("\n" + "=" * 80)

    # 최종 요약
    print("✅ FAISS 인덱스 구축 완료!")
    print("=" * 80)
    print(f"  - 구축된 인덱스: {len(index_configs)}개")
    for config in index_configs:
        index_dir = f"data/indexes/faiss_{config['type'].lower()}"
        print(f"    • {config['name']}: {index_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()
