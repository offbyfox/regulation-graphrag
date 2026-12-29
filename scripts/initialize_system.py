#!/usr/bin/env python3
"""
학칙 RAG 시스템 초기화 스크립트

클론 후 첫 실행시 모든 데이터 생성:
1. 학칙 파싱 (articles.json)
2. 임베딩 생성 (BGE-M3)
3. FAISS 인덱스 구축
4. Neo4j 그래프 구축
"""
import sys
import os
from pathlib import Path
import logging
import time

# 프로젝트 루트 추가
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.data_processing.text_processor import TextProcessor
from src.data_processing.article_parser import ArticleParser
from src.data_processing.metadata_extractor import MetadataExtractor
from src.retrieval.embedding_generator import EmbeddingGenerator
from src.retrieval.faiss_retriever import FAISSRetriever
from src.knowledge_graph.neo4j_connector import Neo4jConnector
from src.knowledge_graph.graph_builder import GraphBuilder

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def step1_parse_regulations():
    """Step 1: 학칙 텍스트 파싱"""
    logger.info("=" * 80)
    logger.info("STEP 1: 학칙 파싱 시작")
    logger.info("=" * 80)

    raw_file = project_root / "data/raw/sample_regulations.txt"
    output_file = project_root / "data/processed/articles.json"

    if not raw_file.exists():
        raise FileNotFoundError(f"원본 학칙 파일이 없습니다: {raw_file}")

    # 텍스트 정규화
    logger.info(f"📖 원본 파일 읽기: {raw_file}")
    with open(raw_file, 'r', encoding='utf-8') as f:
        raw_text = f.read()

    processor = TextProcessor()
    normalized_text = processor.clean_text(raw_text)
    logger.info(f"✅ 텍스트 정규화 완료 ({len(normalized_text)} 글자)")

    # 조문 파싱
    parser = ArticleParser()
    parser.parse_file(raw_file)
    articles = parser.articles
    logger.info(f"✅ 조문 파싱 완료 (총 {len(articles)}개)")

    # 메타데이터 추출
    extractor = MetadataExtractor()
    articles_dict = [article.to_dict() for article in articles]
    articles_with_metadata = extractor.enrich_articles(articles_dict)
    logger.info(f"✅ 메타데이터 추출 완료")

    # JSON 저장
    import json
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(articles_with_metadata, f, ensure_ascii=False, indent=2)
    logger.info(f"✅ JSON 저장 완료: {output_file}")

    return articles_with_metadata


def step2_generate_embeddings(articles):
    """Step 2: 임베딩 생성"""
    logger.info("=" * 80)
    logger.info("STEP 2: 임베딩 생성 시작")
    logger.info("=" * 80)

    output_file = project_root / "data/embeddings/articles_bge_m3.npz"
    output_file.parent.mkdir(parents=True, exist_ok=True)

    generator = EmbeddingGenerator(device="cuda:0")
    logger.info(f"🚀 GPU 0에서 BGE-M3 로드 완료")

    # 임베딩 생성
    embedding_dict = generator.generate_article_embeddings(articles)
    logger.info(f"✅ 임베딩 생성 완료 ({len(embedding_dict)}개)")

    # 저장
    generator.save_embeddings(embedding_dict, output_file)
    logger.info(f"✅ 임베딩 저장 완료: {output_file}")

    return embedding_dict


def step3_build_faiss_index(embedding_dict, articles):
    """Step 3: FAISS 인덱스 구축"""
    logger.info("=" * 80)
    logger.info("STEP 3: FAISS 인덱스 구축 시작")
    logger.info("=" * 80)

    # Flat 인덱스
    flat_dir = project_root / "data/indexes/faiss_flat"
    flat_dir.mkdir(parents=True, exist_ok=True)

    retriever_flat = FAISSRetriever(index_type="Flat", use_gpu=True, gpu_id=0)
    retriever_flat.build_index(embedding_dict, articles)
    retriever_flat.save_index(flat_dir)
    logger.info(f"✅ Flat 인덱스 저장 완료: {flat_dir}")

    # IVFFlat 인덱스
    ivf_dir = project_root / "data/indexes/faiss_ivfflat"
    ivf_dir.mkdir(parents=True, exist_ok=True)

    retriever_ivf = FAISSRetriever(
        index_type="IVFFlat",
        use_gpu=True,
        gpu_id=0,
        nlist=16  # 작은 데이터셋용
    )
    retriever_ivf.build_index(embedding_dict, articles)
    retriever_ivf.save_index(ivf_dir)
    logger.info(f"✅ IVFFlat 인덱스 저장 완료: {ivf_dir}")


def step4_build_graph(articles):
    """Step 4: Neo4j 지식그래프 구축"""
    logger.info("=" * 80)
    logger.info("STEP 4: Neo4j 그래프 구축 시작")
    logger.info("=" * 80)

    # Neo4j 연결 대기 (최대 30초)
    max_retries = 6
    for i in range(max_retries):
        try:
            connector = Neo4jConnector(
                uri="bolt://localhost:7687",
                user="neo4j",
                password="hakchick_password"
            )
            connector.connect()
            logger.info(f"✅ Neo4j 연결 성공")
            break
        except Exception as e:
            if i < max_retries - 1:
                logger.warning(f"⚠️ Neo4j 연결 대기 중... ({i+1}/{max_retries})")
                time.sleep(5)
            else:
                raise Exception(f"Neo4j 연결 실패: {e}")

    # 그래프 구축
    builder = GraphBuilder(connector)

    # 기존 데이터 삭제
    logger.info("🗑️ 기존 그래프 데이터 삭제 중...")
    connector.execute_query("MATCH (n) DETACH DELETE n")

    # 그래프 구축 (한번에 실행)
    logger.info("📊 그래프 구축 중...")
    counts = builder.build_graph(articles)

    # 통계
    stats = builder.get_graph_statistics()
    logger.info(f"✅ 그래프 구축 완료:")
    logger.info(f"   - 총 노드: {stats['total_nodes']}개")
    logger.info(f"   - 총 관계: {stats['total_relationships']}개")
    logger.info(f"   - Article: {stats['articles']}개")
    logger.info(f"   - Chapter: {stats['chapters']}개")
    logger.info(f"   - Section: {stats['sections']}개")

    connector.close()


def main():
    """메인 초기화 프로세스"""
    start_time = time.time()

    logger.info("")
    logger.info("╔" + "═" * 78 + "╗")
    logger.info("║" + " " * 20 + "학칙 RAG 시스템 초기화" + " " * 22 + "║")
    logger.info("╚" + "═" * 78 + "╝")
    logger.info("")

    try:
        # Step 1: 학칙 파싱
        articles = step1_parse_regulations()

        # Step 2: 임베딩 생성
        embedding_dict = step2_generate_embeddings(articles)

        # Step 3: FAISS 인덱스 구축
        step3_build_faiss_index(embedding_dict, articles)

        # Step 4: Neo4j 그래프 구축
        step4_build_graph(articles)

        elapsed = time.time() - start_time
        logger.info("")
        logger.info("=" * 80)
        logger.info(f"✅ 초기화 완료! (소요 시간: {elapsed:.1f}초)")
        logger.info("=" * 80)
        logger.info("")
        logger.info("🚀 이제 FastAPI 서버를 시작할 수 있습니다:")
        logger.info("   python -m uvicorn src.api.main:app --host 0.0.0.0 --port 8001")
        logger.info("")

    except Exception as e:
        logger.error(f"❌ 초기화 실패: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
