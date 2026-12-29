"""
전처리 파이프라인 실행 및 articles.json 생성
"""

import sys
import json
from pathlib import Path

# 프로젝트 루트를 Python 경로에 추가
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.data_processing.article_parser import ArticleParser
from src.data_processing.metadata_extractor import MetadataExtractor


def main():
    print("=" * 70)
    print("전처리 파이프라인 실행")
    print("=" * 70)

    # 1. 조문 파싱
    print("\n📂 Step 1: 조문 파싱...")
    parser = ArticleParser()
    articles = parser.parse_file("data/raw/sample_regulations.txt")
    print(f"  ✓ 파싱 완료: {len(articles)}개 조문")

    # 2. 딕셔너리 변환
    print("\n📝 Step 2: 딕셔너리 변환...")
    extractor = MetadataExtractor()
    article_dicts = [extractor.extract_article_dict(article) for article in articles]
    print(f"  ✓ 변환 완료: {len(article_dicts)}개 조문")

    # 3. 메타데이터 추출
    print("\n🔍 Step 3: 메타데이터 추출...")
    enriched_articles = extractor.enrich_articles(article_dicts)
    print(f"  ✓ 추출 완료: {len(enriched_articles)}개 조문")

    # 4. JSON 파일 저장
    output_path = "data/processed/articles.json"
    print(f"\n💾 Step 4: JSON 파일 저장 ({output_path})...")

    # processed 디렉토리가 없으면 생성
    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)

    # JSON 저장
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(enriched_articles, f, ensure_ascii=False, indent=2)

    file_size = Path(output_path).stat().st_size
    print(f"  ✓ 저장 완료: {file_size:,} bytes")

    # 5. 검증
    print(f"\n✅ Step 5: 검증...")
    with open(output_path, "r", encoding="utf-8") as f:
        loaded_articles = json.load(f)

    print(f"  ✓ 로드 완료: {len(loaded_articles)}개 조문")
    print(f"  ✓ 첫 번째 조문 필드:")
    for key in loaded_articles[0].keys():
        print(f"      - {key}")

    print(f"\n" + "=" * 70)
    print(f"✅ 전처리 파이프라인 완료!")
    print(f"   출력 파일: {output_path}")
    print(f"   조문 수: {len(loaded_articles)}개")
    print("=" * 70)


if __name__ == "__main__":
    main()
