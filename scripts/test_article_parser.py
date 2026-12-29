"""
조문 파서 테스트 스크립트
- article_parser.py 동작 검증
- 파싱 결과 샘플 출력
"""

import sys
from pathlib import Path

# src 경로 추가
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_processing.article_parser import ArticleParser


def test_parser():
    """파서 테스트"""
    
    # 파일 경로
    data_path = Path(__file__).parent.parent / "data" / "raw" / "sample_regulations.txt"
    
    print("=" * 70)
    print("조문 파싱 테스트 시작")
    print("=" * 70)
    
    # 파서 생성
    parser = ArticleParser()
    
    # 파싱 실행
    print(f"\n📂 파일 로딩: {data_path.name}")
    articles = parser.parse_file(str(data_path))
    
    # 통계 출력
    stats = parser.get_statistics()
    print(f"\n📊 파싱 통계:")
    print(f"  - 총 장 수: {stats['total_chapters']}개")
    print(f"  - 총 절 수: {stats['total_sections']}개")
    print(f"  - 총 조문 수: {stats['total_articles']}개")
    print(f"  - 총 항 수: {stats['total_clauses']}개")
    print(f"  - 항이 있는 조문: {stats['articles_with_clauses']}개")
    print(f"  - 개정 날짜가 있는 조문: {stats['articles_with_amendments']}개")
    print(f"  - 평균 항 수/조문: {stats['avg_clauses_per_article']:.2f}개")
    
    # 샘플 조문 출력 (처음 3개)
    print(f"\n📄 샘플 조문 (처음 3개):")
    print("-" * 70)
    
    for i, article in enumerate(articles[:3], 1):
        print(f"\n[{i}] {article.article_id} ({article.article_title})")
        print(f"    장: {article.chapter or '없음'}")
        print(f"    절: {article.section or '없음'}")
        print(f"    항 수: {len(article.clauses)}개")
        
        if article.amendment_dates:
            print(f"    개정: {', '.join(article.amendment_dates)}")
        
        # 첫 번째 항만 출력
        if article.clauses:
            first_clause = article.clauses[0]
            clause_text = first_clause['text'][:100]  # 처음 100자만
            print(f"    ① {clause_text}{'...' if len(first_clause['text']) > 100 else ''}")
    
    # 항이 많은 조문 찾기
    print(f"\n📋 항이 가장 많은 조문 Top 3:")
    print("-" * 70)
    
    sorted_articles = sorted(articles, key=lambda a: len(a.clauses), reverse=True)
    for i, article in enumerate(sorted_articles[:3], 1):
        print(f"  {i}. {article.article_id} ({article.article_title}): {len(article.clauses)}개 항")
    
    # 장별 조문 수
    print(f"\n📚 장별 조문 수:")
    print("-" * 70)
    
    chapter_counts = {}
    for article in articles:
        chapter = article.chapter or '장 정보 없음'
        chapter_counts[chapter] = chapter_counts.get(chapter, 0) + 1
    
    for chapter, count in sorted(chapter_counts.items()):
        print(f"  {chapter}: {count}개 조문")
    
    print("\n" + "=" * 70)
    print("파싱 테스트 완료!")
    print("=" * 70)
    
    return articles, stats


if __name__ == "__main__":
    articles, stats = test_parser()
