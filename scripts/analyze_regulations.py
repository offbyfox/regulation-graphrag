"""
학칙 원본 데이터 구조 분석 스크립트
- 조문 수 파악
- 장/절 구조 분석
- 주요 통계 출력
"""

import re
from pathlib import Path

# 파일 경로
RAW_DATA_PATH = Path(__file__).parent.parent / "data" / "raw" / "sample_regulations.txt"

def analyze_regulations():
    """학칙 데이터 구조 분석"""

    with open(RAW_DATA_PATH, 'r', encoding='utf-8') as f:
        content = f.read()

    # 조문 패턴 (제1조, 제2조 등)
    article_pattern = r'제(\d+)조'
    articles = re.findall(article_pattern, content)
    article_numbers = sorted(set(int(a) for a in articles))

    # 장 패턴
    chapter_pattern = r'제(\d+)장'
    chapters = re.findall(chapter_pattern, content)
    chapter_numbers = sorted(set(int(c) for c in chapters))

    # 절 패턴
    section_pattern = r'제(\d+)절'
    sections = re.findall(section_pattern, content)
    section_numbers = sorted(set(int(s) for s in sections))

    # 항 패턴 (① ②)
    clause_pattern = r'[①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳]'
    clauses = re.findall(clause_pattern, content)

    # 통계 출력
    print("=" * 60)
    print("학칙 데이터 구조 분석 결과")
    print("=" * 60)

    print(f"\n📊 기본 정보:")
    print(f"  - 전체 줄 수: {len(content.splitlines()):,}줄")
    print(f"  - 전체 문자 수: {len(content):,}자")

    print(f"\n📋 구조 정보:")
    print(f"  - 총 장 수: {len(chapter_numbers)}개")
    print(f"    범위: 제{min(chapter_numbers)}장 ~ 제{max(chapter_numbers)}장")

    print(f"  - 총 절 수: {len(section_numbers)}개")
    if section_numbers:
        print(f"    범위: 제{min(section_numbers)}절 ~ 제{max(section_numbers)}절")

    print(f"  - 총 조문 수: {len(article_numbers)}개")
    print(f"    범위: 제{min(article_numbers)}조 ~ 제{max(article_numbers)}조")

    print(f"  - 총 항 개수: {len(clauses)}개")

    # 빠진 조문 확인
    missing_articles = []
    for i in range(min(article_numbers), max(article_numbers) + 1):
        if i not in article_numbers:
            missing_articles.append(i)

    if missing_articles:
        print(f"\n⚠️  빠진 조문: {len(missing_articles)}개")
        if len(missing_articles) <= 10:
            print(f"    {', '.join([f'제{a}조' for a in missing_articles])}")

    # 샘플 조문 출력
    print(f"\n📄 샘플 조문 (제1조):")
    sample_match = re.search(r'(제1조.*?)(?=제2조|\Z)', content, re.DOTALL)
    if sample_match:
        sample = sample_match.group(1).strip()
        lines = sample.split('\n')[:5]  # 처음 5줄만
        for line in lines:
            print(f"    {line}")
        if len(sample.split('\n')) > 5:
            print("    ...")

    print("\n" + "=" * 60)
    print("분석 완료!")
    print("=" * 60)

    return {
        'total_lines': len(content.splitlines()),
        'total_chars': len(content),
        'chapters': chapter_numbers,
        'sections': section_numbers,
        'articles': article_numbers,
        'clauses_count': len(clauses),
        'missing_articles': missing_articles
    }

if __name__ == "__main__":
    result = analyze_regulations()
