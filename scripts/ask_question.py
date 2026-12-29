#!/usr/bin/env python3
"""
FastAPI 서버에 직접 질문하는 스크립트

사용법:
    python scripts/ask_question.py
    python scripts/ask_question.py "휴학 신청 방법이 궁금합니다"
"""

import sys
import requests
import json
from datetime import datetime


def ask_question(query: str, server_url: str = "http://localhost:8001"):
    """
    FastAPI 서버에 질문하고 답변 받기

    Args:
        query: 질문 텍스트
        server_url: API 서버 URL
    """
    print("=" * 80)
    print(f"📝 질문: {query}")
    print("=" * 80)

    # API 요청
    endpoint = f"{server_url}/api/v1/query"
    payload = {
        "query": query,
        "output_format": "markdown",
        "max_articles": 5,
        "enable_validation": True,
    }

    print("\n⏳ 답변 생성 중... (최대 15초 소요)")
    start_time = datetime.now()

    try:
        response = requests.post(endpoint, json=payload, timeout=180)
        elapsed = (datetime.now() - start_time).total_seconds()

        if response.status_code == 200:
            result = response.json()

            print(f"\n✅ 응답 성공 (소요시간: {elapsed:.2f}초)")
            print("=" * 80)

            # 답변 출력
            print("\n💬 답변:")
            print("-" * 80)
            print(result.get("answer", "답변 없음"))
            print("-" * 80)

            # 질문 분류 정보
            if result.get("classification"):
                cls = result["classification"]
                print(
                    f"\n🏷️  질문 분류: {cls.get('query_type_name', 'N/A')} ({cls.get('confidence', 0):.2f})"
                )

            # 검색된 조문
            if result.get("retrieved_articles"):
                articles = result["retrieved_articles"]
                print(f"\n📚 검색된 조문: {len(articles)}개")
                for i, art in enumerate(articles[:3], 1):
                    print(
                        f"   {i}. {art['article_id']} - {art['article_title']} (점수: {art['score']:.3f})"
                    )

            # 성능 메트릭
            print(f"\n⚡ 성능:")
            print(f"   - 총 시간: {elapsed:.2f}초")

            if result.get("metrics"):
                metrics = result["metrics"]
                query_time = metrics.get("query_analysis_ms") or 0
                retrieval_time = metrics.get("retrieval_ms") or 0
                generation_time = metrics.get("generation_ms") or 0
                validation_time = metrics.get("validation_ms") or 0

                if query_time > 0:
                    print(f"   - 질문 분석: {query_time/1000:.2f}초")
                if retrieval_time > 0:
                    print(f"   - 검색: {retrieval_time/1000:.2f}초")
                if generation_time > 0:
                    print(f"   - 생성: {generation_time/1000:.2f}초")
                if validation_time > 0:
                    print(f"   - 검증: {validation_time/1000:.2f}초")

            # 전체 JSON 저장 (옵션)
            output_file = f"logs/query_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
            print(f"\n💾 전체 응답 저장: {output_file}")

        else:
            print(f"\n❌ 에러 (Status {response.status_code})")
            print(response.text)

    except requests.exceptions.Timeout:
        print("\n⏱️  타임아웃: 서버 응답이 너무 느립니다 (180초 초과)")
    except requests.exceptions.ConnectionError:
        print("\n🔌 연결 실패: 서버가 실행 중인지 확인하세요")
        print(f"   서버 URL: {server_url}")
    except Exception as e:
        print(f"\n❌ 예상치 못한 에러: {e}")

    print("\n" + "=" * 80)


def main():
    """메인 함수"""
    # 명령줄 인자로 질문 받기
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
    else:
        # 대화형 모드
        print("=" * 80)
        print("🎓 학칙 질의응답 시스템")
        print("=" * 80)
        print("\n💡 질문을 입력하세요 (종료: quit, exit, q)")
        print()

        while True:
            try:
                query = input("질문> ").strip()

                if query.lower() in ["quit", "exit", "q", ""]:
                    print("\n👋 종료합니다.")
                    break

                ask_question(query)
                print()

            except KeyboardInterrupt:
                print("\n\n👋 종료합니다.")
                break

        return

    # 단일 질문 모드
    ask_question(query)


if __name__ == "__main__":
    main()
