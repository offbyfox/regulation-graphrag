"""
FastAPI 서버 테스트
"""
import requests
import json
import time

BASE_URL = "http://localhost:8001"

def test_health():
    """헬스체크 테스트"""
    print("\n" + "="*80)
    print("[1] Health Check 테스트")
    print("="*80)
    
    try:
        response = requests.get(f"{BASE_URL}/api/v1/health", timeout=10)
        print(f"Status Code: {response.status_code}")
        print(f"Response: {json.dumps(response.json(), indent=2, ensure_ascii=False)}")
        return response.status_code == 200
    except Exception as e:
        print(f"❌ Health check failed: {e}")
        return False


def test_query():
    """질의응답 테스트"""
    print("\n" + "="*80)
    print("[2] Query 테스트")
    print("="*80)
    
    payload = {
        "query": "휴학 신청 방법이 궁금합니다",
        "output_format": "markdown",
        "max_articles": 5,
        "enable_validation": True
    }
    
    try:
        print(f"Request: {json.dumps(payload, indent=2, ensure_ascii=False)}")
        print("\n요청 전송 중...")
        
        start_time = time.time()
        response = requests.post(
            f"{BASE_URL}/api/v1/query",
            json=payload,
            timeout=60
        )
        elapsed = time.time() - start_time
        
        print(f"\nStatus Code: {response.status_code}")
        print(f"응답 시간: {elapsed:.2f}초")
        
        if response.status_code == 200:
            result = response.json()
            print(f"\n성공: {result.get('success')}")
            print(f"질문: {result.get('query')}")
            print(f"\n답변 (처음 500자):\n{result.get('answer', '')[:500]}...")
            
            if result.get('classification'):
                print(f"\n분류:")
                print(f"  - 타입: {result['classification'].get('query_type')}")
                print(f"  - 신뢰도: {result['classification'].get('confidence'):.2f}")
            
            # 성능 메트릭 (실제 측정 시간 사용)
            print(f"\n메트릭:")
            print(f"  - 총 시간: {elapsed:.2f}초")

            if result.get('metrics'):
                metrics = result['metrics']
                query_time = metrics.get('query_analysis_ms') or 0
                retrieval_time = metrics.get('retrieval_ms') or 0
                generation_time = metrics.get('generation_ms') or 0
                validation_time = metrics.get('validation_ms') or 0

                if query_time > 0:
                    print(f"  - 질문 분석: {query_time/1000:.2f}초")
                if retrieval_time > 0:
                    print(f"  - 검색: {retrieval_time/1000:.2f}초")
                if generation_time > 0:
                    print(f"  - 생성: {generation_time/1000:.2f}초")
                if validation_time > 0:
                    print(f"  - 검증: {validation_time/1000:.2f}초")
            
            return True
        else:
            print(f"❌ Query failed: {response.text}")
            return False
            
    except Exception as e:
        print(f"❌ Query test failed: {e}")
        return False


def main():
    """메인 테스트 실행"""
    print("\n" + "="*80)
    print("FastAPI 서버 테스트")
    print("="*80)
    print(f"서버 URL: {BASE_URL}")
    
    # 서버 연결 확인
    print("\n서버 연결 확인 중...")
    try:
        response = requests.get(f"{BASE_URL}/api/v1/", timeout=5)
        if response.status_code == 200:
            print("✓ 서버 연결 성공")
        else:
            print(f"❌ 서버 응답 이상: {response.status_code}")
            return
    except Exception as e:
        print(f"❌ 서버 연결 실패: {e}")
        print("\n서버가 실행 중인지 확인하세요:")
        print("  cd <프로젝트 폴더>")
        print("  python -m uvicorn src.api.main:app --host 0.0.0.0 --port 8001")
        return
    
    # 테스트 실행
    results = []
    
    # 1. Health Check
    results.append(("Health Check", test_health()))
    
    # 2. Query Test
    results.append(("Query Test", test_query()))
    
    # 결과 요약
    print("\n" + "="*80)
    print("테스트 결과 요약")
    print("="*80)
    for test_name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{test_name}: {status}")
    
    total = len(results)
    passed = sum(1 for _, p in results if p)
    print(f"\n총 {total}개 테스트 중 {passed}개 통과 ({passed/total*100:.1f}%)")


if __name__ == "__main__":
    main()
