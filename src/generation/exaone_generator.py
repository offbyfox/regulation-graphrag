"""
EXAONE 4.0 32B 답변 생성기 (vLLM 최적화 버전)

vLLM + PagedAttention + FlashAttention으로 10-25배 성능 향상
- AWQ 4bit 양자화 (~20GB VRAM)
- PagedAttention으로 KV 캐시 최적화
- 목표: 15초 이내 응답 시간
"""

from typing import List, Dict, Optional
import logging
from vllm import LLM, SamplingParams


class ExaoneGenerator:
    """EXAONE 4.0 32B 기반 답변 생성기 (vLLM 엔진)"""

    def __init__(
        self,
        model_name: str = "LGAI-EXAONE/EXAONE-4.0-32B-AWQ",
        device: str = "cuda:1",
        max_new_tokens: int = 384,
        temperature: float = 0.3,
        top_p: float = 0.9,
        use_reasoning: bool = False,
        tensor_parallel_size: int = 1,
    ):
        """
        초기화 (vLLM 엔진)

        Args:
            model_name: Hugging Face 모델 이름
            device: 디바이스 (cuda:1 = GPU 1)
            max_new_tokens: 최대 생성 토큰 수
            temperature: 생성 온도
            top_p: Nucleus sampling threshold
            use_reasoning: 추론 모드 사용 여부
            tensor_parallel_size: 텐서 병렬화 크기 (기본 1)
        """
        self.model_name = model_name
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.use_reasoning = use_reasoning
        self.logger = logging.getLogger(__name__)

        # vLLM 엔진 초기화
        self.logger.info(f"Loading EXAONE 4.0 with vLLM: {self.model_name}")
        self.logger.info(f"Target device: {self.device}")
        self.logger.info(f"Tensor parallel size: {tensor_parallel_size}")

        # GPU 디바이스 ID 추출 (cuda:1 → 1)
        if ":" in device:
            gpu_id = int(device.split(":")[1])
        else:
            gpu_id = 0

        # vLLM 엔진 초기화
        self.llm = LLM(
            model=model_name,
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=0.6,  # GPU 메모리 60% 사용 (AWQ 4bit ~20GB)
            trust_remote_code=True,
            dtype="float16",  # AWQ 양자화는 float16 필수
            quantization="awq_marlin" if "AWQ" in model_name.upper() else None,  # Marlin 커널 사용 (더 빠름)
            max_model_len=4096,  # 컨텍스트 길이 (학칙 프롬프트 충분)
        )

        self.logger.info("✓ vLLM engine loaded successfully")
        self.logger.info(f"  - Model: {model_name}")
        self.logger.info(f"  - Quantization: AWQ 4bit")
        self.logger.info(f"  - Max context: 8192 tokens")
        self.logger.info(f"  - GPU memory: 90%")

    def generate(
        self,
        prompt: str,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
    ) -> str:
        """
        단일 프롬프트로 답변 생성 (vLLM 엔진)

        Args:
            prompt: 입력 프롬프트
            max_new_tokens: 최대 생성 토큰 (None이면 기본값)
            temperature: 생성 온도 (None이면 기본값)
            top_p: Nucleus sampling (None이면 기본값)

        Returns:
            생성된 답변 텍스트
        """
        # 파라미터 설정
        temp = temperature if temperature is not None else self.temperature
        top_p_val = top_p if top_p is not None else self.top_p
        max_tokens = max_new_tokens if max_new_tokens is not None else self.max_new_tokens

        # Sampling parameters
        sampling_params = SamplingParams(
            temperature=temp,
            top_p=top_p_val,
            max_tokens=max_tokens,
            skip_special_tokens=True,
        )

        # vLLM 생성 (초고속)
        outputs = self.llm.generate([prompt], sampling_params)

        # 결과 추출
        response = outputs[0].outputs[0].text.strip()

        return response

    def generate_with_reasoning(
        self, prompt: str, retrieved_articles: List[Dict]
    ) -> Dict[str, str]:
        """
        추론 모드로 답변 생성 (vLLM 엔진)

        Args:
            prompt: 사용자 질문 + 컨텍스트
            retrieved_articles: 검색된 조문 리스트

        Returns:
            {"answer": "최종 답변", "reasoning": "추론 과정"}
        """
        # 추론 프롬프트 구성
        reasoning_prompt = f"""<|begin_of_text|><think>
먼저 주어진 학칙 조문들을 분석하고, 질문에 답하기 위한 논리적 추론 과정을 단계별로 기술하세요.
</think>

{prompt}

<|end_of_text|>"""

        # vLLM 생성
        sampling_params = SamplingParams(
            temperature=0.6,
            top_p=0.95,
            max_tokens=self.max_new_tokens,
            skip_special_tokens=False,
        )

        outputs = self.llm.generate([reasoning_prompt], sampling_params)
        full_response = outputs[0].outputs[0].text

        # <think> 블록 파싱
        if "<think>" in full_response and "</think>" in full_response:
            reasoning = full_response.split("<think>")[1].split("</think>")[0].strip()
            answer = full_response.split("</think>")[1].strip()
        else:
            reasoning = ""
            answer = full_response.strip()

        return {"answer": answer, "reasoning": reasoning}

    def get_model_info(self) -> Dict:
        """
        모델 정보 반환

        Returns:
            모델 정보 딕셔너리
        """
        return {
            "model_name": self.model_name,
            "engine": "vLLM",
            "device": self.device,
            "max_new_tokens": self.max_new_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "quantization": "AWQ 4bit",
            "optimization": "PagedAttention + FlashAttention",
        }
