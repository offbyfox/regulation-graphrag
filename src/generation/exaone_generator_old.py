"""
EXAONE 4.0 32B 답변 생성기

Hugging Face Transformers 기반 EXAONE 4.0 32B 모델 통합.
- AWQ 4bit 양자화로 VRAM 절약 (~20GB)
- 하이브리드 추론 모드 지원 (비추론/추론)
- 학칙 특화 답변 생성
"""

from typing import List, Dict, Optional
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import logging


class ExaoneGenerator:
    """EXAONE 4.0 32B 기반 답변 생성기"""

    def __init__(
        self,
        model_name: str = "LGAI-EXAONE/EXAONE-4.0-32B-AWQ",
        device: str = "cuda:1",
        max_new_tokens: int = 384,
        temperature: float = 0.3,
        top_p: float = 0.9,
        use_reasoning: bool = False,
    ):
        """
        초기화

        Args:
            model_name: Hugging Face 모델 이름
            device: 디바이스 (cuda:1 = GPU 1)
            max_new_tokens: 최대 생성 토큰 수
            temperature: 생성 온도 (낮을수록 보수적)
            top_p: Nucleus sampling threshold
            use_reasoning: 추론 모드 사용 여부
        """
        self.model_name = model_name
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.use_reasoning = use_reasoning
        self.logger = logging.getLogger(__name__)

        # 모델 및 토크나이저 로드
        self._load_model()

    def _load_model(self):
        """모델 및 토크나이저 로드"""
        self.logger.info(f"Loading EXAONE 4.0 model: {self.model_name}")
        self.logger.info(f"Target device: {self.device}")

        # 토크나이저 로드
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name, trust_remote_code=True
        )

        # AWQ 양자화 모델 로드 (4bit)
        try:
            self.logger.info("Loading AWQ quantized model (4bit)...")

            # AWQ 모델은 별도의 quantization config 불필요
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                device_map=self.device,
                trust_remote_code=True,
                torch_dtype=torch.float16,
            )

            self.logger.info(
                f"✓ Model loaded successfully on {self.device} (~20GB VRAM)"
            )

        except Exception as e:
            self.logger.error(f"Failed to load AWQ model: {e}")
            self.logger.info("Falling back to 8bit quantization...")

            # 8bit 양자화 폴백
            quantization_config = BitsAndBytesConfig(
                load_in_8bit=True, llm_int8_enable_fp32_cpu_offload=False
            )

            self.model = AutoModelForCausalLM.from_pretrained(
                "LGAI-EXAONE/EXAONE-4.0-32B",
                device_map=self.device,
                quantization_config=quantization_config,
                trust_remote_code=True,
            )

            self.logger.info(f"✓ Model loaded with 8bit quantization (~35GB VRAM)")

        # 평가 모드
        self.model.eval()

    def generate(
        self,
        prompt: str,
        retrieved_articles: Optional[List[Dict]] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        max_new_tokens: Optional[int] = None,
    ) -> str:
        """
        답변 생성

        Args:
            prompt: 사용자 질문 + 컨텍스트 (프롬프트)
            retrieved_articles: 검색된 조문 리스트 (선택, 의도 분류시 None 가능)
            temperature: 생성 온도 (None이면 기본값 사용)
            top_p: Nucleus sampling (None이면 기본값 사용)
            max_new_tokens: 최대 토큰 수 (None이면 기본값 사용)

        Returns:
            생성된 답변 텍스트
        """
        # 파라미터 설정
        temp = temperature if temperature is not None else self.temperature
        top_p_val = top_p if top_p is not None else self.top_p
        max_tokens = (
            max_new_tokens if max_new_tokens is not None else self.max_new_tokens
        )

        # 토큰화
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        # 생성
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=temp,
                top_p=top_p_val,
                do_sample=True if temp > 0 else False,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        # 디코딩 (입력 프롬프트 제외)
        generated_ids = outputs[0][inputs["input_ids"].shape[1] :]
        response = self.tokenizer.decode(generated_ids, skip_special_tokens=True)

        return response.strip()

    def generate_with_reasoning(
        self, prompt: str, retrieved_articles: List[Dict]
    ) -> Dict[str, str]:
        """
        추론 모드로 답변 생성 (<think> 블록 포함)

        Args:
            prompt: 사용자 질문 + 컨텍스트
            retrieved_articles: 검색된 조문 리스트

        Returns:
            {"reasoning": "사고 과정", "answer": "최종 답변"}
        """
        # 추론 모드 프롬프트에 <think> 지시 추가
        reasoning_prompt = (
            prompt
            + "\n\n단계별로 생각하며 답변하세요. <think> 태그 안에 사고 과정을 작성하고, 최종 답변을 제공하세요."
        )

        # 추론 모드는 온도를 약간 높임
        response = self.generate(
            reasoning_prompt, retrieved_articles, temperature=0.6, top_p=0.95
        )

        # <think> 블록 파싱
        if "<think>" in response and "</think>" in response:
            think_start = response.find("<think>") + len("<think>")
            think_end = response.find("</think>")
            reasoning = response[think_start:think_end].strip()
            answer = response[think_end + len("</think>") :].strip()
        else:
            reasoning = ""
            answer = response

        return {"reasoning": reasoning, "answer": answer}

    def batch_generate(
        self, prompts: List[str], retrieved_articles_list: List[List[Dict]]
    ) -> List[str]:
        """
        배치 생성 (여러 질문을 한 번에 처리)

        Args:
            prompts: 프롬프트 리스트
            retrieved_articles_list: 각 질문별 검색 결과 리스트

        Returns:
            생성된 답변 리스트
        """
        responses = []

        for prompt, articles in zip(prompts, retrieved_articles_list):
            response = self.generate(prompt, articles)
            responses.append(response)

        return responses

    def get_model_info(self) -> Dict[str, any]:
        """모델 정보 반환"""
        return {
            "model_name": self.model_name,
            "device": self.device,
            "parameters": sum(p.numel() for p in self.model.parameters()),
            "dtype": next(self.model.parameters()).dtype,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_new_tokens": self.max_new_tokens,
            "use_reasoning": self.use_reasoning,
        }
