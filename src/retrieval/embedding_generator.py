"""
임베딩 생성기 (BGE-M3)

BGE-M3 모델을 사용하여 학칙 조문의 임베딩 벡터를 생성합니다.
- 모델: BAAI/bge-m3 (한국어 특화)
- 차원: 1024
- GPU 가속 지원
"""

import torch
from typing import List, Dict, Optional, Union
from pathlib import Path
import numpy as np
import json
from tqdm import tqdm
import logging
from transformers import AutoTokenizer, AutoModel


class EmbeddingGenerator:
    """BGE-M3 기반 임베딩 생성기"""

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        device: Optional[str] = None,
        max_length: int = 512,
        batch_size: int = 32,
    ):
        """
        초기화

        Args:
            model_name: Hugging Face 모델 이름
            device: 디바이스 (None이면 자동 감지)
            max_length: 최대 토큰 길이
            batch_size: 배치 크기
        """
        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = batch_size
        self.logger = logging.getLogger(__name__)

        # 디바이스 설정
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.logger.info(f"Using device: {self.device}")

        # 모델 및 토크나이저 로드
        self.logger.info(f"Loading model: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()
        self.logger.info("Model loaded successfully")

    def encode_text(self, text: str) -> np.ndarray:
        """
        단일 텍스트를 임베딩으로 변환

        Args:
            text: 입력 텍스트

        Returns:
            임베딩 벡터 (1024차원)
        """
        with torch.no_grad():
            # 토크나이징
            inputs = self.tokenizer(
                text,
                max_length=self.max_length,
                padding=True,
                truncation=True,
                return_tensors="pt",
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            # 임베딩 생성
            outputs = self.model(**inputs)

            # CLS 토큰의 임베딩 사용 (평균 풀링 대신)
            embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()

            return embeddings[0]

    def encode_batch(self, texts: List[str]) -> np.ndarray:
        """
        배치 텍스트를 임베딩으로 변환

        Args:
            texts: 입력 텍스트 리스트

        Returns:
            임베딩 행렬 (N x 1024)
        """
        all_embeddings = []

        with torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                batch_texts = texts[i : i + self.batch_size]

                # 토크나이징
                inputs = self.tokenizer(
                    batch_texts,
                    max_length=self.max_length,
                    padding=True,
                    truncation=True,
                    return_tensors="pt",
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}

                # 임베딩 생성
                outputs = self.model(**inputs)

                # CLS 토큰의 임베딩 사용
                embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
                all_embeddings.append(embeddings)

        return np.vstack(all_embeddings)

    def generate_article_embeddings(
        self, articles: List[Dict], use_title: bool = True, use_content: bool = True
    ) -> Dict[str, np.ndarray]:
        """
        조문 리스트의 임베딩 생성

        Args:
            articles: 조문 딕셔너리 리스트
            use_title: 제목 포함 여부
            use_content: 내용 포함 여부

        Returns:
            {article_id: embedding} 딕셔너리
        """
        self.logger.info(f"Generating embeddings for {len(articles)} articles...")

        # 텍스트 준비
        texts = []
        article_ids = []

        for article in articles:
            text_parts = []

            if use_title and article.get("article_title"):
                text_parts.append(article["article_title"])

            if use_content and article.get("content"):
                text_parts.append(article["content"])

            text = " ".join(text_parts)
            texts.append(text)
            article_ids.append(article["article_id"])

        # 배치 임베딩 생성
        embeddings = []
        for i in tqdm(
            range(0, len(texts), self.batch_size), desc="Generating embeddings"
        ):
            batch_texts = texts[i : i + self.batch_size]
            batch_embeddings = self.encode_batch(batch_texts)
            embeddings.append(batch_embeddings)

        all_embeddings = np.vstack(embeddings)

        # 딕셔너리로 변환
        embedding_dict = {
            article_id: embedding
            for article_id, embedding in zip(article_ids, all_embeddings)
        }

        self.logger.info(f"Generated {len(embedding_dict)} embeddings")
        return embedding_dict

    def save_embeddings(
        self, embeddings: Dict[str, np.ndarray], output_path: Union[str, Path]
    ):
        """
        임베딩을 파일로 저장

        Args:
            embeddings: {article_id: embedding} 딕셔너리
            output_path: 출력 파일 경로 (.npz)
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # article_id 리스트와 임베딩 행렬 분리
        article_ids = list(embeddings.keys())
        embedding_matrix = np.array([embeddings[aid] for aid in article_ids])

        # .npz 형식으로 저장
        np.savez_compressed(
            output_path, article_ids=article_ids, embeddings=embedding_matrix
        )

        self.logger.info(f"Embeddings saved to {output_path}")
        self.logger.info(f"  - Articles: {len(article_ids)}")
        self.logger.info(f"  - Shape: {embedding_matrix.shape}")
        self.logger.info(f"  - Size: {output_path.stat().st_size / 1024 / 1024:.2f} MB")

    def load_embeddings(
        self, input_path: Union[str, Path]
    ) -> Dict[str, np.ndarray]:
        """
        파일에서 임베딩 로드

        Args:
            input_path: 입력 파일 경로 (.npz)

        Returns:
            {article_id: embedding} 딕셔너리
        """
        input_path = Path(input_path)

        data = np.load(input_path, allow_pickle=True)
        article_ids = data["article_ids"]
        embedding_matrix = data["embeddings"]

        embeddings = {
            str(aid): emb for aid, emb in zip(article_ids, embedding_matrix)
        }

        self.logger.info(f"Embeddings loaded from {input_path}")
        self.logger.info(f"  - Articles: {len(embeddings)}")
        self.logger.info(f"  - Dimension: {embedding_matrix.shape[1]}")

        return embeddings

    def compute_similarity(
        self, query_embedding: np.ndarray, doc_embeddings: np.ndarray
    ) -> np.ndarray:
        """
        코사인 유사도 계산

        Args:
            query_embedding: 쿼리 임베딩 (1024,)
            doc_embeddings: 문서 임베딩 행렬 (N x 1024)

        Returns:
            유사도 벡터 (N,)
        """
        # 정규화
        query_norm = query_embedding / np.linalg.norm(query_embedding)
        doc_norms = doc_embeddings / np.linalg.norm(
            doc_embeddings, axis=1, keepdims=True
        )

        # 코사인 유사도
        similarities = np.dot(doc_norms, query_norm)

        return similarities

    def get_model_info(self) -> Dict:
        """
        모델 정보 반환

        Returns:
            모델 정보 딕셔너리
        """
        return {
            "model_name": self.model_name,
            "device": self.device,
            "max_length": self.max_length,
            "batch_size": self.batch_size,
            "embedding_dim": self.model.config.hidden_size,
        }
