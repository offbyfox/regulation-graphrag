"""
FAISS 검색기

FAISS 인덱스를 사용한 고속 벡터 검색 시스템.
- GPU 가속 지원
- Top-K 검색
- 배치 검색
"""

import faiss
import numpy as np
from typing import List, Dict, Tuple, Optional, Union
from pathlib import Path
import json
import logging


class FAISSRetriever:
    """FAISS 기반 벡터 검색기"""

    def __init__(
        self,
        dimension: int = 1024,
        index_type: str = "IVFFlat",
        nlist: int = 10,
        use_gpu: bool = True,
        gpu_id: int = 0,
    ):
        """
        초기화

        Args:
            dimension: 임베딩 차원
            index_type: 인덱스 타입 ("Flat", "IVFFlat", "IVFPQ")
            nlist: IVF 클러스터 수 (IVFFlat/IVFPQ 전용)
            use_gpu: GPU 사용 여부
            gpu_id: GPU ID
        """
        self.dimension = dimension
        self.index_type = index_type
        self.nlist = nlist
        self.use_gpu = use_gpu and faiss.get_num_gpus() > 0
        self.gpu_id = gpu_id
        self.logger = logging.getLogger(__name__)

        # 인덱스 초기화
        self.index = None
        self.article_ids = []
        self.articles_data = {}

        self.logger.info(f"FAISS Retriever initialized")
        self.logger.info(f"  - Dimension: {dimension}")
        self.logger.info(f"  - Index type: {index_type}")
        self.logger.info(f"  - Use GPU: {self.use_gpu}")
        if self.use_gpu:
            self.logger.info(f"  - GPU ID: {gpu_id}")
            self.logger.info(f"  - GPUs available: {faiss.get_num_gpus()}")

    def _create_index(self) -> faiss.Index:
        """
        FAISS 인덱스 생성

        Returns:
            FAISS 인덱스
        """
        if self.index_type == "Flat":
            # 정확한 검색 (가장 느림, 가장 정확)
            index = faiss.IndexFlatIP(self.dimension)  # Inner Product (코사인 유사도)

        elif self.index_type == "IVFFlat":
            # IVF + Flat (중간 속도, 높은 정확도)
            quantizer = faiss.IndexFlatIP(self.dimension)
            index = faiss.IndexIVFFlat(
                quantizer, self.dimension, self.nlist, faiss.METRIC_INNER_PRODUCT
            )

        elif self.index_type == "IVFPQ":
            # IVF + PQ (가장 빠름, 압축)
            quantizer = faiss.IndexFlatIP(self.dimension)
            index = faiss.IndexIVFPQ(
                quantizer, self.dimension, self.nlist, 64, 8
            )  # 64 sub-vectors, 8 bits

        else:
            raise ValueError(f"Unknown index type: {self.index_type}")

        # GPU로 이동
        if self.use_gpu:
            res = faiss.StandardGpuResources()
            index = faiss.index_cpu_to_gpu(res, self.gpu_id, index)

        return index

    def build_index(
        self, embeddings: Dict[str, np.ndarray], articles: Optional[List[Dict]] = None
    ):
        """
        임베딩으로부터 FAISS 인덱스 구축

        Args:
            embeddings: {article_id: embedding} 딕셔너리
            articles: 조문 메타데이터 리스트 (선택)
        """
        self.logger.info("Building FAISS index...")

        # article_id 리스트 생성
        self.article_ids = list(embeddings.keys())

        # 임베딩 행렬 생성
        embedding_matrix = np.array([embeddings[aid] for aid in self.article_ids])

        # L2 정규화 (코사인 유사도를 위해)
        faiss.normalize_L2(embedding_matrix)

        # 인덱스 생성
        self.index = self._create_index()

        # 학습 필요한 경우 (IVF 계열)
        if self.index_type in ["IVFFlat", "IVFPQ"]:
            if self.use_gpu:
                # GPU 인덱스를 CPU로 이동하여 학습
                index_cpu = faiss.index_gpu_to_cpu(self.index)
                index_cpu.train(embedding_matrix)
                self.index = faiss.index_cpu_to_gpu(
                    faiss.StandardGpuResources(), self.gpu_id, index_cpu
                )
            else:
                self.index.train(embedding_matrix)

        # 벡터 추가
        self.index.add(embedding_matrix)

        # 조문 데이터 저장
        if articles:
            self.articles_data = {a["article_id"]: a for a in articles}

        self.logger.info(f"Index built successfully")
        self.logger.info(f"  - Total vectors: {self.index.ntotal}")
        self.logger.info(f"  - Is trained: {self.index.is_trained}")

    def search(
        self, query_embedding: np.ndarray, k: int = 5, return_scores: bool = True
    ) -> List[Dict]:
        """
        단일 쿼리 검색

        Args:
            query_embedding: 쿼리 임베딩 (1024,)
            k: 반환할 결과 수
            return_scores: 유사도 점수 포함 여부

        Returns:
            검색 결과 리스트
        """
        if self.index is None:
            raise ValueError("Index not built. Call build_index() first.")

        # L2 정규화
        query_embedding = query_embedding.reshape(1, -1)
        faiss.normalize_L2(query_embedding)

        # 검색
        scores, indices = self.index.search(query_embedding, k)

        # 결과 생성
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:  # 유효하지 않은 인덱스
                continue

            article_id = self.article_ids[idx]
            result = {"article_id": article_id}

            if return_scores:
                result["score"] = float(score)

            # 조문 데이터 추가
            if article_id in self.articles_data:
                result.update(self.articles_data[article_id])

            results.append(result)

        return results

    def batch_search(
        self, query_embeddings: np.ndarray, k: int = 5
    ) -> List[List[Dict]]:
        """
        배치 쿼리 검색

        Args:
            query_embeddings: 쿼리 임베딩 행렬 (N x 1024)
            k: 반환할 결과 수

        Returns:
            검색 결과 리스트의 리스트
        """
        if self.index is None:
            raise ValueError("Index not built. Call build_index() first.")

        # L2 정규화
        faiss.normalize_L2(query_embeddings)

        # 검색
        scores, indices = self.index.search(query_embeddings, k)

        # 결과 생성
        batch_results = []
        for query_scores, query_indices in zip(scores, indices):
            results = []
            for score, idx in zip(query_scores, query_indices):
                if idx == -1:
                    continue

                article_id = self.article_ids[idx]
                result = {"article_id": article_id, "score": float(score)}

                if article_id in self.articles_data:
                    result.update(self.articles_data[article_id])

                results.append(result)

            batch_results.append(results)

        return batch_results

    def save_index(self, output_path: Union[str, Path]):
        """
        인덱스를 파일로 저장

        Args:
            output_path: 출력 디렉토리
        """
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)

        # GPU 인덱스를 CPU로 이동하여 저장
        if self.use_gpu:
            index_cpu = faiss.index_gpu_to_cpu(self.index)
        else:
            index_cpu = self.index

        # 인덱스 저장
        index_file = output_path / "faiss.index"
        faiss.write_index(index_cpu, str(index_file))

        # article_ids 저장
        ids_file = output_path / "article_ids.json"
        with open(ids_file, "w", encoding="utf-8") as f:
            json.dump(self.article_ids, f, ensure_ascii=False, indent=2)

        self.logger.info(f"Index saved to {output_path}")

    def load_index(self, input_path: Union[str, Path]):
        """
        파일에서 인덱스 로드

        Args:
            input_path: 입력 디렉토리
        """
        input_path = Path(input_path)

        # 인덱스 로드
        index_file = input_path / "faiss.index"
        index_cpu = faiss.read_index(str(index_file))

        # GPU로 이동
        if self.use_gpu:
            res = faiss.StandardGpuResources()
            self.index = faiss.index_cpu_to_gpu(res, self.gpu_id, index_cpu)
        else:
            self.index = index_cpu

        # article_ids 로드
        ids_file = input_path / "article_ids.json"
        with open(ids_file, "r", encoding="utf-8") as f:
            self.article_ids = json.load(f)

        self.logger.info(f"Index loaded from {input_path}")
        self.logger.info(f"  - Total vectors: {self.index.ntotal}")

    def set_nprobe(self, nprobe: int):
        """
        검색 시 확인할 클러스터 수 설정 (IVF 계열 전용)

        Args:
            nprobe: 확인할 클러스터 수 (기본 1, 높을수록 정확하지만 느림)
        """
        if self.index_type in ["IVFFlat", "IVFPQ"]:
            if self.use_gpu:
                # GPU 인덱스는 파라미터 설정 방식이 다름
                pass
            else:
                self.index.nprobe = nprobe
            self.logger.info(f"nprobe set to {nprobe}")

    def get_index_info(self) -> Dict:
        """
        인덱스 정보 반환

        Returns:
            인덱스 정보 딕셔너리
        """
        return {
            "dimension": self.dimension,
            "index_type": self.index_type,
            "total_vectors": self.index.ntotal if self.index else 0,
            "is_trained": self.index.is_trained if self.index else False,
            "use_gpu": self.use_gpu,
            "gpu_id": self.gpu_id if self.use_gpu else None,
        }
