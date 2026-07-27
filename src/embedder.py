"""
embedder.py
- 여러 임베딩 모델을 동일한 인터페이스로 비교할 수 있게 래핑
- chunker.py의 Chunk 리스트를 받아 임베딩 벡터로 변환

폴더 구조 규칙과 맞추기 위해 모델 key는 chroma_db_<key> / faiss_db_<key> 이름과 동일하게 사용한다.
(예: EMBEDDING_MODELS["jhgan"] -> chroma_db_jhgan, faiss_db_jhgan)
"""

import time
from typing import Dict, List, Optional

import numpy as np
from sentence_transformers import SentenceTransformer

from chunker import Chunk


# ---------------------------------------------------------------------------
# 비교 대상 임베딩 모델 레지스트리
# ---------------------------------------------------------------------------
EMBEDDING_MODELS: Dict[str, dict] = {
    "jhgan": {
        "model_id": "jhgan/ko-sroberta-multitask",
        "dim": 768,
        "desc": "KorSTS/KorNLI로 파인튜닝된 한국어 SBERT. 한국어 문장 유사도 태스크에서 널리 쓰이는 baseline급 모델.",
    },
    "snunlp": {
        "model_id": "snunlp/KR-SBERT-V40K-klueNLI-augSTS",
        "dim": 768,
        "desc": "KLUE-NLI + STS 증강 데이터로 학습된 한국어 SBERT. jhgan과 함께 한국어 임베딩 비교의 단골 조합.",
    },
    "minilm": {
        "model_id": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "dim": 384,
        "desc": "다국어 경량 모델. 차원이 작고 속도가 빨라 '가벼운 baseline'으로 비교하기 좋음.",
    },
    "bge_m3": {
        "model_id": "BAAI/bge-m3",
        "dim": 1024,
        "desc": "다국어(한국어 포함) 지원 + 최대 8192 토큰까지 긴 문맥 임베딩 가능. 최신 모델 중 하나로 비교군에 추가할 가치가 큼.",
    },
}

DEFAULT_MODEL_KEY = "jhgan"


class Embedder:
    """SentenceTransformer 래퍼. model_key만 바꾸면 나머지 파이프라인은 그대로 재사용 가능."""

    def __init__(self, model_key: str = DEFAULT_MODEL_KEY, device: Optional[str] = None):
        if model_key not in EMBEDDING_MODELS:
            raise ValueError(
                f"등록되지 않은 모델 key: {model_key} (가능한 값: {list(EMBEDDING_MODELS)})"
            )
        self.model_key = model_key
        self.config = EMBEDDING_MODELS[model_key]
        self.model = SentenceTransformer(self.config["model_id"], device=device)

    @property
    def dim(self) -> int:
        return self.model.get_sentence_embedding_dimension()

    def encode_texts(
        self, texts: List[str], batch_size: int = 32, show_progress: bool = True
    ) -> np.ndarray:
        return self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=True,  # 정규화 -> 코사인 유사도 = 내적(dot product)
            convert_to_numpy=True,
        )

    def encode_chunks(self, chunks: List[Chunk], batch_size: int = 32) -> np.ndarray:
        texts = [c.text for c in chunks]
        return self.encode_texts(texts, batch_size=batch_size)


def benchmark_models(sample_texts: List[str], model_keys: Optional[List[str]] = None) -> None:
    """모델별 인코딩 속도 + 차원을 간단히 비교 출력.

    주의: 이건 '속도/차원' 비교일 뿐, 실제 검색 품질(어떤 모델이 더 정확한 청크를
    찾아오는가)은 retriever.py로 벡터DB를 만든 뒤 evaluate.py에서 테스트 질문셋으로
    top-k 검색 결과를 비교해야 판단할 수 있다.
    """
    model_keys = model_keys or list(EMBEDDING_MODELS)
    header = f"{'model_key':<10} {'dim':>5} {'sec':>8}  model_id"
    print(header)
    print("-" * len(header))
    for key in model_keys:
        embedder = Embedder(key)
        t0 = time.time()
        _ = embedder.encode_texts(sample_texts, show_progress=False)
        elapsed = time.time() - t0
        print(f"{key:<10} {embedder.dim:>5} {elapsed:>8.2f}  {EMBEDDING_MODELS[key]['model_id']}")


if __name__ == "__main__":
    sample = [
        "국민내일배움카드 발급 대상은 누구인가요?",
        "훈련장려금은 어떤 기준으로 지급되나요?",
        "출석률이 부족하면 어떻게 되나요?",
    ] * 5  # 15개 문장으로 간단 벤치마크
    benchmark_models(sample)