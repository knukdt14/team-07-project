"""
retriever.py
- embedder.py로 만든 벡터를 Chroma / FAISS에 저장하고, 질의에 대해 top-k 유사 청크를 검색
- 폴더 이름 규칙: chroma_db_<model_key>, faiss_db_<model_key> (기존 프로젝트 구조와 동일)
"""

import os
import pickle
from dataclasses import dataclass
from typing import List, Literal, Tuple

import numpy as np
import faiss
import chromadb

from chunker import Chunk
from embedder import Embedder


@dataclass
class SearchResult:
    chunk_id: str
    source: str
    page_num: int
    text: str
    score: float  # 코사인 유사도(정규화된 임베딩 기준). 높을수록 유사.


def _db_dir(backend: Literal["chroma", "faiss"], model_key: str, base_dir: str = ".") -> str:
    prefix = "chroma_db" if backend == "chroma" else "faiss_db"
    return os.path.join(base_dir, f"{prefix}_{model_key}")


# ---------------------------------------------------------------------------
# Chroma 백엔드
# ---------------------------------------------------------------------------
class ChromaStore:
    def __init__(self, model_key: str, base_dir: str = "."):
        self.model_key = model_key
        self.persist_dir = _db_dir("chroma", model_key, base_dir)
        self.client = chromadb.PersistentClient(path=self.persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=f"kdt_{model_key}",
            metadata={"hnsw:space": "cosine"},
        )

    def build(self, chunks: List[Chunk], embeddings: np.ndarray, batch_size: int = 500) -> None:
        ids = [c.chunk_id for c in chunks]
        docs = [c.text for c in chunks]
        metas = [{"source": c.source, "page_num": c.page_num} for c in chunks]
        vecs = embeddings.tolist()

        for i in range(0, len(ids), batch_size):
            self.collection.upsert(
                ids=ids[i : i + batch_size],
                embeddings=vecs[i : i + batch_size],
                documents=docs[i : i + batch_size],
                metadatas=metas[i : i + batch_size],
            )

    def count(self) -> int:
        return self.collection.count()

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[SearchResult]:
        res = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k,
        )
        results = []
        for i in range(len(res["ids"][0])):
            distance = res["distances"][0][i]  # cosine space -> distance ≈ 1 - cosine_sim
            results.append(
                SearchResult(
                    chunk_id=res["ids"][0][i],
                    source=res["metadatas"][0][i]["source"],
                    page_num=res["metadatas"][0][i]["page_num"],
                    text=res["documents"][0][i],
                    score=1 - distance,
                )
            )
        return results


# ---------------------------------------------------------------------------
# FAISS 백엔드 (IndexFlatIP + 별도 docstore.pkl)
# ---------------------------------------------------------------------------
class FaissStore:
    def __init__(self, model_key: str, dim: int, base_dir: str = "."):
        self.model_key = model_key
        self.dim = dim
        self.persist_dir = _db_dir("faiss", model_key, base_dir)
        os.makedirs(self.persist_dir, exist_ok=True)
        self.index_path = os.path.join(self.persist_dir, "index.faiss")
        self.docstore_path = os.path.join(self.persist_dir, "docstore.pkl")

        if os.path.exists(self.index_path) and os.path.exists(self.docstore_path):
            self.index = faiss.read_index(self.index_path)
            with open(self.docstore_path, "rb") as f:
                self.docstore: List[Chunk] = pickle.load(f)
        else:
            self.index = faiss.IndexFlatIP(dim)  # 정규화된 임베딩 -> 내적 = 코사인 유사도
            self.docstore = []

    def build(self, chunks: List[Chunk], embeddings: np.ndarray) -> None:
        self.index.add(embeddings.astype("float32"))
        self.docstore.extend(chunks)
        self._persist()

    def _persist(self) -> None:
        faiss.write_index(self.index, self.index_path)
        with open(self.docstore_path, "wb") as f:
            pickle.dump(self.docstore, f)

    def count(self) -> int:
        return self.index.ntotal

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[SearchResult]:
        scores, idxs = self.index.search(
            query_embedding.reshape(1, -1).astype("float32"), top_k
        )
        results = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx == -1:
                continue
            chunk = self.docstore[idx]
            results.append(
                SearchResult(
                    chunk_id=chunk.chunk_id,
                    source=chunk.source,
                    page_num=chunk.page_num,
                    text=chunk.text,
                    score=float(score),
                )
            )
        return results


# ---------------------------------------------------------------------------
# 통합 헬퍼 (evaluate.py / rag_chain.py에서 그대로 가져다 쓰는 용도)
# ---------------------------------------------------------------------------
def build_store(
    backend: Literal["chroma", "faiss"],
    model_key: str,
    chunks: List[Chunk],
    base_dir: str = ".",
) -> Tuple[object, Embedder]:
    """chunks 전체를 임베딩해서 지정한 backend에 저장하고 (store, embedder)를 반환."""
    embedder = Embedder(model_key)
    embeddings = embedder.encode_chunks(chunks)

    if backend == "chroma":
        store = ChromaStore(model_key, base_dir)
    else:
        store = FaissStore(model_key, embedder.dim, base_dir)

    store.build(chunks, embeddings)
    return store, embedder


def search(store, embedder: Embedder, query: str, top_k: int = 5) -> List[SearchResult]:
    query_vec = embedder.encode_texts([query], show_progress=False)[0]
    return store.search(query_vec, top_k=top_k)


if __name__ == "__main__":
    from loader import load_pdf_directory
    from chunker import chunk_pages

    pages = load_pdf_directory("data/raw")
    chunks = chunk_pages(pages)
    print(f"총 {len(chunks)}개 청크 로드")

    query = "국민내일배움카드 훈련장려금은 얼마까지 받을 수 있나요?"

    # jhgan / snunlp x chroma / faiss 총 4개 조합을 한 번에 구축 + 검색 비교
    for backend in ("chroma", "faiss"):
        for model_key in ("jhgan", "snunlp"):
            print(f"\n=== {backend} / {model_key} ===")
            store, embedder = build_store(backend, model_key, chunks)
            print(f"저장된 벡터 수: {store.count()}")

            results = search(store, embedder, query, top_k=3)
            for r in results:
                preview = r.text[:80].replace("\n", " ")
                print(f"  score={r.score:.4f} [{r.source} p{r.page_num}] {preview}...")