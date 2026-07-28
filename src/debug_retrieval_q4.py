"""
debug_retrieval_q4.py (실험용)
- 문항4 정답이 표(c14, override)와 평문 중복(c79/c80/c86/c87) 중
  실제로 어느 쪽이 검색되는지 chunk_id로 확인.
"""

from chunker import chunk_pages
from loader import load_pdf_directory
from retriever import get_or_build_store, get_retriever

QUESTION = "질병이나 사고 등 불가피한 사유 없이 국민내일배움카드 집체훈련과정을 중도 포기하여 제적된 경우, 1회 발생 시 계좌잔액에서 얼마가 차감되나요?"
CANDIDATE_CHUNK_IDS = {
    "국민내일배움카드 운영규정.pdf_c14": "표(override, 제15조)",
    "국민내일배움카드 운영규정.pdf_c15": "표(override, 제15조 후반)",
    "국민내일배움카드 운영규정.pdf_c79": "평문 중복(50p)",
    "국민내일배움카드 운영규정.pdf_c80": "평문 중복(51p)",
    "국민내일배움카드 운영규정.pdf_c86": "평문 중복(62p)",
    "국민내일배움카드 운영규정.pdf_c87": "평문 중복(62p 후반)",
}
BACKEND = "chroma"
MODEL_KEY = "snunlp"  # jhgan으로도 한 번씩 돌려보세요
TOP_K = 20


def main():
    pages = load_pdf_directory("data/raw")
    chunks = chunk_pages(pages)
    print(f"총 {len(chunks)}개 청크\n")

    store = get_or_build_store(BACKEND, MODEL_KEY, chunks)
    retriever = get_retriever(store, k=TOP_K)
    results = retriever.invoke(QUESTION)

    print(f"임베딩={MODEL_KEY} / 질문: {QUESTION}\n")
    for rank, doc in enumerate(results, start=1):
        cid = doc.metadata.get("chunk_id")
        tag = CANDIDATE_CHUNK_IDS.get(cid, "")
        marker = f"  <<< {tag}" if tag else ""
        preview = doc.page_content.replace("\n", " ")[:80]
        print(f"[{rank:>2}] {cid}{marker}")
        print(f"      {preview}...")

    print("\n실제 top-5(=RAG가 쓰는 문맥)에 후보 청크가 있는지 확인:")
    for rank, doc in enumerate(results[:5], start=1):
        cid = doc.metadata.get("chunk_id")
        if cid in CANDIDATE_CHUNK_IDS:
            print(f"  top-5 안에 {cid} ({CANDIDATE_CHUNK_IDS[cid]}) 있음")


if __name__ == "__main__":
    main()