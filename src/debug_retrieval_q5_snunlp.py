"""
debug_retrieval_q5_snunlp.py (실험용, 일회성 디버깅 스크립트)
- 벡터DB는 그대로 chroma, 임베딩만 jhgan -> snunlp로 바꿔서
  5번 문항 정답 청크(KDT규정집.pdf_c2)가 몇 등으로 나오는지 비교.
"""

from chunker import chunk_pages
from loader import load_pdf_directory
from retriever import get_or_build_store, get_retriever

QUESTION = "훈련 중 본인이 결혼할 경우 출석으로 인정받을 수 있는 휴가 일수는 며칠인가요?"
TARGET_CHUNK_ID = "KDT규정집.pdf_c2"
BACKEND = "chroma"
MODEL_KEY = "snunlp"  # jhgan -> snunlp로 변경 (임베딩 효과만 비교)
TOP_K = 50


def main():
    print("PDF 로딩 및 청킹 중...")
    pages = load_pdf_directory("data/raw")
    chunks = chunk_pages(pages)
    print(f"총 {len(chunks)}개 청크 준비 완료\n")

    store = get_or_build_store(BACKEND, MODEL_KEY, chunks)
    retriever = get_retriever(store, k=TOP_K)
    results = retriever.invoke(QUESTION)

    print(f"임베딩: {MODEL_KEY} / 벡터DB: {BACKEND}")
    print(f"질문: {QUESTION}")
    print(f"찾는 chunk_id: {TARGET_CHUNK_ID}\n")

    hit_rank = None
    for rank, doc in enumerate(results, start=1):
        cid = doc.metadata.get("chunk_id")
        is_target = cid == TARGET_CHUNK_ID
        marker = "  <<< 진짜 정답 청크" if is_target else ""
        preview = doc.page_content.replace("\n", " ")[:100]
        print(f"[{rank:>2}] chunk_id={cid} {marker}")
        print(f"      {preview}...")
        if is_target:
            hit_rank = rank

    print("\n" + "=" * 60)
    if hit_rank is None:
        print(f"결론: 정답 청크가 top-{TOP_K} 안에도 없음 ({MODEL_KEY} 임베딩에서도 실패).")
    elif hit_rank <= 5:
        print(f"결론: 정답 청크가 {hit_rank}위로 top-5 안에 있음 ({MODEL_KEY}에서는 검색 성공!).")
    else:
        print(f"결론: 정답 청크가 {hit_rank}위 ({MODEL_KEY}에서는 top-5 밖).")
    print("=" * 60)


if __name__ == "__main__":
    main()