"""
debug_retrieval.py (실험용, 일회성 디버깅 스크립트)
- eval/results_chroma_jhgan_solar.csv 4번 문항이
  "제공된 규정에서는 해당 내용을 찾을 수 없습니다."로 나온 원인을 좁히기 위한 스크립트.
- chroma_db_jhgan 벡터스토어(retriever.get_or_build_store)에서 top_k=15로 검색해서
  정답 청크("...20만원...")가 몇 등에 나오는지 확인한다.
- retriever.py / rag_chain.py는 수정하지 않음 (결과만 보고 원인 판단용).
"""

from chunker import chunk_pages
from loader import load_pdf_directory
from retriever import get_or_build_store, get_retriever

QUESTION = (
    "질병이나 사고 등 불가피한 사유 없이 국민내일배움카드 집체훈련과정을 중도 포기하여 "
    "제적된 경우, 1회 발생 시 계좌잔액에서 얼마가 차감되나요?"
)
ANSWER_KEYWORD = "20만원"
TARGET_SOURCE = "국민내일배움카드 운영규정.pdf"
BACKEND = "chroma"
MODEL_KEY = "jhgan"
TOP_K = 15


def main():
    print("PDF 로딩 및 청킹 중...")
    pages = load_pdf_directory("data/raw")
    chunks = chunk_pages(pages)
    print(f"총 {len(chunks)}개 청크 준비 완료\n")

    # 1) 청킹 단계에서 정답 문구가 살아있는 청크가 존재하는지부터 확인
    target_chunks = [c for c in chunks if c.source == TARGET_SOURCE]
    print(f"[{TARGET_SOURCE}] 청크 수: {len(target_chunks)}")

    answer_chunks = [c for c in target_chunks if ANSWER_KEYWORD in c.text]
    print(f"'{ANSWER_KEYWORD}' 키워드를 포함하는 청크: {len(answer_chunks)}개")
    for c in answer_chunks:
        preview = c.text.replace("\n", " ")[:200]
        print(f"  - [{c.chunk_id}] p{c.page_num} (길이 {len(c.text)}자): {preview}...")
    if not answer_chunks:
        print("  (경고) 청킹 결과 자체에 정답 키워드가 없음 -> 검색 이전에 청킹 단계 문제")
    print()

    # 2) 실제 벡터스토어(get_or_build_store)에서 top_k=15로 검색
    print(f"=== {BACKEND}_db_{MODEL_KEY} 에서 top_k={TOP_K} 검색 ===")
    print(f"질문: {QUESTION}\n")

    store = get_or_build_store(BACKEND, MODEL_KEY, chunks)
    retriever = get_retriever(store, k=TOP_K)
    results = retriever.invoke(QUESTION)

    hit_rank = None
    for rank, doc in enumerate(results, start=1):
        has_keyword = ANSWER_KEYWORD in doc.page_content
        marker = "  <<< 정답 후보" if has_keyword else ""
        preview = doc.page_content.replace("\n", " ")[:150]
        print(
            f"[{rank:>2}] source={doc.metadata.get('source')} "
            f"page={doc.metadata.get('page_num')} "
            f"has_keyword={has_keyword}{marker}"
        )
        print(f"      {preview}...")
        if has_keyword and hit_rank is None:
            hit_rank = rank

    print("\n" + "=" * 60)
    if hit_rank is None:
        print(f"결론: 정답 키워드('{ANSWER_KEYWORD}')를 포함한 청크가 top-{TOP_K} 안에 없음.")
        print("-> 청킹/임베딩 문제일 가능성: 정답 청크가 질문과 의미적으로 잘 안 엮임.")
    elif hit_rank <= 5:
        print(f"결론: 정답 청크가 {hit_rank}위로 이미 top-5 안에 있음.")
        print("-> 검색 단계는 정상. 문제는 프롬프트/생성 단계에 있을 가능성이 높음.")
    else:
        print(f"결론: 정답 청크가 {hit_rank}위 (top-5 밖, top-{TOP_K} 안).")
        print("-> top_k=5가 너무 작은 것이 원인일 가능성이 높음.")
    print("=" * 60)


if __name__ == "__main__":
    main()
