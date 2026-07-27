"""
chunker.py
- baseline: fixed-size 청킹 (chunk_size=1000, overlap=0)
"""

from dataclasses import dataclass
from typing import List

from loader import PageDoc  # loader.py의 PageDoc 재사용

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 0


@dataclass
class Chunk:
    chunk_id: str
    source: str
    page_num: int
    text: str


def chunk_pages(pages: List[PageDoc], chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[Chunk]:
    """페이지 단위 텍스트를 fixed-size로 자름.
    baseline이므로 문장 경계는 고려하지 않음 (개선 단계에서 RecursiveCharacterTextSplitter 등으로 교체 예정).
    """
    chunks = []
    chunk_counter = 0

    for page in pages:
        text = page.text
        if not text:
            continue

        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk_text = text[start:end]

            chunks.append(Chunk(
                chunk_id=f"{page.source}_p{page.page_num}_c{chunk_counter}",
                source=page.source,
                page_num=page.page_num,
                text=chunk_text,
            ))
            chunk_counter += 1

            start += chunk_size - overlap if overlap > 0 else chunk_size

    return chunks


if __name__ == "__main__":
    from loader import load_pdf

    pages = load_pdf("data/raw/국민내일배움카드 운영규정.pdf")
    chunks = chunk_pages(pages)

    print(f"총 청크 수: {len(chunks)}")
    lengths = [len(c.text) for c in chunks]
    print(f"평균 길이: {sum(lengths)/len(lengths):.0f}자, 최소 {min(lengths)}자, 최대 {max(lengths)}자")

    print("---- 샘플 청크 3개 ----")
    for c in chunks[:3]:
        print(f"[{c.chunk_id}] {c.text[:100]}...")