"""
chunker.py
- 문서(source) 단위로 텍스트를 이어붙인 뒤 overlap을 두고 청킹
  (페이지 경계에서 조항 문맥이 끊기는 문제 개선)
- step <= 0 무한 루프 방지 예외 처리
- 마지막 자투리 청크(MIN_CHUNK_SIZE 미만) 이전 청크 병합 처리
"""

from dataclasses import dataclass
from typing import List
from itertools import groupby

from loader import PageDoc  # loader.py의 PageDoc 재사용

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
MIN_CHUNK_SIZE = 50  # 자투리 청크 최소 기준 (이보다 짧으면 이전 청크에 병합)


@dataclass
class Chunk:
    chunk_id: str
    source: str
    page_num: int
    text: str


def chunk_pages(
    pages: List[PageDoc],
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
    min_chunk_size: int = MIN_CHUNK_SIZE
) -> List[Chunk]:
    """같은 source(파일) 안에서는 페이지 텍스트를 이어붙여서 청킹.
    페이지 경계에서 조항 제목/문맥이 잘리는 걸 막기 위해 overlap을 둠.
    """
    # 1. 무한 루프 방지 검증
    if overlap >= chunk_size:
        raise ValueError(f"overlap({overlap})은 chunk_size({chunk_size})보다 작아야 합니다.")

    chunks = []
    chunk_counter = 0
    step = chunk_size - overlap

    # source(파일)별로 그룹핑 - 파일이 바뀌면 새로 시작
    for source, group in groupby(pages, key=lambda p: p.source):
        group = list(group)

        # 페이지들을 이어붙이면서, 각 글자 위치가 몇 페이지에 속하는지 기록
        full_text = ""
        char_to_page = []  # char_to_page[i] = 그 위치 글자가 속한 page_num

        for page in group:
            if not page.text:
                continue
            full_text += page.text + "\n"
            char_to_page.extend([page.page_num] * (len(page.text) + 1))

        if not full_text:
            continue

        start = 0
        total_len = len(full_text)

        while start < total_len:
            end = start + chunk_size
            chunk_text = full_text[start:end]

            # 2. 마지막 자투리 청크 처리
            # 남은 자투리가 너무 짧고 이미 만들어진 청크가 있다면, 독립 청크 대신 이전 청크에 병합
            if len(chunk_text) < min_chunk_size and chunks:
                # 단, 이전 청크가 현재 파일(source)의 것인지 확인
                if chunks[-1].source == source:
                    # 이전 청크의 중복 구간(overlap)을 제외한 순수 '새로운' 텍스트 부분만 추출해서 덧붙임
                    extra_text = full_text[start + overlap:end] if start + overlap < end else ""
                    if extra_text:
                        chunks[-1].text += extra_text
                    break  # 자투리 병합 완료 후 종료

            page_num = char_to_page[start] if start < len(char_to_page) else char_to_page[-1]

            chunks.append(Chunk(
                chunk_id=f"{source}_c{chunk_counter}",
                source=source,
                page_num=page_num,
                text=chunk_text,
            ))
            chunk_counter += 1
            start += step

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
        print(f"[{c.chunk_id}] (Page {c.page_num}) {c.text[:100]}...")