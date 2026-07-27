"""
loader.py
- PDF/HWP/Word 문서를 읽어 텍스트로 변환
- 텍스트 레이어가 없는 페이지(사진으로 된 표 등)는 OCR로 보완
"""

import os
import glob
from dataclasses import dataclass
from typing import List
import io

import fitz  # PyMuPDF
import pytesseract
from PIL import Image

# 텍스트 추출이 너무 적으면 OCR로 폴백하는 기준 (글자 수)
OCR_FALLBACK_THRESHOLD = 100
OCR_LANG = "kor+eng"
OCR_DPI = 300


@dataclass
class PageDoc:
    source: str      # 원본 파일명
    page_num: int    # 0-indexed 페이지 번호
    text: str        # 추출된 텍스트
    method: str      # "text" 또는 "ocr"


def _ocr_page(page: fitz.Page) -> str:
    """페이지를 이미지로 렌더링 후 OCR로 텍스트 추출"""
    pix = page.get_pixmap(dpi=OCR_DPI)
    img_bytes = pix.tobytes("png")
    image = Image.open(io.BytesIO(img_bytes))
    text = pytesseract.image_to_string(image, lang=OCR_LANG)
    return text.strip()


def load_pdf(path: str) -> List[PageDoc]:
    """PDF 한 개를 페이지 단위로 읽어서 반환.
    텍스트 레이어가 충분하면 그대로 사용하고,
    부족하면(사진으로 된 표 등) OCR로 재시도.
    """
    filename = os.path.basename(path)
    docs = []
    doc = fitz.open(path)

    for i, page in enumerate(doc):
        text = page.get_text().strip()
        method = "text"

        if len(text) < OCR_FALLBACK_THRESHOLD:
            ocr_text = _ocr_page(page)
            if len(ocr_text) > len(text):
                text = ocr_text
                method = "ocr"

        docs.append(PageDoc(source=filename, page_num=i, text=text, method=method))

    doc.close()
    return docs


def load_pdf_directory(dir_path: str) -> List[PageDoc]:
    """디렉토리 내 모든 PDF를 읽어서 하나의 리스트로 반환"""
    all_docs = []
    for path in sorted(glob.glob(os.path.join(dir_path, "*.pdf"))):
        all_docs.extend(load_pdf(path))
    return all_docs


# HWP/DOCX는 추후 구현 (현재 데이터셋엔 PDF만 존재)
def load_docx(path: str) -> List[PageDoc]:
    raise NotImplementedError("docx 로더는 아직 미구현")


def load_hwp(path: str) -> List[PageDoc]:
    raise NotImplementedError("hwp 로더는 아직 미구현")


if __name__ == "__main__":
    # 간단 테스트: 국민내일배움카드 운영규정.pdf 로 확인
    test_path = "data/raw/국민내일배움카드 운영규정.pdf"
    pages = load_pdf(test_path)
    print(f"총 {len(pages)}페이지 로드")

    ocr_pages = [p for p in pages if p.method == "ocr"]
    print(f"OCR로 처리된 페이지: {len(ocr_pages)}개 -> {[p.page_num for p in ocr_pages]}")

    print("---- 첫 페이지 미리보기 ----")
    print(pages[0].text[:300])