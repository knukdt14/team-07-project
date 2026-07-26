# 개발환경 세팅 안내 (team-07-project)

## 0. Python 설치 확인 및 설치

    python --version

- `Python 3.10.x` 또는 `Python 3.11.x`가 나오면 → 이미 준비됨, 바로 1번으로
- 다른 버전(3.9 이하, 3.12 이상)이거나 명령어 자체가 안 되면 → python.org에서 3.10 또는 3.11 설치
  - Windows: 설치 시 "Add python.exe to PATH" 체크 필수
  - 이미 다른 버전(3.12/3.13 등)이 깔려있어도 지울 필요 없음 — Windows는 `py -3.10`, `py -3.11`처럼 버전 지정해서 골라 쓸 수 있음

## 1. 가상환경 생성 (프로젝트 루트에서)

Windows (cmd/PowerShell), Python 버전이 하나뿐이면:

    python -m venv venv
    venv\Scripts\activate

Windows에서 특정 버전을 지정하고 싶으면:

    py -3.10 -m venv venv
    venv\Scripts\activate

macOS/Linux:

    python3 -m venv venv
    source venv/bin/activate

활성화되면 프롬프트 앞에 (venv) 표시됨

## 2. 패키지 설치

    pip install --upgrade pip
    pip install -r requirements.txt

(주의: `pip install --upgrade pip`는 이미 설치된 pip을 최신화하는 것뿐, Python 자체 설치는 별개입니다 — 0번을 먼저 해야 함)

## 3. 시스템 레벨 의존성 (pip로 안 깔림, 따로 설치 필요)
- poppler : pdf2image가 PDF→이미지 변환할 때 필요
- tesseract-OCR : pytesseract가 쓰는 OCR 엔진 (한국어 언어팩(kor)도 같이 설치)
- ghostscript : camelot-py 표 추출 시 필요 (표 추출 안 쓰면 생략 가능)

Windows는 각각 공식 설치파일 받아서 설치 후 시스템 PATH 등록 필요.
(설치 확인되면 팀 채널에 공유 부탁드립니다 — 사람마다 설치 경로가 달라서 오류나면 그것도 이슈로 남겨주세요)

## 4. API 키 발급
- Gemini API: Google AI Studio에서 발급
- Upstage API (solar-pro3): Upstage 콘솔에서 발급 (가입 시 무료 크레딧)

프로젝트 루트에 .env 파일 생성:

    GOOGLE_API_KEY=...
    UPSTAGE_API_KEY=...

.env는 반드시 .gitignore에 포함 (키 커밋 금지)

## 5. venv 관련 주의사항
- venv 폴더는 절대 git에 커밋하지 말 것 → .gitignore에 `venv/` 추가
- 팀원마다 pip install 결과가 다르면(버전 꼬임), `pip freeze > requirements-lock.txt`로 각자 환경을 캡처해서 비교
- 매번 작업 시작 전 activate 하는 걸 잊지 말 것 (안 하면 시스템 파이썬에 설치되어 서로 다른 환경이 됨)

## 6. 문서 읽기 전략 (PDF / HWP / Word)

### PDF
- 텍스트 위주: pypdf 또는 pdfplumber
- 표가 많은 페이지: pdfplumber.extract_tables() 우선 시도, 안 되면 camelot
- 사진으로 된 표(스캔/이미지): 두 가지 방법 비교
  1) pdf2image로 페이지를 이미지로 변환 → pytesseract/easyocr로 텍스트 추출 후 표 구조 직접 복원
  2) 페이지 이미지를 그대로 Gemini(비전 지원)에 넣어서 표를 마크다운으로 정리 요청
     → 2번이 정확도 더 높을 가능성 큼. 둘 다 시도해서 비교하면 좋은 이슈가 됩니다.
- 특수문자(①②③, 한자, 각주 기호 등): UTF-8 인코딩 확인 + 깨진 문자 샘플 별도 이슈로 정리

### HWP
- 순수 파이썬 파싱(pyhwp)은 텍스트는 되지만 표/이미지 포함 문서는 불안정
- 더 안정적인 방법: 한글(HWP) 설치된 PC에서 pywin32 COM 자동화로 HWP → PDF/DOCX 일괄 변환 후 PDF 파이프라인 재사용
  (자동화 스크립트이므로 "노가다"가 아님)

### Word (.docx)
- python-docx로 텍스트/표 추출, 이미지는 docx 내 media 폴더에서 별도 추출

## 체크리스트
- [ ] Python 3.10/3.11 설치 확인 (없으면 python.org에서 설치)
- [ ] venv 생성 및 활성화
- [ ] requirements.txt 설치 완료
- [ ] poppler / tesseract 설치 확인
- [ ] API 키 발급 및 .env 세팅 완료
- [ ] 샘플 문서 1개로 PDF 파이프라인 테스트
- [ ] 표/이미지 포함 페이지로 OCR vs Gemini 비전 비교 테스트