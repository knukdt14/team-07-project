# team-07-project
KDT14기 7팀

## 팀
| 이름 | 역할 |
|---|---|
| 황순봉 | 팀장 |
| 김국성 | 팀원 |
| 하원준 | 팀원 |

## 주제
KDT 교육생을 위한 도우미 챗봇

## 프로젝트 개요
KDT 훈련생 규정집(출결 관리, 휴가·공가, 훈련장려금, 제적 기준 등)을 기반으로,
훈련생들이 자주 묻는 질문에 즉시 답변해주는 RAG 기반 QA 챗봇입니다.
현재는 규정집 문서로 데모를 진행하고, 추후 다른 자료·주제로 확장할 예정입니다.

## 주제 선정이유
KDT 훈련생들은 출결, 휴가·공가, 훈련장려금, 제적 기준 등 학사 관련 규정을 자주 헷갈려하지만,
매번 규정집 전체를 찾아보거나 행정실에 문의하기는 번거롭습니다.
실제로 존재하는 규정집을 데이터로 사용하면 팀원과 교수님이 결과를 바로 검증할 수 있고,
문서 구조(목차, 표, 번호목록)가 명확해 RAG 파이프라인의 청킹·검색 성능을 테스트하기에도 적합하다고 판단하여 이 주제를 선정했습니다.
또한 규정집으로 파이프라인을 검증한 뒤에는 다른 자료나 주제로 쉽게 확장할 수 있다는 점도 고려했습니다.

## 아키텍처
문서(PDF)
↓ 텍스트 추출 + OCR 폴백 (loader)
↓ 조/항/호 경계 기준 청킹 (chunker)
↓ 임베딩 생성 (embedder)
↓ 벡터 DB 저장 (retriever: Chroma / FAISS)
↓ 질문 입력 → 유사도 검색 (retriever)
↓ 검색된 근거 + 질문 → LLM 답변 생성 (rag_chain, LCEL)
↓ 답변 출력

## 사용 기술
- 언어: Python 3.11
- 문서 처리: PyMuPDF(텍스트 추출) + pytesseract(OCR 폴백, 스캔/이미지 표 대응)
- 임베딩 모델: jhgan/ko-sroberta-multitask, snunlp/KR-SBERT-V40K-klueNLI-augSTS
  (비교용으로 MiniLM, BGE-M3도 `embedder.py`에 등록)
- 벡터 DB: Chroma, FAISS (두 백엔드 비교)
- LLM: Upstage Solar Pro, Google Gemini, Groq(Llama 3.3 70B / Qwen) — 조합별 비교
- 평가: BERTScore, LLM-as-judge(Solar 고정), Ragas
  (faithfulness / answer_relevancy / context_precision / context_recall / factual_correctness)
- UI: 별도 데모 UI 없이 `evaluate.py` 실행 결과(CSV/표)로 비교·검증하는 방식으로 진행 (팀 결정)

## 폴더 구조
```
team-07-project/
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
├── data/
│   └── raw/                          # 원본 PDF 6개 (규정집 등)
├── src/
│   ├── loader.py                     # PDF 로드 + OCR 폴백
│   ├── chunker.py                    # 조/항/호 경계 기준 청킹
│   ├── embedder.py                   # 임베딩 모델 로드/비교
│   ├── retriever.py                  # Chroma/FAISS 벡터DB 저장 + 검색
│   ├── rag_chain.py                  # LCEL RAG 체인 (prompt + llm)
│   ├── evaluate.py                   # BERTScore + LLM-judge + Ragas 평가
│   └── debug_retrieval.py            # 검색 결과 디버깅용 스크립트
├── eval/
│   ├── questions.csv                 # 평가 질문/정답셋
│   ├── results_<데이터셋>_<실험>.csv  # 실험 조합별 결과 (질문별 답변 + 점수)
│   ├── summary_<데이터셋>.csv / .md   # 실험별 평균 점수 비교표
│   └── logs/                         # evaluate.py 실행 로그
├── chroma_db_<임베딩키>/, faiss_db_<임베딩키>/   # 벡터DB 캐시 (재사용, 최초 1회만 임베딩)
└── docs/
    └── setup.md                      # 개발환경(venv) 세팅 안내문
```

## 실행 방법
```bash
git clone https://github.com/knukdt14/team-07-project
cd team-07-project
pip install -r requirements.txt
```
`.env` 파일에 API 키 설정 (자세한 내용은 [docs/setup.md](docs/setup.md) 참고):
```
UPSTAGE_API_KEY=...
GOOGLE_API_KEY=...
GROQ_API_KEY=...
```
평가 실행 (임베딩모델 × 벡터DB × LLM 조합별로 RAG 답변 생성 + 채점):
```bash
python src/evaluate.py
```
결과는 `eval/results_*.csv`(질문별 상세), `eval/summary_*.csv` / `.md`(조합별 평균 비교표)로 저장됩니다.

## 예시 질문 / 답변
| 질문 | 답변 |
|---|---|
| 병가 사용 시 어떤 서류가 필요한가요? | 진료비 세부내역 확인서 제출 필요 (진단서 X, 카드영수증 X) |
| 훈련장려금 최대 한도는 얼마인가요? | 단위기간 최대 400,000원 |
| 무단결석하면 언제 제적되나요? | 단위기간 결석이 소정훈련일수의 50% 이상이거나, 전체 결석이 20% 초과 시 다음날 제적 |

## 향후 계획
- [ ] 다른 자료(커리큘럼 안내, 취업 관련 문서 등)로 확장
- [ ] judge 점수가 낮거나 실험 간 편차가 큰 문항 위주로 사람이 직접 결과 대조(spot-check)
- [ ] report / 발표 슬라이드 작성
