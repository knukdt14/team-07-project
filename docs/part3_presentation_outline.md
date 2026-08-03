# Part 3 — 하원준 발표 초안 (11~15번 슬라이드)

> 결론(16번)은 팀 공통 슬라이드라 이 문서에서는 제외. 11~15번(하원준 파트)만 정리.
> 오늘 실제로 실행하고 검증한 결과를 바탕으로 작성. 굵게 표시된 수치는 전부
> `eval/embedding_comparison/`, `eval/llm_comparison/`의 CSV에서 그대로 가져온 실측값 (지어낸 숫자 없음).

---

## 11. 벡터DB(Chroma vs FAISS) 비교

같은 임베딩(snunlp)으로 통제해서 비교:

| | Chroma | FAISS |
|---|---|---|
| BERTScore | 0.5725 | 0.5796 |
| Judge 평균 | 4.67 | 4.69 |

→ **거의 차이 없음.** 같은 임베딩을 쓰면 벡터DB 종류(Chroma/FAISS)는 검색 품질에 영향을 주지 않는다는 걸 통제 실험으로 확인.
(팀 내에서 "Chroma가 더 낫다"는 의견이 있었으나, 검증해보니 실제 원인은 벡터DB가 아니라 비교 시 임베딩모델이 서로 달랐기 때문이었음)

---

## 12. LLM(Solar / Groq-Llama / Groq-Qwen) 비교

**임베딩 bge-m3 + FAISS + service 프롬프트 고정, LLM만 교체**

| LLM | BERTScore | Judge 평균 | 비고 |
|---|---|---|---|
| Solar Pro | 0.6159 | 4.53 | 유료, 안정적 |
| **Groq — Llama-3.3-70B** | **0.7437** | **4.80** | **최고점** |
| Groq — Qwen3.6-27B | 0.6121 | 4.07 | 문항 2개 실패(컨텍스트 크기 초과, 아래 참고) |

**실무적으로 겪은 이슈 (그대로 발표에 넣을 만함)**
- Groq 무료 티어는 모델당 하루 토큰 한도(TPD)가 있어서, 반복 테스트 중 소진되어 재발급받은 API 키로 재검증함
- Qwen은 분당 토큰 한도(TPM)가 8,000으로 낮아서, 하이브리드 검색이 넘겨주는 문맥(최대 10개 청크)이 클 때 일부 문항에서 "요청이 너무 큼(413)" 오류 발생 — 재시도로 해결 안 되는 구조적 한계

→ **Groq-Llama가 Solar보다도 확실히 우수** (무료인데도 최고 점수)

---

## 13. 임베딩모델 비교 → 최종 베스트 조합

**벡터DB=FAISS, LLM=Solar, 프롬프트=service 고정, 임베딩모델만 교체**

| 임베딩모델 | 특징 | BERTScore | Judge 평균 |
|---|---|---|---|
| jhgan/ko-sroberta-multitask | 한국어 특화(STS/NLI) | 0.6221 | 4.67 |
| snunlp/KR-SBERT | 한국어 특화(STS/NLI) | 0.6045 | 4.53 |
| multilingual-MiniLM | 다국어 경량(384차원) | 0.6049 | 4.33 |
| **BAAI/bge-m3** | **다국어 대형·검색 특화(1024차원)** | 0.6058 | **5.00 (15/15 만점)** |

**핵심 발견**: **bge-m3만 15문항 전부 정답** — 나머지 세 모델은 각자 다른 문항에서 실수함
(jhgan은 Q5, snunlp는 Q3·Q9, minilm은 Q3·Q5를 놓침 — bge-m3는 이 전부를 맞힘).

**Q3("지원제외 연령 기준") 사례로 원인 실측 추적** (snunlp vs bge-m3 비교):
- BM25(키워드) 순위는 임베딩과 무관하게 동일(16위) — snunlp는 정답 청크를 dense에서 195위로 평가해 후보에서 탈락
- **bge-m3는 같은 청크를 dense 단독 4위로 평가** → 후보에 포함되어 정답 도출
- 이유: jhgan/snunlp/minilm은 문장 유사도(STS/NLI) 과제로 학습된 반면, bge-m3는 애초에 "질문→문단 검색"을 위해 대규모 query-passage 쌍으로 학습된 검색 특화 모델이라 여러 주제가 섞인 긴 문단에서도 관련 부분을 더 잘 짚어냄

→ **최종 조합: 임베딩 bge-m3 + FAISS + LLM Groq(Llama-3.3-70B) + service 프롬프트**

---

## 14. 성능 종합 정리

- 검증한 축: **벡터DB(Chroma/FAISS) × 임베딩모델(4종) × LLM(Solar/Groq-Llama/Groq-Qwen) × 프롬프트 톤(default/service)**
- 조합별 최종 요약 표 (BERTScore, Judge 평균, 환각테스트 통과 여부)
- 종합 결론: 벡터DB는 성능에 영향 없음 → 임베딩모델(검색 특화 모델 여부)이 가장 큰 변수 → LLM은 무료 모델(Groq-Llama)이 유료(Solar)보다 우수했던 것도 의외의 결과

---

## 15. 시각화 — 조합별 비교

- 전체 실험 결과(`eval/embedding_comparison/`, `eval/llm_comparison/`의 `results_questions_*.csv`, `summary_questions.csv`)를 그래프로 정리
- 구성 예시 (슬라이드 1~2장, 보기 쉽게):
  - 임베딩모델 4종 × BERTScore/Judge 막대그래프
  - LLM 3종 비교 막대그래프
  - 문항별 점수 히트맵 또는 표 (Q3처럼 모델별로 갈린 문항 하이라이트)
- 시각화 스크립트는 별도 파일로 작성 예정 (다음 작업)
