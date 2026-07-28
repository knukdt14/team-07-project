"""
evaluate.py
- eval/questions.csv(질문/정답)를 기준으로 (임베딩모델 x 벡터DB x LLM) 조합별로
  RAG 답변을 생성하고 BERTScore + LLM-as-judge + (선택) Ragas 점수를 매겨 비교표를 만든다.

실행 전 준비물:
  pip install -r requirements.txt   (bert-score, pandas, ragas, langchain 계열 포함되어 있음)
  .env 에 UPSTAGE_API_KEY, GOOGLE_API_KEY, GROQ_API_KEY 설정 (안 쓰는 LLM은 키 없어도 됨)
  data/raw/ 에 원본 PDF 6개
  eval/questions.csv 존재 확인

실행:
  python evaluate.py
결과 (파일명에 QUESTIONS_PATH의 데이터셋 이름이 붙어서, questions.csv/questions30.csv를
      번갈아 돌려도 서로 덮어쓰지 않음):
  eval/results_<데이터셋>_<실험이름>.csv  (질문별 RAG 답변 + BERTScore + judge 점수/사유 + Ragas 점수)
  eval/summary_<데이터셋>.csv, eval/summary_<데이터셋>.md  (실험별 평균 점수 비교표)
"""

import json
import os
import re
import sys
import time
import types
import warnings
from typing import Dict, List, Optional

import pandas as pd
from bert_score import score as bertscore_score

from chunker import chunk_pages
from embedder import get_embedding_model
from loader import load_pdf_directory
from rag_chain import get_llm, get_rag_chain
from retriever import get_hybrid_retriever, get_or_build_store, get_retriever


def _patch_ragas_vertexai_import() -> None:
    """ragas(0.4.3)가 import 시점에 langchain_community.chat_models.vertexai를 무조건
    가져오는데, 이 프로젝트가 쓰는 langchain-community 버전은 그 경로를 완전히
    제거해서(sunset) ImportError가 난다. Vertex AI는 안 쓰므로 빈 스텁 모듈을
    미리 등록해서 import만 통과시킨다."""
    module_name = "langchain_community.chat_models.vertexai"
    if module_name in sys.modules:
        return
    try:
        __import__(module_name)
        return
    except ModuleNotFoundError:
        pass
    stub = types.ModuleType(module_name)

    class ChatVertexAI:  # ragas가 isinstance 체크용으로만 참조, 실제로 호출 안 함
        pass

    stub.ChatVertexAI = ChatVertexAI
    sys.modules[module_name] = stub


# 이번 실행에서 Ragas 지표를 함께 계산할지 여부. Ragas 지표 하나당 LLM 호출이 추가로
# 발생해서(judge_llm 재사용) 시간/쿼터가 꽤 늘어나므로, 빠른 반복 테스트 중에는 꺼두는 게 좋음.
USE_RAGAS = False

# 계산할 Ragas 지표: 리스트에 넣었다 뺐다 하면 됨 (RAGAS_METRIC_FACTORIES에 등록된 이름 기준)
RAGAS_METRICS_TO_USE = [
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
    "factual_correctness",
]

if USE_RAGAS:
    warnings.filterwarnings("ignore", category=DeprecationWarning, module="ragas")
    _patch_ragas_vertexai_import()
    from ragas import evaluate as ragas_evaluate
    from ragas.dataset_schema import EvaluationDataset, SingleTurnSample
    from ragas.metrics import (
        FactualCorrectness,
        answer_relevancy,
        context_precision,
        context_recall,
        faithfulness,
    )

    RAGAS_METRIC_FACTORIES = {
        "faithfulness": faithfulness,
        "answer_relevancy": answer_relevancy,
        "context_precision": context_precision,
        "context_recall": context_recall,
        # 클레임 단위로 쪼개서 NLI로 검증하는 F1 (mode="f1"이 기본값). answer_correctness와
        # 달리 임베딩 유사도를 섞지 않고 순수 사실 일치율만 봄
        "factual_correctness": FactualCorrectness(),
    }

# 비교할 질문셋을 바꾸고 싶으면 이 경로만 바꿔서 두 번 실행하면 됨
# (예: "eval/questions.csv" <-> "eval/questions30.csv")
QUESTIONS_PATH = "eval/questions.csv"
RESULTS_DIR = "eval"
TOP_K = 5

# 문항 하나 처리(RAG 호출 + judge 호출)할 때마다 이 만큼 쉼. Solar 무료 티어 요청 한도(429)를
# 여러 실험 연속 실행 시 자주 때려서 도입 - 몇 초 늦어지는 대신 재실행 없이 한 번에 끝남
API_CALL_DELAY_SECONDS = 2.0

# 임베딩(dense) 검색만 쓸지, BM25(키워드) 검색과 결합한 하이브리드로 할지.
# 특정 숫자/키워드가 질문과 문서에 그대로 겹치는 경우에 도움이 됨 (retriever.py의
# get_hybrid_retriever 주석 참고). 순수 dense와 비교하려면 꺼서 다시 돌려보면 됨.
USE_HYBRID_RETRIEVAL = True

# 결과 파일명에 붙는 데이터셋 태그 (questions.csv -> "questions", questions30.csv -> "questions30")
DATASET_TAG = os.path.splitext(os.path.basename(QUESTIONS_PATH))[0]

# 테스트할 때 문항 x 실험 수를 다 돌리면 시간/API 비용이 아까우니, 정수를 넣으면
# 앞에서 N개만 돌립니다. 전체 실행할 땐 None으로 두세요.
LIMIT_QUESTIONS: Optional[int] = None

# ---------------------------------------------------------------------------
# 비교할 LLM 목록: 여기 리스트에 문자열만 넣었다 뺐다 하면 됨 (get_llm이 지원하는 llm_key 기준)
# 가능한 값: "solar", "gemini", "groq_llama", "groq_qwen", "hf_open"
# ---------------------------------------------------------------------------
LLM_KEYS_TO_COMPARE = [
    "solar",
    # "gemini",
    # "groq_llama",  # 무료 쿼터 소진으로 이번 검증에서 제외
    # "groq_qwen",   # 무료 쿼터 소진으로 이번 검증에서 제외
    # "hf_open",  # 무료 크레딧 소진 시 주석 처리
]

# 비교할 임베딩모델 x 벡터DB 조합. 벡터DB는 faiss로 고정(오늘 실험으로 chroma와 차이
# 없음을 확인함), 임베딩모델 4개(jhgan/snunlp: 한국어 특화 baseline, minilm: 다국어
# 경량, bge_m3: 다국어 대형/최신)를 비교
RETRIEVAL_CONFIGS = [
    {"vector_backend": "faiss", "embed_key": "jhgan"},
    {"vector_backend": "faiss", "embed_key": "snunlp"},
    {"vector_backend": "faiss", "embed_key": "minilm"},
    {"vector_backend": "faiss", "embed_key": "bge_m3"},
]

# 비교할 프롬프트 톤: rag_chain.PROMPT_STYLES에 등록된 이름 기준.
# 톤 비교는 끝났으므로 최종 채택한 "service"로 고정
PROMPT_STYLES_TO_COMPARE = [
    "service",
]

EXPERIMENTS = [
    {
        "name": f"{rc['vector_backend']}_{rc['embed_key']}_{llm_key}_{prompt_style}",
        "vector_backend": rc["vector_backend"],
        "embed_key": rc["embed_key"],
        "llm_key": llm_key,
        "prompt_style": prompt_style,
    }
    for rc in RETRIEVAL_CONFIGS
    for llm_key in LLM_KEYS_TO_COMPARE
    for prompt_style in PROMPT_STYLES_TO_COMPARE
]

# 환각 테스트 문항 (questions.csv 기준 Question ID=14, "지각 2번" 질문)
HALLUCINATION_TEST_QID = 14
HALLUCINATION_PASS_THRESHOLD = 4  # judge 점수가 이 값 이상이면 "통과"로 간주

JUDGE_PROMPT = """당신은 RAG 챗봇의 답변 품질을 평가하는 채점자입니다.
아래 [질문]에 대한 [정답]과 챗봇의 [생성된 답변]을 비교해서 0~5점으로 채점하세요.

채점 순서 (반드시 이 순서로 판단하세요):

1단계 - 먼저 [정답]의 성격을 확인하세요:
  (a) [정답]이 "~규정이 없다/명시되지 않았다/해당 사항 없음" 등 **부재 자체가 정답인 경우**
  (b) [정답]이 숫자·기간·조건·절차 등 **구체적인 사실을 담고 있는 경우**

2단계 - [정답]이 (b)(구체적 사실)인데 [생성된 답변]이 "찾을 수 없습니다/확인할 수 없습니다/
  문의하세요" 등으로 답했다면, 표현이 아무리 정중하거나 그럴듯해도 **예외 없이 0점**입니다.
  "모른다고 답하는 게 정답인 경우"는 오직 (a)일 때만 해당하며, (b)에서 모른다고 하는 것은
  명백한 오답입니다. 이 구분을 헷갈리지 마세요.

3단계 - 위 경우가 아니면 아래 기준으로 채점:
- 5점: 정답의 핵심 사실(숫자/조건/절차 등)을 정확히 포함함. 답변이 장황하거나 부가 설명이
  많아도 핵심 사실이 명확히 포함되어 있으면 감점하지 마세요 (문장 유사도가 아니라 핵심
  사실의 포함 여부로 판단).
- 3~4점: 핵심 방향은 맞지만 수치/조건 일부가 다르거나, 정답의 일부만 포함해 불완전함
- 1~2점: 질문과는 관련 있으나 핵심 내용이 명백히 틀렸거나 근거 없이 추측함(할루시네이션)
- 0점: 완전히 틀렸거나 질문과 무관하거나, 2단계에 해당하는 경우

예시 (2단계 적용): 정답 = "만 75세 이상인 사람은 지원하지 않습니다." / 생성된 답변 = "지원제외
연령 기준을 확인할 수 없습니다. 문의하시기 바랍니다." -> 정답이 구체적 사실(75세)을 담고
있으므로 0점. ("정답과 같은 취지로 확인할 수 없다고 답했다"는 이유로 5점을 주면 안 됨)

[질문]
{question}

[정답]
{ground_truth}

[생성된 답변]
{rag_answer}

아래 JSON 형식으로만 답하세요. 다른 텍스트는 출력하지 마세요.
{{"score": <0~5 정수>, "reason": "<한 문장 채점 사유>"}}
한글만 써라
"""


def parse_judge_response(raw: str) -> Dict:
    """judge LLM 응답에서 JSON을 최대한 안전하게 파싱"""
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        return {"score": None, "reason": f"[파싱 실패] {raw[:200]}"}
    try:
        data = json.loads(match.group(0))
        return {"score": data.get("score"), "reason": data.get("reason", "")}
    except json.JSONDecodeError:
        return {"score": None, "reason": f"[JSON 파싱 실패] {raw[:200]}"}


def judge_answer(judge_llm, question: str, ground_truth: str, rag_answer: str) -> Dict:
    prompt = JUDGE_PROMPT.format(question=question, ground_truth=ground_truth, rag_answer=rag_answer)
    # 429(rate limit)는 대개 몇 초 안에 풀리므로, 한 번 더 쉬었다 재시도해서
    # 실험 전체를 다시 돌려야 하는 상황을 줄임
    for attempt in range(2):
        try:
            raw = judge_llm.invoke(prompt).content
            return parse_judge_response(raw)
        except Exception as e:
            if attempt == 0 and "429" in str(e):
                time.sleep(10)
                continue
            return {"score": None, "reason": f"[judge 호출 실패] {e}"}


def run_experiment(exp: dict, questions_df: pd.DataFrame, chunks, judge_llm) -> pd.DataFrame:
    print(
        f"\n{'=' * 60}\n실험: {exp['name']}  "
        f"(임베딩={exp['embed_key']}, 벡터DB={exp['vector_backend']}, LLM={exp['llm_key']}, "
        f"프롬프트={exp['prompt_style']})\n{'=' * 60}"
    )

    store = get_or_build_store(exp["vector_backend"], exp["embed_key"], chunks)
    if USE_HYBRID_RETRIEVAL:
        retriever = get_hybrid_retriever(store, chunks, k=TOP_K)
    else:
        retriever = get_retriever(store, k=TOP_K)
    chain = get_rag_chain(retriever, llm_key=exp["llm_key"], prompt_style=exp["prompt_style"])

    rows = []
    contexts_by_row: List[List[str]] = []
    for _, row in questions_df.iterrows():
        question = row["Question"]
        ground_truth = row["Ground Truth"]

        # Ragas(faithfulness/context_precision/recall)는 실제 검색된 문맥이 필요해서
        # chain 내부에서 쓰는 것과 별개로 한 번 더 검색함 (로컬 벡터 검색이라 API 비용 없음)
        retrieved_docs = retriever.invoke(question)
        contexts = [d.page_content for d in retrieved_docs]
        contexts_by_row.append(contexts)

        try:
            rag_answer = chain.invoke(question)
        except Exception as e:
            rag_answer = f"[RAG 호출 실패] {e}"

        judged = judge_answer(judge_llm, question, ground_truth, rag_answer)
        time.sleep(API_CALL_DELAY_SECONDS)

        rows.append(
            {
                "Question ID": row["Question ID"],
                "Question": question,
                "Ground Truth": ground_truth,
                "Reference Source": row["Reference Source"],
                "RAG 시스템 답변": rag_answer,
                "LLM 평가 점수": judged["score"],
                "LLM 평가 사유": judged["reason"],
            }
        )
        print(f"  [{row['Question ID']:>2}] judge={judged['score']}  {str(question)[:30]}...")

    result_df = pd.DataFrame(rows)

    # BERTScore는 한 번에 배치로 계산하는 게 훨씬 빠름 (질문마다 호출하지 않음)
    cands = result_df["RAG 시스템 답변"].tolist()
    refs = result_df["Ground Truth"].tolist()
    # klue/bert-base는 bert_score의 내장 모델 목록에 없어서 num_layers를 직접 지정해야 함
    # (12-layer BERT-base 계열 관례값 9 사용, bert-base-multilingual-cased와 동일)
    _, _, f1 = bertscore_score(
        cands, refs, model_type="klue/bert-base", num_layers=9, verbose=False
    )
    result_df["BERTScore_F1"] = f1.tolist()

    if USE_RAGAS:
        print("  Ragas 지표 계산 중...")
        samples = [
            SingleTurnSample(
                user_input=q,
                retrieved_contexts=ctx,
                response=ans,
                reference=ref,
            )
            for q, ctx, ans, ref in zip(
                result_df["Question"],
                contexts_by_row,
                result_df["RAG 시스템 답변"],
                result_df["Ground Truth"],
            )
        ]
        # judge_llm(Solar 고정)을 그대로 재사용해서 실험 간 채점 기준을 통일함
        ragas_embeddings = get_embedding_model(exp["embed_key"])
        ragas_metrics = [RAGAS_METRIC_FACTORIES[m] for m in RAGAS_METRICS_TO_USE]
        try:
            ragas_result = ragas_evaluate(
                EvaluationDataset(samples=samples),
                metrics=ragas_metrics,
                llm=judge_llm,
                embeddings=ragas_embeddings,
                show_progress=False,
            )
            ragas_df = ragas_result.to_pandas()
            for metric_name in RAGAS_METRICS_TO_USE:
                if metric_name in ragas_df.columns:
                    result_df[f"ragas_{metric_name}"] = ragas_df[metric_name].tolist()
        except Exception as e:
            print(f"  [Ragas 계산 실패] {e}")

    out_path = os.path.join(RESULTS_DIR, f"results_{DATASET_TAG}_{exp['name']}.csv")
    result_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"저장: {out_path}")

    return result_df


def print_summary(summary_df: pd.DataFrame) -> None:
    ragas_cols = [c for c in summary_df.columns if c.startswith("평균_ragas_")]

    print("\n" + "=" * 82)
    print("실험 결과 요약 (점수는 전부 높을수록 좋음)")
    print("=" * 82)
    header = f"{'실험':<28}{'임베딩':<10}{'벡터DB':<8}{'LLM':<10}{'프롬프트':<10}{'BERTScore':>11}{'Judge평균':>11}"
    header += "".join(f"{c.replace('평균_ragas_', ''):>16}" for c in ragas_cols)
    header += f"{'환각테스트':>10}"
    print(header)
    print("-" * len(header))
    for _, r in summary_df.iterrows():
        halluc = "통과" if r["환각테스트_통과"] else "미통과"
        line = (
            f"{r['실험']:<28}{r['임베딩']:<10}{r['벡터DB']:<8}{r['LLM']:<10}{r['프롬프트']:<10}"
            f"{r['평균_BERTScore_F1']:>11.4f}{r['평균_LLM평가점수']:>11.2f}"
        )
        line += "".join(f"{r[c]:>16.4f}" if pd.notna(r[c]) else f"{'N/A':>16}" for c in ragas_cols)
        line += f"{halluc:>10}"
        print(line)
    print("=" * 82)


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    questions_df = pd.read_csv(QUESTIONS_PATH)
    if LIMIT_QUESTIONS:
        questions_df = questions_df.head(LIMIT_QUESTIONS)
        print(f"[테스트 모드] 질문 {LIMIT_QUESTIONS}개만 실행합니다.")

    print("PDF 로딩 및 청킹 중...")
    pages = load_pdf_directory("data/raw")
    chunks = chunk_pages(pages)
    print(f"총 {len(chunks)}개 청크 준비 완료")

    # judge는 모든 실험에 동일하게 적용해야 공정한 비교가 됨 -> Solar로 고정
    judge_llm = get_llm("solar")

    summary_rows = []
    for exp in EXPERIMENTS:
        result_df = run_experiment(exp, questions_df, chunks, judge_llm)

        halluc_row = result_df[result_df["Question ID"] == HALLUCINATION_TEST_QID]
        halluc_pass = bool(
            not halluc_row.empty
            and pd.notna(halluc_row["LLM 평가 점수"].iloc[0])
            and halluc_row["LLM 평가 점수"].iloc[0] >= HALLUCINATION_PASS_THRESHOLD
        )

        summary_row = {
            "실험": exp["name"],
            "임베딩": exp["embed_key"],
            "벡터DB": exp["vector_backend"],
            "LLM": exp["llm_key"],
            "프롬프트": exp["prompt_style"],
            "평균_BERTScore_F1": result_df["BERTScore_F1"].mean(),
            "평균_LLM평가점수": result_df["LLM 평가 점수"].mean(skipna=True),
            "환각테스트_통과": halluc_pass,
        }
        if USE_RAGAS:
            for metric_name in RAGAS_METRICS_TO_USE:
                col = f"ragas_{metric_name}"
                if col in result_df.columns:
                    summary_row[f"평균_{col}"] = result_df[col].mean(skipna=True)
        summary_rows.append(summary_row)

    summary_df = pd.DataFrame(summary_rows)
    summary_csv_path = os.path.join(RESULTS_DIR, f"summary_{DATASET_TAG}.csv")
    summary_md_path = os.path.join(RESULTS_DIR, f"summary_{DATASET_TAG}.md")
    summary_df.to_csv(summary_csv_path, index=False, encoding="utf-8-sig")

    # report.pdf / README에 바로 붙여넣을 수 있는 마크다운 표도 같이 생성
    ragas_cols = [c for c in summary_df.columns if c.startswith("평균_ragas_")]
    with open(summary_md_path, "w", encoding="utf-8") as f:
        ragas_headers = "".join(f" {c.replace('평균_ragas_', 'ragas_')} |" for c in ragas_cols)
        f.write(f"| 실험 | 임베딩 | 벡터DB | LLM | 프롬프트 | 평균 BERTScore(F1) | 평균 Judge점수 |{ragas_headers} 환각테스트 |\n")
        f.write("|---|---|---|---|---|---|---|" + "---|" * len(ragas_cols) + "---|\n")
        for _, r in summary_df.iterrows():
            halluc = "통과" if r["환각테스트_통과"] else "미통과"
            ragas_cells = "".join(
                f" {r[c]:.4f} |" if pd.notna(r[c]) else " N/A |" for c in ragas_cols
            )
            f.write(
                f"| {r['실험']} | {r['임베딩']} | {r['벡터DB']} | {r['LLM']} | {r['프롬프트']} "
                f"| {r['평균_BERTScore_F1']:.4f} | {r['평균_LLM평가점수']:.2f} |{ragas_cells} {halluc} |\n"
            )

    print_summary(summary_df)
    print(f"\n요약 저장 완료: {summary_csv_path}, {summary_md_path}")


if __name__ == "__main__":
    main()
