"""
visualize_results.py
- eval/embedding_comparison/, eval/llm_comparison/의 결과 CSV를 모아 하나의 HTML 리포트로 시각화
- 임베딩모델 비교, LLM 비교, 벡터DB 비교, 문항별 히트맵, RAG 답변 비교(정답과 나란히)를 한 페이지에 정리

실행:
  python src/visualize_results.py
결과:
  eval/model_comparison_report.html (브라우저로 열어서 확인)
"""

import json
import os

import pandas as pd

EVAL_DIR = "eval"
OUT_PATH = os.path.join(EVAL_DIR, "model_comparison_report.html")

EMBED_MODELS = ["jhgan", "snunlp", "minilm", "bge_m3"]
LLM_MODELS = ["solar", "groq_llama", "groq_qwen"]

# 통제 비교(같은 임베딩/LLM로 벡터DB만 바꾼 결과) - 별도 폴더 없이 직접 확인한 값
VECTOR_DB_COMPARISON = {
    "chroma": {"bertscore": 0.5725, "judge": 4.67},
    "faiss": {"bertscore": 0.5796, "judge": 4.69},
}


def _load(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def build_data() -> dict:
    data = {"embedding": {}, "llm": {}, "vector_db": VECTOR_DB_COMPARISON}

    for m in EMBED_MODELS:
        path = os.path.join(EVAL_DIR, "embedding_comparison", f"results_questions_faiss_{m}_solar_service.csv")
        df = _load(path)
        data["embedding"][m] = {
            "bertscore": round(df["BERTScore_F1"].mean(), 4),
            "judge": round(df["LLM 평가 점수"].mean(skipna=True), 3),
            "per_q": df.set_index("Question ID")["LLM 평가 점수"].to_dict(),
            "answers": df.set_index("Question ID")["RAG 시스템 답변"].to_dict(),
        }

    for m in LLM_MODELS:
        path = os.path.join(EVAL_DIR, "llm_comparison", f"results_questions_faiss_bge_m3_{m}_service.csv")
        df = _load(path)
        data["llm"][m] = {
            "bertscore": round(df["BERTScore_F1"].mean(), 4),
            "judge": round(df["LLM 평가 점수"].mean(skipna=True), 3),
            "per_q": df.set_index("Question ID")["LLM 평가 점수"].to_dict(),
            "answers": df.set_index("Question ID")["RAG 시스템 답변"].to_dict(),
        }

    q = pd.read_csv(os.path.join(EVAL_DIR, "questions.csv"))
    data["questions"] = q.set_index("Question ID")[["Question", "Ground Truth"]].to_dict("index")

    return data


HTML_TEMPLATE = r"""<!doctype html>
<meta charset="utf-8">
<title>KDT RAG 모델 비교 리포트</title>
<style>
  :root {
    color-scheme: light;
    --surface-1: #fcfcfb; --page: #f9f9f7;
    --text-primary: #0b0b0b; --text-secondary: #52514e; --text-muted: #898781;
    --grid: #e1e0d9; --baseline: #c3c2b7; --border: rgba(11,11,11,0.10);
    --slot-blue: #2a78d6; --slot-orange: #eb6834; --slot-aqua: #1baf7a; --slot-yellow: #eda100;
    --seq-100: #cde2fb; --seq-200: #9ec5f4; --seq-300: #6da7ec; --seq-400: #3987e5;
    --seq-500: #256abf; --seq-650: #104281;
    --good: #0ca30c; --warning: #fab219; --critical: #d03b3b;
  }
  @media (prefers-color-scheme: dark) {
    :root:where(:not([data-theme="light"])) {
      color-scheme: dark; --surface-1: #1a1a19; --page: #0d0d0d;
      --text-primary: #ffffff; --text-secondary: #c3c2b7; --text-muted: #898781;
      --grid: #2c2c2a; --baseline: #383835; --border: rgba(255,255,255,0.10);
      --slot-blue: #3987e5; --slot-orange: #d95926; --slot-aqua: #199e70; --slot-yellow: #c98500;
    }
  }
  :root[data-theme="dark"] {
    color-scheme: dark; --surface-1: #1a1a19; --page: #0d0d0d;
    --text-primary: #ffffff; --text-secondary: #c3c2b7; --text-muted: #898781;
    --grid: #2c2c2a; --baseline: #383835; --border: rgba(255,255,255,0.10);
    --slot-blue: #3987e5; --slot-orange: #d95926; --slot-aqua: #199e70; --slot-yellow: #c98500;
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--page); color: var(--text-primary);
         font-family: system-ui, -apple-system, "Segoe UI", sans-serif; line-height: 1.5; }
  .wrap { max-width: 1080px; margin: 0 auto; padding: 32px 20px 80px; }
  h1 { font-size: 22px; margin: 0 0 4px; }
  .sub { color: var(--text-secondary); font-size: 14px; margin: 0 0 28px; }
  .hero { background: linear-gradient(135deg, var(--slot-blue), var(--slot-aqua));
          border-radius: 16px; padding: 28px; color: #fff; margin-bottom: 32px; }
  .hero .label { font-size: 13px; opacity: 0.85; text-transform: uppercase; letter-spacing: 0.04em; }
  .hero .combo { font-size: 24px; font-weight: 700; margin: 6px 0 18px; }
  .hero-stats { display: flex; gap: 28px; flex-wrap: wrap; }
  .hero-stat .v { font-size: 28px; font-weight: 700; font-variant-numeric: tabular-nums; }
  .hero-stat .k { font-size: 12px; opacity: 0.85; }
  section { margin-bottom: 40px; }
  .card { background: var(--surface-1); border: 1px solid var(--border); border-radius: 12px; padding: 22px 24px; }
  h2 { font-size: 16px; margin: 0 0 4px; }
  .note { color: var(--text-secondary); font-size: 13px; margin: 0 0 18px; }
  .finding { background: color-mix(in srgb, var(--slot-blue) 8%, transparent);
             border-left: 3px solid var(--slot-blue); padding: 10px 14px;
             border-radius: 0 8px 8px 0; font-size: 13px; color: var(--text-secondary); margin-top: 14px; }
  .finding b { color: var(--text-primary); }
  .chart-row { display: flex; gap: 24px; flex-wrap: wrap; }
  .chart-col { flex: 1 1 260px; min-width: 240px; }
  .chart-title { font-size: 12px; color: var(--text-muted); margin-bottom: 10px;
                 text-transform: uppercase; letter-spacing: 0.03em; display: flex; align-items: center; gap: 8px; }
  .axis-note { font-size: 10.5px; color: var(--text-muted); text-transform: none; letter-spacing: 0; font-style: italic; }
  .chart-plot { position: relative; padding: 0 4px 0 40px; }
  .grid-line { position: absolute; left: 40px; right: 0; border-top: 1px solid var(--grid); }
  .grid-label { position: absolute; left: -40px; top: -7px; width: 34px; text-align: right;
                font-size: 10.5px; color: var(--text-muted); font-variant-numeric: tabular-nums; }
  .bars { display: flex; align-items: flex-end; gap: 14px; padding: 0; position: relative; z-index: 1; }
  .bars.tall { height: 220px; }
  .bars.normal { height: 180px; }
  .bar-item { flex: 1; display: flex; flex-direction: column; align-items: center;
              justify-content: flex-end; height: 100%; position: relative; }
  .bar { width: 100%; max-width: 46px; border-radius: 4px 4px 0 0; position: relative; transition: filter 0.15s; }
  .bar:hover { filter: brightness(1.08); }
  .bar.winner { box-shadow: 0 0 0 2px var(--text-primary) inset; }
  .bar-val { font-size: 12px; font-weight: 700; margin-bottom: 4px; font-variant-numeric: tabular-nums; }
  .bar-label { font-size: 11px; color: var(--text-secondary); margin-top: 8px; text-align: center; }
  .winner-badge { position: absolute; top: -18px; left: 50%; transform: translateX(-50%);
                  font-size: 10px; color: var(--good); font-weight: 700; white-space: nowrap; }
  .stat-pill { display: inline-flex; align-items: center; gap: 5px; font-size: 11px; font-weight: 700;
               color: var(--good); background: color-mix(in srgb, var(--good) 14%, transparent);
               padding: 3px 10px; border-radius: 999px; text-transform: none; letter-spacing: 0; }
  table.heat { border-collapse: collapse; width: 100%; font-size: 12px; }
  table.heat th, table.heat td { padding: 6px 8px; text-align: center; border: 1px solid var(--grid); }
  table.heat th { color: var(--text-secondary); font-weight: 600; font-size: 11px; }
  table.heat td.qcell { text-align: left; color: var(--text-secondary); max-width: 260px; font-size: 11.5px; }
  .heat-cell { font-variant-numeric: tabular-nums; font-weight: 600; cursor: default; }
  .heat-tables { display: flex; gap: 28px; flex-wrap: wrap; }
  .heat-tables > div { flex: 1 1 380px; min-width: 320px; }
  .answers { display: flex; flex-direction: column; gap: 14px; }
  .qa-block { border: 1px solid var(--border); border-radius: 10px; padding: 16px 18px; }
  .qa-q { font-size: 13.5px; font-weight: 600; margin-bottom: 6px; }
  .qa-gt { font-size: 12.5px; color: var(--text-secondary); margin-bottom: 12px; padding: 8px 10px;
           background: color-mix(in srgb, var(--good) 10%, transparent); border-radius: 6px; }
  .qa-gt b { color: var(--text-primary); }
  .model-ans { display: grid; grid-template-columns: 130px 1fr; gap: 10px; align-items: start;
               padding: 8px 0; border-top: 1px solid var(--grid); font-size: 12.5px; }
  .model-ans:first-of-type { border-top: none; }
  .model-name { display: flex; align-items: center; gap: 6px; font-weight: 600; }
  .status-badge { display: inline-flex; align-items: center; gap: 4px; font-size: 10.5px;
                   font-weight: 700; padding: 2px 7px; border-radius: 999px; }
  .status-good { background: color-mix(in srgb, var(--good) 16%, transparent); color: var(--good); }
  .status-warn { background: color-mix(in srgb, var(--warning) 22%, transparent); color: #8a5a00; }
  .status-bad { background: color-mix(in srgb, var(--critical) 16%, transparent); color: var(--critical); }
  .ans-text { color: var(--text-secondary); white-space: pre-wrap; }
  .conclusion ul { margin: 6px 0 0; padding-left: 20px; font-size: 13px; color: var(--text-secondary); }
  .conclusion li { margin-bottom: 6px; }
  .tooltip { position: fixed; pointer-events: none; z-index: 50; background: var(--text-primary);
             color: var(--surface-1); font-size: 11.5px; padding: 6px 9px; border-radius: 6px;
             max-width: 260px; opacity: 0; transition: opacity 0.1s; }
</style>
<body>
<div class="wrap">
  <h1>KDT RAG 챗봇 — 모델 비교 종합 리포트</h1>
  <p class="sub">임베딩모델 × 벡터DB × LLM × 프롬프트 비교 실험 결과 (질문 15문항, 실측값 기준)</p>

  <div class="hero">
    <div class="label">최종 선정 조합</div>
    <div class="combo">임베딩 BAAI/bge-m3 + FAISS + LLM Groq Llama-3.3-70B + Service 프롬프트</div>
    <div class="hero-stats">
      <div class="hero-stat"><div class="v">15 / 15</div><div class="k">bge-m3 임베딩 만점 문항</div></div>
      <div class="hero-stat"><div class="v" id="hero-judge">-</div><div class="k">Groq-Llama Judge 평균</div></div>
      <div class="hero-stat"><div class="v" id="hero-bert">-</div><div class="k">Groq-Llama BERTScore</div></div>
    </div>
  </div>

  <section><div class="card">
    <h2>벡터DB 비교 — Chroma vs FAISS</h2>
    <p class="note">같은 임베딩(snunlp)·LLM(Solar)으로 통제한 비교</p>
    <div class="chart-row">
      <div class="chart-col"><div class="chart-title">BERTScore</div><div class="chart-plot"><div class="bars normal" id="db-bert"></div></div></div>
      <div class="chart-col"><div class="chart-title">Judge 평균</div><div class="chart-plot"><div class="bars normal" id="db-judge"></div></div></div>
    </div>
    <div class="finding"><b>결론:</b> 거의 차이 없음 — 벡터DB 종류는 검색 품질에 영향을 주지 않음.</div>
  </div></section>

  <section><div class="card">
    <h2>임베딩모델 비교 (4종) <span class="stat-pill">★ 오늘의 핵심 지표</span></h2>
    <p class="note">벡터DB=FAISS, LLM=Solar, 프롬프트=service 고정 — 이 프로젝트에서 가장 큰 성능 차이를 만든 축</p>
    <div class="chart-row">
      <div class="chart-col"><div class="chart-title">BERTScore <span class="axis-note" id="embed-bert-axis"></span></div><div class="chart-plot"><div class="bars tall" id="embed-bert"></div></div></div>
      <div class="chart-col"><div class="chart-title">Judge 평균 <span class="axis-note" id="embed-judge-axis"></span></div><div class="chart-plot"><div class="bars tall" id="embed-judge"></div></div></div>
    </div>
    <div class="finding"><b>핵심 발견:</b> bge-m3만 15문항 전부 정답(만점 <span class="stat-pill">15/15</span>). 나머지 세 모델은 각자 다른 문항에서 실수함(jhgan→Q5, snunlp→Q3·Q9, minilm→Q3·Q5).</div>
  </div></section>

  <section><div class="card">
    <h2>LLM 비교 (3종)</h2>
    <p class="note">임베딩=bge-m3, 벡터DB=FAISS, 프롬프트=service 고정</p>
    <div class="chart-row">
      <div class="chart-col"><div class="chart-title">BERTScore <span class="axis-note" id="llm-bert-axis"></span></div><div class="chart-plot"><div class="bars normal" id="llm-bert"></div></div></div>
      <div class="chart-col"><div class="chart-title">Judge 평균 <span class="axis-note" id="llm-judge-axis"></span></div><div class="chart-plot"><div class="bars normal" id="llm-judge"></div></div></div>
    </div>
    <div class="finding"><b>핵심 발견:</b> 무료 모델인 Groq-Llama가 유료 Solar보다도 우수.</div>
  </div></section>

  <section><div class="card">
    <h2>문항별 점수 히트맵</h2>
    <p class="note">각 셀 = Judge 점수(0~5). 색이 진할수록 높은 점수.</p>
    <div class="heat-tables">
      <div><div class="chart-title">임베딩모델별 (LLM=Solar)</div><div id="heat-embed"></div></div>
      <div><div class="chart-title">LLM별 (임베딩=bge-m3)</div><div id="heat-llm"></div></div>
    </div>
  </div></section>

  <section><div class="card">
    <h2>RAG 시스템 답변 비교 — 모델별로 갈린 문항</h2>
    <p class="note">정답(Ground Truth)과 각 모델의 실제 답변을 나란히 비교</p>
    <div class="answers" id="qa-compare"></div>
  </div></section>

  <section><div class="card conclusion">
    <h2>결론</h2>
    <ul>
      <li><b>최종 모델: bge-m3(임베딩) + FAISS + Groq Llama-3.3-70B + service 프롬프트.</b></li>
      <li>벡터DB 종류(Chroma/FAISS)는 성능에 영향이 없어 관리 편의성 기준으로 FAISS 채택.</li>
      <li>검색 특화 학습 여부가 한국어 특화 여부보다 검색 품질에 더 큰 영향을 준다는 것을 실측으로 규명.</li>
    </ul>
  </div></section>
</div>
<div class="tooltip" id="tooltip"></div>
<script>
const DATA = __DATA_JSON__;
const SLOTS = ["var(--slot-blue)", "var(--slot-orange)", "var(--slot-aqua)", "var(--slot-yellow)"];
const EMBED_ORDER = ["jhgan", "snunlp", "minilm", "bge_m3"];
const EMBED_LABEL = {jhgan: "jhgan", snunlp: "snunlp", minilm: "minilm", bge_m3: "bge-m3"};
const LLM_ORDER = ["solar", "groq_llama", "groq_qwen"];
const LLM_LABEL = {solar: "Solar", groq_llama: "Groq-Llama", groq_qwen: "Groq-Qwen"};

document.getElementById('hero-judge').textContent = DATA.llm.groq_llama.judge.toFixed(2);
document.getElementById('hero-bert').textContent = DATA.llm.groq_llama.bertscore.toFixed(3);

const tooltip = document.getElementById('tooltip');
function showTip(e, text) {
  tooltip.textContent = text; tooltip.style.opacity = 1;
  tooltip.style.left = (e.clientX + 14) + 'px'; tooltip.style.top = (e.clientY + 14) + 'px';
}
function hideTip() { tooltip.style.opacity = 0; }

// 값이 좁은 범위에 몰려있으면(예: BERTScore 0.60~0.62) 0부터 그리면 막대 높이 차이가
// 안 보이므로, 데이터 min/max에 여유를 두고 축을 확대(zoom)한다. 대신 눈금+수치를
// 명시적으로 표시해서 "0부터가 아니다"를 숨기지 않는다 (막대그래프 축 조작 문제 방지).
function computeDomain(values, hardMin) {
  const dataMin = Math.min(...values);
  const dataMax = Math.max(...values);
  const range = dataMax - dataMin;
  const pad = range > 0 ? range * 0.7 : Math.max(dataMax * 0.05, 0.02);
  return { min: Math.max(hardMin, dataMin - pad), max: dataMax + pad };
}

function renderBars(containerId, items, hardMin, fmt, winnerKey, axisNoteId) {
  const el = document.getElementById(containerId);
  const plot = el.parentElement;
  const domain = computeDomain(items.map(it => it.value), hardMin);
  const span = domain.max - domain.min || 1;

  // gridlines (4단계)
  const gridWrap = document.createElement('div');
  const steps = 4;
  for (let s = 0; s <= steps; s++) {
    const v = domain.min + (span * s / steps);
    const line = document.createElement('div');
    line.className = 'grid-line';
    line.style.bottom = `${(s / steps) * 100}%`;
    line.innerHTML = `<span class="grid-label">${fmt(v)}</span>`;
    gridWrap.appendChild(line);
  }
  plot.insertBefore(gridWrap, el);

  if (axisNoteId) {
    const note = document.getElementById(axisNoteId);
    if (note) note.textContent = `(축 확대: ${fmt(domain.min)}~${fmt(domain.max)})`;
  }

  items.forEach((it, i) => {
    const wrap = document.createElement('div');
    wrap.className = 'bar-item';
    const pct = Math.max(2, ((it.value - domain.min) / span) * 100);
    const isWinner = winnerKey && it.key === winnerKey;
    wrap.innerHTML = `<div class="bar-val">${fmt(it.value)}</div>
      <div class="bar ${isWinner ? 'winner' : ''}" style="height:${pct}%; background:${SLOTS[i % SLOTS.length]}">${isWinner ? '<div class="winner-badge">&#9733; 최고</div>' : ''}</div>
      <div class="bar-label">${it.label}</div>`;
    const bar = wrap.querySelector('.bar');
    bar.addEventListener('mousemove', (e) => showTip(e, `${it.label}: ${fmt(it.value)}`));
    bar.addEventListener('mouseleave', hideTip);
    el.appendChild(wrap);
  });
}

const dbBert = [{key:'chroma', label:'Chroma', value:DATA.vector_db.chroma.bertscore}, {key:'faiss', label:'FAISS', value:DATA.vector_db.faiss.bertscore}];
const dbJudge = [{key:'chroma', label:'Chroma', value:DATA.vector_db.chroma.judge}, {key:'faiss', label:'FAISS', value:DATA.vector_db.faiss.judge}];
renderBars('db-bert', dbBert, 0, v => v.toFixed(3));
renderBars('db-judge', dbJudge, 0, v => v.toFixed(2));

const embedBert = EMBED_ORDER.map(k => ({key:k, label:EMBED_LABEL[k], value:DATA.embedding[k].bertscore}));
const embedJudge = EMBED_ORDER.map(k => ({key:k, label:EMBED_LABEL[k], value:DATA.embedding[k].judge}));
renderBars('embed-bert', embedBert, 0, v => v.toFixed(3), 'bge_m3', 'embed-bert-axis');
renderBars('embed-judge', embedJudge, 0, v => v.toFixed(2), 'bge_m3', 'embed-judge-axis');

const llmBert = LLM_ORDER.map(k => ({key:k, label:LLM_LABEL[k], value:DATA.llm[k].bertscore}));
const llmJudge = LLM_ORDER.map(k => ({key:k, label:LLM_LABEL[k], value:DATA.llm[k].judge}));
renderBars('llm-bert', llmBert, 0, v => v.toFixed(3), 'groq_llama', 'llm-bert-axis');
renderBars('llm-judge', llmJudge, 0, v => v.toFixed(2), 'groq_llama', 'llm-judge-axis');

function seqColor(score) {
  const steps = ['--seq-100','--seq-200','--seq-300','--seq-400','--seq-500','--seq-650'];
  const idx = Math.max(0, Math.min(steps.length - 1, Math.round((score / 5) * (steps.length - 1))));
  return `var(${steps[idx]})`;
}
function buildHeatTable(containerId, modelOrder, modelLabels, modelData) {
  const el = document.getElementById(containerId);
  const qids = Object.keys(DATA.questions).map(Number).sort((a,b)=>a-b);
  let html = '<table class="heat"><thead><tr><th style="text-align:left">문항</th>';
  modelOrder.forEach(k => html += `<th>${modelLabels[k]}</th>`);
  html += '</tr></thead><tbody>';
  qids.forEach(qid => {
    const q = DATA.questions[qid];
    const qShort = q.Question.length > 34 ? q.Question.slice(0,34) + '…' : q.Question;
    html += `<tr><td class="qcell" title="${q.Question.replace(/"/g,'&quot;')}">Q${qid}. ${qShort}</td>`;
    modelOrder.forEach(k => {
      const score = modelData[k].per_q[String(qid)];
      const bg = seqColor(score === undefined ? 0 : score);
      html += `<td class="heat-cell" style="background:${bg}" data-q="${qid}" data-m="${k}">${score}</td>`;
    });
    html += '</tr>';
  });
  html += '</tbody></table>';
  el.innerHTML = html;
  el.querySelectorAll('.heat-cell').forEach(cell => {
    cell.addEventListener('mousemove', (e) => {
      showTip(e, `${modelLabels[cell.dataset.m]} · Q${cell.dataset.q}: ${cell.textContent}점`);
    });
    cell.addEventListener('mouseleave', hideTip);
  });
}
buildHeatTable('heat-embed', EMBED_ORDER, EMBED_LABEL, DATA.embedding);
buildHeatTable('heat-llm', LLM_ORDER, LLM_LABEL, DATA.llm);

const HIGHLIGHT_QIDS = [3, 5, 9];
function statusFor(score) {
  if (score >= 5) return {cls:'status-good', label:'정답'};
  if (score >= 3) return {cls:'status-warn', label:'부분정답'};
  return {cls:'status-bad', label:'오답'};
}
function renderQA() {
  const el = document.getElementById('qa-compare');
  HIGHLIGHT_QIDS.forEach(qid => {
    const q = DATA.questions[qid];
    const block = document.createElement('div');
    block.className = 'qa-block';
    let modelsHtml = '';
    EMBED_ORDER.forEach((k, i) => {
      const score = DATA.embedding[k].per_q[String(qid)];
      const ans = DATA.embedding[k].answers[String(qid)];
      const st = statusFor(score);
      modelsHtml += `<div class="model-ans">
        <div class="model-name"><span style="width:8px;height:8px;border-radius:2px;background:${SLOTS[i % SLOTS.length]};display:inline-block"></span>${EMBED_LABEL[k]}
          <span class="status-badge ${st.cls}">${st.label} ${score}</span></div>
        <div class="ans-text">${ans}</div>
      </div>`;
    });
    block.innerHTML = `<div class="qa-q">Q${qid}. ${q.Question}</div>
      <div class="qa-gt"><b>정답:</b> ${q['Ground Truth']}</div>${modelsHtml}`;
    el.appendChild(block);
  });
}
renderQA();
</script>
"""


def main():
    data = build_data()
    html = HTML_TEMPLATE.replace("__DATA_JSON__", json.dumps(data, ensure_ascii=False))
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"저장 완료: {OUT_PATH}")


if __name__ == "__main__":
    main()
