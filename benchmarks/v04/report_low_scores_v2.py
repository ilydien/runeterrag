"""Report HTML RAGAS v2 dengan trace intermediate dan filter diagnostik."""

from __future__ import annotations

import argparse
import html
import json
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS = ROOT / "benchmarks" / "runs" / "v05" / "ragas_v2" / "ragas_results.json"
DEFAULT_GENERATION = (
    ROOT / "benchmarks" / "runs" / "v05" / "ragas_v2" / "generation_hybrid.jsonl"
)
DEFAULT_TRACES = ROOT / "benchmarks" / "runs" / "v05" / "ragas_v2" / "ragas_traces.jsonl"
DEFAULT_OUTPUT = ROOT / "benchmarks" / "runs" / "v05" / "ragas_v2" / "ragas_low_scores.html"

METRICS = ("faithfulness", "answer_relevancy")
GROUPS = ("normal", "refusal", "fallback")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def as_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def score_text(value: float | None) -> str:
    return f"{value:.3f}" if value is not None else "—"


def esc(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def summary_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    result = {group: 0 for group in GROUPS}
    for row in rows:
        result[row["group"]] = result.get(row["group"], 0) + 1
    return result


def load_traces(path: Path) -> dict[str, dict[str, dict[str, Any]]]:
    if not path.exists():
        return {}
    result: dict[str, dict[str, dict[str, Any]]] = {}
    for trace in read_jsonl(path):
        query_id = str(trace.get("query_id") or "")
        metric = str(trace.get("metric") or "")
        if query_id and metric:
            result.setdefault(query_id, {})[metric] = trace
    return result


def metric_status(
    value: float | None,
    trace: dict[str, Any] | None,
) -> str:
    if trace and trace.get("validation_status") == "invalid":
        return "invalid"
    if value is None:
        return "missing"
    return "valid"


def load_rows(
    results_path: Path,
    generation_path: Path,
    traces_path: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    summary = payload.get("summary") or {}
    generation = {
        str(row.get("query_id")): row
        for row in read_jsonl(generation_path)
        if row.get("query_id")
    }
    traces = load_traces(traces_path)
    rows: list[dict[str, Any]] = []
    for score in payload.get("scores") or []:
        query_id = str(score.get("query_id") or "")
        gen = generation.get(query_id, {})
        trace = traces.get(query_id, {})
        faithfulness = as_float(score.get("faithfulness"))
        answer_relevancy = as_float(score.get("answer_relevancy"))
        f_trace = trace.get("faithfulness")
        r_trace = trace.get("answer_relevancy")
        group = str(gen.get("response_status") or "")
        if group not in GROUPS:
            group = "fallback" if not gen.get("llm_used", True) else "normal"
        rows.append(
            {
                "query_id": query_id,
                "category": str(score.get("category") or gen.get("category") or ""),
                "split": str(score.get("split") or gen.get("split") or ""),
                "question": str(score.get("user_input") or gen.get("question") or ""),
                "answer": str(score.get("response") or gen.get("answer") or ""),
                "contexts": score.get("retrieved_contexts")
                or gen.get("generation_contexts")
                or gen.get("contexts")
                or [],
                "citations": gen.get("citations") or [],
                "card_codes": score.get("card_codes") or gen.get("card_codes") or [],
                "llm_used": bool(gen.get("llm_used", True)),
                "group": group,
                "faithfulness": faithfulness,
                "answer_relevancy": answer_relevancy,
                "faithfulness_status": metric_status(faithfulness, f_trace),
                "answer_relevancy_status": metric_status(answer_relevancy, r_trace),
                "trace": trace,
                "gen_meta": {
                    "retrieved_count": len(gen.get("retrieved_card_codes") or []),
                    "supplied_count": len(gen.get("generation_card_codes") or []),
                    "context_count": gen.get("context_count"),
                    "context_hash": gen.get("context_hash"),
                    "response_status": gen.get("response_status"),
                    "generation_model": gen.get("generation_model"),
                    "prompt_version": gen.get("generation_prompt_version")
                    or gen.get("prompt_version"),
                    "context_schema_version": gen.get("context_schema_version"),
                },
            }
        )
    rows.sort(key=worst_score)
    return rows, summary


def worst_score(row: dict[str, Any]) -> float:
    values = [
        row["faithfulness"] if row["faithfulness"] is not None else 2.0,
        row["answer_relevancy"] if row["answer_relevancy"] is not None else 2.0,
    ]
    return min(values)


def render_contexts(contexts: list[str]) -> str:
    if not contexts:
        return '<span class="muted">(tidak ada context)</span>'
    return "".join(
        f'<div class="context">{esc(context)}</div>' for context in contexts
    )


def render_generation(row: dict[str, Any]) -> str:
    meta = row["gen_meta"]
    return f"""
    <section class="trace-block">
      <h4>Generation</h4>
      <p><strong>Question:</strong> {esc(row['question'])}</p>
      <p><strong>Answer:</strong></p>
      <pre>{esc(row['answer']) or '(kosong)'}</pre>
      <p>
        retrieved={meta['retrieved_count']} ·
        supplied={meta['supplied_count']} ·
        context_count={esc(meta['context_count'])} ·
        status={esc(meta['response_status'])}
      </p>
      <p>citations={len(row['citations'])} · card_codes={esc(', '.join(row['card_codes']))}</p>
      <p>model={esc(meta['generation_model'])} · prompt={esc(meta['prompt_version'])} ·
         context_schema={esc(meta['context_schema_version'])}</p>
      <p>context_hash=<code>{esc(meta['context_hash'])}</code></p>
      <details><summary>Actual generation contexts ({len(row['contexts'])})</summary>
        {render_contexts(row['contexts'])}
      </details>
    </section>
    """


def render_faithfulness(row: dict[str, Any]) -> str:
    trace = row["trace"].get("faithfulness") or {}
    statements = trace.get("extracted_statements") or []
    judgments = trace.get("judgments") or []
    judgment_rows = "".join(
        "<tr>"
        f"<td>{esc(item.get('i'))}</td>"
        f"<td>{esc(item.get('statement'))}</td>"
        f"<td>{esc(item.get('verdict'))}</td>"
        f"<td>{esc(item.get('reason'))}</td>"
        "</tr>"
        for item in judgments
    )
    statement_items = "".join(
        f"<li>{esc(statement)}</li>" for statement in statements
    ) or '<li class="muted">(tidak ada statement)</li>'
    return f"""
    <section class="trace-block">
      <h4>Faithfulness trace</h4>
      <p>status={esc(trace.get('validation_status'))} ·
         score={score_text(as_float(trace.get('score')))} ·
         supported={esc(trace.get('n_supported'))}/{esc(trace.get('n_statements'))} ·
         retries={esc(trace.get('retries', trace.get('statement_retries')))}</p>
      <p>cache={esc(trace.get('cache'))}</p>
      <details><summary>Extracted statements ({len(statements)})</summary>
        <ul>{statement_items}</ul>
      </details>
      <details><summary>Verdicts and reasons ({len(judgments)})</summary>
        <table class="trace-table"><thead><tr><th>i</th><th>Statement</th><th>Verdict</th><th>Reason</th></tr></thead>
        <tbody>{judgment_rows}</tbody></table>
      </details>
      <details><summary>Validation errors</summary>
        <pre>{esc(json.dumps(trace.get('validation_errors') or [], ensure_ascii=False, indent=2))}</pre>
      </details>
    </section>
    """


def render_answer_relevancy(row: dict[str, Any]) -> str:
    trace = row["trace"].get("answer_relevancy") or {}
    questions = trace.get("generated_questions") or []
    question_rows = "".join(
        "<tr>"
        f"<td>{esc(item.get('i'))}</td>"
        f"<td>{esc(item.get('question'))}</td>"
        f"<td>{esc(item.get('noncommittal'))}</td>"
        f"<td>{esc(item.get('cosine'))}</td>"
        "</tr>"
        for item in questions
    )
    return f"""
    <section class="trace-block">
      <h4>Answer relevancy trace</h4>
      <p>status={esc(trace.get('validation_status'))} ·
         score={score_text(as_float(trace.get('score')))} ·
         strictness={esc(trace.get('strictness'))} ·
         retries={esc(trace.get('retries'))} ·
         mean_cosine={esc(trace.get('mean_cosine'))}</p>
      <p>cache={esc(trace.get('cache'))}</p>
      <details><summary>Generated questions ({len(questions)})</summary>
        <table class="trace-table"><thead><tr><th>i</th><th>Question</th><th>Noncommittal</th><th>Cosine</th></tr></thead>
        <tbody>{question_rows}</tbody></table>
      </details>
      <details><summary>Raw structured output</summary>
        <pre>{esc(json.dumps(trace.get('raw_output'), ensure_ascii=False, indent=2))}</pre>
      </details>
    </section>
    """


def render_diagnostics(row: dict[str, Any]) -> str:
    trace = row["trace"]
    return f"""
    <section class="trace-block">
      <h4>Diagnostics</h4>
      <p>context_hash=<code>{esc(row['gen_meta']['context_hash'])}</code></p>
      <p>faithfulness_status={esc(row['faithfulness_status'])} ·
         answer_relevancy_status={esc(row['answer_relevancy_status'])}</p>
      <details><summary>Trace metadata</summary>
        <pre>{esc(json.dumps(trace, ensure_ascii=False, indent=2))}</pre>
      </details>
    </section>
    """


def render_rows(rows: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for row in rows:
        f_value = row["faithfulness"]
        r_value = row["answer_relevancy"]
        f_attr = "" if f_value is None else f"{f_value:.6f}"
        r_attr = "" if r_value is None else f"{r_value:.6f}"
        answer = row["answer"]
        preview = answer[:360] + ("…" if len(answer) > 360 else "")
        group = row["group"]
        parts.append(
            f"""
            <tr data-f="{f_attr}" data-r="{r_attr}"
                data-group="{esc(group)}"
                data-category="{esc(row['category'])}"
                data-query="{esc(row['query_id'].lower())}"
                data-f-status="{esc(row['faithfulness_status'])}"
                data-r-status="{esc(row['answer_relevancy_status'])}">
              <td class="query-cell">
                <div class="qid">{esc(row['query_id'])}</div>
                <div class="question">{esc(row['question'])}</div>
              </td>
              <td>
                <span class="badge category">{esc(row['category'])}</span>
                <div class="muted">{esc(row['split'])}</div>
              </td>
              <td class="score-cell">
                <span class="score" data-score="f">{score_text(f_value)}</span>
                <div class="muted">{esc(row['faithfulness_status'])}</div>
              </td>
              <td class="score-cell">
                <span class="score" data-score="r">{score_text(r_value)}</span>
                <div class="muted">{esc(row['answer_relevancy_status'])}</div>
              </td>
              <td><span class="badge group-{esc(group)}">{esc(group)}</span></td>
              <td class="answer-cell">
                <div class="answer-preview">{esc(preview)}</div>
                <details>
                  <summary>Detail generation, RAGAS trace, diagnostics</summary>
                  {render_generation(row)}
                  {render_faithfulness(row)}
                  {render_answer_relevancy(row)}
                  {render_diagnostics(row)}
                </details>
              </td>
            </tr>
            """
        )
    return "".join(parts)


def render_report(
    rows: list[dict[str, Any]],
    summary: dict[str, Any],
    *,
    f_threshold: float,
    r_threshold: float,
    results_path: Path,
    generation_path: Path,
    traces_path: Path,
) -> str:
    counts = summary_counts(rows)
    invalid = sum(
        1
        for row in rows
        if "invalid" in (row["faithfulness_status"], row["answer_relevancy_status"])
    )
    missing = sum(
        1
        for row in rows
        if "missing" in (row["faithfulness_status"], row["answer_relevancy_status"])
    )
    categories = sorted({row["category"] for row in rows if row["category"]})
    f_mean = score_text(as_float((summary.get("faithfulness") or {}).get("mean")))
    r_mean = score_text(as_float((summary.get("answer_relevancy") or {}).get("mean")))
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")
    return f"""<!doctype html>
<html lang="id">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RAGAS v2 Low Scores</title>
<style>
:root {{ --bg:#f5f4ef; --panel:#fff; --ink:#202124; --muted:#6b7280; --line:#d8d5ca;
  --blue:#1d4ed8; --blue-soft:#e8efff; --red:#b42318; --red-soft:#fee4e2;
  --amber:#9a6700; --amber-soft:#fff1c2; --green:#166534; --green-soft:#e6f4e8;
  --shadow:0 8px 24px rgba(32,33,36,.08); }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:radial-gradient(circle at top left,#fffdf5 0,var(--bg) 42%);
  color:var(--ink); font-family:Inter,ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif; line-height:1.45; }}
main {{ max-width:1680px; margin:0 auto; padding:28px 24px 56px; }}
h1 {{ margin:0 0 4px; font-size:clamp(1.55rem,2.6vw,2.35rem); letter-spacing:-.03em; }}
.subtitle,.muted {{ color:var(--muted); }}
.stats {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(145px,1fr)); gap:10px; margin:18px 0; }}
.stat,.controls,.table-wrap {{ background:var(--panel); border:1px solid var(--line); border-radius:14px; box-shadow:var(--shadow); }}
.stat {{ padding:13px 15px; }}
.stat .value {{ display:block; font-size:1.45rem; font-weight:750; }}
.stat .label {{ color:var(--muted); font-size:.78rem; text-transform:uppercase; letter-spacing:.08em; }}
.controls {{ display:flex; flex-wrap:wrap; gap:12px 16px; align-items:end; padding:14px 16px; margin-bottom:12px; }}
.control {{ display:grid; gap:5px; }}
.control label {{ color:var(--muted); font-size:.78rem; font-weight:650; text-transform:uppercase; letter-spacing:.06em; }}
input[type="number"],input[type="text"],select,button {{ min-height:36px; border:1px solid var(--line); border-radius:9px; padding:6px 9px; background:#fff; color:var(--ink); font:inherit; }}
input[type="number"] {{ width:90px; }} input[type="text"] {{ width:118px; }}
button {{ cursor:pointer; }} button:hover {{ border-color:var(--blue); color:var(--blue); }}
.visible-count {{ margin-left:auto; color:var(--muted); font-size:.9rem; }}
.note {{ background:var(--blue-soft); border:1px solid #c7d5ff; border-radius:12px; padding:11px 14px; margin-bottom:14px; color:#1e3a8a; font-size:.92rem; }}
.table-wrap {{ overflow:auto; }}
table {{ width:100%; min-width:1200px; border-collapse:collapse; table-layout:fixed; }}
th {{ position:sticky; top:0; z-index:1; background:#f1efe7; color:#4b5563; font-size:.72rem; text-transform:uppercase; letter-spacing:.08em; text-align:left; padding:11px 12px; border-bottom:1px solid var(--line); }}
td {{ vertical-align:top; padding:13px 12px; border-bottom:1px solid #eceae2; }}
tbody tr:hover {{ background:#fbfaf6; }}
th:nth-child(1) {{ width:22%; }} th:nth-child(2) {{ width:11%; }} th:nth-child(3),th:nth-child(4) {{ width:8%; }} th:nth-child(5) {{ width:8%; }} th:nth-child(6) {{ width:43%; }}
.qid {{ font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-weight:750; color:var(--blue); }}
.question {{ font-weight:600; }}
.badge {{ display:inline-block; border-radius:999px; padding:2px 8px; font-size:.72rem; font-weight:700; white-space:nowrap; }}
.category {{ background:#eef0f3; color:#374151; }}
.group-normal {{ background:var(--green-soft); color:var(--green); }}
.group-refusal {{ background:var(--red-soft); color:var(--red); }}
.group-fallback {{ background:var(--amber-soft); color:var(--amber); }}
.score-cell {{ text-align:right; }}
.score {{ display:inline-block; min-width:58px; text-align:center; border-radius:8px; padding:3px 7px; font-weight:750; font-variant-numeric:tabular-nums; }}
.score.ok {{ background:var(--green-soft); color:var(--green); }}
.score.warn {{ background:var(--amber-soft); color:var(--amber); }}
.score.critical {{ background:var(--red-soft); color:var(--red); }}
.answer-preview {{ color:#374151; font-size:.9rem; }}
details {{ margin-top:8px; }} summary {{ cursor:pointer; color:var(--blue); font-size:.82rem; font-weight:650; }}
.trace-block {{ margin-top:12px; border-top:1px dashed var(--line); padding-top:10px; }}
.trace-block h4 {{ margin:0 0 6px; font-size:.92rem; }}
.trace-block pre,.context {{ background:#f8f7f2; border:1px solid #e6e2d7; border-radius:8px; padding:7px 9px; white-space:pre-wrap; overflow-wrap:anywhere; font-size:.78rem; }}
.context {{ font-family:ui-monospace,SFMono-Regular,Menlo,monospace; margin-top:5px; }}
.trace-table {{ width:100%; min-width:0; margin:6px 0; table-layout:auto; }}
.trace-table th,.trace-table td {{ padding:5px 6px; font-size:.78rem; }}
.empty {{ display:none; text-align:center; padding:36px; color:var(--muted); }}
footer {{ margin-top:14px; color:var(--muted); font-size:.78rem; overflow-wrap:anywhere; }}
@media(max-width:760px) {{ main {{ padding:18px 12px 36px; }} .visible-count {{ margin-left:0; width:100%; }} }}
</style>
</head>
<body>
<main>
  <header><h1>RAGAS v2 Low Scores</h1>
    <p class="subtitle">Faithfulness, answer relevancy, response status, dan trace · {esc(generated_at)}</p></header>
  <section class="stats" aria-label="Ringkasan">
    <div class="stat"><span class="value">{len(rows)}</span><span class="label">Total query</span></div>
    <div class="stat"><span class="value">{counts.get('normal',0)}</span><span class="label">Normal</span></div>
    <div class="stat"><span class="value">{counts.get('refusal',0)}</span><span class="label">Refusal</span></div>
    <div class="stat"><span class="value">{counts.get('fallback',0)}</span><span class="label">Fallback</span></div>
    <div class="stat"><span class="value">{invalid}</span><span class="label">Invalid metric</span></div>
    <div class="stat"><span class="value">{missing}</span><span class="label">Missing metric</span></div>
    <div class="stat"><span class="value">{f_mean}</span><span class="label">Mean faithfulness</span></div>
    <div class="stat"><span class="value">{r_mean}</span><span class="label">Mean answer relevancy</span></div>
  </section>
  <section class="controls" aria-label="Filter">
    <div class="control"><label for="mode">Tampilkan</label><select id="mode">
      <option value="or">F atau AR rendah</option><option value="both">F dan AR rendah</option>
      <option value="f">F rendah saja</option><option value="r">AR rendah saja</option><option value="all">Semua</option>
    </select></div>
    <div class="control"><label for="f-threshold">Faithfulness &lt;</label><input id="f-threshold" type="number" min="0" max="1" step="0.05" value="{f_threshold:.2f}"></div>
    <div class="control"><label for="r-threshold">Answer relevancy &lt;</label><input id="r-threshold" type="number" min="0" max="1" step="0.05" value="{r_threshold:.2f}"></div>
    <div class="control"><label for="group">Response status</label><select id="group">
      <option value="all">Semua</option><option value="normal">Normal</option><option value="refusal">Refusal</option><option value="fallback">Fallback</option>
    </select></div>
    <div class="control"><label for="category">Kategori</label><select id="category">
      <option value="all">Semua</option>{''.join(f'<option value="{esc(value)}">{esc(value)}</option>' for value in categories)}
    </select></div>
    <div class="control"><label for="query">Query ID</label><input id="query" type="text" placeholder="mis. SF19"></div>
    <div class="control"><label for="status">Metric status</label><select id="status">
      <option value="all">Semua</option><option value="invalid">Invalid</option><option value="missing">Missing</option><option value="invalid_or_missing">Invalid atau missing</option>
    </select></div>
    <button id="reset" type="button">Reset</button>
    <div class="visible-count" id="visible-count"></div>
  </section>
  <div class="note">Trace diambil dari pemanggilan RAGAS yang benar-benar menghasilkan skor. Invalid/missing bukan nol. Refusal dan fallback dipisahkan dari jawaban normal.</div>
  <div class="table-wrap"><table><thead><tr>
    <th>Query</th><th>Kategori</th><th>Faith.</th><th>Answer rel.</th><th>Status</th><th>Jawaban / detail</th>
  </tr></thead><tbody>{render_rows(rows)}</tbody></table>
    <div class="empty" id="empty">Tidak ada baris yang cocok dengan filter.</div>
  </div>
  <footer>Input results: {esc(results_path)}<br>Input generation: {esc(generation_path)}<br>Input traces: {esc(traces_path)}<br>F = faithfulness · AR = answer relevancy · evaluator = ragas-v2.</footer>
</main>
<script>
const defaultF = {f_threshold}; const defaultR = {r_threshold};
const rows = Array.from(document.querySelectorAll("tbody tr"));
const mode = document.getElementById("mode"); const fThreshold = document.getElementById("f-threshold");
const rThreshold = document.getElementById("r-threshold"); const group = document.getElementById("group");
const category = document.getElementById("category"); const query = document.getElementById("query");
const status = document.getElementById("status"); const visibleCount = document.getElementById("visible-count");
const empty = document.getElementById("empty");
function value(row,key) {{ const raw=row.dataset[key]; return raw===""||raw===undefined?NaN:Number(raw); }}
function scoreClass(value,limit) {{ if(Number.isNaN(value)) return ""; if(value<0.5) return "critical"; if(value<limit) return "warn"; return "ok"; }}
function apply() {{
  const fl=Number(fThreshold.value), rl=Number(rThreshold.value), m=mode.value, g=group.value,
    c=category.value, q=query.value.trim().toLowerCase(), s=status.value;
  let visible=0;
  rows.forEach((row)=>{{
    const f=value(row,"f"), r=value(row,"r");
    const fLow=!Number.isNaN(f)&&f<fl, rLow=!Number.isNaN(r)&&r<rl;
    let low=false;
    if(m==="or") low=fLow||rLow; else if(m==="both") low=fLow&&rLow; else if(m==="f") low=fLow; else if(m==="r") low=rLow; else low=true;
    let statusOk=true;
    const fs=row.dataset.fStatus, rs=row.dataset.rStatus;
    if(s==="invalid") statusOk=fs==="invalid"||rs==="invalid";
    else if(s==="missing") statusOk=fs==="missing"||rs==="missing";
    else if(s==="invalid_or_missing") statusOk=["invalid","missing"].includes(fs)||["invalid","missing"].includes(rs);
    const categoryOk=c==="all"||row.dataset.category===c;
    const queryOk=!q||row.dataset.query.includes(q);
    const groupOk=g==="all"||row.dataset.group===g;
    const match=low&&statusOk&&categoryOk&&queryOk&&groupOk;
    row.hidden=!match; if(match) visible+=1;
    row.querySelector('[data-score="f"]').className="score "+scoreClass(f,fl);
    row.querySelector('[data-score="r"]').className="score "+scoreClass(r,rl);
  }});
  visibleCount.textContent=visible+" / "+rows.length+" query";
  empty.style.display=visible===0?"block":"none";
}}
[mode,group,category,status].forEach((el)=>el.addEventListener("change",apply));
[fThreshold,rThreshold,query].forEach((el)=>el.addEventListener("input",apply));
document.getElementById("reset").addEventListener("click",()=>{{mode.value="or";group.value="all";category.value="all";query.value="";status.value="all";fThreshold.value=defaultF.toFixed(2);rThreshold.value=defaultR.toFixed(2);apply();}});
apply();
</script>
</body></html>
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Report HTML RAGAS v2.")
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--generation", type=Path, default=DEFAULT_GENERATION)
    parser.add_argument("--traces", type=Path, default=DEFAULT_TRACES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--f-threshold", type=float, default=0.70)
    parser.add_argument("--r-threshold", type=float, default=0.70)
    args = parser.parse_args(argv)
    if not args.results.exists():
        raise SystemExit(f"Hasil RAGAS v2 belum ada: {args.results}")
    if not args.generation.exists():
        raise SystemExit(f"Generation v2 belum ada: {args.generation}")
    rows, summary = load_rows(args.results, args.generation, args.traces)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        render_report(
            rows,
            summary,
            f_threshold=args.f_threshold,
            r_threshold=args.r_threshold,
            results_path=args.results,
            generation_path=args.generation,
            traces_path=args.traces,
        ),
        encoding="utf-8",
    )
    counts = summary_counts(rows)
    low = [
        row for row in rows
        if (row["faithfulness"] is not None and row["faithfulness"] < args.f_threshold)
        or (row["answer_relevancy"] is not None and row["answer_relevancy"] < args.r_threshold)
    ]
    print(f"rows={len(rows)} low={len(low)} groups={counts}")
    print(f"report: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
