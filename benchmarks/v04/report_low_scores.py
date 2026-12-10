"""Buat report HTML untuk hasil RAGAS dengan skor rendah.

Report membaca ``ragas_results.json`` dan generation JSONL, lalu menampilkan
baris dengan ``faithfulness`` atau ``answer_relevancy`` di bawah threshold.
Threshold dan filter grup bisa diubah langsung di HTML tanpa server.

Contoh:
    python -m benchmarks.v04.report_low_scores
    python -m benchmarks.v04.report_low_scores --f-threshold 0.5 --r-threshold 0.5
"""

from __future__ import annotations

import argparse
import html
import json
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS = ROOT / "benchmarks" / "runs" / "v04" / "ragas_results.json"
DEFAULT_GENERATION = ROOT / "benchmarks" / "runs" / "v04" / "generation_hybrid.jsonl"
DEFAULT_OUTPUT = ROOT / "benchmarks" / "runs" / "v04" / "ragas_low_scores.html"

METRICS = ("faithfulness", "answer_relevancy")
REFUSAL_MARKERS = (
    "bukti tidak cukup",
    "tidak dapat memastikan",
    "tidak mencantumkan informasi",
    "tidak memuat informasi",
)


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


def classify_group(answer: str, llm_used: bool) -> str:
    normalized = answer.strip().lower()
    if not llm_used:
        return "fallback"
    if any(marker in normalized for marker in REFUSAL_MARKERS):
        return "refusal"
    return "normal"


def load_report_rows(
    results_path: Path,
    generation_path: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    summary = payload.get("summary") or {}
    generation = {
        str(row.get("query_id")): row
        for row in read_jsonl(generation_path)
        if row.get("query_id")
    }

    rows: list[dict[str, Any]] = []
    for score in payload.get("scores") or []:
        query_id = str(score.get("query_id") or "")
        gen = generation.get(query_id, {})
        answer = str(score.get("response") or gen.get("answer") or "").strip()
        question = str(score.get("user_input") or gen.get("question") or "").strip()
        contexts = score.get("retrieved_contexts") or gen.get("contexts") or []
        contexts = [str(item) for item in contexts if item]
        llm_used = bool(gen.get("llm_used", True))
        group = classify_group(answer, llm_used)
        faithfulness = as_float(score.get("faithfulness"))
        answer_relevancy = as_float(score.get("answer_relevancy"))
        rows.append(
            {
                "query_id": query_id,
                "category": str(score.get("category") or gen.get("category") or ""),
                "split": str(score.get("split") or gen.get("split") or ""),
                "question": question,
                "answer": answer,
                "contexts": contexts,
                "citations": gen.get("citations") or [],
                "card_codes": score.get("card_codes") or gen.get("card_codes") or [],
                "llm_used": llm_used,
                "group": group,
                "faithfulness": faithfulness,
                "answer_relevancy": answer_relevancy,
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


def esc(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def render_contexts(contexts: list[str]) -> str:
    if not contexts:
        return '<span class="muted">(tidak ada context)</span>'
    return "".join(
        f'<div class="context">{esc(context)}</div>' for context in contexts
    )


def render_rows(rows: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for row in rows:
        f_value = row["faithfulness"]
        r_value = row["answer_relevancy"]
        f_attr = "" if f_value is None else f"{f_value:.6f}"
        r_attr = "" if r_value is None else f"{r_value:.6f}"
        group = row["group"]
        answer = row["answer"]
        preview = answer[:360] + ("…" if len(answer) > 360 else "")
        citations = row["citations"]
        card_codes = ", ".join(str(code) for code in row["card_codes"]) or "—"
        parts.append(
            f"""
            <tr data-f="{f_attr}" data-r="{r_attr}" data-group="{esc(group)}">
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
              </td>
              <td class="score-cell">
                <span class="score" data-score="r">{score_text(r_value)}</span>
              </td>
              <td>
                <span class="badge group-{esc(group)}">{esc(group)}</span>
              </td>
              <td class="answer-cell">
                <div class="answer-preview">{esc(preview)}</div>
                <details>
                  <summary>Jawaban lengkap, contexts, metadata</summary>
                  <div class="detail-block">
                    <strong>Jawaban</strong>
                    <p class="answer-full">{esc(answer) or '(kosong)'}</p>
                  </div>
                  <div class="detail-block">
                    <strong>Contexts ({len(row['contexts'])})</strong>
                    {render_contexts(row['contexts'])}
                  </div>
                  <div class="detail-block">
                    <strong>Metadata</strong>
                    <div>citations: {len(citations)} · llm_used: {esc(row['llm_used'])}</div>
                    <div>card_codes: {esc(card_codes)}</div>
                  </div>
                </details>
              </td>
            </tr>
            """
        )
    return "".join(parts)


def group_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = {"normal": 0, "refusal": 0, "fallback": 0}
    for row in rows:
        counts[row["group"]] = counts.get(row["group"], 0) + 1
    return counts


def render_report(
    rows: list[dict[str, Any]],
    summary: dict[str, Any],
    *,
    f_threshold: float,
    r_threshold: float,
    results_path: Path,
    generation_path: Path,
) -> str:
    counts = group_counts(rows)
    f_mean = score_text(as_float((summary.get("faithfulness") or {}).get("mean")))
    r_mean = score_text(as_float((summary.get("answer_relevancy") or {}).get("mean")))
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")
    rows_html = render_rows(rows)
    return f"""<!doctype html>
<html lang="id">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RAGAS Low Scores</title>
<style>
:root {{
  --bg: #f5f4ef;
  --panel: #ffffff;
  --ink: #202124;
  --muted: #6b7280;
  --line: #d8d5ca;
  --blue: #1d4ed8;
  --blue-soft: #e8efff;
  --red: #b42318;
  --red-soft: #fee4e2;
  --amber: #9a6700;
  --amber-soft: #fff1c2;
  --green: #166534;
  --green-soft: #e6f4e8;
  --shadow: 0 8px 24px rgba(32, 33, 36, .08);
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0;
  background: radial-gradient(circle at top left, #fffdf5 0, var(--bg) 42%);
  color: var(--ink);
  font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  line-height: 1.45;
}}
main {{ max-width: 1680px; margin: 0 auto; padding: 28px 24px 56px; }}
header {{ margin-bottom: 18px; }}
h1 {{ margin: 0 0 4px; font-size: clamp(1.55rem, 2.6vw, 2.35rem); letter-spacing: -.03em; }}
.subtitle {{ color: var(--muted); margin: 0; }}
.stats {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; margin: 18px 0; }}
.stat {{ background: var(--panel); border: 1px solid var(--line); border-radius: 14px; padding: 13px 15px; box-shadow: var(--shadow); }}
.stat .value {{ display: block; font-size: 1.45rem; font-weight: 750; letter-spacing: -.02em; }}
.stat .label {{ color: var(--muted); font-size: .78rem; text-transform: uppercase; letter-spacing: .08em; }}
.controls {{ display: flex; flex-wrap: wrap; gap: 12px 18px; align-items: end; background: var(--panel); border: 1px solid var(--line); border-radius: 14px; padding: 14px 16px; box-shadow: var(--shadow); margin-bottom: 14px; }}
.control {{ display: grid; gap: 5px; }}
.control label {{ color: var(--muted); font-size: .78rem; font-weight: 650; text-transform: uppercase; letter-spacing: .06em; }}
input[type="number"], select {{ min-height: 36px; border: 1px solid var(--line); border-radius: 9px; padding: 6px 9px; background: #fff; color: var(--ink); font: inherit; }}
input[type="number"] {{ width: 92px; }}
button {{ min-height: 36px; border: 1px solid var(--line); border-radius: 9px; padding: 6px 12px; background: #fff; color: var(--ink); font: inherit; cursor: pointer; }}
button:hover {{ border-color: var(--blue); color: var(--blue); }}
.visible-count {{ margin-left: auto; color: var(--muted); font-size: .9rem; }}
.note {{ background: var(--blue-soft); border: 1px solid #c7d5ff; border-radius: 12px; padding: 11px 14px; margin-bottom: 14px; color: #1e3a8a; font-size: .92rem; }}
.table-wrap {{ overflow: auto; background: var(--panel); border: 1px solid var(--line); border-radius: 14px; box-shadow: var(--shadow); }}
table {{ width: 100%; min-width: 1180px; border-collapse: collapse; table-layout: fixed; }}
th {{ position: sticky; top: 0; z-index: 1; background: #f1efe7; color: #4b5563; font-size: .72rem; text-transform: uppercase; letter-spacing: .08em; text-align: left; padding: 11px 12px; border-bottom: 1px solid var(--line); }}
td {{ vertical-align: top; padding: 13px 12px; border-bottom: 1px solid #eceae2; }}
tbody tr:hover {{ background: #fbfaf6; }}
th:nth-child(1) {{ width: 23%; }}
th:nth-child(2) {{ width: 12%; }}
th:nth-child(3), th:nth-child(4) {{ width: 7%; }}
th:nth-child(5) {{ width: 9%; }}
th:nth-child(6) {{ width: 42%; }}
.qid {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-weight: 750; color: var(--blue); margin-bottom: 3px; }}
.question {{ font-weight: 600; }}
.muted {{ color: var(--muted); font-size: .8rem; }}
.badge {{ display: inline-block; border-radius: 999px; padding: 2px 8px; font-size: .72rem; font-weight: 700; white-space: nowrap; }}
.category {{ background: #eef0f3; color: #374151; }}
.group-normal {{ background: var(--green-soft); color: var(--green); }}
.group-refusal {{ background: var(--red-soft); color: var(--red); }}
.group-fallback {{ background: var(--amber-soft); color: var(--amber); }}
.score-cell {{ text-align: right; }}
.score {{ display: inline-block; min-width: 58px; text-align: center; border-radius: 8px; padding: 3px 7px; font-weight: 750; font-variant-numeric: tabular-nums; }}
.score.ok {{ background: var(--green-soft); color: var(--green); }}
.score.warn {{ background: var(--amber-soft); color: var(--amber); }}
.score.critical {{ background: var(--red-soft); color: var(--red); }}
.answer-preview {{ color: #374151; font-size: .9rem; }}
details {{ margin-top: 8px; }}
summary {{ cursor: pointer; color: var(--blue); font-size: .82rem; font-weight: 650; }}
.detail-block {{ margin-top: 10px; font-size: .86rem; }}
.answer-full {{ white-space: pre-wrap; margin: 4px 0 0; }}
.context {{ background: #f8f7f2; border: 1px solid #e6e2d7; border-radius: 8px; padding: 7px 9px; margin-top: 5px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: .78rem; overflow-wrap: anywhere; }}
.empty {{ display: none; text-align: center; padding: 36px; color: var(--muted); }}
footer {{ margin-top: 14px; color: var(--muted); font-size: .78rem; overflow-wrap: anywhere; }}
@media (max-width: 760px) {{
  main {{ padding: 18px 12px 36px; }}
  .visible-count {{ margin-left: 0; width: 100%; }}
}}
</style>
</head>
<body>
<main>
  <header>
    <h1>RAGAS Low Scores</h1>
    <p class="subtitle">Faithfulness dan answer relevancy rendah · {esc(generated_at)}</p>
  </header>

  <section class="stats" aria-label="Ringkasan">
    <div class="stat"><span class="value">{len(rows)}</span><span class="label">Total query</span></div>
    <div class="stat"><span class="value">{counts.get('normal', 0)}</span><span class="label">Normal</span></div>
    <div class="stat"><span class="value">{counts.get('refusal', 0)}</span><span class="label">Refusal</span></div>
    <div class="stat"><span class="value">{counts.get('fallback', 0)}</span><span class="label">Fallback</span></div>
    <div class="stat"><span class="value">{f_mean}</span><span class="label">Mean faithfulness</span></div>
    <div class="stat"><span class="value">{r_mean}</span><span class="label">Mean answer relevancy</span></div>
  </section>

  <section class="controls" aria-label="Filter">
    <div class="control">
      <label for="mode">Tampilkan</label>
      <select id="mode">
        <option value="or">F atau AR rendah</option>
        <option value="both">F dan AR rendah</option>
        <option value="f">F rendah saja</option>
        <option value="r">AR rendah saja</option>
        <option value="all">Semua</option>
      </select>
    </div>
    <div class="control">
      <label for="f-threshold">Faithfulness &lt;</label>
      <input id="f-threshold" type="number" min="0" max="1" step="0.05" value="{f_threshold:.2f}">
    </div>
    <div class="control">
      <label for="r-threshold">Answer relevancy &lt;</label>
      <input id="r-threshold" type="number" min="0" max="1" step="0.05" value="{r_threshold:.2f}">
    </div>
    <div class="control">
      <label for="group">Grup</label>
      <select id="group">
        <option value="all">Semua</option>
        <option value="normal">Normal</option>
        <option value="refusal">Refusal</option>
        <option value="fallback">Fallback</option>
      </select>
    </div>
    <button id="reset" type="button">Reset</button>
    <div class="visible-count" id="visible-count"></div>
  </section>

  <div class="note">
    Refusal sering punya faithfulness tinggi karena tidak membuat klaim, tetapi
    answer relevancy 0. Fallback deterministik adalah jawaban saat LLM gagal.
    Gunakan filter grup untuk memisahkan keduanya dari jawaban normal.
  </div>

  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>Query</th>
          <th>Kategori</th>
          <th>Faith.</th>
          <th>Answer rel.</th>
          <th>Grup</th>
          <th>Jawaban / detail</th>
        </tr>
      </thead>
      <tbody>
        {rows_html}
      </tbody>
    </table>
    <div class="empty" id="empty">Tidak ada baris yang cocok dengan filter.</div>
  </div>

  <footer>
    Input results: {esc(results_path)}<br>
    Input generation: {esc(generation_path)}<br>
    F = faithfulness · AR = answer relevancy · threshold dapat diubah tanpa server.
  </footer>
</main>
<script>
const defaultF = {f_threshold};
const defaultR = {r_threshold};
const rows = Array.from(document.querySelectorAll("tbody tr"));
const mode = document.getElementById("mode");
const fThreshold = document.getElementById("f-threshold");
const rThreshold = document.getElementById("r-threshold");
const group = document.getElementById("group");
const visibleCount = document.getElementById("visible-count");
const empty = document.getElementById("empty");

function value(row, key) {{
  const raw = row.dataset[key];
  return raw === "" || raw === undefined ? NaN : Number(raw);
}}

function scoreClass(value, threshold) {{
  if (Number.isNaN(value)) return "";
  if (value < 0.5) return "critical";
  if (value < threshold) return "warn";
  return "ok";
}}

function apply() {{
  const fLimit = Number(fThreshold.value);
  const rLimit = Number(rThreshold.value);
  const selectedMode = mode.value;
  const selectedGroup = group.value;
  let visible = 0;
  rows.forEach((row) => {{
    const f = value(row, "f");
    const r = value(row, "r");
    const fLow = !Number.isNaN(f) && f < fLimit;
    const rLow = !Number.isNaN(r) && r < rLimit;
    let matches = false;
    if (selectedMode === "or") matches = fLow || rLow;
    else if (selectedMode === "both") matches = fLow && rLow;
    else if (selectedMode === "f") matches = fLow;
    else if (selectedMode === "r") matches = rLow;
    else matches = true;
    if (selectedGroup !== "all") matches = matches && row.dataset.group === selectedGroup;
    row.hidden = !matches;
    if (matches) visible += 1;

    const fScore = row.querySelector('[data-score="f"]');
    const rScore = row.querySelector('[data-score="r"]');
    fScore.className = "score " + scoreClass(f, fLimit);
    rScore.className = "score " + scoreClass(r, rLimit);
  }});
  visibleCount.textContent = visible + " / " + rows.length + " query";
  empty.style.display = visible === 0 ? "block" : "none";
}}

[mode, group].forEach((element) => element.addEventListener("change", apply));
[fThreshold, rThreshold].forEach((element) => element.addEventListener("input", apply));
document.getElementById("reset").addEventListener("click", () => {{
  mode.value = "or";
  group.value = "all";
  fThreshold.value = defaultF.toFixed(2);
  rThreshold.value = defaultR.toFixed(2);
  apply();
}});
apply();
</script>
</body>
</html>
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Report HTML untuk hasil RAGAS dengan skor rendah."
    )
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--generation", type=Path, default=DEFAULT_GENERATION)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--f-threshold", type=float, default=0.70)
    parser.add_argument("--r-threshold", type=float, default=0.70)
    args = parser.parse_args(argv)

    if not args.results.exists():
        raise SystemExit(f"Hasil RAGAS belum ada: {args.results}")
    if not args.generation.exists():
        raise SystemExit(f"Generation belum ada: {args.generation}")

    rows, summary = load_report_rows(args.results, args.generation)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        render_report(
            rows,
            summary,
            f_threshold=args.f_threshold,
            r_threshold=args.r_threshold,
            results_path=args.results,
            generation_path=args.generation,
        ),
        encoding="utf-8",
    )
    counts = group_counts(rows)
    low = [
        row
        for row in rows
        if (row["faithfulness"] is not None and row["faithfulness"] < args.f_threshold)
        or (
            row["answer_relevancy"] is not None
            and row["answer_relevancy"] < args.r_threshold
        )
    ]
    print(f"rows={len(rows)} low={len(low)} groups={counts}")
    print(f"report: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
