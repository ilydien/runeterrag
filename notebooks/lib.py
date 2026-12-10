"""Loader dan gaya grafik untuk notebook eksperimen RuneTerraG.

Semua angka dibaca dari artefak yang tersimpan. Notebook tidak menghitung ulang
retrieval atau generasi kecuali mode ``fresh`` dipilih secara eksplisit.
"""

from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
BENCH = ROOT / "benchmarks"
GEN = BENCH / "baselines" / "generation"
PROCESSED = ROOT / "data" / "processed"
MANIFESTS = BENCH / "manifests"

CONFIG_DIRS = {"G1": "b2c", "G2": "b3", "G3": "b4a", "G4": "b4b"}
RESULTS_PATHS = {
    "v0.2": BENCH / "baselines" / "v0.2" / "results_core.json",
    "v0.2_extended": BENCH / "baselines" / "v0.2" / "results_extended.json",
    "v0.3": BENCH / "baselines" / "v0.3" / "results.json",
}
RUN_RESULTS_PATHS = {
    "v0.2_gold": BENCH / "results" / "v0.2_gold.json",
    "v0.2_regex": BENCH / "results" / "v0.2_regex.json",
    "v0.2_llm": BENCH / "results" / "v0.2_llm.json",
}
REQUEST_PATHS = {
    "v0.2": BENCH / "rag" / "requests_v0.2.jsonl",
    "v0.3": BENCH / "rag" / "requests_v0.3.jsonl",
}
RUN_ID = "gen-2x2-v1"
RUN_DIR = BENCH / "rag" / "runs" / RUN_ID


class ArtifactMismatchError(RuntimeError):
    """Artefak tidak cocok dengan manifest atau tidak lengkap."""


_MANIFEST_CACHE: dict[str, dict[str, Any]] = {}
_HASH_CACHE: dict[tuple[str, str], str] = {}
_SCORED_CACHE: dict[str, list[dict[str, Any]]] = {}
CONFIG_NAMES = {
    "G0": "template",
    "G1": "base, konteks polos",
    "G2": "LoRA, konteks polos",
    "G3": "base, konteks berpenanda",
    "G4": "LoRA, konteks berpenanda",
}

COLORS = {
    "base": "#7a7a7a",
    "adapter": "#0072B2",
    "template": "#b3b3b3",
    "vector": "#0072B2",
    "graph": "#E69F00",
    "hybrid": "#009E73",
    "intent": "#CC79A7",
    "muted": "#6b6b6b",
    "warn": "#D55E00",
    "blue": "#2166AC",
    "blue_light": "#92C5DE",
    "red": "#B2182B",
    "red_light": "#F4A582",
}


def setup() -> None:
    """Tema seaborn yang dipakai semua notebook."""
    sns.set_theme(context="notebook", style="whitegrid", palette="colorblind", font_scale=1.0)
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 160,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#555555",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.color": "#e8e8e8",
            "axes.titleweight": "bold",
            "axes.titlesize": 11,
        }
    )


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def clear_cache() -> None:
    _MANIFEST_CACHE.clear()
    _HASH_CACHE.clear()
    _SCORED_CACHE.clear()


def load_manifest(manifest_id: str) -> dict[str, Any]:
    if manifest_id not in _MANIFEST_CACHE:
        path = MANIFESTS / f"{manifest_id}.json"
        if not path.exists():
            path = BENCH / "rag" / "runs" / manifest_id / "manifest.json"
        if not path.exists():
            raise ArtifactMismatchError(f"manifest tidak ada: {path}")
        _MANIFEST_CACHE[manifest_id] = json.loads(path.read_text(encoding="utf-8"))
    return _MANIFEST_CACHE[manifest_id]


def _relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path)


def verify_artifact(path: Path, manifest_id: str) -> None:
    manifest = load_manifest(manifest_id)
    rel = _relative(path)
    match = next(
        (item for item in manifest.get("artifacts", []) if item.get("path") == rel),
        None,
    )
    if match is None:
        raise ArtifactMismatchError(
            f"{rel} tidak terdaftar di manifest {manifest_id}"
        )
    if not path.exists():
        raise ArtifactMismatchError(f"artefak tidak ada: {rel}")
    key = (manifest_id, rel)
    if key not in _HASH_CACHE:
        from benchmarks.manifest import sha256_file

        _HASH_CACHE[key] = sha256_file(path)
    if match.get("sha256") != _HASH_CACHE[key]:
        raise ArtifactMismatchError(
            f"checksum berbeda: {rel} manifest={match.get('sha256')} aktual={_HASH_CACHE[key]}"
        )


def load_queries() -> list[dict[str, Any]]:
    path = BENCH / "queries_v0.2.jsonl"
    verify_artifact(path, "frozen-v0.2")
    return read_jsonl(path)


def load_queries_v03() -> list[dict[str, Any]]:
    path = BENCH / "queries_v0.3.jsonl"
    verify_artifact(path, "frozen-v0.3")
    return read_jsonl(path)


def load_requests(version: str = "v0.2") -> dict[str, dict[str, Any]]:
    if version in CONFIG_DIRS:
        path = RUN_DIR / "requests" / f"{version}.jsonl"
        verify_artifact(path, RUN_ID)
    else:
        path = REQUEST_PATHS[version]
        verify_artifact(path, "frozen-v0.2" if version == "v0.2" else "generation-frozen")
    return {row["query_id"]: row for row in read_jsonl(path)}


def requests_for(config: str) -> dict[str, dict[str, Any]]:
    """Request generation yang dipakai konfigurasi tersebut."""
    return load_requests(config)


def load_edges() -> list[dict[str, Any]]:
    path = PROCESSED / "edges.jsonl"
    verify_artifact(path, "local-corpus-and-adapter")
    return read_jsonl(path)


def load_cards() -> dict[str, dict[str, Any]]:
    path = PROCESSED / "cards.jsonl"
    verify_artifact(path, "local-corpus-and-adapter")
    return {card["cardCode"]: card for card in read_jsonl(path)}


def load_results(name: str = "v0.2_extended") -> dict[str, Any]:
    path = RESULTS_PATHS[name]
    verify_artifact(path, "frozen-v0.3" if name == "v0.3" else "frozen-v0.2")
    return json.loads(path.read_text(encoding="utf-8"))


def load_run_results(name: str) -> dict[str, Any]:
    """Load hasil run baru (tidak terikat manifest frozen)."""
    path = RUN_RESULTS_PATHS[name]
    if not path.exists():
        raise FileNotFoundError(f"Hasil run belum ada: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def answers_path(config: str, run_id: str | None = None) -> Path:
    if run_id:
        return BENCH / "rag" / "runs" / run_id / "answers" / f"{config}.jsonl"
    return GEN / CONFIG_DIRS[config] / "answers.jsonl"


def load_answers(config: str, run_id: str | None = None) -> list[dict[str, Any]]:
    path = answers_path(config, run_id)
    if run_id:
        manifest_id = run_id
    else:
        manifest_id = "generation-frozen"
    verify_artifact(path, manifest_id)
    return read_jsonl(path)


def load_diagnose() -> list[dict[str, Any]]:
    path = GEN / "b3" / "diagnose_variant.jsonl"
    verify_artifact(path, "generation-frozen")
    return read_jsonl(path)


def load_audit() -> list[dict[str, Any]]:
    path = BENCH / "rag" / "claim_audit_b4b.jsonl"
    verify_artifact(path, "frozen-v0.2")
    return read_jsonl(path)


def load_train() -> list[dict[str, Any]]:
    path = BENCH / "rag" / "train.jsonl"
    verify_artifact(path, "local-corpus-and-adapter")
    return read_jsonl(path)


def load_train_summary() -> dict[str, Any] | None:
    path = GEN / "b3" / "train_summary.json"
    if not path.exists():
        return None
    verify_artifact(path, "generation-frozen")
    return json.loads(path.read_text(encoding="utf-8"))


def scored(config: str, run_id: str | None = None) -> list[dict[str, Any]]:
    """Baris metrik per query untuk satu konfigurasi."""
    cache_key = f"{config}:{run_id or 'frozen'}"
    if cache_key in _SCORED_CACHE:
        return _SCORED_CACHE[cache_key]
    from benchmarks.rag.evaluate import (
        build_name_index,
        build_name_pattern,
        score_answer,
    )

    cards = load_cards()
    corpus = set(cards)
    name_index = build_name_index(list(cards.values()))
    name_pattern = build_name_pattern(list(name_index))
    name_of = {code: str(card.get("name") or "").lower() for code, card in cards.items()}

    queries = {q["query_id"]: q for q in load_queries()}
    requests = requests_for(config)
    rows: list[dict[str, Any]] = []
    for row in load_answers(config, run_id):
        query = queries.get(row["query_id"], {})
        labels = {
            label["card_code"]
            for label in query.get("silver_labels") or []
            if label.get("card_code")
        }
        payload = dict(row)
        payload["required_evidence"] = requests.get(row["query_id"], {}).get(
            "required_evidence"
        ) or []
        result = score_answer(
            payload,
            corpus,
            name_index=name_index,
            name_pattern=name_pattern,
            name_of=name_of,
            labels=labels,
        )
        result["category"] = row.get("category")
        result["split"] = row.get("split")
        result["latency_ms"] = row.get("latency_ms")
        result["condition"] = config
        result["manifest_id"] = run_id or "generation-frozen"
        rows.append(result)
    _SCORED_CACHE[cache_key] = rows
    return rows


def _mean(values: list[float]) -> float:
    return statistics.mean(values) if values else 0.0


def summarize(rows: list[dict[str, Any]]) -> dict[str, float]:
    lat = [r["latency_ms"] for r in rows if r.get("latency_ms") is not None]
    return {
        "n": len(rows),
        "labelP": _mean([r["label_precision"] for r in rows if r["label_precision"] is not None]),
        "labelR": _mean([r["label_recall"] for r in rows if r["label_recall"] is not None]),
        "entGrounded": _mean([r["entity_grounded_rate"] for r in rows]),
        "grounded": _mean([r["grounded_rate"] for r in rows]),
        "evCited": _mean([r["evidence_cited_recall"] for r in rows]),
        "refAcc": _mean([1.0 if r["refusal_correct"] else 0.0 for r in rows]),
        "noCit": sum(1 for r in rows if r["n_cited"] == 0),
        "p50": statistics.median(lat) if lat else 0.0,
    }


def evaluate(config: str) -> dict[str, float]:
    return summarize(scored(config))


def by_category(config: str) -> dict[str, dict[str, float]]:
    rows = scored(config)
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row.get("category")), []).append(row)
    return {category: summarize(items) for category, items in sorted(grouped.items())}


def relational(config: str) -> pd.DataFrame:
    """Ketepatan pemilihan target pada query level-up dan champion spell."""
    from benchmarks.rag.analyze_relational import classify

    queries = {q["query_id"]: q for q in load_queries()}
    requests = load_requests()
    cards = load_cards()
    answers = {row["query_id"]: row for row in load_answers(config)}
    records: list[dict[str, Any]] = []
    for query_id, query in queries.items():
        if query.get("category") != "associated_relation":
            continue
        request = requests.get(query_id, {})
        target = seed = None
        for item in request.get("required_evidence") or []:
            role = item.get("role")
            if role in {"LEVELS_INTO", "CHAMPION_SPELL"}:
                target = item["card_code"]
            elif role == "seed":
                seed = item["card_code"]
        if target is None:
            labels = [label["card_code"] for label in query.get("silver_labels") or []]
            if len(labels) == 1:
                target = labels[0]
        if target is None:
            continue
        context = set(request.get("context_codes") or [])
        answer = (answers.get(query_id) or {}).get("answer") or ""
        names = {code: str(cards.get(code, {}).get("name") or "").lower() for code in context}
        label = classify(answer, target, seed, context, names)
        subtype = "level_up" if str(query.get("query")).lower().startswith("level 2") else "champion_spell"
        records.append(
            {
                "config": config,
                "subtype": subtype,
                "target": target,
                "label": label,
                "hit": label in {"correct", "correct_listed"},
            }
        )
    return pd.DataFrame(records)


def comparisons() -> pd.DataFrame:
    """Empat perbandingan berpasangan yang sudah dihitung sebelumnya."""
    sources = [
        ("G2 vs G1", GEN / "b3" / "comparison_vs_b2c.json"),
        ("G3 vs G1", GEN / "b4a" / "comparison_vs_b2c.json"),
        ("G4 vs G2", GEN / "b4b" / "comparison_vs_b3.json"),
        ("G4 vs G3", GEN / "b4b" / "comparison_vs_b4a.json"),
    ]
    rows: list[dict[str, Any]] = []
    for label, path in sources:
        verify_artifact(path, "generation-frozen")
        data = json.loads(path.read_text(encoding="utf-8")).get("comparison", {})
        metric = data.get("label_precision")
        if not metric:
            raise ArtifactMismatchError(
                f"{path} tidak punya comparison.label_precision"
            )
        rows.append(
            {
                "perbandingan": label,
                "metrik": "labelP",
                "n": metric["pairs"],
                "selisih": metric["mean_diff"],
                "lo": metric["ci95"][0],
                "hi": metric["ci95"][1],
                "p": metric["sign_test_p"],
                "wins": metric["wins"],
                "losses": metric["losses"],
                "ties": metric["ties"],
            }
        )
    if len(rows) != 4:
        raise ArtifactMismatchError(f"perbandingan tidak lengkap: {len(rows)} dari 4")
    return pd.DataFrame(rows)


def citation_cohort(left: str, right: str) -> pd.DataFrame:
    """Transisi sitasi per query antara dua konfigurasi.

    ``left`` adalah perlakuan, ``right`` adalah kontrol. Presisi tanpa sitasi
    tetap nol supaya delta resmi dapat direkonstruksi.
    """
    left_rows = {row["query_id"]: row for row in scored(left)}
    right_rows = {row["query_id"]: row for row in scored(right)}
    ids = sorted(set(left_rows) & set(right_rows))
    records: list[dict[str, Any]] = []
    for query_id in ids:
        a, b = left_rows[query_id], right_rows[query_id]
        if a.get("label_precision") is None or b.get("label_precision") is None:
            continue
        a_cited = a["n_cited"] > 0
        b_cited = b["n_cited"] > 0
        records.append(
            {
                "query_id": query_id,
                "category": a.get("category"),
                "left_precision": a["label_precision"],
                "right_precision": b["label_precision"],
                "left_cited": a_cited,
                "right_cited": b_cited,
                "delta": a["label_precision"] - b["label_precision"],
                "transition": (
                    "gained"
                    if a_cited and not b_cited
                    else "lost"
                    if b_cited and not a_cited
                    else "retained"
                    if a_cited and b_cited
                    else "none"
                ),
            }
        )
    return pd.DataFrame(records)


def cohort_summary(left: str, right: str) -> dict[str, Any]:
    """Ringkasan resmi, transisi, dan common-citer untuk satu kontras."""
    from benchmarks.rag.evaluate import paired_test

    frame = citation_cohort(left, right)
    n = len(frame)
    if n == 0:
        raise ArtifactMismatchError(f"tidak ada pasangan untuk {left} vs {right}")
    gained = frame[frame["transition"] == "gained"]
    lost = frame[frame["transition"] == "lost"]
    common = frame[frame["left_cited"] & frame["right_cited"]]
    common_delta = float(common["delta"].mean()) if len(common) else 0.0
    common_ci: list[float] | None = None
    common_p: float | None = None
    if len(common) > 1:
        test = paired_test(
            common["left_precision"].tolist(),
            common["right_precision"].tolist(),
            resamples=5000,
        )
        common_ci = test["ci95"]
        common_p = test["sign_test_p"]
    return {
        "kontras": f"{left} vs {right}",
        "n_labelled": n,
        "n_cited_left": int(frame["left_cited"].sum()),
        "n_cited_right": int(frame["right_cited"].sum()),
        "gained": len(gained),
        "lost": len(lost),
        "retained": int((frame["transition"] == "retained").sum()),
        "official_delta": float(frame["delta"].mean()),
        "contribution_gained": float(gained["left_precision"].sum() / n),
        "contribution_lost": float(-lost["right_precision"].sum() / n),
        "common_n": len(common),
        "common_delta": common_delta,
        "common_lo": common_ci[0] if common_ci else None,
        "common_hi": common_ci[1] if common_ci else None,
        "common_p": common_p,
    }


def cohort_table(
    contrasts: list[tuple[str, str]] | None = None,
) -> pd.DataFrame:
    if contrasts is None:
        contrasts = [
            ("G2", "G1"),
            ("G3", "G1"),
            ("G4", "G2"),
            ("G4", "G3"),
        ]
    return pd.DataFrame([cohort_summary(left, right) for left, right in contrasts])


def factorial_contrast() -> dict[str, float]:
    """Interaksi deskriptif pada skala labelP resmi."""
    cells = {config: evaluate(config)["labelP"] for config in CONFIG_DIRS}
    return {
        "G4_minus_G1": cells["G4"] - cells["G1"],
        "G2_minus_G1": cells["G2"] - cells["G1"],
        "G3_minus_G1": cells["G3"] - cells["G1"],
        "interaction": (cells["G4"] - cells["G2"]) - (cells["G3"] - cells["G1"]),
    }


def template_scores(
    k: int = 5,
    *,
    source: str = "retrieved",
    all_codes: bool = False,
) -> dict[str, Any]:
    """Kontrol penyajian: daftar kartu teratas tanpa LLM.

    ``source`` menentukan daftar yang dipakai. ``retrieved`` adalah kandidat
    jawaban, ``context`` adalah daftar yang benar-benar dilihat generator
    (termasuk kartu ``related``). Perbandingan dengan model hanya sah bila
    memakai ``source="context"``.
    """
    queries = {q["query_id"]: q for q in load_queries()}
    precision: list[float] = []
    recall: list[float] = []
    sizes: list[int] = []

    if source == "context" and not all_codes:
        requests = load_requests("G4")
        for query_id, request in requests.items():
            query = queries.get(query_id, {})
            if not query.get("answerable", True):
                continue
            labels = {
                label["card_code"]
                for label in query.get("silver_labels") or []
                if label.get("card_code")
            }
            codes = list(request.get("context_codes") or [])[:k]
            if not codes or not labels:
                continue
            hits = len(set(codes) & labels)
            precision.append(hits / len(codes))
            recall.append(hits / len(labels))
            sizes.append(len(codes))
    else:
        results = load_results("v0.2_extended")
        records = results["modes"]["intent_aware"]["records"]
        for record in records:
            if record.get("skipped"):
                continue
            query = queries.get(record["query_id"], {})
            if not query.get("answerable", True):
                continue
            labels = {
                label["card_code"]
                for label in query.get("silver_labels") or []
                if label.get("card_code")
            }
            codes = list(record.get("context" if source == "context" else source) or [])
            if not all_codes:
                codes = codes[:k]
            if not codes or not labels:
                continue
            hits = len(set(codes) & labels)
            precision.append(hits / len(codes))
            recall.append(hits / len(labels))
            sizes.append(len(codes))

    return {
        "k": "semua" if all_codes else k,
        "source": source,
        "labelP": statistics.mean(precision) if precision else 0.0,
        "labelR": statistics.mean(recall) if recall else 0.0,
        "context": statistics.mean(sizes) if sizes else 0.0,
        "n": len(precision),
    }


def conditional(config: str) -> dict[str, Any]:
    """Metrik resmi dan metrik bersyarat sudah menyitir.

    ``labelP`` resmi memberi nol pada jawaban tanpa sitasi. ``labelP_cited``
    hanya menghitung jawaban yang menyitir, sehingga memisahkan coverage dari
    kualitas pemilihan.
    """
    rows = scored(config)
    labelled = [row for row in rows if row["label_precision"] is not None]
    cited = [row for row in labelled if row["n_cited"] > 0]
    answerable = [row for row in rows if row.get("answerable", True)]
    unanswerable = [row for row in rows if not row.get("answerable", True)]
    total_cited = sum(row["n_cited"] for row in rows)
    total_grounded = sum(row["n_grounded"] for row in rows)
    return {
        "config": config,
        "n_label": len(labelled),
        "n_cited": len(cited),
        "coverage": len(cited) / len(labelled) if labelled else 0.0,
        "labelP": _mean([row["label_precision"] for row in labelled]),
        "labelP_cited": _mean([row["label_precision"] for row in cited]),
        "labelR": _mean([row["label_recall"] for row in labelled]),
        "labelR_cited": _mean([row["label_recall"] for row in cited]),
        "mean_cited": _mean([row["n_cited"] for row in rows]),
        "no_cit_answerable": sum(row["n_cited"] == 0 for row in answerable),
        "no_cit_unanswerable": sum(row["n_cited"] == 0 for row in unanswerable),
        "grounded_micro": total_grounded / total_cited if total_cited else 0.0,
        "grounded_macro": _mean([row["grounded_rate"] for row in rows]),
        "code_grounding_pooled": total_grounded / total_cited if total_cited else 0.0,
        "code_grounding_per_answer": _mean([row["grounded_rate"] for row in rows]),
    }


def template_vs_model() -> pd.DataFrame:
    """Kontrol penyajian pada daftar yang berbeda, plus G4 sebagai pembanding."""
    rows = [
        {**template_scores(5, source="retrieved"), "config": "G0 retrieved top5"},
        {**template_scores(5, source="context"), "config": "G0 context top5"},
        {**template_scores(8, source="context"), "config": "G0 context top8"},
        {
            **template_scores(source="context", all_codes=True),
            "config": "G0 seluruh context",
        },
    ]
    g4 = evaluate("G4")
    requests = load_requests("G4")
    rows.append(
        {
            "config": "G4",
            "k": "-",
            "source": "model",
            "labelP": g4["labelP"],
            "labelR": g4["labelR"],
            "context": statistics.mean(
                len(row.get("context_codes") or [])
                for row in requests.values()
                if row.get("context_codes")
            ),
            "n": sum(1 for query in load_queries() if query.get("silver_labels")),
        }
    )
    return pd.DataFrame(rows)


def context_alignment(config: str = "G4") -> dict[str, Any]:
    """Pastikan top-8 context retrieval sama dengan request yang dilihat model."""
    results = load_results("v0.2_extended")
    records = {
        row["query_id"]: row
        for row in results["modes"]["intent_aware"]["records"]
        if not row.get("skipped")
    }
    requests = load_requests(config)
    checked = 0
    mismatched: list[str] = []
    for query_id, request in requests.items():
        record = records.get(query_id)
        if record is None:
            continue
        checked += 1
        if list(record.get("context") or [])[:8] != list(request.get("context_codes") or []):
            mismatched.append(query_id)
    return {"checked": checked, "mismatched": mismatched}


def claim_checks(config: str) -> pd.DataFrame:
    """Pemeriksaan aturan untuk target relasional, tanpa gold di dalam filter."""
    from benchmarks.rag.evaluate import cited_codes

    queries = {q["query_id"]: q for q in load_queries()}
    requests = requests_for(config)
    answers = {row["query_id"]: row for row in load_answers(config)}
    rows: list[dict[str, Any]] = []
    for query_id, query in queries.items():
        if query.get("category") != "associated_relation":
            continue
        target = seed = None
        for item in requests.get(query_id, {}).get("required_evidence") or []:
            role = str(item.get("role") or "").upper()
            if role in {"LEVELS_INTO", "CHAMPION_SPELL"}:
                target = item.get("card_code")
            elif role == "SEED":
                seed = item.get("card_code")
        if target is None:
            labels = [label["card_code"] for label in query.get("silver_labels") or []]
            target = labels[0] if len(labels) == 1 else None
        if target is None:
            continue
        cited = cited_codes((answers.get(query_id) or {}).get("answer") or "")
        subtype = (
            "level_up"
            if str(query.get("query") or "").lower().startswith("level 2")
            else "champion_spell"
        )
        rows.append(
            {
                "config": config,
                "query_id": query_id,
                "subtype": subtype,
                "target": target,
                "seed": seed,
                "target_match": target in cited,
                "base_only": bool(seed) and seed in cited and target not in cited,
                "n_cited": len(cited),
            }
        )
    return pd.DataFrame(rows)


def filter_contexts(mode: str = "safe") -> pd.DataFrame:
    """P1-a: saring konteks relasional tanpa memakai label benchmark.

    Hanya berlaku untuk intent ``level_up`` dan ``champion_spell``. Filter
    membaca target dari query dan edge graph, bukan ``required_evidence``.

    ``mode="safe"`` menyisakan kartu dasar dan target varian, sehingga penanda
    ``variant`` tetap bisa diturunkan. ``mode="target_only"`` hanya menyisakan
    target varian, untuk menguji apakah kehadiran kartu dasar itulah yang
    membuat model memilih kode yang salah.
    """
    from src.common.text import normalize_name
    from src.retrieval.intent import classify_intent

    role_map: dict[tuple[str, str], list[str]] = {}
    for edge in load_edges():
        props = edge.get("props") or {}
        role = str(props.get("role") or "").upper()
        if role in {"LEVELS_INTO", "CHAMPION_SPELL"}:
            key = (str(edge.get("srcKey")), role)
            role_map.setdefault(key, []).append(str(edge.get("dstKey")))

    cards = load_cards()
    queries = {q["query_id"]: q for q in load_queries()}
    requests = load_requests("G4")
    rows: list[dict[str, Any]] = []
    for query_id, request in requests.items():
        query = queries.get(query_id, {})
        decision = classify_intent(
            str(request.get("query") or query.get("query") or "")
        )
        intent = decision.get("intent")
        target = decision.get("target_code")
        before = list(request.get("context_codes") or [])
        after = before
        role = {"level_up": "LEVELS_INTO", "champion_spell": "CHAMPION_SPELL"}.get(
            intent
        )
        variants: list[str] = []
        if target and role:
            variants = [
                code
                for code in role_map.get((target, role), [])
                if code in before
            ]
            # Level-up bisa punya beberapa target, misalnya level 2 dan bentuk
            # revivel. Pertahankan varian yang namanya sama dengan kartu dasar.
            if intent == "level_up" and variants:
                base_name = normalize_name(str((cards.get(target) or {}).get("name") or ""))
                same_name = [
                    code
                    for code in variants
                    if normalize_name(str((cards.get(code) or {}).get("name") or ""))
                    == base_name
                ]
                if same_name:
                    variants = same_name
        if variants:
            keep = set(variants) if mode == "target_only" else {str(target), *variants}
            after = [code for code in before if code in keep]
        rows.append(
            {
                "query_id": query_id,
                "category": query.get("category"),
                "query": request.get("query"),
                "intent": intent,
                "relational": intent in {"level_up", "champion_spell"},
                "eligible": bool(variants),
                "target": target,
                "target_source": "query+edge",
                "uses_required_evidence": False,
                "decision_inputs": {
                    "query": request.get("query"),
                    "context_codes": before,
                    "role_map": role,
                },
                "variants": variants,
                "variant": variants[0] if len(variants) == 1 else variants,
                "before": before,
                "after": after,
                "changed": before != after,
            }
        )
    return pd.DataFrame(rows)


def filter_metrics(mode: str = "safe") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Metrik konteks sebelum dan sesudah P1-a."""
    from benchmarks import metrics as metrics_mod

    queries = {q["query_id"]: q for q in load_queries()}
    requests = load_requests("G4")
    rows: list[dict[str, Any]] = []
    for record in filter_contexts(mode).to_dict("records"):
        query_id = record["query_id"]
        labels = {
            label["card_code"]
            for label in queries.get(query_id, {}).get("silver_labels") or []
        }
        required = {
            item["card_code"]
            for item in requests.get(query_id, {}).get("required_evidence") or []
            if item.get("card_code")
        }
        for stage in ("before", "after"):
            codes = record[stage]
            codes5 = codes[:5]
            hits = len(set(codes5) & labels)
            rows.append(
                {
                    "query_id": query_id,
                    "category": record["category"],
                    "intent": record["intent"],
                    "relational": record["relational"],
                    "stage": stage,
                    "size": len(codes),
                    "evidence_recall": metrics_mod.evidence_recall(codes, required),
                    "evidence_precision": metrics_mod.evidence_precision(codes, required),
                    "evidence_completeness": metrics_mod.evidence_completeness(codes, required),
                    "template_labelP": hits / len(codes5) if codes5 else 0.0,
                    "target_present": bool(record["target"]) and record["target"] in codes,
                    "target_kept": bool(record["target"]) and record["target"] in codes,
                    "heuristic_variant_present": any(
                        code in codes for code in (record.get("variants") or [])
                    ),
                    "variant_kept": any(
                        code in codes for code in (record.get("variants") or [])
                    ),
                    "target": record["target"],
                }
            )
    detail = pd.DataFrame(rows)

    def agg(frame: pd.DataFrame) -> pd.DataFrame:
        return (
            frame.groupby("stage")
            .agg(
                n=("query_id", "count"),
                size=("size", "mean"),
                evidence_recall=("evidence_recall", "mean"),
                evidence_precision=("evidence_precision", "mean"),
                evidence_completeness=("evidence_completeness", "mean"),
                template_labelP=("template_labelP", "mean"),
                target_kept=("target_kept", "mean"),
                variant_kept=("variant_kept", "mean"),
            )
            .round(3)
        )

    summary = agg(detail)
    summary["subset"] = "semua"
    return summary, detail


def filter_comparison() -> pd.DataFrame:
    """Ringkasan P1-a safe dan target_only pada subset relasional."""
    rows: list[dict[str, Any]] = []
    for mode in ("safe", "target_only"):
        _, detail = filter_metrics(mode)
        subset = detail[detail["relational"]]
        for stage, values in subset.groupby("stage").mean(numeric_only=True).iterrows():
            rows.append({"mode": mode, "stage": stage, **values.to_dict()})
    return pd.DataFrame(rows).reset_index(drop=True)


def evidence_gate(mode: str = "safe") -> dict[str, Any]:
    """Gerbang bukti sebelum P1-b. Tidak memakai model atau label keputusan."""
    comparison = filter_comparison()
    subset = comparison[comparison["mode"] == mode]
    after = subset[subset["stage"] == "after"].iloc[0]
    before = subset[subset["stage"] == "before"].iloc[0]
    reasons: list[str] = []
    if after["evidence_recall"] < 0.95:
        reasons.append("evidence_recall < 0.95")
    if after["evidence_completeness"] < 0.95:
        reasons.append("evidence_completeness < 0.95")
    if after["target_present"] < 1.0:
        reasons.append("target_present < 1.0")
    return {
        "mode": mode,
        "pass": not reasons,
        "reasons": reasons,
        "evidence_recall_before": float(before["evidence_recall"]),
        "evidence_recall_after": float(after["evidence_recall"]),
        "evidence_completeness_before": float(before["evidence_completeness"]),
        "evidence_completeness_after": float(after["evidence_completeness"]),
        "target_present_after": float(after["target_present"]),
        "changed_queries": int(
            filter_contexts(mode).query("changed").shape[0]
        ),
    }




def kg_breakdown() -> pd.DataFrame:
    """nDCG per kelompok label: bisa diputuskan KG atau residual semantik."""
    kg = {"structured_filter", "keyword", "references", "associated_relation"}
    results = load_results()
    rows: list[dict[str, Any]] = []
    for mode, data in results["modes"].items():
        for group, keep in (("KG-decidable", True), ("residual", False)):
            records = [
                record
                for record in data["records"]
                if not record.get("skipped")
                and (record.get("category") in kg) == keep
            ]
            if not records:
                continue
            rows.append(
                {
                    "mode": mode,
                    "group": group,
                    "n": len(records),
                    "ndcg": statistics.mean(
                        record["metrics"]["ndcg@k"] for record in records
                    ),
                }
            )
    return pd.DataFrame(rows)



def savefig(fig: matplotlib.figure.Figure, name: str, enabled: bool = False) -> None:
    if not enabled:
        return
    out = ROOT / "docs" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png", bbox_inches="tight")


def style_axes(ax: Any, title: str | None = None, xlabel: str | None = None) -> Any:
    if title:
        ax.set_title(title, loc="left")
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9, color=COLORS["muted"])
    ax.tick_params(colors="#333333", labelsize=9)
    return ax
