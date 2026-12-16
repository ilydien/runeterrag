"""Helper analisis dan visualisasi retrieval v0.5."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
from pathlib import Path
from typing import Any, Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

BENCHMARK_VERSION = "v0.5"
MODE_ORDER = ["vector", "graph", "hybrid"]
MODE_LABELS = {"vector": "Vector", "graph": "Graph", "hybrid": "Hybrid"}
MODE_COLORS = {"vector": "#0072B2", "graph": "#E69F00", "hybrid": "#009E73"}
CATEGORY_ORDER = [
    "entity_lookup",
    "structured_filter",
    "relational",
    "multi_hop",
    "semantic",
    "mixed",
]
CATEGORY_LABELS = {
    "entity_lookup": "Entity lookup",
    "structured_filter": "Structured filter",
    "relational": "Relational",
    "multi_hop": "Multi-hop",
    "semantic": "Semantic",
    "mixed": "Mixed",
}
METRIC_ORDER = ["ndcg", "mrr", "precision", "recall"]
METRIC_LABELS = {
    "ndcg": "nDCG@10",
    "mrr": "MRR@10",
    "precision": "Precision@10",
    "recall": "Recall@10",
}
TOL = 1e-9


def apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "font.family": "sans-serif",
            "font.size": 11,
            "axes.labelsize": 11,
            "axes.titlesize": 13,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "figure.titlesize": 15,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#E8E8E8",
            "grid.linewidth": 0.8,
        }
    )


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path | str) -> list[dict[str, Any]]:
    target = Path(path)
    if not target.exists():
        return []
    with target.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_queries(path: Path | str) -> list[dict[str, Any]]:
    return read_jsonl(path)


def git_commit(root: Path | str) -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(root), text=True
        ).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def query_index(queries: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(query["query_id"]): query for query in queries}


def relevant_codes(query: dict[str, Any]) -> set[str]:
    return {
        str(item["card_code"])
        for item in query.get("silver_labels") or []
        if item.get("card_code")
    }


def validate_dataset(queries: list[dict[str, Any]]) -> list[str]:
    errors: list[str] = []
    if len(queries) != 120:
        errors.append(f"jumlah query {len(queries)}, seharusnya 120")
    counts: dict[str, int] = {}
    splits: dict[str, int] = {}
    for query in queries:
        counts[str(query.get("category"))] = counts.get(str(query.get("category")), 0) + 1
        splits[str(query.get("split"))] = splits.get(str(query.get("split")), 0) + 1
    if counts != {category: 20 for category in CATEGORY_ORDER}:
        errors.append(f"kategori tidak seimbang: {counts}")
    if splits != {"development": 84, "evaluation": 36}:
        errors.append(f"split tidak seimbang: {splits}")
    ids = [str(query.get("query_id")) for query in queries]
    if len(ids) != len(set(ids)):
        errors.append("query_id duplikat")
    pairs: dict[str, set[str]] = {}
    for query in queries:
        codes = [str(item["card_code"]) for item in query.get("silver_labels") or []]
        if not codes:
            errors.append(f"{query.get('query_id')}: qrels kosong")
        if len(codes) != len(set(codes)):
            errors.append(f"{query.get('query_id')}: card_code duplikat dalam qrels")
        pair_id = query.get("pair_id")
        if pair_id:
            pairs.setdefault(str(pair_id), set()).add(str(query.get("split")))
    for pair_id, splits_for_pair in pairs.items():
        if len(splits_for_pair) != 1:
            errors.append(f"{pair_id}: split tidak konsisten")
    return errors


def profile_table(queries: list[dict[str, Any]], *, top_k: int = 10) -> pd.DataFrame:
    rows = []
    for category in CATEGORY_ORDER:
        group = [query for query in queries if query["category"] == category]
        counts = [len(relevant_codes(query)) for query in group]
        rows.append(
            {
                "category": category,
                "category_label": CATEGORY_LABELS[category],
                "queries": len(group),
                "development": sum(query["split"] == "development" for query in group),
                "evaluation": sum(query["split"] == "evaluation" for query in group),
                "judgments": sum(counts),
                "min": min(counts),
                "median": float(np.median(counts)),
                "mean": float(np.mean(counts)),
                "max": max(counts),
                "precision_ceiling": float(
                    np.mean([min(top_k, count) / top_k for count in counts])
                ),
                "recall_ceiling": float(
                    np.mean([min(1.0, top_k / count) for count in counts])
                ),
            }
        )
    return pd.DataFrame(rows)


def qrels_rows(queries: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "query_id": query["query_id"],
                "category": query["category"],
                "qrels": len(relevant_codes(query)),
            }
            for query in queries
        ]
    )


def build_manifest(
    *,
    dataset_path: Path | str,
    queries: list[dict[str, Any]],
    records_path: Path | str,
    cypher_cache_path: Path | str,
    top_k: int,
    pool: int,
    rrf_k: int,
    strict_cypher: bool,
    graph_provider: str,
    cypher_model: str,
    embedding_model: str,
    commit: str,
    execution_gate: bool,
) -> dict[str, Any]:
    return {
        "benchmark_version": BENCHMARK_VERSION,
        "dataset_path": str(dataset_path),
        "dataset_sha256": sha256_file(dataset_path),
        "query_count": len(queries),
        "git_commit": commit,
        "top_k": int(top_k),
        "pool": int(pool),
        "rrf_k": int(rrf_k),
        "strict_cypher": bool(strict_cypher),
        "graph_provider": graph_provider,
        "cypher_model": cypher_model,
        "embedding_model": embedding_model,
        "records_path": str(records_path),
        "cypher_cache_path": str(cypher_cache_path),
        "execution_gate": bool(execution_gate),
    }


def manifest_mismatches(
    manifest: dict[str, Any], expected: dict[str, Any]
) -> list[str]:
    keys = (
        "dataset_sha256",
        "query_count",
        "top_k",
        "pool",
        "rrf_k",
        "strict_cypher",
        "graph_provider",
        "cypher_model",
        "embedding_model",
    )
    return [
        f"{key}: {manifest.get(key)!r} != {expected.get(key)!r}"
        for key in keys
        if manifest.get(key) != expected.get(key)
    ]


def validate_resume(
    records: list[dict[str, Any]],
    queries: list[dict[str, Any]],
    *,
    top_k: int,
) -> list[str]:
    by_id = query_index(queries)
    errors: list[str] = []
    seen: set[str] = set()
    for record in records:
        query_id = str(record.get("query_id"))
        if query_id in seen:
            errors.append(f"{query_id}: record duplikat")
        seen.add(query_id)
        query = by_id.get(query_id)
        if query is None:
            errors.append(f"{query_id}: tidak ada di dataset")
            continue
        if record.get("query") != query.get("query"):
            errors.append(f"{query_id}: query text berbeda")
        if record.get("category") != query.get("category"):
            errors.append(f"{query_id}: category berbeda")
        if record.get("split") != query.get("split"):
            errors.append(f"{query_id}: split berbeda")
        if record.get("relevant_count") != len(relevant_codes(query)):
            errors.append(f"{query_id}: relevant_count berbeda")
        if record.get("top_k") != top_k:
            errors.append(f"{query_id}: top_k berbeda")
        for mode in MODE_ORDER:
            if mode not in (record.get("metrics") or {}):
                errors.append(f"{query_id}: metrik {mode} hilang")
    return errors


def run_status(
    records: list[dict[str, Any]], queries: list[dict[str, Any]]
) -> dict[str, Any]:
    completed = len({str(record.get("query_id")) for record in records})
    total = len(queries)
    return {
        "completed": completed,
        "pending": max(0, total - completed),
        "total": total,
        "complete": completed == total and total > 0,
    }


def record_index(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(record["query_id"]): record for record in records}


def flatten_records(records: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for record in records:
        for mode in MODE_ORDER:
            metrics = record["metrics"][mode]
            rows.append(
                {
                    "query_id": record["query_id"],
                    "pair_id": record.get("pair_id"),
                    "category": record["category"],
                    "split": record["split"],
                    "mode": mode,
                    "relevant_count": record["relevant_count"],
                    "returned": record["returned"][mode],
                    "latency_ms": record["latency_ms"][mode],
                    **{metric: metrics[metric] for metric in METRIC_ORDER},
                }
            )
    return pd.DataFrame(rows)


def overall_table(rows: pd.DataFrame) -> pd.DataFrame:
    table = rows.groupby("mode")[METRIC_ORDER].mean().reindex(MODE_ORDER)
    table.insert(0, "queries", rows.groupby("mode").size().reindex(MODE_ORDER))
    return table.reset_index()


def category_table(rows: pd.DataFrame) -> pd.DataFrame:
    table = (
        rows.groupby(["category", "mode"])[METRIC_ORDER]
        .mean()
        .reset_index()
    )
    counts = rows.groupby(["category", "mode"]).size().rename("queries").reset_index()
    table = table.merge(counts, on=["category", "mode"])
    table["category"] = pd.Categorical(
        table["category"], categories=CATEGORY_ORDER, ordered=True
    )
    table["mode"] = pd.Categorical(table["mode"], categories=MODE_ORDER, ordered=True)
    return table.sort_values(["category", "mode"]).reset_index(drop=True)


def split_table(rows: pd.DataFrame) -> pd.DataFrame:
    table = (
        rows.groupby(["split", "mode"])[METRIC_ORDER]
        .mean()
        .reset_index()
    )
    counts = rows.groupby(["split", "mode"]).size().rename("queries").reset_index()
    table = table.merge(counts, on=["split", "mode"])
    table["mode"] = pd.Categorical(table["mode"], categories=MODE_ORDER, ordered=True)
    return table.sort_values(["split", "mode"]).reset_index(drop=True)


def ceiling_table(rows: pd.DataFrame, queries: list[dict[str, Any]]) -> pd.DataFrame:
    query_map = query_index(queries)
    per_query = rows[rows["mode"] == "vector"].copy()
    per_query["precision_ceiling"] = per_query["relevant_count"].map(
        lambda count: min(10, int(count)) / 10
    )
    per_query["recall_ceiling"] = per_query["relevant_count"].map(
        lambda count: min(1.0, 10 / int(count)) if count else 0.0
    )
    table = (
        per_query.groupby("category")[
            ["precision", "recall", "precision_ceiling", "recall_ceiling"]
        ]
        .mean()
        .reset_index()
    )
    table["category"] = pd.Categorical(
        table["category"], categories=CATEGORY_ORDER, ordered=True
    )
    return table.sort_values("category").reset_index(drop=True)


def distribution_table(rows: pd.DataFrame) -> pd.DataFrame:
    long = rows.melt(
        id_vars=["mode"],
        value_vars=METRIC_ORDER,
        var_name="metric",
        value_name="score",
    )
    grouped = long.groupby(["mode", "metric"])["score"]
    table = grouped.agg(
        mean="mean",
        median="median",
        std="std",
        minimum="min",
        maximum="max",
        queries="count",
    ).reset_index()
    table["metric"] = pd.Categorical(table["metric"], categories=METRIC_ORDER, ordered=True)
    table["mode"] = pd.Categorical(table["mode"], categories=MODE_ORDER, ordered=True)
    return table.sort_values(["metric", "mode"]).reset_index(drop=True)


def _pivot_metric(rows: pd.DataFrame, metric: str) -> pd.DataFrame:
    return rows.pivot(index="query_id", columns="mode", values=metric)[MODE_ORDER]


def _compare(left: float, right: float) -> str:
    delta = float(left) - float(right)
    if delta > TOL:
        return "left"
    if delta < -TOL:
        return "right"
    return "tie"


def complementarity_table(rows: pd.DataFrame) -> pd.DataFrame:
    output = []
    for metric in METRIC_ORDER:
        pivot = _pivot_metric(rows, metric)
        graph_win = vector_win = tie = 0
        for _, row in pivot.iterrows():
            result = _compare(row["graph"], row["vector"])
            if result == "left":
                graph_win += 1
            elif result == "right":
                vector_win += 1
            else:
                tie += 1
        output.append(
            {
                "metric": metric,
                "vector_win": vector_win,
                "tie": tie,
                "graph_win": graph_win,
                "queries": len(pivot),
            }
        )
    return pd.DataFrame(output)


def complementarity_by_category(rows: pd.DataFrame) -> pd.DataFrame:
    output = []
    for category in CATEGORY_ORDER:
        subset = rows[rows["category"] == category]
        if subset.empty:
            continue
        pivot = _pivot_metric(subset, "ndcg")
        counts = {"vector": 0, "tie": 0, "graph": 0}
        for _, row in pivot.iterrows():
            result = _compare(row["graph"], row["vector"])
            counts["graph" if result == "left" else "vector" if result == "right" else "tie"] += 1
        output.append({"category": category, **counts, "queries": len(pivot)})
    return pd.DataFrame(output)


def complementarity_category_metrics(rows: pd.DataFrame) -> pd.DataFrame:
    output = []
    for category in CATEGORY_ORDER:
        subset = rows[rows["category"] == category]
        if subset.empty:
            continue
        for metric in METRIC_ORDER:
            pivot = _pivot_metric(subset, metric)
            counts = {"vector": 0, "tie": 0, "graph": 0}
            for _, row in pivot.iterrows():
                result = _compare(row["graph"], row["vector"])
                counts[
                    "graph" if result == "left" else "vector" if result == "right" else "tie"
                ] += 1
            output.append({"category": category, "metric": metric, **counts})
    return pd.DataFrame(output)


def hybrid_delta_table(rows: pd.DataFrame) -> pd.DataFrame:
    meta = rows.drop_duplicates("query_id").set_index("query_id")[["category", "split"]]
    output = []
    for metric in METRIC_ORDER:
        pivot = _pivot_metric(rows, metric)
        for query_id, row in pivot.iterrows():
            best = max(float(row["vector"]), float(row["graph"]))
            delta = float(row["hybrid"]) - best
            output.append(
                {
                    "query_id": query_id,
                    "category": meta.loc[query_id, "category"],
                    "split": meta.loc[query_id, "split"],
                    "metric": metric,
                    "vector": float(row["vector"]),
                    "graph": float(row["graph"]),
                    "hybrid": float(row["hybrid"]),
                    "delta": delta,
                    "status": "improved"
                    if delta > TOL
                    else "degraded"
                    if delta < -TOL
                    else "equal",
                }
            )
    return pd.DataFrame(output)


def hybrid_delta_summary(delta: pd.DataFrame) -> pd.DataFrame:
    counts = (
        delta.groupby(["metric", "status"]).size().unstack(fill_value=0).reset_index()
    )
    for status in ("improved", "equal", "degraded"):
        if status not in counts:
            counts[status] = 0
    means = delta.groupby("metric")["delta"].mean().rename("mean_delta").reset_index()
    table = counts.merge(means, on="metric")
    table["metric"] = pd.Categorical(table["metric"], categories=METRIC_ORDER, ordered=True)
    return table.sort_values("metric").reset_index(drop=True)


def pair_table(
    records: list[dict[str, Any]], queries: list[dict[str, Any]]
) -> pd.DataFrame:
    by_id = query_index(queries)
    record_map = record_index(records)
    rows = []
    for index in range(1, 21):
        semantic_id = f"SEM{index:02d}"
        mixed_id = f"MIX{index:02d}"
        semantic = by_id.get(semantic_id)
        mixed = by_id.get(mixed_id)
        if not semantic or not mixed:
            continue
        rows.append(
            {
                "pair_id": semantic.get("pair_id", f"PAIR{index:02d}"),
                "semantic_id": semantic_id,
                "semantic_query": semantic["query"],
                "mixed_id": mixed_id,
                "mixed_query": mixed["query"],
                "hard_constraint": str(
                    (mixed.get("annotation") or {}).get("hard_filters") or ""
                ),
                "split": semantic["split"],
                "semantic_qrels": len(relevant_codes(semantic)),
                "mixed_qrels": len(relevant_codes(mixed)),
                "semantic_complete": semantic_id in record_map,
                "mixed_complete": mixed_id in record_map,
            }
        )
    table = pd.DataFrame(rows)
    if not table.empty:
        table["complete"] = table["semantic_complete"] & table["mixed_complete"]
    return table


def pair_delta_table(
    records: list[dict[str, Any]], queries: list[dict[str, Any]]
) -> pd.DataFrame:
    pairs = pair_table(records, queries)
    record_map = record_index(records)
    rows = []
    for _, pair in pairs[pairs.get("complete", False)].iterrows():
        semantic = record_map[pair["semantic_id"]]
        mixed = record_map[pair["mixed_id"]]
        row = {
            "pair_id": pair["pair_id"],
            "split": pair["split"],
            "semantic_id": pair["semantic_id"],
            "mixed_id": pair["mixed_id"],
        }
        for metric in METRIC_ORDER:
            for mode in MODE_ORDER:
                row[f"{mode}_{metric}_semantic"] = semantic["metrics"][mode][metric]
                row[f"{mode}_{metric}_mixed"] = mixed["metrics"][mode][metric]
                row[f"{mode}_{metric}_delta"] = (
                    mixed["metrics"][mode][metric] - semantic["metrics"][mode][metric]
                )
        rows.append(row)
    return pd.DataFrame(rows)


def pair_score_table(pairs_delta: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in pairs_delta.iterrows():
        for metric in METRIC_ORDER:
            for mode in MODE_ORDER:
                rows.append(
                    {
                        "pair_id": row["pair_id"],
                        "split": row["split"],
                        "metric": metric,
                        "mode": mode,
                        "semantic": row[f"{mode}_{metric}_semantic"],
                        "mixed": row[f"{mode}_{metric}_mixed"],
                        "delta": row[f"{mode}_{metric}_delta"],
                    }
                )
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame["metric"] = pd.Categorical(
            frame["metric"], categories=METRIC_ORDER, ordered=True
        )
        frame["mode"] = pd.Categorical(
            frame["mode"], categories=MODE_ORDER, ordered=True
        )
        frame = frame.sort_values(["pair_id", "metric", "mode"]).reset_index(drop=True)
    return frame


def graph_status_table(records: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for record in records:
        meta = record.get("graph") or {}
        if meta.get("strict_failed"):
            status = "Strict failure"
        elif record["returned"]["graph"] == 0:
            status = "Empty result"
        else:
            status = "Non-empty"
        rows.append({"query_id": record["query_id"], "category": record["category"], "status": status})
    table = pd.DataFrame(rows)
    if table.empty:
        return pd.DataFrame(columns=["category", "Non-empty", "Empty result", "Strict failure"])
    counts = (
        table.groupby(["category", "status"]).size().unstack(fill_value=0).reset_index()
    )
    for status in ("Non-empty", "Empty result", "Strict failure"):
        if status not in counts:
            counts[status] = 0
    counts["category"] = pd.Categorical(
        counts["category"], categories=CATEGORY_ORDER, ordered=True
    )
    return counts.sort_values("category").reset_index(drop=True)


def graph_failure_details(records: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for record in records:
        meta = record.get("graph") or {}
        if not meta.get("strict_failed") and record["returned"]["graph"] > 0:
            continue
        rows.append(
            {
                "query_id": record["query_id"],
                "query": record["query"],
                "category": record["category"],
                "action": meta.get("cypher_action"),
                "attempts": meta.get("cypher_attempts"),
                "error": meta.get("cypher_error") or "",
                "cypher": meta.get("cypher") or "",
                "params": json.dumps(meta.get("cypher_params") or {}, ensure_ascii=False),
                "returned": record["returned"]["graph"],
            }
        )
    return pd.DataFrame(rows)


def candidate_table(rows: pd.DataFrame) -> pd.DataFrame:
    table = (
        rows.groupby(["category", "mode"])["returned"]
        .agg(mean="mean", median="median", minimum="min")
        .reset_index()
    )
    table["category"] = pd.Categorical(
        table["category"], categories=CATEGORY_ORDER, ordered=True
    )
    table["mode"] = pd.Categorical(table["mode"], categories=MODE_ORDER, ordered=True)
    return table.sort_values(["category", "mode"]).reset_index(drop=True)


def latency_table(rows: pd.DataFrame) -> pd.DataFrame:
    table = (
        rows.groupby(["category", "mode"])["latency_ms"]
        .agg(
            median="median",
            p95=lambda values: float(np.percentile(values, 95)),
            zero_or_missing=lambda values: int((values <= 0).sum()),
        )
        .reset_index()
    )
    table["category"] = pd.Categorical(
        table["category"], categories=CATEGORY_ORDER, ordered=True
    )
    table["mode"] = pd.Categorical(table["mode"], categories=MODE_ORDER, ordered=True)
    return table.sort_values(["category", "mode"]).reset_index(drop=True)


def latency_summary(rows: pd.DataFrame) -> pd.DataFrame:
    return (
        rows.groupby("mode")["latency_ms"]
        .agg(
            median="median",
            p95=lambda values: float(np.percentile(values, 95)),
            zero_or_missing=lambda values: int((values <= 0).sum()),
            queries="count",
        )
        .reindex(MODE_ORDER)
        .reset_index()
    )


def query_rankings(
    record: dict[str, Any], query: dict[str, Any], corpus: Any
) -> dict[str, pd.DataFrame]:
    relevant = relevant_codes(query)
    output = {}
    for mode in MODE_ORDER:
        codes = record["retrieved"][mode]
        rows = []
        for rank in range(1, 11):
            if rank <= len(codes):
                code = str(codes[rank - 1])
                card = corpus.by_code.get(code, {})
                rows.append(
                    {
                        "rank": rank,
                        "card_code": code,
                        "name": card.get("name") or "",
                        "status": "relevant" if code in relevant else "non-relevant",
                    }
                )
            else:
                rows.append(
                    {
                        "rank": rank,
                        "card_code": "",
                        "name": "",
                        "status": "empty",
                    }
                )
        output[mode] = pd.DataFrame(rows)
    return output


def card_table(corpus: Any, codes: Iterable[str]) -> pd.DataFrame:
    rows = []
    for code in codes:
        card = corpus.by_code.get(str(code), {})
        rows.append(
            {
                "card_code": code,
                "name": card.get("name") or "",
                "type": card.get("type") or "",
                "regions": ", ".join(card.get("regions") or []),
                "keywords": ", ".join(card.get("keywords") or []),
                "cost": card.get("cost"),
                "text": card.get("descriptionRaw") or "",
                "level_up": card.get("levelupDescriptionRaw") or "",
            }
        )
    return pd.DataFrame(rows)


def hits_misses(
    record: dict[str, Any], query: dict[str, Any], corpus: Any
) -> dict[str, dict[str, Any]]:
    relevant = relevant_codes(query)
    output = {}
    for mode in MODE_ORDER:
        retrieved = [str(code) for code in record["retrieved"][mode]]
        retrieved_set = set(retrieved)
        output[mode] = {
            "relevant_retrieved": card_table(
                corpus, [code for code in retrieved if code in relevant]
            ),
            "non_relevant_retrieved": card_table(
                corpus, [code for code in retrieved if code not in relevant]
            ),
            "relevant_missed": card_table(
                corpus, sorted(relevant - retrieved_set)
            ),
        }
    return output


def graph_trace(record: dict[str, Any]) -> dict[str, Any]:
    return dict(record.get("graph") or {})


def save_figure(fig: plt.Figure, figures_dir: Path | str, name: str) -> dict[str, Path]:
    target = Path(figures_dir)
    target.mkdir(parents=True, exist_ok=True)
    png = target / f"{name}.png"
    svg = target / f"{name}.svg"
    fig.savefig(png, dpi=200, bbox_inches="tight")
    fig.savefig(svg, bbox_inches="tight")
    # In Jupyter the inline backend displays the figure; savefig alone does not.
    if "agg" not in plt.get_backend().lower():
        plt.show()
    return {"png": png, "svg": svg}


def plot_qrels_distribution(qrels: pd.DataFrame, path: Path | str, name: str) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.boxplot(
        data=qrels,
        y="category",
        x="qrels",
        order=CATEGORY_ORDER,
        color="#B8C4CE",
        width=0.55,
        showfliers=False,
        ax=ax,
    )
    sns.stripplot(
        data=qrels,
        y="category",
        x="qrels",
        order=CATEGORY_ORDER,
        color="#3B4A55",
        size=3,
        alpha=0.55,
        jitter=0.12,
        ax=ax,
    )
    ax.set_xscale("log")
    ax.set_xlabel("Relevant judgments per query (log scale)")
    ax.set_ylabel("")
    ax.set_yticks(range(len(CATEGORY_ORDER)))
    ax.set_yticklabels([CATEGORY_LABELS[c] for c in CATEGORY_ORDER])
    ax.set_title("Qrels distribution by category", fontsize=15)
    fig.tight_layout()
    save_figure(fig, path, name)
    plt.close(fig)


def plot_overall_performance(
    overall: pd.DataFrame, path: Path | str, name: str, *, subtitle: str
) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.8))
    x = np.arange(len(METRIC_ORDER))
    width = 0.26
    for offset, mode in zip((-width, 0, width), MODE_ORDER):
        row = overall[overall["mode"] == mode].iloc[0]
        values = [row[metric] for metric in METRIC_ORDER]
        bars = ax.bar(
            x + offset,
            values,
            width=width,
            color=MODE_COLORS[mode],
            label=MODE_LABELS[mode],
        )
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.015,
                f"{value:.2f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )
    ax.set_xticks(x)
    ax.set_xticklabels([METRIC_LABELS[metric] for metric in METRIC_ORDER])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    fig.suptitle("Overall retrieval performance", fontsize=15, x=0.01, ha="left")
    ax.set_title(subtitle, fontsize=11, loc="left")
    ax.legend(ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout()
    save_figure(fig, path, name)
    plt.close(fig)


def plot_category_performance(
    category: pd.DataFrame, path: Path | str, name: str
) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(20, 7.5), sharey=True)
    offsets = {"vector": -0.26, "graph": 0.0, "hybrid": 0.26}
    bar_height = 0.24
    for panel_index, (ax, metric) in enumerate(zip(axes.flat, METRIC_ORDER)):
        pivot = category.pivot(index="category", columns="mode", values=metric).reindex(
            CATEGORY_ORDER
        )
        present = [
            category_name
            for category_name in CATEGORY_ORDER
            if category_name in pivot.index
            and not pivot.loc[category_name].isna().any()
        ]
        y = np.arange(len(present))
        for mode in MODE_ORDER:
            values = [pivot.loc[category_name, mode] for category_name in present]
            bars = ax.barh(
                y + offsets[mode],
                values,
                height=bar_height,
                color=MODE_COLORS[mode],
                label=MODE_LABELS[mode],
            )
            for bar, value in zip(bars, values):
                ax.text(
                    value + 0.012,
                    bar.get_y() + bar.get_height() / 2,
                    f"{value:.2f}",
                    va="center",
                    ha="left",
                    fontsize=8,
                )
        ax.set_yticks(y)
        if panel_index == 0:
            ax.set_yticklabels([CATEGORY_LABELS[c] for c in present])
        else:
            ax.tick_params(axis="y", labelleft=False)
        ax.set_xlim(0, 1.12)
        ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_xlabel(METRIC_LABELS[metric])
        ax.set_title(METRIC_LABELS[metric], loc="left")
    if len(present):
        axes[0].set_ylim(len(present) - 0.5, -0.5)
    handles = [
        plt.Line2D([], [], marker="s", linestyle="", color=MODE_COLORS[mode], label=MODE_LABELS[mode])
        for mode in MODE_ORDER
    ]
    fig.legend(handles=handles, ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.95))
    fig.suptitle("Performance by category", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    save_figure(fig, path, name)
    plt.close(fig)


def plot_split_performance(
    split: pd.DataFrame, path: Path | str, name: str
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, split_name in zip(axes, ("development", "evaluation")):
        subset = split[split["split"] == split_name]
        x = np.arange(len(METRIC_ORDER))
        width = 0.26
        for offset, mode in zip((-width, 0, width), MODE_ORDER):
            row = subset[subset["mode"] == mode]
            if row.empty:
                continue
            values = [row.iloc[0][metric] for metric in METRIC_ORDER]
            bars = ax.bar(
                x + offset,
                values,
                width=width,
                color=MODE_COLORS[mode],
                label=MODE_LABELS[mode],
            )
            for bar, value in zip(bars, values):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    value + 0.015,
                    f"{value:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )
        ax.set_xticks(x)
        ax.set_xticklabels([METRIC_LABELS[m] for m in METRIC_ORDER], rotation=15)
        ax.set_ylim(0, 1.08)
        ax.set_title(split_name.capitalize(), loc="left")
    axes[0].set_ylabel("Score")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.98))
    fig.suptitle("Performance by split", y=1.03)
    fig.tight_layout()
    save_figure(fig, path, name)
    plt.close(fig)


def plot_score_distributions(
    rows: pd.DataFrame, path: Path | str, name: str
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    rng = np.random.default_rng(13)
    for ax, metric in zip(axes.flat, METRIC_ORDER):
        sns.boxplot(
            data=rows,
            x="mode",
            y=metric,
            hue="mode",
            order=MODE_ORDER,
            palette=MODE_COLORS,
            legend=False,
            width=0.5,
            showfliers=False,
            ax=ax,
        )
        for index, mode in enumerate(MODE_ORDER):
            values = rows[rows["mode"] == mode][metric].values
            jitter = rng.uniform(-0.12, 0.12, size=len(values))
            ax.scatter(
                np.full(len(values), index) + jitter,
                values,
                color=MODE_COLORS[mode],
                alpha=0.3,
                s=10,
                edgecolors="none",
                zorder=3,
            )
        ax.set_xticks(range(len(MODE_ORDER)))
        ax.set_xticklabels([MODE_LABELS[m] for m in MODE_ORDER])
        ax.set_xlabel("")
        ax.set_ylim(0, 1.02)
        ax.set_ylabel(METRIC_LABELS[metric])
        ax.set_title(METRIC_LABELS[metric], loc="left")
    fig.suptitle("Score distribution by retrieval mode", y=1.01)
    fig.tight_layout()
    save_figure(fig, path, name)
    plt.close(fig)


def plot_vector_graph_complementarity(
    rows: pd.DataFrame, path: Path | str, name: str
) -> None:
    pivot = _pivot_metric(rows, "ndcg")
    counts = pivot.groupby(["vector", "graph"]).size().reset_index(name="count")
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.plot([0, 1], [0, 1], color="#999999", linewidth=1, linestyle="--")
    sizes = 30 + counts["count"] * 18
    ax.scatter(
        counts["vector"],
        counts["graph"],
        s=sizes,
        color="#6B7C8A",
        alpha=0.65,
        edgecolors="white",
        linewidths=0.8,
    )
    for _, row in counts.iterrows():
        if row["count"] > 1:
            ax.annotate(
                int(row["count"]),
                (row["vector"], row["graph"]),
                ha="center",
                va="center",
                fontsize=8,
                color="white",
            )
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_aspect("equal")
    ax.set_xlabel("Vector nDCG@10")
    ax.set_ylabel("Graph nDCG@10")
    ax.text(0.05, 0.95, "Graph better", transform=ax.transAxes, fontsize=10, color="#8A6A00")
    ax.text(0.95, 0.05, "Vector better", transform=ax.transAxes, ha="right", fontsize=10, color="#00557F")
    ax.set_title("Vector vs Graph per query", fontsize=15)
    fig.tight_layout()
    save_figure(fig, path, name)
    plt.close(fig)


def plot_complementarity_by_category(
    table: pd.DataFrame, path: Path | str, name: str
) -> None:
    fig, ax = plt.subplots(figsize=(10, 5.2))
    indexed = table.set_index("category").reindex(CATEGORY_ORDER)
    present = [
        category for category in CATEGORY_ORDER
        if category in indexed.index and not indexed.loc[category].isna().any()
    ]
    y = np.arange(len(present))
    left = np.zeros(len(present))
    colors = {"vector": MODE_COLORS["vector"], "tie": "#B0B0B0", "graph": MODE_COLORS["graph"]}
    labels = {"vector": "Vector win", "tie": "Tie", "graph": "Graph win"}
    for key in ("vector", "tie", "graph"):
        values = indexed.loc[present, key].values
        ax.barh(y, values, left=left, color=colors[key], label=labels[key], height=0.55)
        for index, value in enumerate(values):
            if value:
                ax.text(left[index] + value / 2, y[index], str(int(value)), ha="center", va="center", fontsize=9)
        left += values
    ax.set_yticks(y)
    ax.set_yticklabels([CATEGORY_LABELS[c] for c in present])
    ax.invert_yaxis()
    ax.set_xlabel("Queries")
    fig.suptitle("nDCG@10 win/tie/loss by category", y=0.98)
    fig.legend(ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.93))
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    save_figure(fig, path, name)
    plt.close(fig)


def plot_hybrid_delta(
    delta: pd.DataFrame, path: Path | str, name: str
) -> None:
    data = delta[delta["metric"] == "ndcg"].copy()
    fig, ax = plt.subplots(figsize=(10, 5.2))
    rng = np.random.default_rng(17)
    for index, category in enumerate(CATEGORY_ORDER):
        subset = data[data["category"] == category]
        jitter = rng.uniform(-0.15, 0.15, size=len(subset))
        colors = [
            "#009E73" if value > TOL else "#D55E00" if value < -TOL else "#9E9E9E"
            for value in subset["delta"]
        ]
        ax.scatter(
            subset["delta"],
            np.full(len(subset), index) + jitter,
            c=colors,
            s=26,
            alpha=0.75,
            edgecolors="none",
        )
        if len(subset):
            ax.scatter(
                subset["delta"].mean(),
                index,
                marker="D",
                color="black",
                s=46,
                zorder=4,
                label="Mean" if index == 0 else None,
            )
    ax.axvline(0, color="#555555", linewidth=1)
    ax.set_yticks(range(len(CATEGORY_ORDER)))
    ax.set_yticklabels([CATEGORY_LABELS[c] for c in CATEGORY_ORDER])
    ax.invert_yaxis()
    ax.set_xlim(-1, 1)
    ax.set_xlabel("Hybrid nDCG@10 minus best single retriever")
    ax.set_title("Hybrid fusion delta by category", fontsize=15)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    save_figure(fig, path, name)
    plt.close(fig)


def plot_paired_semantic_mixed(
    pairs: pd.DataFrame, path: Path | str, name: str
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
    offsets = {"vector": -0.025, "graph": 0.0, "hybrid": 0.025}
    for ax, metric in zip(axes.flat, METRIC_ORDER):
        for mode in MODE_ORDER:
            semantic = pairs[f"{mode}_{metric}_semantic"].mean()
            mixed = pairs[f"{mode}_{metric}_mixed"].mean()
            ax.plot([0, 1], [semantic, mixed], marker="o", color=MODE_COLORS[mode], label=MODE_LABELS[mode])
            ax.text(-0.04, semantic + offsets[mode], f"{semantic:.2f}", ha="right", va="center", fontsize=9)
            ax.text(1.04, mixed + offsets[mode], f"{mixed:.2f}", ha="left", va="center", fontsize=9)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Semantic", "Mixed"])
        ax.set_xlim(-0.2, 1.2)
        ax.set_ylim(0, 1.02)
        ax.set_ylabel(METRIC_LABELS[metric])
        ax.set_title(METRIC_LABELS[metric], loc="left")
    handles = [
        plt.Line2D([], [], marker="o", color=MODE_COLORS[mode], label=MODE_LABELS[mode])
        for mode in MODE_ORDER
    ]
    fig.legend(handles=handles, ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.94))
    fig.suptitle("Paired semantic vs mixed performance", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    save_figure(fig, path, name)
    plt.close(fig)


def plot_paired_heatmap(
    delta: pd.DataFrame, path: Path | str, name: str
) -> None:
    matrix = []
    labels = []
    for _, row in delta.iterrows():
        labels.append(row["pair_id"])
        matrix.append(
            [
                row[f"vector_ndcg_delta"],
                row[f"graph_ndcg_delta"],
                row[f"hybrid_ndcg_delta"],
            ]
        )
    frame = pd.DataFrame(matrix, index=labels, columns=[MODE_LABELS[m] for m in MODE_ORDER])
    fig, ax = plt.subplots(figsize=(6.5, 9))
    sns.heatmap(
        frame,
        annot=True,
        fmt=".2f",
        cmap="RdYlGn",
        center=0,
        vmin=-1,
        vmax=1,
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"label": "Mixed minus semantic nDCG@10"},
        ax=ax,
    )
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title("Paired nDCG@10 delta", fontsize=15)
    fig.tight_layout()
    save_figure(fig, path, name)
    plt.close(fig)


def plot_graph_status(
    table: pd.DataFrame, path: Path | str, name: str
) -> None:
    fig, ax = plt.subplots(figsize=(10, 5.2))
    indexed = table.set_index("category").reindex(CATEGORY_ORDER)
    present = [
        category for category in CATEGORY_ORDER
        if category in indexed.index and not indexed.loc[category].isna().any()
    ]
    y = np.arange(len(present))
    left = np.zeros(len(present))
    colors = {"Non-empty": "#7A9DB5", "Empty result": "#D6B65F", "Strict failure": "#D55E00"}
    for status in ("Non-empty", "Empty result", "Strict failure"):
        values = indexed.loc[present, status].values if status in indexed else np.zeros(len(present))
        ax.barh(y, values, left=left, color=colors[status], label=status, height=0.55)
        for index, value in enumerate(values):
            if value:
                ax.text(left[index] + value / 2, y[index], str(int(value)), ha="center", va="center", fontsize=9)
        left += values
    ax.set_yticks(y)
    ax.set_yticklabels([CATEGORY_LABELS[c] for c in present])
    ax.invert_yaxis()
    ax.set_xlabel("Queries")
    fig.suptitle("Graph execution status by category", y=0.98)
    fig.legend(ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.93))
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    save_figure(fig, path, name)
    plt.close(fig)


def plot_returned_count(
    table: pd.DataFrame, path: Path | str, name: str
) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 5))
    pivot = table.pivot(index="category", columns="mode", values="mean").reindex(CATEGORY_ORDER)
    present = [
        category for category in CATEGORY_ORDER
        if category in pivot.index and not pivot.loc[category].isna().all()
    ]
    y = np.arange(len(present))
    offsets = {"vector": -0.18, "graph": 0.0, "hybrid": 0.18}
    for mode in MODE_ORDER:
        ax.scatter(
            [pivot.loc[category, mode] for category in present],
            y + offsets[mode],
            color=MODE_COLORS[mode],
            s=52,
            label=MODE_LABELS[mode],
            edgecolors="white",
            linewidths=0.6,
        )
    ax.set_yticks(y)
    ax.set_yticklabels([CATEGORY_LABELS[c] for c in present])
    ax.invert_yaxis()
    ax.set_xlim(0, 10.5)
    ax.set_xlabel("Mean returned cards")
    fig.suptitle("Mean candidate count by category", y=0.98)
    fig.legend(ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.93))
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    save_figure(fig, path, name)
    plt.close(fig)


def plot_latency(
    rows: pd.DataFrame, path: Path | str, name: str
) -> None:
    positive = rows[rows["latency_ms"] > 0].copy()
    positive["seconds"] = positive["latency_ms"] / 1000.0
    fig, ax = plt.subplots(figsize=(8, 4.8))
    if len(positive):
        sns.boxplot(
            data=positive,
            x="mode",
            y="seconds",
            hue="mode",
            order=MODE_ORDER,
            palette=MODE_COLORS,
            legend=False,
            width=0.5,
            showfliers=False,
            ax=ax,
        )
        rng = np.random.default_rng(19)
        for index, mode in enumerate(MODE_ORDER):
            values = positive[positive["mode"] == mode]["seconds"].values
            ax.scatter(
                np.full(len(values), index) + rng.uniform(-0.12, 0.12, size=len(values)),
                values,
                color=MODE_COLORS[mode],
                alpha=0.3,
                s=10,
                edgecolors="none",
            )
        ax.set_yscale("log")
    else:
        ax.text(0.5, 0.5, "No positive latency values", ha="center", va="center", transform=ax.transAxes)
    ax.set_xticks(range(len(MODE_ORDER)))
    ax.set_xticklabels([MODE_LABELS[m] for m in MODE_ORDER])
    ax.set_xlabel("")
    ax.set_ylabel("Latency (seconds, log scale)")
    ax.set_title("Latency distribution by mode", fontsize=15)
    fig.tight_layout()
    save_figure(fig, path, name)
    plt.close(fig)
