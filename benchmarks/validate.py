"""Validasi deterministik artefak dan klaim notebook RuneTerraG.

Tidak memanggil model, Neo4j, Qdrant, atau API. Semua pemeriksaan membaca
artefak beku dan manifest.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "notebooks") not in sys.path:
    sys.path.insert(0, str(ROOT / "notebooks"))

import lib  # noqa: E402
from benchmarks.manifest import load_manifest, verify_manifest  # noqa: E402
from benchmarks.rag.conditions import validate_run  # noqa: E402

MANIFESTS = [
    "frozen-v0.2",
    "frozen-v0.3",
    "generation-frozen",
    "local-corpus-and-adapter",
]


def check_manifests() -> list[str]:
    errors: list[str] = []
    for name in MANIFESTS:
        path = ROOT / "benchmarks" / "manifests" / f"{name}.json"
        if not path.exists():
            errors.append(f"manifest hilang: {path}")
            continue
        errors.extend(f"{name}: {error}" for error in verify_manifest(load_manifest(path), strict=False))
    return errors


def check_conditions() -> list[str]:
    return validate_run(ROOT / "benchmarks" / "rag" / "runs" / "gen-2x2-v1")


def check_loaders() -> list[str]:
    errors: list[str] = []
    try:
        assert lib.load_results("v0.2")["query_count"] == 47
        assert lib.load_results("v0.2_extended")["query_count"] == 94
        assert lib.load_results("v0.3")["query_count"] == 140
        assert len(lib.load_requests("v0.2")) == 94
        assert len(lib.load_requests("G4")) == 94
    except Exception as exc:  # noqa: BLE001
        errors.append(f"loader gagal: {exc}")
    alignment = lib.context_alignment()
    if alignment["mismatched"]:
        errors.append(f"context tidak sejajar: {alignment['mismatched'][:5]}")
    if alignment["checked"] != 84:
        errors.append(f"context alignment checked {alignment['checked']}, seharusnya 84")
    return errors


def check_cohorts() -> list[str]:
    errors: list[str] = []
    table = lib.cohort_table().set_index("kontras")
    expected = {
        "G2 vs G1": (0.3196, 34, 1, 49, 0.1146),
        "G3 vs G1": (0.2475, 18, 0, 50, 0.1025),
        "G4 vs G2": (0.1052, 0, 0, 83, 0.1064),
        "G4 vs G3": (0.1772, 16, 1, 67, 0.0521),
    }
    for label, (official, gained, lost, common, common_delta) in expected.items():
        row = table.loc[label]
        for name, value, actual in (
            ("official", official, row["official_delta"]),
            ("gained", gained, row["gained"]),
            ("lost", lost, row["lost"]),
            ("common_n", common, row["common_n"]),
            ("common_delta", common_delta, row["common_delta"]),
        ):
            if abs(float(actual) - float(value)) > 0.0006:
                errors.append(f"{label} {name}: {actual} != {value}")
    factor = lib.factorial_contrast()
    if abs(factor["interaction"] + 0.1424) > 0.001:
        errors.append(f"interaksi: {factor['interaction']} != -0.1424")
    return errors


def check_retrieval() -> list[str]:
    errors: list[str] = []
    results = lib.load_results("v0.2_extended")
    queries = {q["query_id"]: q for q in lib.load_queries()}
    records = {
        mode: {row["query_id"]: row for row in data["records"] if not row.get("skipped")}
        for mode, data in results["modes"].items()
    }
    eval_ids = [
        query_id
        for query_id, query in queries.items()
        if query.get("split") == "evaluation" and query.get("answerable", True)
    ]
    for mode, expected in (("vector", 0.660), ("intent_aware", 0.807)):
        values = [records[mode][query_id]["metrics"]["ndcg@k"] for query_id in eval_ids]
        if abs(sum(values) / len(values) - expected) > 0.001:
            errors.append(f"A5 {mode} evaluation: {sum(values) / len(values)} != {expected}")
    no_edge = [
        query_id
        for query_id in eval_ids
        if queries[query_id]["category"] not in {"references", "associated_relation"}
    ]
    values = [records["intent_aware"][query_id]["metrics"]["ndcg@k"] for query_id in no_edge]
    if abs(sum(values) / len(values) - 0.693) > 0.001:
        errors.append(f"A5 tanpa edge: {sum(values) / len(values)} != 0.693")
    kg = lib.kg_breakdown()
    kg = kg[kg["mode"] == "intent_aware"].set_index("group")
    if abs(kg.loc["KG-decidable", "ndcg"] - 0.994) > 0.001:
        errors.append("KG-decidable intent_aware != 0.994")
    if abs(kg.loc["residual", "ndcg"] - 0.539) > 0.001:
        errors.append("residual intent_aware != 0.539")

    v3 = lib.load_queries_v03()
    by_cluster: dict[str, set[str]] = {}
    for row in v3:
        by_cluster.setdefault(str(row["cluster_id"]), set()).add(str(row["split"]))
    cross = {key: value for key, value in by_cluster.items() if len(value) > 1}
    if len(cross) != 7:
        errors.append(f"cluster lintas split: {len(cross)}, seharusnya 7")
    if sum(1 for row in v3 if row.get("answerable")) != 124:
        errors.append("v0.3 answerable != 124")
    return errors


def check_filters() -> list[str]:
    errors: list[str] = []
    safe = lib.evidence_gate("safe")
    target = lib.evidence_gate("target_only")
    if not safe["pass"]:
        errors.append(f"safe gagal gate: {safe['reasons']}")
    if target["pass"]:
        errors.append("target_only seharusnya gagal gate")
    if abs(target["evidence_recall_after"] - 0.643) > 0.001:
        errors.append(f"target_only recall: {target['evidence_recall_after']}")
    if abs(target["evidence_completeness_after"] - 0.286) > 0.001:
        errors.append(f"target_only completeness: {target['evidence_completeness_after']}")
    return errors


def check_metrics() -> list[str]:
    errors: list[str] = []
    cond = lib.conditional("G4")
    if abs(cond["code_grounding_pooled"] - 1.0) > 1e-9:
        errors.append(f"grounding pooled G4: {cond['code_grounding_pooled']}")
    if abs(cond["code_grounding_per_answer"] - 0.883) > 0.001:
        errors.append(f"grounding per answer G4: {cond['code_grounding_per_answer']}")
    if cond["no_cit_answerable"] != 1:
        errors.append(f"G4 no_cit_answerable: {cond['no_cit_answerable']}")
    audit = pd.DataFrame(lib.load_audit())
    counts = audit["label"].value_counts().to_dict()
    expected = {
        "supported": 17,
        "partially_supported": 5,
        "unsupported": 1,
        "contradicted": 2,
    }
    if counts != expected:
        errors.append(f"audit counts: {counts}")
    return errors


def check_docs() -> list[str]:
    errors: list[str] = []
    forbidden = [
        "0,034",
        "0.034",
        "Semua konfigurasi menerima 94 request yang sama",
        "seleksi +0,034",
    ]
    paths = [
        ROOT / "README.md",
        ROOT / "benchmarks" / "README.md",
        ROOT / "benchmarks" / "rag" / "README.md",
        ROOT / "notebooks" / "README.md",
        ROOT / "docs" / "lampiran-evaluasi.html",
    ]
    for path in paths + sorted((ROOT / "notebooks").glob("*.ipynb")):
        text = path.read_text(encoding="utf-8")
        for needle in forbidden:
            if needle in text:
                errors.append(f"{path.name}: masih memuat {needle!r}")
    html = (ROOT / "docs" / "lampiran-evaluasi.html").read_text(encoding="utf-8")
    if "G0 berbanding G1" in html:
        errors.append("lampiran masih memetakan B1 ke G1")
    return errors


SUITES: dict[str, Callable[[], list[str]]] = {
    "manifests": check_manifests,
    "conditions": check_conditions,
    "loaders": check_loaders,
    "cohorts": check_cohorts,
    "retrieval": check_retrieval,
    "filters": check_filters,
    "metrics": check_metrics,
    "docs": check_docs,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validasi artefak dan klaim RuneTerraG.")
    parser.add_argument("--suite", default="all", choices=["all", *SUITES])
    args = parser.parse_args(argv)

    names = list(SUITES) if args.suite == "all" else [args.suite]
    failed = 0
    for name in names:
        errors = SUITES[name]()
        if errors:
            failed += 1
            print(f"GAGAL {name}")
            for error in errors:
                print(f"- {error}")
        else:
            print(f"OK {name}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
