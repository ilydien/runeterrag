"""Validasi deterministik artefak retrieval RuneTerraG.

Tidak memanggil model, Neo4j, Qdrant, atau API. Generation G1-G4 sudah
dihapus; validasi sekarang fokus pada artefak retrieval dan dokumen aktif.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "notebooks") not in sys.path:
    sys.path.insert(0, str(ROOT / "notebooks"))

import lib  # noqa: E402
from benchmarks.manifest import load_manifest, verify_manifest  # noqa: E402

MANIFESTS = [
    "frozen-v0.2",
    "frozen-v0.3",
    "local-corpus-and-adapter",
]


def check_manifests() -> list[str]:
    errors: list[str] = []
    for name in MANIFESTS:
        path = ROOT / "benchmarks" / "manifests" / f"{name}.json"
        if not path.exists():
            errors.append(f"manifest hilang: {path}")
            continue
        errors.extend(
            f"{name}: {error}"
            for error in verify_manifest(load_manifest(path), strict=False)
        )
    return errors


def check_loaders() -> list[str]:
    errors: list[str] = []
    try:
        assert lib.load_results("v0.2")["query_count"] == 47
        assert lib.load_results("v0.2_extended")["query_count"] == 94
        assert lib.load_results("v0.3")["query_count"] == 140
        assert len(lib.load_queries()) == 94
        assert len(lib.load_queries_v03()) == 140
    except Exception as exc:  # noqa: BLE001
        errors.append(f"loader gagal: {exc}")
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
            errors.append(
                f"A5 {mode} evaluation: {sum(values) / len(values)} != {expected}"
            )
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
    ]
    for path in paths + sorted((ROOT / "notebooks").glob("*.ipynb")):
        text = path.read_text(encoding="utf-8")
        for needle in forbidden:
            if needle in text:
                errors.append(f"{path.name}: masih memuat {needle!r}")
    return errors


SUITES: dict[str, Callable[[], list[str]]] = {
    "manifests": check_manifests,
    "loaders": check_loaders,
    "retrieval": check_retrieval,
    "docs": check_docs,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validasi artefak retrieval RuneTerraG.")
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
