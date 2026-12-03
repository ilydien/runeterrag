"""Kontrak empat kondisi generation RuneTerraG.

G1/G2 memakai konteks polos, G3/G4 memakai konteks berpenanda. Adapter hanya
aktif pada G2/G4. Daftar ``context_codes`` dan ``required_evidence`` harus
identik untuk keempat kondisi.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from benchmarks.manifest import artifact, build_manifest, load_manifest, verify_manifest, write_manifest
from benchmarks.rag.evaluate import read_jsonl
from benchmarks.rag.export_requests import build_requests

ROOT = Path(__file__).resolve().parents[2]
RUN_ID = "gen-2x2-v1"
RUN_DIR = ROOT / "benchmarks" / "rag" / "runs" / RUN_ID

CONDITIONS: dict[str, dict[str, Any]] = {
    "G1": {"marker": False, "adapter": False, "legacy": "benchmarks/rag/requests_v0.2.jsonl"},
    "G2": {"marker": False, "adapter": True, "legacy": "benchmarks/rag/requests_v0.2.jsonl"},
    "G3": {"marker": True, "adapter": False, "legacy": "benchmarks/rag/requests_v0.3.jsonl"},
    "G4": {"marker": True, "adapter": True, "legacy": "benchmarks/rag/requests_v0.3.jsonl"},
}


def request_path(condition: str, run_dir: Path = RUN_DIR) -> Path:
    if condition not in CONDITIONS:
        raise KeyError(f"kondisi tidak dikenal: {condition}")
    return run_dir / "requests" / f"{condition}.jsonl"


def _load_inputs() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    results = json.loads((ROOT / "benchmarks/baselines/v0.2/results_extended.json").read_text(encoding="utf-8"))
    queries = {
        str(row["query_id"]): row
        for row in read_jsonl(ROOT / "benchmarks/queries_v0.2.jsonl")
    }
    cards = {
        str(row["cardCode"]): row
        for row in read_jsonl(ROOT / "data/processed/cards.jsonl")
    }
    edges = read_jsonl(ROOT / "data/processed/edges.jsonl")
    return results, queries, cards, edges


def build_run(run_dir: Path = RUN_DIR) -> dict[str, Any]:
    results, queries, cards, edges = _load_inputs()
    plain = build_requests(
        results, queries, cards, mode="intent_aware", context_limit=8, edges=None
    )
    marked = build_requests(
        results, queries, cards, mode="intent_aware", context_limit=8, edges=edges
    )
    if [row["query_id"] for row in plain] != [row["query_id"] for row in marked]:
        raise ValueError("urutan query plain dan marker berbeda")

    payloads = {"G1": plain, "G2": plain, "G3": marked, "G4": marked}
    run_dir.mkdir(parents=True, exist_ok=True)
    artifacts = []
    for condition, rows in payloads.items():
        path = request_path(condition, run_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        artifacts.append(
            artifact(
                path.resolve().relative_to(ROOT),
                role=f"requests-{condition}",
                n_records=len(rows),
            )
        )

    manifest = build_manifest(
        manifest_id=RUN_ID,
        stage="generation",
        notes="Request 2x2 yang sudah dipisahkan. Belum ada jawaban.",
        artifacts=artifacts,
    )
    manifest["status"] = "requests_only"
    manifest["conditions"] = {
        name: {
            "marker": spec["marker"],
            "adapter": spec["adapter"],
            "n": len(payloads[name]),
        }
        for name, spec in CONDITIONS.items()
    }
    manifest["inputs"] = {
        "results_sha256": artifact(
            "benchmarks/baselines/v0.2/results_extended.json", role="retrieval"
        )["sha256"],
        "queries_sha256": artifact(
            "benchmarks/queries_v0.2.jsonl", role="queries"
        )["sha256"],
        "edges_sha256": artifact("data/processed/edges.jsonl", role="edges")["sha256"],
    }
    write_manifest(run_dir / "manifest.json", manifest)
    return manifest


def _without_variant(cards: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{key: value for key, value in card.items() if key != "variant"} for card in cards]


def validate_run(run_dir: Path = RUN_DIR) -> list[str]:
    errors: list[str] = []
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.exists():
        return [f"manifest tidak ada: {manifest_path}"]
    manifest = load_manifest(manifest_path)
    errors.extend(verify_manifest(manifest, strict=False))
    if manifest.get("status") not in {"requests_only", "complete"}:
        errors.append(f"status run tidak siap: {manifest.get('status')}")

    rows: dict[str, list[dict[str, Any]]] = {}
    for condition in CONDITIONS:
        path = request_path(condition, run_dir)
        if not path.exists():
            errors.append(f"request hilang: {path}")
            continue
        rows[condition] = read_jsonl(path)

    if set(rows) != set(CONDITIONS):
        return errors

    base_ids = [row["query_id"] for row in rows["G1"]]
    for condition, items in rows.items():
        ids = [row["query_id"] for row in items]
        if ids != base_ids:
            errors.append(f"{condition}: urutan atau jumlah query berbeda")
        if len(items) != 94:
            errors.append(f"{condition}: jumlah request {len(items)}, seharusnya 94")
        answerable = sum(1 for row in items if row.get("answerable"))
        if answerable != 84:
            errors.append(f"{condition}: answerable {answerable}, seharusnya 84")

    for condition in ("G2", "G3", "G4"):
        for left, right in zip(rows["G1"], rows[condition]):
            if left["context_codes"] != right["context_codes"]:
                errors.append(f"{condition}: context_codes berbeda pada {left['query_id']}")
                break
            if left["required_evidence"] != right["required_evidence"]:
                errors.append(f"{condition}: required_evidence berbeda pada {left['query_id']}")
                break
            if _without_variant(left["cards"]) != _without_variant(right["cards"]):
                errors.append(f"{condition}: payload kartu berbeda pada {left['query_id']}")
                break

    for condition, expected in (("G1", 0), ("G2", 0), ("G3", 39), ("G4", 39)):
        count = sum(
            any(card.get("variant") for card in row.get("cards") or [])
            for row in rows[condition]
        )
        if count != expected:
            errors.append(f"{condition}: marker {count}, seharusnya {expected}")

    for condition, spec in CONDITIONS.items():
        if bool(spec["adapter"]) != bool(manifest.get("conditions", {}).get(condition, {}).get("adapter")):
            errors.append(f"{condition}: adapter manifest tidak cocok")

    return errors


def finalize_run(run_dir: Path = RUN_DIR) -> dict[str, Any]:
    """Daftarkan jawaban empat kondisi dan tandai run selesai."""
    manifest_path = run_dir / "manifest.json"
    manifest = load_manifest(manifest_path)
    by_path = {item["path"]: item for item in manifest.get("artifacts", [])}
    for condition in CONDITIONS:
        path = run_dir / "answers" / f"{condition}.jsonl"
        if not path.exists():
            raise FileNotFoundError(path)
        payload = artifact(
            path.resolve().relative_to(ROOT),
            role=f"answers-{condition}",
            n_records=94,
        )
        by_path[payload["path"]] = payload
    manifest["artifacts"] = list(by_path.values())
    manifest["status"] = "complete"
    write_manifest(manifest_path, manifest)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bangun atau validasi request 2x2.")
    parser.add_argument("--run-dir", type=Path, default=RUN_DIR)
    parser.add_argument("--dry-run", action="store_true", help="hanya validasi, jangan menulis")
    parser.add_argument("--build", action="store_true", help="bangun request lalu validasi")
    parser.add_argument("--finalize", action="store_true", help="daftarkan jawaban dan tandai selesai")
    args = parser.parse_args(argv)

    if args.build and not args.dry_run:
        manifest = build_run(args.run_dir)
        print(f"dibangun {args.run_dir} ({len(manifest['artifacts'])} artefak)")
    if args.finalize:
        manifest = finalize_run(args.run_dir)
        print(f"finalized {args.run_dir} ({len(manifest['artifacts'])} artefak)")
    errors = validate_run(args.run_dir)
    if errors:
        print(f"GAGAL {args.run_dir}")
        for error in errors:
            print(f"- {error}")
        return 1
    print(f"OK {args.run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
