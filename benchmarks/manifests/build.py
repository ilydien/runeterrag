"""Bangun manifest beku RuneTerraG.

Jalankan setelah artefak beku selesai dan sebelum notebook dibaca ulang.
"""

from __future__ import annotations

from pathlib import Path

from benchmarks.manifest import artifact, build_manifest, write_manifest

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "benchmarks" / "manifests"


def main() -> int:
    v02 = build_manifest(
        manifest_id="frozen-v0.2",
        stage="retrieval",
        notes="Artefak beku v0.2. Jangan ditimpa oleh run baru.",
        artifacts=[
            artifact("benchmarks/queries_v0.2.jsonl", role="queries"),
            artifact("benchmarks/baselines/v0.2/results_core.json", role="retrieval-core"),
            artifact("benchmarks/baselines/v0.2/results_extended.json", role="retrieval-extended"),
        ],
    )
    v03 = build_manifest(
        manifest_id="frozen-v0.3",
        stage="retrieval",
        notes="Superset v0.2. Tambahan 46 query hanya untuk retrieval.",
        artifacts=[
            artifact("benchmarks/queries_v0.3.jsonl", role="queries"),
            artifact("benchmarks/baselines/v0.3/results.json", role="retrieval-full"),
        ],
    )
    local = build_manifest(
        manifest_id="local-corpus-and-adapter",
        stage="local",
        notes="Artefak korpus lokal (cards/edges). Training dan adapter sudah dihapus.",
        artifacts=[
            artifact("data/processed/cards.jsonl", role="cards"),
            artifact("data/processed/edges.jsonl", role="edges"),
        ],
    )
    for name, payload in (
        ("frozen-v0.2.json", v02),
        ("frozen-v0.3.json", v03),
        ("local-corpus-and-adapter.json", local),
    ):
        write_manifest(OUT / name, payload)
        print(f"wrote {OUT / name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
