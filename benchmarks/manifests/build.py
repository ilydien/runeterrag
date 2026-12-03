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
            artifact("benchmarks/rag/requests_v0.2.jsonl", role="generation-requests-plain"),
            artifact("benchmarks/rag/claim_audit_b4b.jsonl", role="claim-audit"),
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
    generation = build_manifest(
        manifest_id="generation-frozen",
        stage="generation",
        notes="Jawaban dan konfigurasi G1-G4 beku. Run baru tidak menimpa direktori ini.",
        artifacts=[
            artifact("benchmarks/rag/requests_v0.2.jsonl", role="requests-plain"),
            artifact("benchmarks/rag/requests_v0.3.jsonl", role="requests-marker"),
            artifact("benchmarks/baselines/generation/b2c/config.json", role="G1-config"),
            artifact("benchmarks/baselines/generation/b2c/answers.jsonl", role="G1-answers"),
            artifact("benchmarks/baselines/generation/b3/config.json", role="G2-config"),
            artifact("benchmarks/baselines/generation/b3/answers.jsonl", role="G2-answers"),
            artifact("benchmarks/baselines/generation/b4a/config.json", role="G3-config"),
            artifact("benchmarks/baselines/generation/b4a/answers.jsonl", role="G3-answers"),
            artifact("benchmarks/baselines/generation/b4b/config.json", role="G4-config"),
            artifact("benchmarks/baselines/generation/b4b/answers.jsonl", role="G4-answers"),
            artifact("benchmarks/baselines/generation/b2/config.json", role="ollama-config"),
            artifact("benchmarks/baselines/generation/b2/answers.jsonl", role="ollama-answers"),
            artifact("benchmarks/baselines/generation/b3/diagnose_variant.jsonl", role="variant-diagnostics"),
            artifact("benchmarks/baselines/generation/b3/train_summary.json", role="train-summary"),
            artifact("benchmarks/baselines/generation/b3/comparison_vs_b2c.json", role="G2-vs-G1"),
            artifact("benchmarks/baselines/generation/b4a/comparison_vs_b2c.json", role="G3-vs-G1"),
            artifact("benchmarks/baselines/generation/b4b/comparison_vs_b3.json", role="G4-vs-G2"),
            artifact("benchmarks/baselines/generation/b4b/comparison_vs_b4a.json", role="G4-vs-G3"),
        ],
    )
    local = build_manifest(
        manifest_id="local-corpus-and-adapter",
        stage="local",
        notes="Artefak lokal yang tidak dilacak git. Verifikasi hanya pada mesin yang memilikinya.",
        artifacts=[
            artifact("data/processed/cards.jsonl", role="cards"),
            artifact("data/processed/edges.jsonl", role="edges"),
            artifact("benchmarks/rag/train.jsonl", role="training-data"),
            artifact("benchmarks/rag/adapter/adapter_config.json", role="adapter-config"),
            artifact("benchmarks/rag/adapter/adapter_model.safetensors", role="adapter-weights"),
        ],
    )
    for name, payload in (
        ("frozen-v0.2.json", v02),
        ("frozen-v0.3.json", v03),
        ("generation-frozen.json", generation),
        ("local-corpus-and-adapter.json", local),
    ):
        write_manifest(OUT / name, payload)
        print(f"wrote {OUT / name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
