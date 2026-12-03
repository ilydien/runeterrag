"""Manifest artefak eksperimen RuneTerraG.

Manifest mengikat path, checksum, jumlah record, dan peran artefak. Notebook
dan validator memakai modul ini supaya tidak ada pembacaan artefak "default"
yang bisa mencampur run berbeda.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def count_jsonl(path: Path) -> int:
    with path.open(encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def git_dirty() -> bool:
    try:
        output = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return bool(output.strip())
    except Exception:
        return True


def artifact(
    path: str | Path,
    *,
    role: str,
    n_records: int | None = None,
    required: bool = True,
) -> dict[str, Any]:
    absolute = ROOT / path
    if not absolute.exists():
        raise FileNotFoundError(absolute)
    payload: dict[str, Any] = {
        "path": str(Path(path)),
        "role": role,
        "sha256": sha256_file(absolute),
        "bytes": absolute.stat().st_size,
        "required": required,
    }
    if n_records is not None:
        payload["n_records"] = n_records
    elif absolute.suffix == ".jsonl":
        payload["n_records"] = count_jsonl(absolute)
    return payload


def build_manifest(
    *,
    manifest_id: str,
    stage: str,
    artifacts: list[dict[str, Any]],
    notes: str | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "manifest_id": manifest_id,
        "stage": stage,
        "created_at": _now(),
        "source_commit": git_commit(),
        "dirty": git_dirty(),
        "notes": notes,
        "artifacts": artifacts,
    }


def write_manifest(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_manifest(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def verify_manifest(
    manifest: dict[str, Any],
    *,
    root: Path = ROOT,
    strict: bool = True,
) -> list[str]:
    errors: list[str] = []
    seen: set[str] = set()
    for item in manifest.get("artifacts", []):
        rel = str(item.get("path") or "")
        if not rel:
            errors.append("artifact tanpa path")
            continue
        if rel in seen:
            errors.append(f"path duplikat di manifest: {rel}")
        seen.add(rel)
        path = root / rel
        required = bool(item.get("required", True))
        if not path.exists():
            if required:
                errors.append(f"hilang: {rel}")
            continue
        expected = item.get("sha256")
        actual = sha256_file(path)
        if expected and actual != expected:
            errors.append(f"checksum berbeda: {rel} expected={expected} actual={actual}")
        if "bytes" in item and path.stat().st_size != int(item["bytes"]):
            errors.append(f"ukuran berbeda: {rel}")
        if "n_records" in item and path.suffix == ".jsonl":
            actual_records = count_jsonl(path)
            if actual_records != int(item["n_records"]):
                errors.append(
                    f"jumlah record berbeda: {rel} expected={item['n_records']} actual={actual_records}"
                )
    if strict and manifest.get("status") not in (None, "complete", "requests_only", "frozen"):
        errors.append(f"status manifest tidak siap dipakai: {manifest.get('status')}")
    return errors


def diff_manifests(left: dict[str, Any], right: dict[str, Any]) -> list[str]:
    left_map = {item["path"]: item["sha256"] for item in left.get("artifacts", [])}
    right_map = {item["path"]: item["sha256"] for item in right.get("artifacts", [])}
    errors: list[str] = []
    for rel in sorted(set(left_map) | set(right_map)):
        if rel not in left_map:
            errors.append(f"hanya di kanan: {rel}")
        elif rel not in right_map:
            errors.append(f"hanya di kiri: {rel}")
        elif left_map[rel] != right_map[rel]:
            errors.append(f"checksum berbeda: {rel}")
    return errors


def _now() -> str:
    import datetime as dt

    return dt.datetime.now(dt.timezone.utc).isoformat()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verifikasi manifest artefak RuneTerraG.")
    sub = parser.add_subparsers(dest="command", required=True)

    verify = sub.add_parser("verify", help="verifikasi checksum dan record manifest")
    verify.add_argument("--manifest", type=Path, required=True)
    verify.add_argument("--root", type=Path, default=ROOT)
    verify.add_argument("--strict", action="store_true")

    diff = sub.add_parser("diff", help="bandingkan dua manifest")
    diff.add_argument("--left", type=Path, required=True)
    diff.add_argument("--right", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.command == "verify":
        manifest = load_manifest(args.manifest)
        errors = verify_manifest(manifest, root=args.root, strict=args.strict)
        if errors:
            print(f"GAGAL {args.manifest}")
            for error in errors:
                print(f"- {error}")
            return 1
        print(f"OK {args.manifest} ({len(manifest.get('artifacts', []))} artefak)")
        return 0
    if args.command == "diff":
        errors = diff_manifests(load_manifest(args.left), load_manifest(args.right))
        if errors:
            for error in errors:
                print(error)
            return 1
        print("OK manifest identik")
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
