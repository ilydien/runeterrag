#!/usr/bin/env python3
"""Unduh artwork kartu dari CDN resmi LoR secara idempoten.

Sumber:
    https://dd.b.pvp.net/7_11_0/<set>/en_us/img/cards/<cardCode>.png

Tujuan:
    data/image/cards_<set>/<cardCode>.png

Script aman dijalankan berulang. File valid dilewati, file rusak diunduh ulang,
dan penulisan memakai file sementara + rename atomik.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import struct
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LATEST = ROOT / "data" / "latest"
DEFAULT_OUTPUT = ROOT / "data" / "image"
DEFAULT_THUMBS = ROOT / "web" / "public" / "cards"
BASE_URL = "https://dd.b.pvp.net/7_11_0"
MIN_BYTES = 10_000
USER_AGENT = "RuneTerraG-image-fetch/1.0"


def read_cards(latest: Path) -> list[dict[str, Any]]:
    cards: dict[str, dict[str, Any]] = {}
    for path in sorted(latest.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            continue
        for card in payload:
            code = str(card.get("cardCode") or "").strip()
            set_code = str(card.get("set") or "").strip()
            if code and set_code:
                cards[code] = card
    return sorted(cards.values(), key=lambda card: str(card["cardCode"]))


def source_path(output: Path, card: dict[str, Any]) -> Path:
    set_dir = f"cards_{str(card['set']).lower()}"
    return output / set_dir / f"{card['cardCode']}.png"


def image_url(card: dict[str, Any]) -> str:
    return (
        f"{BASE_URL}/{str(card['set']).lower()}/en_us/img/cards/"
        f"{card['cardCode']}.png"
    )


def validate_png(path: Path) -> tuple[bool, str]:
    if not path.exists():
        return False, "tidak ada"
    size = path.stat().st_size
    if size < MIN_BYTES:
        return False, f"terlalu kecil ({size} byte)"
    with path.open("rb") as handle:
        header = handle.read(24)
    if header[:8] != b"\x89PNG\r\n\x1a\n":
        return False, "bukan PNG"
    if header[12:16] != b"IHDR":
        return False, "IHDR tidak ditemukan"
    width, height = struct.unpack(">II", header[16:24])
    if width <= 0 or height <= 0:
        return False, f"dimensi tidak valid ({width}x{height})"
    return True, "ok"


def download(card: dict[str, Any], output: Path, retries: int, timeout: float) -> tuple[str, str]:
    destination = source_path(output, card)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".png.part")
    url = image_url(card)
    request = urllib.request.Request(
        url,
        headers={"User-Agent": USER_AGENT, "Accept": "image/png"},
    )

    last_error = ""
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                data = response.read()
            if len(data) < MIN_BYTES:
                raise ValueError(f"respons terlalu kecil ({len(data)} byte)")
            with temporary.open("wb") as handle:
                handle.write(data)
            os.replace(temporary, destination)
            valid, reason = validate_png(destination)
            if not valid:
                raise ValueError(f"PNG tidak valid: {reason}")
            return "downloaded", str(destination)
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, ValueError) as exc:
            last_error = str(exc)
            temporary.unlink(missing_ok=True)
            if attempt < retries:
                time.sleep(min(8.0, (2 ** (attempt - 1)) + random.random()))
        except Exception as exc:  # noqa: BLE001
            last_error = str(exc)
            temporary.unlink(missing_ok=True)
            break
    return "failed", f"{card['cardCode']} {url} {last_error}"


def thumbnail_is_stale(card: dict[str, Any], source: Path, thumbnails: Path) -> bool:
    thumb = thumbnails.joinpath(f"{card['cardCode']}.webp")
    if not thumb.exists():
        return True
    if thumb.stat().st_size < 5_000:
        return True
    return source.stat().st_mtime > thumb.stat().st_mtime


def refresh_thumbnail(card: dict[str, Any], source: Path, thumbnails: Path) -> None:
    if thumbnail_is_stale(card, source, thumbnails):
        thumbnails.joinpath(f"{card['cardCode']}.webp").unlink(missing_ok=True)


def chunked(items: list[dict[str, Any]], size: int) -> list[list[dict[str, Any]]]:
    return [items[index : index + size] for index in range(0, len(items), size)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Unduh artwork kartu LoR secara idempoten.")
    parser.add_argument("--latest", type=Path, default=DEFAULT_LATEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--thumbnails", type=Path, default=DEFAULT_THUMBS)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=45)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--refresh-thumbnails", action="store_true")
    args = parser.parse_args(argv)

    cards = read_cards(args.latest)
    if args.limit is not None:
        cards = cards[: max(0, args.limit)]
    if not cards:
        print("tidak ada kartu", file=sys.stderr)
        return 1

    print(f"kartu={len(cards)} output={args.output}")
    counters = {"downloaded": 0, "skipped": 0, "repaired": 0, "failed": 0}
    failures: list[str] = []

    if args.check:
        for card in cards:
            valid, reason = validate_png(source_path(args.output, card))
            if valid:
                counters["skipped"] += 1
            else:
                counters["failed"] += 1
                failures.append(f"{card['cardCode']} {reason}")
    else:
        pending: list[dict[str, Any]] = []
        for card in cards:
            path = source_path(args.output, card)
            valid, reason = validate_png(path)
            if valid and not args.force:
                counters["skipped"] += 1
                if args.refresh_thumbnails:
                    refresh_thumbnail(card, path, args.thumbnails)
                continue
            if path.exists() and not valid:
                path.unlink(missing_ok=True)
            pending.append(card)

        print(f"perlu diunduh={len(pending)}")
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futures = {
                pool.submit(download, card, args.output, args.retries, args.timeout): card
                for card in pending
            }
            for index, future in enumerate(as_completed(futures), start=1):
                card = futures[future]
                try:
                    status, detail = future.result()
                except Exception as exc:  # noqa: BLE001
                    status, detail = "failed", str(exc)
                if status == "downloaded":
                    counters["downloaded"] += 1
                    if args.refresh_thumbnails:
                        refresh_thumbnail(
                            card, source_path(args.output, card), args.thumbnails
                        )
                else:
                    counters["failed"] += 1
                    failures.append(detail)
                if index % 25 == 0 or index == len(pending):
                    print(
                        f"[{index}/{len(pending)}] downloaded={counters['downloaded']} "
                        f"failed={counters['failed']}",
                        flush=True,
                    )

    print(
        "selesai "
        f"downloaded={counters['downloaded']} skipped={counters['skipped']} "
        f"failed={counters['failed']}"
    )
    if failures:
        print("kegagalan:", file=sys.stderr)
        for item in failures[:50]:
            print(f"- {item}", file=sys.stderr)
        if len(failures) > 50:
            print(f"- ... {len(failures) - 50} lainnya", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
