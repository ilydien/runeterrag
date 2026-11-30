#!/usr/bin/env python3
"""Build the web catalog and compressed card thumbnails from local Data Dragon assets.

Outputs (ignored by git):
  web/public/data/cards.json
  web/public/data/meta.json
  web/public/cards/<cardCode>.webp
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
LATEST = ROOT / "data" / "latest"
GLOBALS = ROOT / "data" / "globals-en_us.json"
SOURCE_IMAGES = ROOT / "data" / "image"
PUBLIC = ROOT / "web" / "public"
DATA_OUT = PUBLIC / "data"
CARDS_OUT = DATA_OUT / "cards.json"
META_OUT = DATA_OUT / "meta.json"
IMAGES_OUT = PUBLIC / "cards"

THUMB_WIDTH = 192
WEBP_QUALITY = 72


def natural_set_key(code: str) -> tuple[int, str]:
    match = re.match(r"Set(\d+)(.*)$", code or "")
    if not match:
        return (999, code or "")
    return (int(match.group(1)), match.group(2))


def load_cards() -> list[dict]:
    cards: list[dict] = []
    for path in sorted(LATEST.glob("*.json")):
        with path.open(encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, list):
            print(f"skip {path.name}: not a card list", file=sys.stderr)
            continue
        cards.extend(payload)
    return cards


def compact_card(card: dict) -> dict:
    return {
        "cardCode": card.get("cardCode") or "",
        "name": card.get("name") or "",
        "cost": card.get("cost") or 0,
        "attack": card.get("attack") or 0,
        "health": card.get("health") or 0,
        "type": card.get("type") or "",
        "supertype": card.get("supertype") or "",
        "regions": card.get("regions") or [],
        "keywords": card.get("keywords") or [],
        "subtypes": card.get("subtypes") or [],
        "descriptionRaw": card.get("descriptionRaw") or "",
        "levelupDescriptionRaw": card.get("levelupDescriptionRaw") or "",
        "flavorText": card.get("flavorText") or "",
        "rarity": card.get("rarity") or "",
        "set": card.get("set") or "",
        "collectible": bool(card.get("collectible")),
        "artistName": card.get("artistName") or "",
        "associatedCardRefs": card.get("associatedCardRefs") or [],
        "spellSpeed": card.get("spellSpeed") or "",
    }


def build_meta(cards: list[dict], globals_data: dict) -> dict:
    used_keywords = sorted({keyword for card in cards for keyword in card["keywords"]})
    keyword_defs = {item.get("name"): item.get("description", "") for item in globals_data.get("keywords", [])}
    used_sets = {card["set"] for card in cards if card["set"]}
    set_names = {item.get("nameRef"): item.get("name", "") for item in globals_data.get("sets", [])}
    used_regions = sorted({region for card in cards for region in card["regions"]})
    region_meta = {item.get("name"): item for item in globals_data.get("regions", [])}

    sets = [
        {"code": code, "name": set_names.get(code) or code}
        for code in sorted(used_sets, key=natural_set_key)
    ]
    regions = [
        {
            "name": name,
            "abbreviation": (region_meta.get(name) or {}).get("abbreviation", ""),
        }
        for name in used_regions
    ]
    keywords = [
        {"name": name, "description": keyword_defs.get(name, "No definition available in this patch.")}
        for name in used_keywords
    ]

    return {
        "sets": sets,
        "regions": regions,
        "keywords": keywords,
        "stats": {
            "cards": len(cards),
            "collectible": sum(1 for card in cards if card["collectible"]),
            "regions": len(regions),
            "keywords": len(keywords),
            "sets": len(sets),
        },
    }


def prepare_json(cards: list[dict], globals_data: dict) -> dict:
    DATA_OUT.mkdir(parents=True, exist_ok=True)
    ordered = sorted(cards, key=lambda card: (natural_set_key(card["set"]), card["name"], card["cardCode"]))
    with CARDS_OUT.open("w", encoding="utf-8") as handle:
        json.dump(ordered, handle, ensure_ascii=False, separators=(",", ":"))
    meta = build_meta(ordered, globals_data)
    with META_OUT.open("w", encoding="utf-8") as handle:
        json.dump(meta, handle, ensure_ascii=False, indent=2)
    return meta


def source_image(card: dict) -> Path:
    return SOURCE_IMAGES / f"cards_{card['set'].lower()}" / f"{card['cardCode']}.png"


def prepare_images(cards: list[dict], force: bool = False) -> tuple[int, int, int]:
    IMAGES_OUT.mkdir(parents=True, exist_ok=True)
    generated = skipped = failed = 0
    started = time.time()

    for index, card in enumerate(cards, start=1):
        source = source_image(card)
        destination = IMAGES_OUT / f"{card['cardCode']}.webp"
        if not source.exists():
            print(f"MISSING source: {source}", file=sys.stderr)
            failed += 1
            continue
        if not force and destination.exists() and destination.stat().st_mtime >= source.stat().st_mtime:
            skipped += 1
            continue
        try:
            with Image.open(source) as image:
                image = image.convert("RGBA")
                width = THUMB_WIDTH
                height = max(1, round(image.height * (width / image.width)))
                thumb = image.resize((width, height), Image.Resampling.LANCZOS)
                thumb.save(destination, "WEBP", quality=WEBP_QUALITY, method=6)
            generated += 1
        except Exception as exc:  # noqa: BLE001 - keep going and report
            print(f"FAILED {source}: {exc}", file=sys.stderr)
            failed += 1
        if index % 250 == 0:
            print(f"images {index}/{len(cards)} · generated={generated} skipped={skipped} failed={failed}")

    elapsed = time.time() - started
    print(f"images done in {elapsed:.1f}s · generated={generated} skipped={skipped} failed={failed}")
    return generated, skipped, failed


def human_size(path: Path) -> str:
    total = sum(item.stat().st_size for item in path.rglob("*") if item.is_file())
    return f"{total / (1024 * 1024):.1f} MB"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="regenerate every thumbnail")
    args = parser.parse_args()

    if not LATEST.exists():
        print(f"missing {LATEST}", file=sys.stderr)
        return 1
    if not GLOBALS.exists():
        print(f"missing {GLOBALS}", file=sys.stderr)
        return 1

    cards = [compact_card(card) for card in load_cards()]
    if not cards:
        print("no cards found", file=sys.stderr)
        return 1

    with GLOBALS.open(encoding="utf-8") as handle:
        globals_data = json.load(handle)

    meta = prepare_json(cards, globals_data)
    generated, skipped, failed = prepare_images(cards, force=args.force)

    print(
        f"cards={len(cards)} · sets={meta['stats']['sets']} · regions={meta['stats']['regions']} · "
        f"keywords={meta['stats']['keywords']}"
    )
    print(f"cards.json={CARDS_OUT.stat().st_size / 1024:.0f} KB · thumbnails={human_size(IMAGES_OUT)}")
    print(f"generated={generated} · up_to_date={skipped} · failed={failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
