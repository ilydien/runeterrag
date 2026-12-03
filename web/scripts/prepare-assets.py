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

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
LATEST = ROOT / "data" / "latest"
GLOBALS = ROOT / "data" / "globals-en_us.json"
SOURCE_IMAGES = ROOT / "data" / "image"
PUBLIC = ROOT / "web" / "public"
DATA_OUT = PUBLIC / "data"
CARDS_OUT = DATA_OUT / "cards.json"
META_OUT = DATA_OUT / "meta.json"
IMAGES_OUT = PUBLIC / "cards"
ICONS_OUT = PUBLIC / "icons"

THUMB_WIDTH = 192
WEBP_QUALITY = 72
ICON_SIZE = 48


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
        "formats": card.get("formats") or [],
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
    formats = [
        fmt
        for fmt in sorted({fmt for card in cards for fmt in card["formats"]})
        if fmt in {"Standard", "Eternal"}
    ]

    return {
        "sets": sets,
        "regions": regions,
        "keywords": keywords,
        "formats": formats,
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


def placeholder_image(size: tuple[int, int], title: str, subtitle: str = "") -> Image.Image:
    image = Image.new("RGBA", size, (20, 22, 26, 255))
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    draw.text((10, 10), title[:26], fill=(220, 210, 190, 255), font=font)
    if subtitle:
        draw.text((10, 30), subtitle[:26], fill=(150, 150, 150, 255), font=font)
    return image


def prepare_images(cards: list[dict], force: bool = False) -> tuple[int, int, int, int]:
    IMAGES_OUT.mkdir(parents=True, exist_ok=True)
    generated = skipped = placeholders = failed = 0
    started = time.time()

    for index, card in enumerate(cards, start=1):
        source = source_image(card)
        destination = IMAGES_OUT / f"{card['cardCode']}.webp"
        if not source.exists():
            placeholder_image(
                (THUMB_WIDTH, 268),
                card["name"],
                card["cardCode"],
            ).save(destination, "WEBP", quality=WEBP_QUALITY, method=6)
            placeholders += 1
            if index % 250 == 0:
                print(
                    f"images {index}/{len(cards)} · generated={generated} "
                    f"placeholders={placeholders} skipped={skipped} failed={failed}"
                )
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
            placeholder_image(
                (THUMB_WIDTH, 268),
                card["name"],
                card["cardCode"],
            ).save(destination, "WEBP", quality=WEBP_QUALITY, method=6)
            placeholders += 1
        if index % 250 == 0:
            print(
                f"images {index}/{len(cards)} · generated={generated} "
                f"placeholders={placeholders} skipped={skipped} failed={failed}"
            )

    elapsed = time.time() - started
    print(
        f"images done in {elapsed:.1f}s · generated={generated} "
        f"placeholders={placeholders} skipped={skipped} failed={failed}"
    )
    return generated, skipped, placeholders, failed


def slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.lower())


def prepare_icon(source: Path, destination: Path, force: bool) -> bool:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not source.exists():
        placeholder_image(
            (ICON_SIZE, ICON_SIZE),
            destination.stem[:2].upper(),
        ).save(destination, "WEBP", quality=82, method=6)
        return True
    if not force and destination.exists() and destination.stat().st_mtime >= source.stat().st_mtime:
        return True
    try:
        with Image.open(source) as image:
            icon = image.convert("RGBA")
            icon.thumbnail((ICON_SIZE, ICON_SIZE), Image.Resampling.LANCZOS)
            icon.save(destination, "WEBP", quality=82, method=6)
        return True
    except Exception as exc:  # noqa: BLE001 - keep going and report
        print(f"FAILED icon {source}: {exc}", file=sys.stderr)
        placeholder_image(
            (ICON_SIZE, ICON_SIZE),
            destination.stem[:2].upper(),
        ).save(destination, "WEBP", quality=82, method=6)
        return True


def prepare_icons(meta: dict, force: bool = False) -> tuple[int, int]:
    jobs: list[tuple[Path, Path]] = []

    for region in meta["regions"]:
        slug = slugify(region["name"])
        jobs.append(
            (
                SOURCE_IMAGES / "regions" / f"icon-{slug}.png",
                ICONS_OUT / "regions" / f"{slug}.webp",
            )
        )

    set_icon_files = {"set6": "set6ab"}
    for item in meta["sets"]:
        code = item["code"].lower()
        source_name = set_icon_files.get(code, code)
        jobs.append(
            (
                SOURCE_IMAGES / "sets" / f"{source_name}.png",
                ICONS_OUT / "sets" / f"{code}.webp",
            )
        )

    for fmt in meta["formats"]:
        slug = fmt.lower()
        jobs.append(
            (
                SOURCE_IMAGES / "formats" / f"queue_select_{slug}_toggle_active.png",
                ICONS_OUT / "formats" / f"{slug}.webp",
            )
        )

    ok = 0
    for source, destination in jobs:
        if prepare_icon(source, destination, force):
            ok += 1
    return ok, len(jobs)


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
    generated, skipped, placeholders, failed = prepare_images(cards, force=args.force)
    icons_ok, icons_total = prepare_icons(meta, force=args.force)

    print(
        f"cards={len(cards)} · sets={meta['stats']['sets']} · regions={meta['stats']['regions']} · "
        f"keywords={meta['stats']['keywords']} · formats={len(meta['formats'])}"
    )
    print(
        f"cards.json={CARDS_OUT.stat().st_size / 1024:.0f} KB · thumbnails={human_size(IMAGES_OUT)} · "
        f"icons={icons_ok}/{icons_total}"
    )
    print(
        f"generated={generated} · placeholders={placeholders} · "
        f"up_to_date={skipped} · failed={failed}"
    )
    # Placeholder dibuat agar clean clone tetap bisa build web tanpa data/image.
    return 0 if cards else 1


if __name__ == "__main__":
    raise SystemExit(main())
