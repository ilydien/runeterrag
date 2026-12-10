"""Spesifikasi query benchmark v0.5.

Delapan puluh query objektif diambil apa adanya dari v0.4. Dua puluh query
semantic memakai spesifikasi peneliti. Dua puluh query mixed adalah pasangan
semantic yang sama dengan satu hard constraint deterministik.

Modul ini tidak memanggil LLM dan tidak membaca hasil retrieval.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

OBJECTIVE_CATEGORIES = ("entity_lookup", "structured_filter", "relational", "multi_hop")
SEMANTIC_CATEGORY = "semantic"
MIXED_CATEGORY = "mixed"
PAIR_COUNT = 20
DEVELOPMENT_PAIRS = 14


@dataclass(frozen=True)
class SemanticSpec:
    spec_id: str
    pair_id: str
    query: str
    inclusion: str
    exclusion: str
    mechanics: tuple[str, ...]
    operational_limits: tuple[str, ...]
    audit_cues: tuple[str, ...]
    split: str


MIXED_CONSTRAINTS: dict[str, dict[str, Any]] = {
    "MIX01": {"region": "Freljord"},
    "MIX02": {"region": "Noxus"},
    "MIX03": {"type": "Unit"},
    "MIX04": {"region": "Demacia"},
    "MIX05": {"region": "Shadow Isles"},
    "MIX06": {"type": "Spell"},
    "MIX07": {"region": "Ionia"},
    "MIX08": {"type": "Unit"},
    "MIX09": {"region": "Ionia"},
    "MIX10": {"type": "Spell"},
    "MIX11": {"max_cost": 4},
    "MIX12": {"type": "Spell"},
    "MIX13": {"region": "Noxus"},
    "MIX14": {"region": "Bilgewater"},
    "MIX15": {"region": "Targon"},
    "MIX16": {"type": "Spell"},
    "MIX17": {"region": "Noxus"},
    "MIX18": {"region": "Piltover & Zaun"},
    "MIX19": {"type": "Unit"},
    "MIX20": {"region": "Ionia"},
}


def _split(index: int) -> str:
    return "development" if index <= DEVELOPMENT_PAIRS else "evaluation"


SEMANTIC_SPECS: tuple[SemanticSpec, ...] = (
    SemanticSpec(
        "SEM01", "PAIR01",
        "Kartu apa yang bisa membuat kekuatan serangan musuh menjadi nol?",
        "Efek secara langsung menetapkan Power unit musuh menjadi 0, termasuk efek Frostbite.",
        "Stun, pengurangan Power yang belum tentu mencapai 0, atau efek yang hanya menyebut Frostbite tanpa menerapkannya.",
        ("Frostbite", "Stun"),
        ("Frostbite dihitung relevan karena definisi resmi menetapkan Power menjadi 0; Stun tidak mengubah Power dan dikecualikan.",),
        ("stun",),
        _split(1),
    ),
    SemanticSpec(
        "SEM02", "PAIR02",
        "Kartu apa yang dapat mencegah unit musuh menyerang maupun memblokir pada ronde ini?",
        "Efek Stun terhadap unit musuh.",
        "Pengurangan Power dan efek lain yang hanya dianggap setara dengan Stun.",
        ("Stun",),
        ("Hanya teks Stun yang dihitung; efek yang dianggap berfungsi setara tidak diterima.",),
        ("frostbite", "reduce"),
        _split(2),
    ),
    SemanticSpec(
        "SEM03", "PAIR03",
        "Kartu apa yang membantu menambah kartu di tangan dengan mengambilnya dari deck?",
        "Efek draw dianggap mengambil kartu dari deck sendiri meskipun teks tidak menyebut deck secara eksplisit, selama tidak ada indikasi mengambil dari deck lawan. Nab tetap dikecualikan.",
        "Nab, create, manifest, recall, dan efek yang mengambil kartu dari deck lawan.",
        ("Draw", "Nab"),
        ("Draw tidak memiliki definisi resmi; selama tidak ada indikasi deck lawan, Draw dianggap dari deck sendiri. Nab dikecualikan.",),
        ("nab",),
        _split(3),
    ),
    SemanticSpec(
        "SEM04", "PAIR04",
        "Kartu apa yang dapat melindungi unit lain dari damage berikutnya?",
        "Efek memberikan Barrier kepada unit lain.",
        "Barrier untuk diri sendiri, penambahan Health, dan Tough.",
        ("Barrier",),
        (),
        ("give me barrier", "grant me barrier"),
        _split(4),
    ),
    SemanticSpec(
        "SEM05", "PAIR05",
        "Kartu apa yang memungkinkan unit tambahan muncul di papan tanpa dimainkan secara langsung dari tangan?",
        "Efek summon unit tambahan di pihak sendiri, termasuk salinan diri.",
        "Summon normal kartu itu sendiri saat dimainkan, membuat kartu di tangan, dan summon unit untuk lawan.",
        ("Summon",),
        ("Summon tidak memiliki definisi resmi; dihitung bila teks memakai kata Summon untuk menghasilkan unit tambahan di pihak sendiri.",),
        ("opponent summons", "enemy summons", "create in hand"),
        _split(5),
    ),
    SemanticSpec(
        "SEM06", "PAIR06",
        "Kartu apa yang dapat memulihkan Health Nexus kita?",
        "Efek menyembuhkan Nexus sendiri secara langsung, Lifesteal, dan Drain, termasuk Lifesteal bawaan.",
        "Penyembuhan unit saja dan efek yang hanya menyebut heal tanpa menyembuhkan Nexus.",
        ("Lifesteal", "Drain"),
        (),
        ("heal an ally", "heal allies"),
        _split(6),
    ),
    SemanticSpec(
        "SEM07", "PAIR07",
        "Kartu apa yang membantu unit lain melewati pertahanan unit biasa?",
        "Efek memberikan Elusive kepada unit lain.",
        "Elusive bawaan atau pemberian Elusive kepada diri sendiri.",
        ("Elusive",),
        (),
        ("give me elusive", "grant me elusive"),
        _split(7),
    ),
    SemanticSpec(
        "SEM08", "PAIR08",
        "Kartu apa yang bisa menyingkirkan unit lawan tanpa bergantung pada damage?",
        "Efek Kill atau Obliterate yang dapat secara langsung menyingkirkan unit lawan tanpa bergantung pada damage. Efek dengan target umum seperti \"a unit\" atau \"a unit or landmark\" tetap relevan apabila dapat menargetkan unit lawan.",
        "Efek yang hanya menargetkan unit sekutu, damage yang berpotensi membunuh, Capture, Recall, dan Stun.",
        ("Kill", "Obliterate"),
        ("Target tidak harus secara eksklusif merupakan unit lawan. Efek Kill atau Obliterate dengan target umum dapat memenuhi kriteria selama unit lawan merupakan target yang valid.", "Efek yang membunuh sebagai akibat atau pemicu damage, seperti 'when it takes damage, kill it', tetap bergantung pada damage dan tidak memenuhi kriteria relevansi."),
        ("deal ", "strike", "capture", "recall"),
        _split(8),
    ),
    SemanticSpec(
        "SEM09", "PAIR09",
        "Kartu apa yang dapat memaksa unit musuh kembali ke tangan pemiliknya?",
        "Efek Recall yang dapat menargetkan unit musuh.",
        "Recall yang hanya berlaku pada ally.",
        ("Recall",),
        (),
        ("recall an ally",),
        _split(9),
    ),
    SemanticSpec(
        "SEM10", "PAIR10",
        "Kartu apa yang dapat melindungi unit lain dari spell atau skill musuh berikutnya?",
        "Efek memberikan SpellShield kepada unit lain.",
        "SpellShield bawaan dan Barrier.",
        ("SpellShield",),
        (),
        ("give me spellshield", "grant me spellshield"),
        _split(10),
    ),
    SemanticSpec(
        "SEM11", "PAIR11",
        "Kartu apa yang membantu memainkan kartu lain dengan biaya mana lebih murah?",
        "Efek mengurangi cost kartu lain milik pemain, sementara maupun permanen.",
        "Pengurangan cost yang hanya berlaku pada kartu itu sendiri.",
        ("Cost",),
        (),
        ("i cost", "my cost"),
        _split(11),
    ),
    SemanticSpec(
        "SEM12", "PAIR12",
        "Kartu apa yang dapat menghidupkan kembali unit sekutu yang sudah mati?",
        "Efek revive atau summon kembali ally yang telah mati.",
        "Summon salinan unit hidup.",
        ("Revive", "Obliterate"),
        ("Revive tidak memiliki definisi resmi; dihitung bila teks menyatakan Revive atau summon kembali ally yang mati.",),
        ("summon an exact copy", "summon a copy"),
        _split(12),
    ),
    SemanticSpec(
        "SEM13", "PAIR13",
        "Kartu apa yang memungkinkan serangan tambahan dalam ronde yang sama?",
        "Efek Rally atau free attack.",
        "Scout bawaan dan efek yang hanya meningkatkan Power.",
        ("Rally", "Free Attack"),
        ("Free Attack tidak memiliki definisi resmi; dihitung bila teks menyatakan free attack.",),
        ("scout",),
        _split(13),
    ),
    SemanticSpec(
        "SEM14", "PAIR14",
        "Kartu apa yang memungkinkan kita memaksa unit tertentu menjadi blocker?",
        "Efek memberikan Challenger atau menerapkan Vulnerable sehingga pemain dapat memilih unit musuh sebagai blocker.",
        "Challenger bawaan pada kartu itu sendiri tanpa efek pemberian.",
        ("Challenger", "Vulnerable"),
        (),
        ("grant me challenger",),
        _split(14),
    ),
    SemanticSpec(
        "SEM15", "PAIR15",
        "Kartu apa yang dapat menonaktifkan keyword atau kemampuan unit lawan?",
        "Efek Silence atau penghilangan keyword yang dapat diterapkan pada unit musuh.",
        "Stun dan pengurangan statistik saja.",
        ("Silence", "Silenced"),
        (),
        ("stun",),
        _split(15),
    ),
    SemanticSpec(
        "SEM16", "PAIR16",
        "Kartu apa yang memberikan keuntungan dengan mengorbankan unit sekutu?",
        "Efek yang secara eksplisit membunuh ally sebagai biaya atau kondisi untuk manfaat lain.",
        "Efek yang hanya terpicu ketika ally mati.",
        ("Kill", "Last Breath"),
        ("Kill tidak memiliki definisi resmi; dihitung bila teks memakai Kill an ally sebagai syarat atau biaya.",),
        ("last breath", "when another ally dies"),
        _split(16),
    ),
    SemanticSpec(
        "SEM17", "PAIR17",
        "Kartu apa yang dapat membuat salinan kartu lain di tangan?",
        "Efek membuat salinan kartu lain di tangan.",
        "Draw, summon salinan ke papan, dan create kartu yang berbeda.",
        ("Copy",),
        ("Copy tidak memiliki definisi resmi; dihitung bila teks menyatakan create a copy of ... in hand.",),
        ("draw", "summon a copy"),
        _split(17),
    ),
    SemanticSpec(
        "SEM18", "PAIR18",
        "Kartu apa yang memungkinkan kita memilih kartu baru dari beberapa pilihan untuk dimasukkan ke tangan?",
        "Efek Manifest atau Invoke yang menghasilkan kartu pilihan ke tangan.",
        "Predict.",
        ("Manifest", "Invoke", "Predict"),
        (),
        ("predict",),
        _split(18),
    ),
    SemanticSpec(
        "SEM19", "PAIR19",
        "Kartu apa yang memberikan keuntungan dengan membuang kartu dari tangan sendiri?",
        "Efek discard satu, beberapa, atau seluruh kartu dari tangan sendiri untuk manfaat lain.",
        "Efek yang hanya terpicu oleh discard dari sumber lain.",
        ("Discard", "Fleeting"),
        ("Discard tidak memiliki definisi resmi; dihitung bila teks memerintahkan discard kartu dari tangan sendiri sebagai syarat atau biaya.",),
        ("when you discard", "when i'm discarded"),
        _split(19),
    ),
    SemanticSpec(
        "SEM20", "PAIR20",
        "Kartu apa yang dapat menggandakan penggunaan spell tanpa harus memainkan salinan spell tersebut secara manual?",
        "Efek menyalin atau mengulang eksekusi spell.",
        "Membuat salinan spell di tangan.",
        ("Recast", "Animate"),
        ("Spell copy tidak memiliki definisi generik; dihitung bila teks menyatakan spell disalin atau dieksekusi ulang, bukan create copy di tangan.",),
        ("create in hand", "create a copy"),
        _split(20),
    ),
)

def constraint_description(constraint: dict[str, Any]) -> str:
    if "region" in constraint:
        return f"region={constraint['region']}"
    if "type" in constraint:
        return f"type={constraint['type']}"
    if "max_cost" in constraint:
        return f"max_cost<={constraint['max_cost']}"
    raise ValueError(f"constraint tidak dikenal: {constraint}")


def mixed_pair_id(mixed_id: str) -> str:
    index = int(mixed_id.removeprefix("MIX"))
    return f"PAIR{index:02d}"


def mixed_query_text(semantic_query: str, constraint: dict[str, Any]) -> str:
    body = semantic_query[:1].lower() + semantic_query[1:]
    if "region" in constraint:
        return f"Dari region {constraint['region']}, {body}"
    if "type" in constraint:
        return f"Berupa {constraint['type']}, {body}"
    if "max_cost" in constraint:
        return f"Dengan biaya maksimal {constraint['max_cost']}, {body}"
    raise ValueError(f"constraint tidak dikenal: {constraint}")


def validate_specs() -> list[str]:
    errors: list[str] = []
    if len(SEMANTIC_SPECS) != PAIR_COUNT:
        errors.append(f"semantic specs {len(SEMANTIC_SPECS)}, seharusnya {PAIR_COUNT}")
    if len(MIXED_CONSTRAINTS) != PAIR_COUNT:
        errors.append(f"mixed constraints {len(MIXED_CONSTRAINTS)}, seharusnya {PAIR_COUNT}")
    split_counts = {"development": 0, "evaluation": 0}
    for index, spec in enumerate(SEMANTIC_SPECS, start=1):
        expected_id = f"SEM{index:02d}"
        expected_pair = f"PAIR{index:02d}"
        if spec.spec_id != expected_id:
            errors.append(f"urutan spec: {spec.spec_id}, seharusnya {expected_id}")
        if spec.pair_id != expected_pair:
            errors.append(f"pair_id {spec.spec_id}: {spec.pair_id}, seharusnya {expected_pair}")
        if not spec.inclusion.strip():
            errors.append(f"{spec.spec_id}: inclusion kosong")
        if not spec.exclusion.strip():
            errors.append(f"{spec.spec_id}: exclusion kosong")
        if mixed_pair_id(f"MIX{index:02d}") != spec.pair_id:
            errors.append(f"pasangan mixed salah untuk {spec.spec_id}")
        split_counts[spec.split] += 1
    if split_counts != {"development": DEVELOPMENT_PAIRS, "evaluation": PAIR_COUNT - DEVELOPMENT_PAIRS}:
        errors.append(f"split pairs tidak seimbang: {split_counts}")
    return errors
