"""Corpora, typological external benchmarks (ASJP v20, CLICS³), and language metadata."""

from __future__ import annotations

import csv
import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def _find_default_data_dir() -> Path:
    """Locate the bundled backend/app/data directory from repo root or installed package."""
    here = Path(__file__).resolve()
    for parent in [here.parent, *here.parents]:
        cand = parent / "backend" / "app" / "data"
        if cand.is_dir():
            return cand
        cand2 = parent / "data"
        if (cand2 / "swadesh_100.json").exists():
            return cand2
    raise FileNotFoundError(
        "Could not locate InterpretCognates data directory containing swadesh_100.json. "
        "Pass data_dir explicitly or run from the InterpretCognates repository."
    )


DEFAULT_DATA_DIR = _find_default_data_dir()


@dataclass(frozen=True)
class Corpus:
    """A multilingual concept corpus mapping concept -> language_code -> surface word form."""

    name: str
    languages: List[str]
    concepts: Dict[str, Dict[str, str]]
    metadata: Dict[str, Any]


EXCLUDED_LANGUAGES = {
    "ary_Arab",  # Moroccan Arabic
    "bod_Tibt",  # Tibetan
    "uzb_Latn",  # Uzbek
    "knc_Latn",  # Kanuri
    "san_Deva",  # Sanskrit
    "ban_Latn",  # Balinese
}

# 40 major national/high-resource languages (the original 40-language core set
# minus uzb_Latn, plus standard high-resource European/Asian languages).
# Exactly matches the 40-vs-95 RHM split in the v2 manuscript.
HIGH_RESOURCE_LANGUAGES = {
    "eng_Latn", "spa_Latn", "fra_Latn", "deu_Latn", "ita_Latn", "por_Latn",
    "rus_Cyrl", "pol_Latn", "nld_Latn", "swe_Latn", "dan_Latn", "nob_Latn",
    "ron_Latn", "ces_Latn", "bul_Cyrl", "ukr_Cyrl", "hrv_Latn", "slk_Latn",
    "slv_Latn", "srp_Cyrl", "cat_Latn", "ell_Grek", "fin_Latn", "hun_Latn",
    "est_Latn", "lit_Latn", "lav_Latn", "tur_Latn", "arb_Arab", "heb_Hebr",
    "pes_Arab", "hin_Deva", "ben_Beng", "urd_Arab", "zho_Hans", "zho_Hant",
    "jpn_Jpan", "kor_Hang", "vie_Latn", "ind_Latn",
}

SAMPLE_DIVERSE_30 = [
    "eng_Latn", "spa_Latn", "fra_Latn", "deu_Latn", "rus_Cyrl", "pol_Latn",
    "hin_Deva", "pes_Arab", "ell_Grek", "zho_Hans", "jpn_Jpan", "kor_Hang",
    "arb_Arab", "heb_Hebr", "tur_Latn", "vie_Latn", "tha_Thai", "ind_Latn",
    "tgl_Latn", "swh_Latn", "yor_Latn", "hau_Latn", "fin_Latn", "hun_Latn",
    "kat_Geor", "tam_Taml", "mya_Mymr", "khm_Khmr", "amh_Ethi", "eus_Latn",
]

LANGUAGE_FAMILY_MAP: Dict[str, str] = {
    "eng_Latn": "IE: Germanic",
    "spa_Latn": "IE: Romance", "fra_Latn": "IE: Romance",
    "ita_Latn": "IE: Romance", "por_Latn": "IE: Romance",
    "ron_Latn": "IE: Romance", "cat_Latn": "IE: Romance",
    "glg_Latn": "IE: Romance", "ast_Latn": "IE: Romance",
    "oci_Latn": "IE: Romance", "scn_Latn": "IE: Romance",
    "deu_Latn": "IE: Germanic", "nld_Latn": "IE: Germanic",
    "swe_Latn": "IE: Germanic", "dan_Latn": "IE: Germanic",
    "nob_Latn": "IE: Germanic", "isl_Latn": "IE: Germanic",
    "afr_Latn": "IE: Germanic", "ltz_Latn": "IE: Germanic",
    "fao_Latn": "IE: Germanic", "ydd_Hebr": "IE: Germanic",
    "rus_Cyrl": "IE: Slavic", "ukr_Cyrl": "IE: Slavic",
    "pol_Latn": "IE: Slavic", "ces_Latn": "IE: Slavic",
    "bul_Cyrl": "IE: Slavic", "hrv_Latn": "IE: Slavic",
    "bel_Cyrl": "IE: Slavic", "slk_Latn": "IE: Slavic",
    "srp_Cyrl": "IE: Slavic", "slv_Latn": "IE: Slavic",
    "mkd_Cyrl": "IE: Slavic",
    "hin_Deva": "IE: Indo-Iranian", "ben_Beng": "IE: Indo-Iranian",
    "urd_Arab": "IE: Indo-Iranian", "pes_Arab": "IE: Indo-Iranian",
    "mar_Deva": "IE: Indo-Iranian", "guj_Gujr": "IE: Indo-Iranian",
    "pan_Guru": "IE: Indo-Iranian", "sin_Sinh": "IE: Indo-Iranian",
    "npi_Deva": "IE: Indo-Iranian", "asm_Beng": "IE: Indo-Iranian",
    "ory_Orya": "IE: Indo-Iranian", "pbt_Arab": "IE: Indo-Iranian",
    "tgk_Cyrl": "IE: Indo-Iranian", "ckb_Arab": "IE: Indo-Iranian",
    "kmr_Latn": "IE: Indo-Iranian", "san_Deva": "IE: Indo-Iranian",
    "ell_Grek": "IE: Hellenic",
    "lit_Latn": "IE: Baltic", "lav_Latn": "IE: Baltic",
    "cym_Latn": "IE: Celtic", "gle_Latn": "IE: Celtic", "gla_Latn": "IE: Celtic",
    "hye_Armn": "IE: Armenian",
    "als_Latn": "IE: Albanian",
    "zho_Hans": "Sino-Tibetan", "zho_Hant": "Sino-Tibetan",
    "mya_Mymr": "Sino-Tibetan", "bod_Tibt": "Sino-Tibetan",
    "jpn_Jpan": "Japonic & Koreanic", "kor_Hang": "Japonic & Koreanic",
    "arb_Arab": "Afro-Asiatic", "heb_Hebr": "Afro-Asiatic",
    "amh_Ethi": "Afro-Asiatic", "som_Latn": "Afro-Asiatic",
    "mlt_Latn": "Afro-Asiatic", "tir_Ethi": "Afro-Asiatic",
    "hau_Latn": "Afro-Asiatic", "ary_Arab": "Afro-Asiatic",
    "kab_Latn": "Afro-Asiatic", "gaz_Latn": "Afro-Asiatic",
    "tam_Taml": "Dravidian", "tel_Telu": "Dravidian",
    "kan_Knda": "Dravidian", "mal_Mlym": "Dravidian",
    "tur_Latn": "Turkic", "uzb_Latn": "Turkic", "kaz_Cyrl": "Turkic",
    "azj_Latn": "Turkic", "kir_Cyrl": "Turkic", "tuk_Latn": "Turkic",
    "tat_Cyrl": "Turkic", "crh_Latn": "Turkic",
    "vie_Latn": "Austroasiatic", "khm_Khmr": "Austroasiatic",
    "tha_Thai": "Tai-Kadai", "lao_Laoo": "Tai-Kadai",
    "ind_Latn": "Austronesian", "zsm_Latn": "Austronesian",
    "tgl_Latn": "Austronesian", "jav_Latn": "Austronesian",
    "plt_Latn": "Austronesian", "sun_Latn": "Austronesian",
    "ceb_Latn": "Austronesian", "ilo_Latn": "Austronesian",
    "war_Latn": "Austronesian", "ace_Latn": "Austronesian",
    "min_Latn": "Austronesian", "bug_Latn": "Austronesian",
    "ban_Latn": "Austronesian", "pag_Latn": "Austronesian",
    "mri_Latn": "Austronesian", "smo_Latn": "Austronesian",
    "fij_Latn": "Austronesian",
    "swh_Latn": "Niger-Congo", "yor_Latn": "Niger-Congo",
    "ibo_Latn": "Niger-Congo", "zul_Latn": "Niger-Congo",
    "xho_Latn": "Niger-Congo", "lin_Latn": "Niger-Congo",
    "lug_Latn": "Niger-Congo", "kin_Latn": "Niger-Congo",
    "sna_Latn": "Niger-Congo", "wol_Latn": "Niger-Congo",
    "tsn_Latn": "Niger-Congo", "aka_Latn": "Niger-Congo",
    "ewe_Latn": "Niger-Congo", "fon_Latn": "Niger-Congo",
    "bam_Latn": "Niger-Congo", "mos_Latn": "Niger-Congo",
    "nso_Latn": "Niger-Congo", "ssw_Latn": "Niger-Congo",
    "tso_Latn": "Niger-Congo", "nya_Latn": "Niger-Congo",
    "run_Latn": "Niger-Congo", "fuv_Latn": "Niger-Congo",
    "bem_Latn": "Niger-Congo", "sot_Latn": "Niger-Congo",
    "fin_Latn": "Uralic", "hun_Latn": "Uralic", "est_Latn": "Uralic",
    "kat_Geor": "Kartvelian",
    "khk_Cyrl": "Mongolic",
    "luo_Latn": "Nilo-Saharan", "knc_Latn": "Nilo-Saharan",
    "eus_Latn": "Language Isolate",
    "quy_Latn": "Indigenous Americas", "grn_Latn": "Indigenous Americas",
    "ayr_Latn": "Indigenous Americas",
    "hat_Latn": "Creole", "tpi_Latn": "Creole",
}

NLLB_TO_ISO: Dict[str, str] = {
    "eng_Latn": "eng", "spa_Latn": "spa", "fra_Latn": "fra", "deu_Latn": "deu",
    "ita_Latn": "ita", "por_Latn": "por", "rus_Cyrl": "rus", "pol_Latn": "pol",
    "hin_Deva": "hin", "pes_Arab": "fas", "ell_Grek": "ell", "ron_Latn": "ron",
    "nld_Latn": "nld", "swe_Latn": "swe", "ben_Beng": "ben", "zho_Hans": "cmn",
    "jpn_Jpan": "jpn", "kor_Hang": "kor", "arb_Arab": "arb", "heb_Hebr": "heb",
    "tur_Latn": "tur", "vie_Latn": "vie", "tha_Thai": "tha", "ind_Latn": "ind",
    "tgl_Latn": "tgl", "swh_Latn": "swh", "yor_Latn": "yor", "hau_Latn": "hau",
    "fin_Latn": "fin", "hun_Latn": "hun", "kat_Geor": "kat", "tam_Taml": "tam",
    "tel_Telu": "tel", "mya_Mymr": "mya", "khm_Khmr": "khm", "amh_Ethi": "amh",
    "eus_Latn": "eus", "kaz_Cyrl": "kaz", "uzb_Latn": "uzb", "khk_Cyrl": "khk",
    "glg_Latn": "glg", "ast_Latn": "ast", "oci_Latn": "oci", "scn_Latn": "scn",
    "afr_Latn": "afr", "ltz_Latn": "ltz", "srp_Cyrl": "srp", "slv_Latn": "slv",
    "mkd_Cyrl": "mkd", "hye_Armn": "hye", "als_Latn": "sqi", "asm_Beng": "asm",
    "ory_Orya": "ori", "pbt_Arab": "pbt", "tgk_Cyrl": "tgk", "ckb_Arab": "ckb",
    "kmr_Latn": "kmr", "ary_Arab": "ary", "kab_Latn": "kab", "gaz_Latn": "gaz",
    "tat_Cyrl": "tat", "crh_Latn": "crh", "tsn_Latn": "tsn", "aka_Latn": "aka",
    "ewe_Latn": "ewe", "fon_Latn": "fon", "bam_Latn": "bam", "mos_Latn": "mos",
    "nso_Latn": "nso", "ssw_Latn": "ssw", "tso_Latn": "tso", "nya_Latn": "nya",
    "run_Latn": "run", "fuv_Latn": "fuv", "bem_Latn": "bem", "sot_Latn": "sot",
    "sun_Latn": "sun", "ceb_Latn": "ceb", "ilo_Latn": "ilo", "war_Latn": "war",
    "ace_Latn": "ace", "min_Latn": "min", "bug_Latn": "bug", "ban_Latn": "ban",
    "pag_Latn": "pag", "mri_Latn": "mri", "luo_Latn": "luo", "knc_Latn": "knc",
    "grn_Latn": "grn", "ayr_Latn": "ayr", "est_Latn": "est", "som_Latn": "som",
    "fao_Latn": "fao", "ydd_Hebr": "ydd", "gla_Latn": "gla", "san_Deva": "san",
    "bod_Tibt": "bod", "smo_Latn": "smo", "fij_Latn": "fij", "tpi_Latn": "tpi",
}

SWADESH_CATEGORIES: Dict[str, List[str]] = {
    "Body": [
        "blood", "bone", "breast", "ear", "eye", "flesh", "foot", "hair",
        "hand", "head", "heart", "horn", "knee", "liver", "mouth", "neck",
        "nose", "skin", "tongue", "tooth", "belly", "claw", "feather", "tail",
    ],
    "Nature": [
        "cloud", "cold", "earth", "fire", "hot", "moon", "mountain", "night",
        "rain", "sand", "star", "stone", "sun", "water", "tree", "smoke",
        "ash", "leaf", "root", "seed",
    ],
    "Animals": ["bird", "dog", "egg", "fish", "fly", "louse"],
    "People": ["man", "woman", "person", "name"],
    "Actions": [
        "bite", "burn", "come", "die", "drink", "eat", "give", "hear",
        "kill", "know", "lie", "say", "see", "sit", "sleep", "stand",
        "swim", "walk",
    ],
    "Properties": [
        "big", "dry", "full", "good", "green", "long", "new", "red",
        "round", "small", "white", "black", "yellow",
    ],
    "Pronouns": [
        "I", "you", "he", "we", "who", "what", "this", "that", "not",
        "all", "many",
    ],
    "Other": ["one", "two", "bark", "grease", "path"],
}

CONCEPT_TO_CATEGORY: Dict[str, str] = {
    c: cat for cat, members in SWADESH_CATEGORIES.items() for c in members
}

SWADESH_CONCRETE_NOUNS = {
    "woman", "man", "person", "fish", "bird", "dog", "louse",
    "tree", "seed", "leaf", "root", "bark", "skin", "flesh",
    "blood", "bone", "grease", "egg", "horn", "tail", "feather",
    "hair", "head", "ear", "eye", "nose", "mouth", "tooth",
    "tongue", "claw", "foot", "knee", "hand", "belly", "neck",
    "breast", "heart", "liver", "sun", "moon", "star", "water",
    "rain", "stone", "sand", "earth", "cloud", "smoke", "fire",
    "ash", "path", "mountain",
}

NON_SWADESH_SEMI_ABSTRACT_8 = {
    "anger", "fear", "hunger", "thirst", "dream", "harvest", "shadow", "well",
}

SWADESH_POS: Dict[str, str] = {}
for _c in SWADESH_CONCRETE_NOUNS | {"name", "night"}:
    SWADESH_POS[_c] = "noun"
for _c in SWADESH_CATEGORIES["Actions"] + ["fly"]:
    SWADESH_POS[_c] = "verb"
for _c in SWADESH_CATEGORIES["Properties"] + ["cold", "hot", "one", "two"]:
    SWADESH_POS[_c] = "adj"
for _c in SWADESH_CATEGORIES["Pronouns"]:
    SWADESH_POS[_c] = "pronoun"

DEFAULT_OFFSET_PAIRS: List[Tuple[str, str]] = [
    ("man", "woman"),
    ("one", "two"),
    ("I", "we"),
    ("sun", "moon"),
    ("fire", "water"),
    ("big", "small"),
    ("hot", "cold"),
    ("good", "new"),
    ("dog", "fish"),
    ("die", "kill"),
    ("come", "give"),
    ("eye", "ear"),
    ("black", "white"),
    ("night", "sun"),
    ("eat", "drink"),
    # Negative controls
    ("stone", "sleep"),
    ("rain", "tooth"),
    ("tree", "red"),
    ("leaf", "come"),
    ("cloud", "bone"),
    ("path", "tongue"),
    ("seed", "night"),
]

SEMANTIC_OFFSET_CONTROL_PAIRS = {
    ("stone", "sleep"),
    ("rain", "tooth"),
    ("tree", "red"),
    ("leaf", "come"),
    ("cloud", "bone"),
    ("path", "tongue"),
    ("seed", "night"),
}

BERLIN_KAY_STAGES: Dict[str, float] = {
    "white": 1.0,
    "black": 1.0,
    "red": 2.0,
    "green": 3.5,
    "yellow": 3.5,
    "blue": 5.0,
    "brown": 6.0,
    "purple": 7.0,
    "pink": 7.0,
    "orange": 7.0,
    "grey": 5.0,
}

# Exact CLICS³ Concepticon gloss mapping (matching backend/app/benchmarks.py)
CLICS_GLOSS_TO_SWADESH: Dict[str, str] = {
    "I": "I", "THOU": "you", "YOU": "you", "HE": "he", "WE": "we",
    "THIS": "this", "THAT": "that", "WHO": "who", "WHAT": "what",
    "NOT": "not", "ALL": "all", "MANY": "many", "ONE": "one", "TWO": "two",
    "BIG": "big", "LONG": "long", "SMALL": "small", "ROUND": "round",
    "DRY": "dry", "FULL": "full", "NEW": "new", "GOOD": "good",
    "HOT": "hot", "COLD": "cold",
    "WOMAN": "woman", "MAN": "man", "PERSON": "person",
    "FISH": "fish", "BIRD": "bird", "DOG": "dog", "LOUSE": "louse",
    "TREE": "tree", "SEED": "seed", "LEAF": "leaf", "ROOT": "root", "BARK": "bark",
    "SKIN": "skin", "FLESH": "flesh", "BLOOD": "blood", "BONE": "bone",
    "FAT (ORGANIC SUBSTANCE)": "grease",
    "EGG": "egg", "HORN (ANATOMY)": "horn", "TAIL": "tail", "FEATHER": "feather",
    "HAIR": "hair", "HEAD": "head", "EAR": "ear", "EYE": "eye", "NOSE": "nose",
    "MOUTH": "mouth", "TOOTH": "tooth", "TONGUE": "tongue", "CLAW": "claw",
    "FOOT": "foot", "KNEE": "knee", "HAND": "hand", "BELLY": "belly",
    "NECK": "neck", "BREAST": "breast", "HEART": "heart", "LIVER": "liver",
    "DRINK": "drink", "EAT": "eat", "BITE": "bite", "SEE": "see", "HEAR": "hear",
    "KNOW (SOMETHING)": "know", "KNOW (SOMEBODY)": "know", "KNOW OR BE ABLE": "know",
    "SLEEP": "sleep", "DIE": "die", "KILL": "kill", "SWIM": "swim",
    "FLY (MOVE THROUGH AIR)": "fly", "WALK": "walk", "COME": "come",
    "LIE (REST)": "lie", "LIE DOWN": "lie", "SIT": "sit", "STAND": "stand",
    "GIVE": "give", "SAY": "say", "BURN": "burn",
    "SUN": "sun", "MOON": "moon", "STAR": "star", "WATER": "water",
    "RAIN (PRECIPITATION)": "rain", "RAIN (RAINING)": "rain", "RAINING OR RAIN": "rain",
    "STONE": "stone", "SAND": "sand", "EARTH (SOIL)": "earth", "CLOUD": "cloud",
    "SMOKE (EXHAUST)": "smoke", "SMOKE (EMIT SMOKE)": "smoke", "SMOKE (INHALE)": "smoke",
    "FIRE": "fire", "ASH": "ash", "PATH": "path", "MOUNTAIN": "mountain",
    "NIGHT": "night", "NAME": "name",
    "RED": "red", "GREEN": "green", "YELLOW": "yellow", "WHITE": "white",
    "BLACK": "black", "BLUE": "blue", "BROWN": "brown", "PURPLE": "purple",
    "ORANGE (COLOR)": "orange", "GREY": "grey", "PINK": "pink",
}


def language_script(lang_code: str) -> str:
    """Extract the 4-letter ISO 15924 script tag from an NLLB language code (e.g. eng_Latn -> Latn)."""
    if "_" in lang_code:
        return lang_code.rsplit("_", 1)[-1]
    return "Unknown"


def classify_language_pair_tier(fam_a: str, fam_b: str) -> str:
    """Classify a pair of languages into same-subfamily, cross-branch-IE, or between-family."""
    if fam_a == fam_b and fam_a != "Unknown":
        return "same-subfamily"
    if fam_a.startswith("IE:") and fam_b.startswith("IE:"):
        return "cross-branch-IE"
    return "between-family"


def load_swadesh_corpus(
    data_dir: Optional[Path] = None,
    exclude_languages: Optional[set[str]] = None,
) -> Corpus:
    """Load the 101-concept, 135-language Swadesh corpus."""
    root = Path(data_dir) if data_dir else DEFAULT_DATA_DIR
    excl = EXCLUDED_LANGUAGES if exclude_languages is None else exclude_languages
    with open(root / "swadesh_100.json", encoding="utf-8") as f:
        raw = json.load(f)
    languages = [l["code"] for l in raw["languages"] if l["code"] not in excl]
    concepts: Dict[str, Dict[str, str]] = {}
    for c, trans in raw["concepts"].items():
        concepts[c] = {k: v for k, v in trans.items() if k not in excl and v}
    return Corpus(
        name="swadesh",
        languages=languages,
        concepts=concepts,
        metadata={
            "source": str(root / "swadesh_100.json"),
            "excluded_languages": sorted(excl),
            "language_records": [l for l in raw["languages"] if l["code"] not in excl],
        },
    )


def load_non_swadesh_60(
    data_dir: Optional[Path] = None,
    exclude_languages: Optional[set[str]] = None,
) -> Corpus:
    """Load the 60-item uncurated modern-loanword non-Swadesh corpus."""
    root = Path(data_dir) if data_dir else DEFAULT_DATA_DIR
    excl = EXCLUDED_LANGUAGES if exclude_languages is None else exclude_languages
    with open(root / "non_swadesh_60.json", encoding="utf-8") as f:
        raw = json.load(f)
    languages = [l["code"] for l in raw["languages"] if l["code"] not in excl]
    concepts = {
        c: {k: v for k, v in trans.items() if k not in excl and v}
        for c, trans in raw["concepts"].items()
    }
    return Corpus(name="non_swadesh_60", languages=languages, concepts=concepts, metadata=raw.get("metadata", {}))


def load_non_swadesh_controlled(
    data_dir: Optional[Path] = None,
    exclude_languages: Optional[set[str]] = None,
) -> Corpus:
    """Load the 60-item non-loanword concrete noun controlled corpus."""
    root = Path(data_dir) if data_dir else DEFAULT_DATA_DIR
    excl = EXCLUDED_LANGUAGES if exclude_languages is None else exclude_languages
    with open(root / "non_swadesh_controlled.json", encoding="utf-8") as f:
        raw = json.load(f)
    languages = [l["code"] for l in raw["languages"] if l["code"] not in excl]
    concepts = {
        c: {k: v for k, v in trans.items() if k not in excl and v}
        for c, trans in raw["concepts"].items()
    }
    return Corpus(name="non_swadesh_controlled", languages=languages, concepts=concepts, metadata=raw.get("metadata", {}))


def load_color_terms(
    data_dir: Optional[Path] = None,
    exclude_languages: Optional[set[str]] = None,
) -> Corpus:
    """Load the 11 Berlin & Kay basic color terms across languages."""
    root = Path(data_dir) if data_dir else DEFAULT_DATA_DIR
    excl = EXCLUDED_LANGUAGES if exclude_languages is None else exclude_languages
    with open(root / "color_terms.json", encoding="utf-8") as f:
        raw = json.load(f)
    concepts: Dict[str, Dict[str, str]] = {}
    active_codes: set[str] = set()
    for color, trans in raw["colors"].items():
        clean = {k: v for k, v in trans.items() if k not in excl and v}
        concepts[color] = clean
        active_codes.update(clean.keys())
    languages = [
        l["code"] for l in raw["languages"]
        if l["code"] not in excl and l["code"] in active_codes
    ]
    return Corpus(name="color_terms", languages=languages, concepts=concepts, metadata=raw.get("metadata", {}))


def load_corpus_from_csv(path: str | Path, name: str = "custom") -> Corpus:
    """Load a user-supplied multilingual word list from a wide CSV (first column = concept, rest = language codes)."""
    p = Path(path)
    concepts: Dict[str, Dict[str, str]] = {}
    with open(p, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or len(reader.fieldnames) < 3:
            raise ValueError("CSV must have a concept column followed by at least 2 language columns.")
        concept_col = reader.fieldnames[0]
        languages = [col.strip() for col in reader.fieldnames[1:] if col.strip()]
        for row in reader:
            concept = (row.get(concept_col) or "").strip()
            if not concept:
                continue
            trans = {}
            for lang in languages:
                w = (row.get(lang) or "").strip()
                if w:
                    trans[lang] = w
            if trans:
                concepts[concept] = trans
    return Corpus(name=name, languages=languages, concepts=concepts, metadata={"source": str(p)})


# ---------------------------------------------------------------------------
# External Typological Databases: ASJP v20 (NLD + Jäger LDND) and CLICS³
# ---------------------------------------------------------------------------

def _levenshtein(s: str, t: str) -> int:
    n, m = len(s), len(t)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    curr = [0] * (m + 1)
    for i in range(1, n + 1):
        curr[0] = i
        si = s[i - 1]
        for j in range(1, m + 1):
            cost = 0 if si == t[j - 1] else 1
            curr[j] = min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost)
        prev, curr = curr, prev
    return prev[m]


def normalized_edit_distance(s: str, t: str) -> float:
    ml = max(len(s), len(t))
    if ml == 0:
        return 0.0
    return _levenshtein(s, t) / ml


_ASJP_WORDLIST_CACHE: Dict[str, Dict[str, Dict[str, List[str]]]] = {}


def load_asjp_wordlists(data_dir: Optional[Path] = None) -> Dict[str, Dict[str, List[str]]]:
    """Load ASJP v20 CLDF wordlists keyed by ISO 639-3 code."""
    root = Path(data_dir) if data_dir else DEFAULT_DATA_DIR
    cache_key = str(root)
    if cache_key in _ASJP_WORDLIST_CACHE:
        return _ASJP_WORDLIST_CACHE[cache_key]

    cldf_dir = root / "external" / "asjp" / "lexibank-asjp-f0f1d0d" / "cldf"
    langs_csv = cldf_dir / "languages.csv"
    forms_csv = cldf_dir / "forms.csv"
    if not langs_csv.exists() or not forms_csv.exists():
        raise FileNotFoundError(f"ASJP CLDF files missing in {cldf_dir}")

    needed_isos = set(NLLB_TO_ISO.values())
    iso_to_lids: Dict[str, List[str]] = {}
    with open(langs_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            iso = row["ISO639P3code"].strip()
            if iso and iso in needed_isos:
                iso_to_lids.setdefault(iso, []).append(row["ID"].strip())

    needed_lids = {lid for lids in iso_to_lids.values() for lid in lids}
    lang_wl: Dict[str, Dict[str, List[str]]] = {}
    with open(forms_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            lid = row["Language_ID"]
            if lid not in needed_lids:
                continue
            form = row["Form"].strip()
            if form:
                lang_wl.setdefault(lid, {}).setdefault(row["Parameter_ID"], []).append(form)

    result: Dict[str, Dict[str, List[str]]] = {}
    for iso, lids in iso_to_lids.items():
        best_lid = max(lids, key=lambda lid: len(lang_wl.get(lid, {})), default=None)
        if best_lid and best_lid in lang_wl:
            result[iso] = lang_wl[best_lid]

    _ASJP_WORDLIST_CACHE[cache_key] = result
    return result


def compute_asjp_matrices(
    languages: Sequence[str],
    data_dir: Optional[Path] = None,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Compute BOTH ASJP v20 NLD and Jäger (2018) off-diagonal normalized LDND matrices.

    Results are cached on disk under external/asjp/ keyed by language list so multi-model
    sweeps load instantly. Returns (nld_matrix, ldnd_matrix, mapped_languages).
    """
    import hashlib

    root = Path(data_dir) if data_dir else DEFAULT_DATA_DIR
    lang_key = hashlib.sha256(",".join(languages).encode("utf-8")).hexdigest()[:12]
    cache_path = root / "external" / "asjp" / f".asjp_nld_ldnd_cache_{lang_key}.npz"
    if cache_path.exists():
        z = np.load(cache_path, allow_pickle=False)
        return z["nld"], z["ldnd"], z["mapped"].tolist()

    iso_wl = load_asjp_wordlists(data_dir=root)
    mapped = [l for l in languages if NLLB_TO_ISO.get(l) in iso_wl]
    n = len(mapped)
    nld_mat = np.zeros((n, n), dtype=np.float64)
    ldnd_mat = np.zeros((n, n), dtype=np.float64)

    def _pair_min_nld(forms_a: List[str], forms_b: List[str]) -> float:
        best = 1.0
        for fa in forms_a:
            for fb in forms_b:
                ml = max(len(fa), len(fb))
                if ml == 0:
                    continue
                d = _levenshtein(fa, fb) / ml
                if d < best:
                    best = d
        return best

    for i in range(n):
        wl_i = iso_wl[NLLB_TO_ISO[mapped[i]]]
        for j in range(i + 1, n):
            wl_j = iso_wl[NLLB_TO_ISO[mapped[j]]]
            shared = sorted(set(wl_i) & set(wl_j))
            if not shared:
                nld_mat[i, j] = nld_mat[j, i] = 1.0
                ldnd_mat[i, j] = ldnd_mat[j, i] = 1.0
                continue
            diag_vals = [_pair_min_nld(wl_i[pid], wl_j[pid]) for pid in shared]
            mean_nld = float(np.mean(diag_vals))

            off_vals = []
            for a_idx, pid_a in enumerate(shared):
                for b_idx, pid_b in enumerate(shared):
                    if a_idx != b_idx:
                        off_vals.append(_pair_min_nld(wl_i[pid_a], wl_j[pid_b]))
            mean_off = float(np.mean(off_vals)) if off_vals else 1.0
            ldnd = mean_nld / mean_off if mean_off > 1e-8 else mean_nld

            nld_mat[i, j] = nld_mat[j, i] = mean_nld
            ldnd_mat[i, j] = ldnd_mat[j, i] = ldnd

    try:
        np.savez_compressed(cache_path, nld=nld_mat, ldnd=ldnd_mat, mapped=np.array(mapped))
    except OSError:
        pass
    return nld_mat, ldnd_mat, mapped


_CLICS_CACHE: Dict[str, Dict[Tuple[str, str], int]] = {}


def load_clics_frequencies(data_dir: Optional[Path] = None) -> Dict[Tuple[str, str], int]:
    """Load CLICS³ cross-family colexification counts for Swadesh concept pairs."""
    root = Path(data_dir) if data_dir else DEFAULT_DATA_DIR
    cache_key = str(root)
    if cache_key in _CLICS_CACHE:
        return _CLICS_CACHE[cache_key]

    db_path = root / "external" / "clics3" / "clics.sqlite"
    if not db_path.exists():
        raise FileNotFoundError(f"CLICS³ database missing at {db_path}")

    gloss_list = list(CLICS_GLOSS_TO_SWADESH.keys())
    placeholders = ",".join(["?"] * len(gloss_list))

    conn = sqlite3.connect(str(db_path))
    try:
        cur = conn.cursor()
        cur.execute(
            f"SELECT ID, Concepticon_Gloss, dataset_ID FROM ParameterTable "
            f"WHERE Concepticon_Gloss IN ({placeholders})",
            gloss_list,
        )
        param_to_concept: Dict[Tuple[str, str], str] = {
            (pid, did): CLICS_GLOSS_TO_SWADESH[gloss]
            for pid, gloss, did in cur.fetchall()
        }

        cur.execute("SELECT ID, Family, dataset_ID FROM LanguageTable WHERE Family IS NOT NULL")
        lang_to_family: Dict[Tuple[str, str], str] = {
            (lid, did): family for lid, family, did in cur.fetchall()
        }

        cur.execute(
            f"SELECT f.clics_form, f.Language_ID, f.Parameter_ID, f.dataset_ID "
            f"FROM FormTable f "
            f"JOIN ParameterTable p ON f.Parameter_ID = p.ID AND f.dataset_ID = p.dataset_ID "
            f"WHERE p.Concepticon_Gloss IN ({placeholders}) "
            f"AND f.clics_form IS NOT NULL AND f.clics_form != ''",
            gloss_list,
        )
        form_groups: Dict[Tuple[str, str, str], set[str]] = {}
        form_families: Dict[Tuple[str, str, str], Optional[str]] = {}
        for clics_form, lang_id, param_id, dataset_id in cur.fetchall():
            concept = param_to_concept.get((param_id, dataset_id))
            if concept is None:
                continue
            key = (clics_form, lang_id, dataset_id)
            form_groups.setdefault(key, set()).add(concept)
            if key not in form_families:
                form_families[key] = lang_to_family.get((lang_id, dataset_id))
    finally:
        conn.close()

    pair_families: Dict[Tuple[str, str], set[str]] = {}
    for key, concepts in form_groups.items():
        if len(concepts) < 2:
            continue
        fam = form_families.get(key)
        if not fam:
            continue
        sorted_c = sorted(concepts)
        for i in range(len(sorted_c)):
            for j in range(i + 1, len(sorted_c)):
                pair_families.setdefault((sorted_c[i], sorted_c[j]), set()).add(fam)

    freqs = {pair: len(fams) for pair, fams in pair_families.items()}
    _CLICS_CACHE[cache_key] = freqs
    return freqs
