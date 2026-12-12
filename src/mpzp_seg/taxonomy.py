"""Canonical 12-class Polish MPZP zoning taxonomy & deterministic symbol normalizer.

Follows Polish urban planning designation conventions (Dz.U. MRiT 2003 & 2021 MPZP standards)
with strict precedence rules so mixed designations (e.g., `14.MN/U`, `3.U/P`) never collapse
into single-use classes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Tuple

IGNORE_INDEX: int = 255
NUM_CLASSES: int = 12
SETBACK_NUM_CLASSES: int = 3  # 0: NONE, 1: NIEPRZEKRACZALNA (LZN), 2: OBOWIAZUJACA (LZO), 255: IGNORE

SETBACK_ID_TO_CODE: Dict[int, str] = {
    0: "NONE",
    1: "NIEPRZEKRACZALNA",
    2: "OBOWIAZUJACA",
}
SETBACK_COLORS_RGB: Dict[int, Tuple[int, int, int]] = {
    0: (0, 0, 0),
    1: (0, 220, 255),   # Cyan for nieprzekraczalna linia zabudowy (LZN)
    2: (255, 215, 0),   # Gold for obowiazujaca linia zabudowy (LZO)
}


@dataclass(frozen=True)
class ZoningClass:
    id: int
    code: str
    name_pl: str
    color_rgb: Tuple[int, int, int]


CLASSES: Tuple[ZoningClass, ...] = (
    ZoningClass(0, "BG", "Tło / poza planem", (245, 245, 242)),
    ZoningClass(1, "MN", "Zabudowa mieszkaniowa jednorodzinna", (217, 155, 82)),
    ZoningClass(2, "MW", "Zabudowa mieszkaniowa wielorodzinna", (180, 83, 9)),
    ZoningClass(3, "MN_U", "Zabudowa mieszkaniowo-usługowa", (234, 88, 12)),
    ZoningClass(4, "U", "Zabudowa usługowa", (220, 38, 38)),
    ZoningClass(5, "P_U", "Przemysł, produkcja, składy, magazyny", (109, 40, 217)),
    ZoningClass(6, "KD", "Komunikacja i drogi", (100, 116, 139)),
    ZoningClass(7, "ZP_ZL", "Zieleń urządzona, parki i lasy", (21, 128, 61)),
    ZoningClass(8, "R", "Tereny rolnicze", (234, 179, 8)),
    ZoningClass(9, "WS", "Wody powierzchniowe", (2, 132, 199)),
    ZoningClass(10, "IT", "Infrastruktura techniczna i energetyka", (71, 85, 105)),
    ZoningClass(11, "OTHER", "Inne tereny wydzielone", (168, 162, 158)),
)

CLASS_ID_TO_CODE: Dict[int, str] = {c.id: c.code for c in CLASSES}
CLASS_CODE_TO_ID: Dict[str, int] = {c.code: c.id for c in CLASSES}
CLASS_COLORS_RGB: Dict[int, Tuple[int, int, int]] = {c.id: c.color_rgb for c in CLASSES}

# Strip leading numbering / sector prefixes like "14.", "A.2.", "01-", "12a ", "I.3."
_LEADING_PREFIX_RE = re.compile(
    r"^(?:[IVX]+\.|[A-Z]{1,2}\d*[\.\-_])?(?:\d+[A-Z]?[\.\-_/:\s]+)+",
    re.IGNORECASE,
)
# Also strip compact leading digits directly attached to letters: "14MN/U" -> "MN/U"
_COMPACT_LEADING_DIGITS_RE = re.compile(r"^\d+(?=[A-Z])")
# Strip trailing pure numeric indices separated by dot/dash/space or attached: "MN-1" -> "MN", "KDL.02" -> "KDL"
_TRAILING_INDEX_RE = re.compile(r"[\.\-_\s]*\d+[A-Z]?$")
# Normalize brackets/commas/plus to slash so "MN(U)" or "MN,U" or "MN+U" becomes "MN/U"
_PARENS_TO_SLASH_RE = re.compile(r"\(([A-Z]+)\)")

# Ordered (class_id, compiled_regex) rules. Order is load-bearing and formally tested!
_RULES: List[Tuple[int, re.Pattern[str]]] = [
    # 1. Mixed residential-service (MUST precede MN, MW, U)
    (
        3,
        re.compile(
            r"^(?:"
            r"(?:MN|MW|M)[A-Z0-9]*[/,\-\+]U[A-Z0-9]*"
            r"|U[A-Z0-9]*[/,\-\+](?:MN|MW|M)[A-Z0-9]*"
            r"|MNU|MWU|MU|UM|MS"
            r")$"
        ),
    ),
    # 2. Industrial / production / warehouses / P+U (MUST precede U and P)
    (
        5,
        re.compile(
            r"^(?:"
            r"P[A-Z0-9]*[/,\-\+](?:U|S|M|G)[A-Z0-9]*"
            r"|U[A-Z0-9]*[/,\-\+]P[A-Z0-9]*"
            r"|PU|UPP|PP|PS|P|BA|AG|RU|SP"
            r")$"
        ),
    ),
    # 3. Roads & transport (MUST precede K=sewage/IT)
    (
        6,
        re.compile(
            r"^(?:"
            r"KD[A-Z]*|KD[\-/][A-Z]+"
            r"|KP[A-Z]*|KS[A-Z]*|KK[A-Z]*|KT[A-Z]*|KR[A-Z]*|KX[A-Z]*|KU[A-Z]*|KDD|KDL|KDZ|KDG|KDGP|KDS|KDA|KDW|KDX|KDP"
            r")$"
        ),
    ),
    # 4. Multi-family residential
    (2, re.compile(r"^(?:MW[A-Z]*|M2|MWN|MWW)$")),
    # 5. Single-family / detached / homestead residential
    (1, re.compile(r"^(?:MN[A-Z]*|M1|M|ML|MR|RM|MNW|MNE|MNI)$")),
    # 6. Services (commercial, public, education, sport, health)
    (4, re.compile(r"^(?:U[A-Z]?|UC|UO|UZ|UK|US|UH|UA|UN|UP|UR|UT|UI|UG|UE|UL|UW)$")),
    # 7. Green spaces, parks, forests, cemeteries
    (7, re.compile(r"^(?:ZP[A-Z]*|ZL[A-Z]*|ZN[A-Z]*|ZI[A-Z]*|ZD[A-Z]*|ZC[A-Z]*|ZE[A-Z]*|ZO[A-Z]*|ZR[A-Z]*|Z)$")),
    # 8. Surface water (before generic W=infra)
    (9, re.compile(r"^(?:WS[A-Z]*|WP[A-Z]*|WR[A-Z]*|W)$")),
    # 9. Agriculture
    (8, re.compile(r"^(?:R|RN|RZM|RO|RZ|RP|RL|RMN|R/Z)$")),
    # 10. Technical infrastructure & energy/OZE
    (10, re.compile(r"^(?:IT[A-Z]*|IE|IW|IK|IG|IO|IC|E[A-Z]?|EF|EW|PE|G|K|T|O|NO|NU|C|WOD|KAN)$")),
    # 11. Other explicit valid Polish zones (mining, closed/military, special)
    (11, re.compile(r"^(?:PG|TZ|IS|KKZ|INNE|OTHER)$")),
]


def clean_symbol(raw: str | None) -> str:
    """Normalize a raw Polish MPZP designation string into its core zoning symbol."""
    if raw is None:
        return ""
    s = str(raw).strip().upper()
    if not s:
        return ""
    # Replace Polish whitespace/unicode dashes
    s = s.replace("\u2013", "-").replace("\u2014", "-").replace("\\", "/")
    s = re.sub(r"\s+", " ", s)
    # Handle "MN(U)" -> "MN/U"
    s = _PARENS_TO_SLASH_RE.sub(r"/\1", s)
    # Take first token if long description attached after space + Polish text, e.g. "14.MN/U - zabudowa..."
    if " - " in s:
        s = s.split(" - ", 1)[0].strip()
    elif " " in s and len(s) > 12:
        # Keep prefix+symbol portion
        parts = s.split(" ")
        s = parts[0] if not parts[0].rstrip(".").isdigit() else f"{parts[0]}.{parts[1]}"

    # Strip leading numeric / sector prefix ("14.MN/U" -> "MN/U", "A.12-KDL" -> "KDL")
    s = _LEADING_PREFIX_RE.sub("", s)
    s = _COMPACT_LEADING_DIGITS_RE.sub("", s)
    s = s.replace(" ", "")

    # Preserve M1 / M2 before stripping trailing numbers
    if s not in {"M1", "M2"}:
        # Split on slash to preserve mixed tokens like "MN1/U2" -> "MN/U"
        if "/" in s or "," in s or "+" in s:
            sep = "/" if "/" in s else ("," if "," in s else "+")
            tokens = [_TRAILING_INDEX_RE.sub("", tok) for tok in s.split(sep) if tok]
            s = "/".join(t for t in tokens if t)
        else:
            # Handle "KD-L1" -> "KD-L", "MN-14" -> "MN", "KDL.02" -> "KDL"
            s = _TRAILING_INDEX_RE.sub("", s)

    return s.strip(".-_/+ ")


def symbol_to_class_id(raw: str | None) -> int:
    """Map any raw Polish MPZP zone symbol to canonical class ID in [0..11] or IGNORE_INDEX (255).

    Rules:
    - None / empty / pure punctuation -> IGNORE_INDEX (255)
    - Explicit Polish keyword fallbacks if raw text is a Polish description instead of code
    - Matches ordered canonical regex table
    - Any other non-empty alphabetic zone code -> 11 (OTHER)
    """
    if raw is None:
        return IGNORE_INDEX
    raw_str = str(raw).strip()
    if not raw_str:
        return IGNORE_INDEX

    if raw_str.upper() in {"BD", "BRAK", "BRAK DANYCH", "NULL", "NONE", "N/A", "ND", "-"}:
        return IGNORE_INDEX

    cleaned = clean_symbol(raw_str)
    if cleaned:
        for cid, pattern in _RULES:
            if pattern.match(cleaned):
                return cid

        # Handle compound slash combinations not covered directly (e.g., "MN/ZP", "U/ZP", "P/K")
        if "/" in cleaned:
            parts = [p for p in cleaned.split("/") if p]
            if any(p.startswith(("MN", "MW")) for p in parts) and any(p.startswith("U") for p in parts):
                return 3  # MN_U
            if any(p.startswith("P") for p in parts) and any(p.startswith(("U", "S", "M")) for p in parts):
                return 5  # P_U
            # Fall back to dominant (first) part
            first = parts[0]
            for cid, pattern in _RULES:
                if pattern.match(first):
                    return cid

    # Fallback on Polish descriptive labels (some municipalities put prose in `przeznaczenie`)
    low = raw_str.lower()
    if "mieszkaniowo-usług" in low or "mieszkaniowo usług" in low or "mieszkaniowej i usług" in low:
        return 3
    if "wielorodzin" in low:
        return 2
    if "jednorodzin" in low or "zagrodow" in low:
        return 1
    if "produkcy" in low or "przemysł" in low or "skład" in low or "magazyn" in low:
        return 5
    if "usług" in low:
        return 4
    if "drog" in low or "dróg" in low or "komunikac" in low or "ulic" in low or "kolej" in low or "parking" in low:
        return 6
    if "ziele" in low or "las" in low or "park" in low or "cmentarz" in low:
        return 7
    if "roln" in low:
        return 8
    if "wod" in low or "rzek" in low or "ciek" in low:
        return 9
    if "infrastruk" in low or "energet" in low or "elektro" in low or "fotowolta" in low or "stacj" in low:
        return 10

    # Any other non-empty alphanumeric zoning designation -> OTHER (11)
    if any(ch.isalpha() for ch in cleaned or raw_str):
        return 11

    return IGNORE_INDEX


def class_id_to_code(cid: int) -> str:
    if cid == IGNORE_INDEX:
        return "IGNORE"
    return CLASS_ID_TO_CODE.get(cid, "UNKNOWN")


def setback_type_to_class_id(raw: str | None) -> int:
    """Map municipal setback-line type string to 1 (NIEPRZEKRACZALNA), 2 (OBOWIAZUJACA), or 0 (skip).

    Covers Poznan (`NIEPRZEKRACZALNE LINIE ZABUDOWY` / `OBOWIĄZUJĄCE LINIE ZABUDOWY`),
    Wroclaw (`LZN`, `LZI`, `LZO`, `LZO_C`), and Gdansk (`nieprzekraczalna_linia_zabudowy`, `obowiazujaca_linia_zabudowy`).
    """
    if raw is None:
        return 0
    s = str(raw).strip().lower()
    if not s:
        return 0
    if "obowi" in s or s in {"lzo", "lzo_c", "ob"} or s.startswith("lzo"):
        return 2
    if "nieprzekr" in s or "maksymaln" in s or "inna linia zabud" in s or s in {"lzn", "lzi", "nie"} or s.startswith("lz"):
        return 1
    if "linia_zabudowy" in s or "linie_zabudowy" in s or "linia zabudowy" in s:
        return 1
    return 0
