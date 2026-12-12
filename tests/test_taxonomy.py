"""Formal property & unit tests for Polish MPZP 12-class taxonomy (`src/mpzp_seg/taxonomy.py`)."""

from __future__ import annotations

import pytest

from mpzp_seg.taxonomy import (
    CLASSES,
    IGNORE_INDEX,
    NUM_CLASSES,
    class_id_to_code,
    clean_symbol,
    symbol_to_class_id,
)

VALID_IDS = set(range(NUM_CLASSES)) | {IGNORE_INDEX}


@pytest.mark.parametrize(
    "raw,expected_code",
    [
        ("14.MN/U", "MN_U"),
        ("14MN/U", "MN_U"),
        ("3.MN(U)", "MN_U"),
        ("MW/U", "MN_U"),
        ("U/MN", "MN_U"),
        ("2a.MU", "MN_U"),
        ("1.MN", "MN"),
        ("12.MN1", "MN"),
        ("M1", "MN"),
        ("4.RM", "MN"),
        ("7.MW", "MW"),
        ("M2", "MW"),
        ("3.MWn", "MW"),
        ("2.U", "U"),
        ("5.UO", "U"),
        ("1.UC", "U"),
        ("8.US", "U"),
        ("1.P", "P_U"),
        ("3.P/U", "P_U"),
        ("2a.U/P", "P_U"),
        ("14.AG", "P_U"),
        ("1.KDL", "KD"),
        ("02.KDD", "KD"),
        ("A.3.KD-Z", "KD"),
        ("4.KDW", "KD"),
        ("2.KP", "KD"),
        ("1.ZP", "ZP_ZL"),
        ("12.ZL", "ZP_ZL"),
        ("3.ZD", "ZP_ZL"),
        ("1.ZC", "ZP_ZL"),
        ("2.R", "R"),
        ("4.RN", "R"),
        ("1.WS", "WS"),
        ("2.IT", "IT"),
        ("3.E", "IT"),
        ("1.EF", "IT"),
        ("2.K", "IT"),
        ("1.PG", "OTHER"),
        ("3.TZ", "OTHER"),
        ("Tereny zabudowy mieszkaniowo-usługowej", "MN_U"),
        ("Tereny dróg publicznych lokalnych", "KD"),
        ("Tereny zieleni urządzonej", "ZP_ZL"),
    ],
)
def test_canonical_polish_symbols(raw: str, expected_code: str) -> None:
    cid = symbol_to_class_id(raw)
    assert cid in VALID_IDS
    assert class_id_to_code(cid) == expected_code


def test_mixed_precedence_never_collapses() -> None:
    """Invariant: mixed designations MUST NEVER collapse into pure MN, MW, or U."""
    assert symbol_to_class_id("14.MN/U") == 3
    assert symbol_to_class_id("14.MN/U") != symbol_to_class_id("14.MN")
    assert symbol_to_class_id("3.U/P") == 5
    assert symbol_to_class_id("3.U/P") != symbol_to_class_id("3.U")
    assert symbol_to_class_id("1.KDL") == 6
    assert symbol_to_class_id("1.KDL") != symbol_to_class_id("1.K")


def test_empty_and_malformed_inputs_never_crash() -> None:
    """Total function invariant: empty, None, BD ('brak danych'), numbers-only stay bounded."""
    for bad in [None, "", "   ", "---", "12345", "///", "\t\n", "BD", "brak danych", "NULL"]:
        cid = symbol_to_class_id(bad)
        assert cid == IGNORE_INDEX


def test_clean_symbol_idempotent() -> None:
    samples = ["14.MN/U", "A.3.KD-Z", "2a.P/U", "12.MN1", "M1", "M2", "3.MN(U)"]
    for s in samples:
        once = clean_symbol(s)
        twice = clean_symbol(once)
        assert once == twice


def test_class_table_contiguous_and_bounded() -> None:
    assert len(CLASSES) == NUM_CLASSES
    assert [c.id for c in CLASSES] == list(range(NUM_CLASSES))
