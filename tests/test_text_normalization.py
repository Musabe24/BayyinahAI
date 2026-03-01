from __future__ import annotations

from bayyinah_ai.text_normalization import normalize_for_match


def test_normalize_for_match_handles_umlauts_and_ss() -> None:
    assert normalize_for_match("Übertretung") == "uebertretung"
    assert normalize_for_match("Maß") == "mass"


def test_normalize_for_match_splits_hyphenated_terms() -> None:
    assert normalize_for_match("nicht-Muslime") == "nicht muslime"

