"""Shared normalization helpers for retrieval and prompt heuristics.

The goal is stable lexical matching across:
- PDF extraction quirks (mojibake sequences)
- German umlauts/ß
- General unicode diacritics (é -> e)
"""

from __future__ import annotations

import re
import unicodedata

_NON_ALNUM_PATTERN = re.compile(r"[^a-z0-9]+")

_MOJIBAKE_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    ("Ã¤", "ae"),
    ("Ã¶", "oe"),
    ("Ã¼", "ue"),
    ("ÃŸ", "ss"),
    ("ÃƒÂ¤", "ae"),
    ("ÃƒÂ¶", "oe"),
    ("ÃƒÂ¼", "ue"),
    ("ÃƒÅ¸", "ss"),
    ("ÃƒÆ’Ã‚Â¤", "ae"),
    ("ÃƒÆ’Ã‚Â¶", "oe"),
    ("ÃƒÆ’Ã‚Â¼", "ue"),
    ("ÃƒÆ’Ã…Â¸", "ss"),
)

_GERMAN_TRANSLATION = str.maketrans(
    {
        "ä": "ae",
        "ö": "oe",
        "ü": "ue",
        "ß": "ss",
        "ẞ": "ss",
    }
)


def normalize_for_match(text: str) -> str:
    """Normalize text to lowercase ascii tokens separated by spaces."""
    normalized = text.casefold()
    for source, target in _MOJIBAKE_REPLACEMENTS:
        normalized = normalized.replace(source, target)

    normalized = normalized.translate(_GERMAN_TRANSLATION)
    normalized = unicodedata.normalize("NFKD", normalized)
    normalized = "".join(
        character for character in normalized if not unicodedata.combining(character)
    )
    normalized = _NON_ALNUM_PATTERN.sub(" ", normalized)
    return " ".join(normalized.split())

