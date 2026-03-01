"""Language detection and localized guardrail strings.

BayyinahAI currently needs only lightweight heuristics to keep outputs aligned with the
user's input language (primarily German/English, with basic Arabic support).
"""

from __future__ import annotations

import re

from .text_normalization import normalize_for_match

LANGUAGE_GERMAN = "de"
LANGUAGE_ENGLISH = "en"
LANGUAGE_ARABIC = "ar"

_ARABIC_CHAR_PATTERN = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]")

_GERMAN_MARKERS = {
    "der",
    "die",
    "das",
    "sind",
    "und",
    "nicht",
    "man",
    "darf",
    "soll",
    "muss",
    "wer",
    "wie",
    "ist",
    "im",
    "eine",
    "einer",
    "einen",
    "welche",
    "bedingungen",
    "krankheit",
    "fuer",
    "gelten",
    "bei",
    "gibt",
    "dazu",
    "beleg",
    "belege",
    "was",
    "bitte",
}
_ENGLISH_MARKERS = {
    "the",
    "and",
    "not",
    "can",
    "should",
    "must",
    "who",
    "how",
    "is",
    "in",
    "a",
    "an",
    "allowed",
    "forbidden",
}


def detect_language(text: str) -> str:
    """Best-effort language detection for output-locking.

    - Arabic: any Arabic script codepoints.
    - German vs English: token marker scoring on normalized text.
    """

    if _ARABIC_CHAR_PATTERN.search(text):
        return LANGUAGE_ARABIC

    normalized = normalize_for_match(text)
    german_score, english_score = _language_scores(normalized)
    if german_score == english_score:
        return LANGUAGE_GERMAN if _contains_german_umlauts(text) else LANGUAGE_ENGLISH
    return LANGUAGE_GERMAN if german_score > english_score else LANGUAGE_ENGLISH


def unknown_token(language: str) -> str:
    if language == LANGUAGE_GERMAN:
        return "Unbekannt"
    if language == LANGUAGE_ARABIC:
        return "غير معروف"
    return "Unknown"


def language_label(language: str) -> str:
    if language == LANGUAGE_GERMAN:
        return "German"
    if language == LANGUAGE_ARABIC:
        return "Arabic"
    return "English"


def default_disclaimer(language: str) -> str:
    if language == LANGUAGE_GERMAN:
        return (
            "Dies ist eine Forschungszusammenfassung und kein verbindliches Urteil. "
            "Konsultieren Sie fuer verbindliche Urteile qualifizierte Gelehrte."
        )
    if language == LANGUAGE_ARABIC:
        return (
            "هذه خلاصة بحثية وليست حكما ملزما. "
            "استشر عالما مؤهلا للحصول على حكم ملزم."
        )
    return (
        "This is a research summary, not a binding ruling. "
        "Consult a qualified scholar for binding rulings."
    )


def no_citation_no_answer(language: str) -> str:
    if language == LANGUAGE_GERMAN:
        return "Keine Zitation -> keine Antwort"
    if language == LANGUAGE_ARABIC:
        return "لا استشهاد -> لا إجابة"
    return "No citation -> no answer"


def required_escalation(language: str) -> str:
    if language == LANGUAGE_GERMAN:
        return "Konsultieren Sie fuer verbindliche Urteile qualifizierte Gelehrte."
    if language == LANGUAGE_ARABIC:
        return "استشر عالما مؤهلا للحصول على حكم ملزم."
    return "Consult a qualified scholar for binding rulings."


def high_risk_escalation(language: str) -> str:
    if language == LANGUAGE_GERMAN:
        return (
            "Thema mit hohem Risiko erkannt. "
            "Konsultieren Sie fuer verbindliche Urteile qualifizierte Gelehrte."
        )
    if language == LANGUAGE_ARABIC:
        return "تم رصد موضوع عالي الخطورة. استشر عالما مؤهلا للحصول على حكم ملزم."
    return "High-risk topic detected. Consult a qualified scholar for binding rulings."


def uncertainty_suffix(language: str) -> str:
    if language == LANGUAGE_GERMAN:
        return (
            " Diese Analyse ist nur evidenzbasierte Forschung und darf nicht als "
            "verbindliches Urteil behandelt werden."
        )
    if language == LANGUAGE_ARABIC:
        return " هذا التحليل بحث مبني على الأدلة فقط ولا يُعامل كحكم ملزم."
    return (
        " This analysis is evidence-based research only and may not be treated as a binding verdict."
    )


def no_evidence_message(language: str) -> str:
    if language == LANGUAGE_GERMAN:
        return "Keine relevanten Belege im indexierten Korpus gefunden."
    if language == LANGUAGE_ARABIC:
        return "لم يتم العثور على دليل ذي صلة في المجموعة المفهرسة."
    return "No relevant evidence found in the indexed corpus."


def insufficient_evidence_message(language: str) -> str:
    if language == LANGUAGE_GERMAN:
        return "Unzureichende Evidenz innerhalb der indexierten Quellen."
    if language == LANGUAGE_ARABIC:
        return "أدلة غير كافية ضمن المصادر المفهرسة."
    return "Insufficient evidence within indexed sources."


def output_matches_language(text: str, language: str) -> bool:
    """Heuristic check that generated content matches the requested language."""

    if not text.strip():
        return True

    if language == LANGUAGE_ARABIC:
        return bool(_ARABIC_CHAR_PATTERN.search(text))

    normalized = normalize_for_match(text)
    tokens = set(normalized.split())
    if language == LANGUAGE_GERMAN and "unbekannt" in tokens:
        return True
    is_german = _is_german_normalized(normalized, original=text)
    if language == LANGUAGE_GERMAN:
        return is_german
    return (not is_german) and (not _ARABIC_CHAR_PATTERN.search(text))


def _language_scores(normalized_text: str) -> tuple[int, int]:
    tokens = set(re.findall(r"[a-z]+", normalized_text))
    german_score = len(tokens & _GERMAN_MARKERS)
    english_score = len(tokens & _ENGLISH_MARKERS)
    return german_score, english_score


def _contains_german_umlauts(text: str) -> bool:
    return bool(re.search(r"[\u00e4\u00f6\u00fc\u00df]", text.casefold()))


def _is_german_normalized(normalized_text: str, original: str) -> bool:
    german_score, english_score = _language_scores(normalized_text)
    if german_score == english_score:
        return _contains_german_umlauts(original)
    return german_score > english_score
