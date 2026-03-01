"""Simple in-memory adapters useful for local testing and bootstrapping."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence

from .agents import GenerationAgent, RetrievalAgent
from .models import RetrievedChunk, StructuredResearchOutput

_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+")
_UMLAUT_TRANSLATION = str.maketrans(
    {
        "ä": "ae",
        "ö": "oe",
        "ü": "ue",
        "ß": "ss",
    }
)
_GERMAN_STOPWORDS = {
    "aber",
    "als",
    "am",
    "an",
    "auch",
    "auf",
    "aus",
    "bei",
    "bin",
    "bis",
    "bist",
    "da",
    "damit",
    "dann",
    "das",
    "dass",
    "dein",
    "dem",
    "den",
    "der",
    "des",
    "dessen",
    "deshalb",
    "die",
    "dies",
    "dieser",
    "dieses",
    "doch",
    "dort",
    "du",
    "durch",
    "ein",
    "eine",
    "einem",
    "einer",
    "eines",
    "er",
    "es",
    "euch",
    "euer",
    "euren",
    "fuer",
    "frage",
    "gefragt",
    "genau",
    "habt",
    "habe",
    "hat",
    "hier",
    "ich",
    "ihr",
    "ihren",
    "im",
    "in",
    "ist",
    "ja",
    "jede",
    "jeder",
    "jenes",
    "kann",
    "kein",
    "keine",
    "man",
    "mein",
    "mit",
    "muss",
    "muessen",
    "musst",
    "nicht",
    "noch",
    "nun",
    "nur",
    "oder",
    "quran",
    "sein",
    "seine",
    "sich",
    "sie",
    "sind",
    "so",
    "soll",
    "sollen",
    "sollte",
    "sollten",
    "und",
    "uns",
    "unser",
    "unter",
    "vom",
    "von",
    "vor",
    "war",
    "waren",
    "was",
    "weil",
    "wenn",
    "wer",
    "wie",
    "wird",
    "wir",
    "wo",
    "wurde",
    "zu",
    "zum",
    "zur",
}
_PREFIX_MATCH_MIN_LENGTH = 5


class TokenOverlapRetrievalAgent(RetrievalAgent):
    """In-memory retriever scoring chunks with weighted lexical overlap."""

    def __init__(self, chunks: Sequence[RetrievedChunk]) -> None:
        self._indexed_chunks: list[tuple[RetrievedChunk, set[str]]] = []
        document_frequency: Counter[str] = Counter()

        for item in chunks:
            tokens = _tokenize(item.evidence.quoted_text)
            if not tokens:
                continue

            token_set = set(tokens)
            document_frequency.update(token_set)
            self._indexed_chunks.append((item, token_set))

        total_documents = len(self._indexed_chunks)
        self._idf_by_token = {
            token: math.log((1 + total_documents) / (1 + df)) + 1.0
            for token, df in document_frequency.items()
        }
        self._tokens_by_prefix = _build_prefix_index(self._idf_by_token.keys())
        self._max_idf_by_prefix = _build_prefix_max_idf(self._idf_by_token)

    def retrieve(self, question: str, top_k: int) -> Sequence[RetrievedChunk]:
        question_tokens = set(_tokenize(question))
        known_question_tokens = {
            token for token in question_tokens if self._token_weight(token) > 0.0
        }
        if not known_question_tokens:
            return []

        total_question_weight = sum(self._token_weight(token) for token in known_question_tokens)
        if total_question_weight <= 0:
            return []

        ranked: list[RetrievedChunk] = []
        for item, evidence_tokens in self._indexed_chunks:
            overlap_weight = 0.0
            for question_token in known_question_tokens:
                if self._matches_question_token(question_token, evidence_tokens):
                    overlap_weight += self._token_weight(question_token)

            if overlap_weight <= 0:
                continue

            score = overlap_weight / total_question_weight
            ranked.append(RetrievedChunk(evidence=item.evidence, score=score))

        ranked.sort(key=lambda item: item.score, reverse=True)
        return ranked[:top_k]

    def _token_weight(self, token: str) -> float:
        if token in self._idf_by_token:
            return self._idf_by_token[token]

        if len(token) < _PREFIX_MATCH_MIN_LENGTH:
            return 0.0

        return self._max_idf_by_prefix.get(token[:_PREFIX_MATCH_MIN_LENGTH], 0.0)

    def _matches_question_token(self, question_token: str, evidence_tokens: set[str]) -> bool:
        if question_token in evidence_tokens:
            return True

        if len(question_token) < _PREFIX_MATCH_MIN_LENGTH:
            return False

        prefix = question_token[:_PREFIX_MATCH_MIN_LENGTH]
        candidate_tokens = self._tokens_by_prefix.get(prefix)
        if not candidate_tokens:
            return False

        return any(candidate_token in evidence_tokens for candidate_token in candidate_tokens)


class TemplateGenerationAgent(GenerationAgent):
    """Minimal structured generator used to bootstrap the project."""

    def generate(
        self,
        question: str,
        evidences: Sequence[RetrievedChunk],
    ) -> StructuredResearchOutput:
        extracted = [item.evidence for item in evidences]
        return StructuredResearchOutput(
            clarification_of_question=question,
            taswir_al_masala=(
                "Question context requires further factual details for case specificity."
            ),
            relevant_usul=[
                "No citation -> no answer",
                "Evidence is presented before analysis",
            ],
            extracted_evidences=extracted,
            positions_of_scholars=["Unknown"],
            analytical_comparison="Comparative analysis requires additional indexed sources.",
            conditional_practical_implications=(
                "Any practical application depends on full context, madhhab constraints, "
                "and expert scholarly review."
            ),
        )


def _tokenize(text: str) -> list[str]:
    normalized_text = text.lower().translate(_UMLAUT_TRANSLATION)
    tokens: list[str] = []

    for raw_token in _TOKEN_PATTERN.findall(normalized_text):
        if len(raw_token) < 2:
            continue
        if raw_token in _GERMAN_STOPWORDS:
            continue

        tokens.append(raw_token)

    return tokens


def _build_prefix_index(tokens: Sequence[str]) -> dict[str, set[str]]:
    index: dict[str, set[str]] = {}
    for token in tokens:
        if len(token) < _PREFIX_MATCH_MIN_LENGTH:
            continue

        prefix = token[:_PREFIX_MATCH_MIN_LENGTH]
        index.setdefault(prefix, set()).add(token)
    return index


def _build_prefix_max_idf(idf_by_token: dict[str, float]) -> dict[str, float]:
    max_idf_by_prefix: dict[str, float] = {}
    for token, idf in idf_by_token.items():
        if len(token) < _PREFIX_MATCH_MIN_LENGTH:
            continue

        prefix = token[:_PREFIX_MATCH_MIN_LENGTH]
        existing = max_idf_by_prefix.get(prefix, 0.0)
        if idf > existing:
            max_idf_by_prefix[prefix] = idf
    return max_idf_by_prefix
