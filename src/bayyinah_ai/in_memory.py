"""In-memory retrieval and generation adapters for local bootstrapping."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Sequence

from .agents import GenerationAgent, RetrievalAgent
from .models import RetrievalFilters, RetrievedChunk, StructuredResearchOutput
from .text_normalization import normalize_for_match

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
_TRIGRAM_PATTERN = re.compile(r"[a-z0-9]+")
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
    "darf",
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
    "geben",
    "gegeben",
    "gibt",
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


class HybridRetrievalAgent(RetrievalAgent):
    """Hybrid retriever with BM25 + char-trigram similarity + reranking.

    Intentionally generic: no domain- or question-specific heuristics.
    """

    def __init__(
        self,
        chunks: Sequence[RetrievedChunk],
        bm25_weight: float = 0.65,
        semantic_weight: float = 0.35,
        rerank_weight: float = 0.2,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self._bm25_weight = bm25_weight
        self._semantic_weight = semantic_weight
        self._rerank_weight = rerank_weight
        self._k1 = k1
        self._b = b

        self._indexed_chunks: list[RetrievedChunk] = []
        self._token_counters: list[Counter[str]] = []
        self._token_sets: list[set[str]] = []
        self._trigram_counters: list[Counter[str]] = []
        document_frequency: Counter[str] = Counter()
        total_length = 0

        for item in chunks:
            tokens = _tokenize(item.evidence.quoted_text)
            if not tokens:
                continue

            token_counter = Counter(tokens)
            token_set = set(tokens)
            trigram_counter = _char_trigram_vector_from_tokens(tokens)

            total_length += sum(token_counter.values())
            document_frequency.update(token_set)
            self._indexed_chunks.append(item)
            self._token_counters.append(token_counter)
            self._token_sets.append(token_set)
            self._trigram_counters.append(trigram_counter)

        total_documents = len(self._indexed_chunks)
        self._avg_doc_length = (total_length / total_documents) if total_documents else 0.0
        self._idf_by_token = {
            token: math.log(1 + ((total_documents - df + 0.5) / (df + 0.5)))
            for token, df in document_frequency.items()
        }
        self._tokens_by_prefix = _build_prefix_index(self._idf_by_token.keys())

    def retrieve(
        self,
        question: str,
        top_k: int,
        filters: RetrievalFilters | None = None,
    ) -> Sequence[RetrievedChunk]:
        if top_k <= 0:
            return []

        question_tokens = _tokenize_question(question)
        if not question_tokens:
            return []
        normalized_question = _normalize_text(question)

        question_trigrams = _char_trigram_vector_from_tokens(question_tokens)
        if not question_trigrams:
            return []

        candidate_indices = self._eligible_indices(filters=filters)
        if not candidate_indices:
            return []

        bm25_scores: dict[int, float] = {}
        semantic_scores: dict[int, float] = {}
        rerank_scores: dict[int, float] = {}

        for index in candidate_indices:
            bm25_scores[index] = self._bm25_score(question_tokens, index=index)
            semantic_scores[index] = _cosine_counter_similarity(
                question_trigrams,
                self._trigram_counters[index],
            )
            rerank_scores[index] = self._rerank_score(question_tokens, index=index)

        bm25_max = max(bm25_scores.values(), default=0.0)
        ranked: list[RetrievedChunk] = []

        for index in candidate_indices:
            bm25_component = (bm25_scores[index] / bm25_max) if bm25_max > 0 else 0.0
            semantic_component = semantic_scores[index]
            base_score = (self._bm25_weight * bm25_component) + (
                self._semantic_weight * semantic_component
            )
            final_score = ((1.0 - self._rerank_weight) * base_score) + (
                self._rerank_weight * rerank_scores[index]
            )
            if final_score <= 0:
                continue

            item = self._indexed_chunks[index]
            ranked.append(RetrievedChunk(evidence=item.evidence, score=final_score))

        ranked.sort(key=lambda item: item.score, reverse=True)
        return ranked[:top_k]

    def _eligible_indices(self, filters: RetrievalFilters | None) -> list[int]:
        eligible: list[int] = []
        for index, item in enumerate(self._indexed_chunks):
            metadata = item.evidence.source_metadata
            if filters is None:
                eligible.append(index)
                continue

            strict = bool(filters.strict_metadata)

            apply_madhhab_filter = filters.madhhab and not filters.comparative_mode
            if apply_madhhab_filter:
                current_madhhab = (metadata.madhhab or "").strip()
                if current_madhhab:
                    if current_madhhab.lower() != filters.madhhab.lower():
                        continue
                elif strict:
                    continue

            if filters.topic_category:
                current_topic = (metadata.topic_category or "").strip()
                is_unknown_topic = current_topic.lower() in {"", "unspecified", "unknown"}
                if not is_unknown_topic:
                    if current_topic.lower() != filters.topic_category.lower():
                        continue
                elif strict:
                    continue

            if filters.author:
                current_author = (metadata.author or "").strip()
                is_unknown_author = current_author.lower() in {"", "unknown"}
                if not is_unknown_author:
                    if current_author.lower() != filters.author.lower():
                        continue
                elif strict:
                    continue
            eligible.append(index)
        return eligible

    def _bm25_score(self, question_tokens: Sequence[str], index: int) -> float:
        doc_tokens = self._token_counters[index]
        doc_length = sum(doc_tokens.values())
        if doc_length == 0 or self._avg_doc_length <= 0:
            return 0.0

        total = 0.0
        for question_token in question_tokens:
            token_matches = self._matching_doc_tokens(question_token, index=index)
            for matched_token in token_matches:
                frequency = doc_tokens.get(matched_token, 0)
                if frequency <= 0:
                    continue
                idf = self._idf_by_token.get(matched_token, 0.0)
                denominator = frequency + self._k1 * (
                    1.0 - self._b + self._b * (doc_length / self._avg_doc_length)
                )
                if denominator <= 0:
                    continue
                total += idf * ((frequency * (self._k1 + 1.0)) / denominator)

        return total

    def _matching_doc_tokens(self, question_token: str, index: int) -> set[str]:
        doc_tokens = self._token_sets[index]
        if question_token in doc_tokens:
            return {question_token}

        if len(question_token) < _PREFIX_MATCH_MIN_LENGTH:
            return set()

        prefix = question_token[:_PREFIX_MATCH_MIN_LENGTH]
        candidate_tokens = self._tokens_by_prefix.get(prefix, set())
        return {candidate for candidate in candidate_tokens if candidate in doc_tokens}

    def _rerank_score(self, question_tokens: Sequence[str], index: int) -> float:
        doc_tokens = self._token_sets[index]
        if not doc_tokens:
            return 0.0

        question_bigrams = _bigrams(question_tokens)
        doc_bigrams = _bigrams(sorted(doc_tokens))
        bigram_overlap = _jaccard(question_bigrams, doc_bigrams)
        token_overlap = _jaccard(set(question_tokens), doc_tokens)
        return 0.7 * token_overlap + 0.3 * bigram_overlap

class TokenOverlapRetrievalAgent(HybridRetrievalAgent):
    """Backward-compatible name that now uses the hybrid retriever implementation."""


class TemplateGenerationAgent(GenerationAgent):
    """Minimal structured generator used to bootstrap the project."""

    def generate(
        self,
        question: str,
        evidences: Sequence[RetrievedChunk],
    ) -> StructuredResearchOutput:
        extracted = [item.evidence for item in evidences]
        evidence_ids = [item.evidence.chunk_id for item in evidences]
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
            evidence_trace={
                "taswir_al_masala": evidence_ids,
                "relevant_usul": evidence_ids,
                "positions_of_scholars": evidence_ids,
                "analytical_comparison": evidence_ids,
                "conditional_practical_implications": evidence_ids,
            },
        )


def _tokenize(text: str) -> list[str]:
    normalized_text = normalize_for_match(text)
    tokens: list[str] = []

    for raw_token in _TOKEN_PATTERN.findall(normalized_text):
        token = raw_token.strip()
        if len(token) < 2:
            continue
        if token in _GERMAN_STOPWORDS:
            continue
        tokens.append(token)

    return tokens


def _tokenize_question(question: str) -> list[str]:
    return _tokenize(question)


def _build_prefix_index(tokens: Sequence[str]) -> dict[str, set[str]]:
    index: dict[str, set[str]] = defaultdict(set)
    for token in tokens:
        if len(token) < _PREFIX_MATCH_MIN_LENGTH:
            continue
        prefix = token[:_PREFIX_MATCH_MIN_LENGTH]
        index[prefix].add(token)
    return dict(index)


def _char_trigram_vector(text: str) -> Counter[str]:
    tokens = _tokenize(text)
    return _char_trigram_vector_from_tokens(tokens)


def _char_trigram_vector_from_tokens(tokens: Sequence[str]) -> Counter[str]:
    if not tokens:
        return Counter()
    collapsed = "".join(tokens)
    if not collapsed:
        return Counter()
    if len(collapsed) < 3:
        return Counter({collapsed: 1})
    return Counter(collapsed[index : index + 3] for index in range(len(collapsed) - 2))


def _cosine_counter_similarity(left: Counter[str], right: Counter[str]) -> float:
    if not left or not right:
        return 0.0
    dot_product = sum(left[token] * right.get(token, 0) for token in left)
    left_norm = math.sqrt(sum(value * value for value in left.values()))
    right_norm = math.sqrt(sum(value * value for value in right.values()))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return dot_product / (left_norm * right_norm)


def _bigrams(tokens: Sequence[str]) -> set[tuple[str, str]]:
    if len(tokens) < 2:
        return set()
    return {(tokens[index], tokens[index + 1]) for index in range(len(tokens) - 1)}


def _jaccard(left: set, right: set) -> float:
    if not left or not right:
        return 0.0
    union = left | right
    if not union:
        return 0.0
    return len(left & right) / len(union)


def _normalize_text(text: str) -> str:
    return normalize_for_match(text)

    lowered = text.lower()
    replacements = (
        ("ä", "ae"),
        ("ö", "oe"),
        ("ü", "ue"),
        ("ß", "ss"),
        ("Ã¤", "ae"),
        ("Ã¶", "oe"),
        ("Ã¼", "ue"),
        ("ÃŸ", "ss"),
        ("ÃƒÂ¤", "ae"),
        ("ÃƒÂ¶", "oe"),
        ("ÃƒÂ¼", "ue"),
        ("ÃƒÅ¸", "ss"),
    )
    normalized = lowered
    for source, target in replacements:
        normalized = normalized.replace(source, target)
    normalized = _NON_ALNUM_PATTERN.sub(" ", normalized)
    return " ".join(normalized.split())


def _contains_any_substring(text: str, candidates: Sequence[str]) -> bool:
    return any(candidate in text for candidate in candidates)
