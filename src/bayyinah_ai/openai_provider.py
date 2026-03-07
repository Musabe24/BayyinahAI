"""OpenAI adapters for structured, citation-backed generation.

This module is optional: it requires the `openai` Python package and an API key.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping, Sequence
from json import JSONDecodeError
from typing import Any

from .agents import GenerationAgent, QueryExpansionAgent
from .language import no_citation_no_answer
from .models import EvidenceChunk, RetrievedChunk, StructuredResearchOutput
from .ollama import (
    _default_disclaimer_for_language,
    _detect_question_language,
    _output_matches_language,
    _parse_evidence_trace,
    _unknown_for_language,
)
from .text_normalization import normalize_for_match

_DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
_EVIDENCE_TRACE_KEYS = (
    "taswir_al_masala",
    "relevant_usul",
    "positions_of_scholars",
    "analytical_comparison",
    "conditional_practical_implications",
)
_QUERY_EXPANSION_CACHE_LIMIT = 256
_PROMPT_QUOTE_MAX_CHARS = 700
_SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?؟؛])\s+|\n+")


def resolve_openai_api_key(explicit_api_key: str | None) -> str | None:
    """Resolve the API key without ever printing it."""

    if explicit_api_key and explicit_api_key.strip():
        return explicit_api_key.strip()
    env_key = os.getenv("OPENAI_API_KEY")
    if env_key and env_key.strip():
        return env_key.strip()
    return None


class OpenAIClient:
    """Minimal wrapper around `openai` for JSON-schema constrained outputs."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> None:
        try:
            from openai import OpenAI  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "OpenAI provider is unavailable because the `openai` package is not installed. "
                "Install it via `pip install -e '.[openai]'`."
            ) from exc

        resolved_key = resolve_openai_api_key(api_key)
        if not resolved_key:
            raise RuntimeError(
                "Missing OpenAI API key. Provide `--openai-api-key` or set `OPENAI_API_KEY`."
            )

        client_kwargs: dict[str, Any] = {"api_key": resolved_key}
        if base_url and base_url.strip():
            client_kwargs["base_url"] = base_url.strip()

        self._client = OpenAI(**client_kwargs)

    def chat_json_schema(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
        schema_name: str,
        schema: Mapping[str, Any],
        temperature: float | None = None,
    ) -> str:
        request_kwargs: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "schema": dict(schema),
                    "strict": True,
                },
            },
        }
        if temperature is not None:
            request_kwargs["temperature"] = float(temperature)

        try:
            response = self._client.chat.completions.create(**request_kwargs)
        except Exception as exc:
            # Some models only support the default temperature and reject explicit values
            # (including 0.0). Retry once without the parameter.
            if "temperature" in str(exc).lower() and "only the default" in str(exc).lower():
                request_kwargs.pop("temperature", None)
                response = self._client.chat.completions.create(**request_kwargs)
            else:
                raise

        content = response.choices[0].message.content
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("OpenAI returned an empty response.")
        return content


class OpenAIQueryExpansionAgent(QueryExpansionAgent):
    """Generate retrieval query expansions via OpenAI JSON schema output."""

    def __init__(
        self,
        client: OpenAIClient,
        model: str = _DEFAULT_OPENAI_MODEL,
        temperature: float | None = None,
    ) -> None:
        self._client = client
        self._model = model
        self._temperature = temperature
        self._cache: dict[tuple[str, int], tuple[str, ...]] = {}

    def expand(self, question: str, max_queries: int = 6) -> Sequence[str]:
        cleaned_question = question.strip()
        if not cleaned_question or max_queries <= 0:
            return []

        cache_key = (_query_expansion_cache_key(cleaned_question), max_queries)
        cached = self._cache.get(cache_key)
        if cached is not None:
            return list(cached)

        prompt = "\n".join(
            [
                'Return JSON with one key: "queries".',
                f'Write between 3 and {max_queries} short retrieval queries in "queries".',
                "Do not answer, analyze, or provide rulings.",
                "Write queries in the same language as the question AND in English AND in Turkish.",
                "Ensure at least one query is in English.",
                "Ensure at least one query is in Turkish.",
                f"Question: {cleaned_question}",
            ]
        )

        try:
            raw = self._client.chat_json_schema(
                model=self._model,
                system_prompt=(
                    "You generate retrieval search queries only. "
                    "Return valid JSON only."
                ),
                user_prompt=prompt,
                schema_name="bayyinah_query_expansion",
                schema={
                    "type": "object",
                    "properties": {
                        "queries": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["queries"],
                    "additionalProperties": False,
                },
                temperature=self._temperature,
            )
        except RuntimeError:
            return []

        try:
            payload = json.loads(raw)
        except JSONDecodeError:
            return []

        queries = payload.get("queries") if isinstance(payload, dict) else None
        if not isinstance(queries, list):
            return []

        deduped: list[str] = []
        seen = {cleaned_question.lower()}
        for item in queries:
            text = _as_text(item)
            if not text:
                continue
            normalized = text.lower()
            if normalized in seen:
                continue
            seen.add(normalized)
            deduped.append(text)
            if len(deduped) >= max_queries:
                break
        self._store_cache_value(cache_key, deduped)
        return deduped

    def _store_cache_value(self, cache_key: tuple[str, int], queries: Sequence[str]) -> None:
        if cache_key not in self._cache and len(self._cache) >= _QUERY_EXPANSION_CACHE_LIMIT:
            oldest_key = next(iter(self._cache))
            self._cache.pop(oldest_key, None)
        self._cache[cache_key] = tuple(queries)


class OpenAIGenerationAgent(GenerationAgent):
    """Generation agent that delegates analysis drafting to OpenAI."""

    def __init__(
        self,
        client: OpenAIClient,
        model: str = _DEFAULT_OPENAI_MODEL,
        temperature: float | None = None,
    ) -> None:
        self._client = client
        self._model = model
        self._temperature = temperature

    def generate(
        self,
        question: str,
        evidences: Sequence[RetrievedChunk],
    ) -> StructuredResearchOutput:
        target_language = _detect_question_language(question)
        extracted_evidences = [item.evidence for item in evidences]
        if not extracted_evidences:
            return self._fallback_output(
                question=question,
                extracted_evidences=[],
                language=target_language,
            )

        prompt = self._build_user_prompt(
            question=question,
            evidences=evidences,
            language=target_language,
        )

        try:
            raw_content = self._client.chat_json_schema(
                model=self._model,
                system_prompt=(
                    "You are the BayyinahAI generation agent. "
                    "Use only provided evidence, answer directly when explicit, label inference "
                    "when needed, and do not issue binding rulings. "
                    "Return valid JSON only."
                ),
                user_prompt=prompt,
                schema_name="bayyinah_structured_output",
                schema=_structured_output_schema(),
                temperature=self._temperature,
            )
        except RuntimeError:
            return self._fallback_output(
                question=question,
                extracted_evidences=extracted_evidences,
                language=target_language,
            )

        parsed = self._parse_json_output(raw_content, language=target_language)
        if parsed is None:
            return self._fallback_output(
                question=question,
                extracted_evidences=extracted_evidences,
                language=target_language,
            )

        if not _output_matches_language(parsed=parsed, language=target_language):
            # Keep the evidence pack but fail closed; pipeline will convert to
            # "Insufficient evidence" if the schema validation fails downstream.
            return self._fallback_output(
                question=question,
                extracted_evidences=extracted_evidences,
                language=target_language,
            )

        evidence_trace = _parse_evidence_trace(
            value=parsed.get("evidence_trace"),
            extracted_evidences=extracted_evidences,
        )

        return StructuredResearchOutput(
            clarification_of_question=parsed["clarification_of_question"],
            taswir_al_masala=parsed["taswir_al_masala"],
            relevant_usul=parsed["relevant_usul"],
            extracted_evidences=extracted_evidences,
            positions_of_scholars=parsed["positions_of_scholars"],
            analytical_comparison=parsed["analytical_comparison"],
            conditional_practical_implications=parsed["conditional_practical_implications"],
            evidence_trace=evidence_trace,
            research_disclaimer=(
                parsed["research_disclaimer"] or _default_disclaimer_for_language(target_language)
            ),
        )

    def _build_user_prompt(
        self,
        question: str,
        evidences: Sequence[RetrievedChunk],
        language: str,
    ) -> str:
        language_label = (
            "German" if language == "de" else ("Arabic" if language == "ar" else "English")
        )
        unknown_text = _unknown_for_language(language)
        lines = [
            "Return JSON with these exact keys:",
            "clarification_of_question",
            "taswir_al_masala",
            "relevant_usul",
            "positions_of_scholars",
            "analytical_comparison",
            "conditional_practical_implications",
            "evidence_trace",
            "research_disclaimer",
            "",
            "Rules:",
            "- Use only the listed evidences.",
            "- State the answer directly when a quote is explicit.",
            "- If you infer, label it clearly as inference and mention uncertainty.",
            f"- Use '{unknown_text}' only when no grounded inference is possible.",
            (
                "- Do not claim consensus, madhhab positions, or scholar agreement unless a quote "
                "states it. "
                f"Otherwise write '{unknown_text}'."
            ),
            f"- Write every output field in {language_label}.",
            "- Include a disclaimer to consult a qualified scholar for binding rulings.",
            (
                "- evidence_trace must be an object with these keys: "
                f"{', '.join(_EVIDENCE_TRACE_KEYS)}. Each value is a list of used chunk_id strings."
            ),
            "",
            f"Question: {question}",
            "",
            "Evidences:",
        ]

        for item in evidences:
            citation = item.evidence.citation().to_brief()
            prompt_quote = _compress_quote_for_prompt(
                quoted_text=item.evidence.quoted_text,
                question=question,
            )
            lines.append(f"- chunk_id: {item.evidence.chunk_id}")
            lines.append(f"  citation: {citation}")
            lines.append(f"  quote_excerpt: {prompt_quote}")

        return "\n".join(lines)

    def _parse_json_output(self, raw_content: str, language: str) -> dict[str, Any] | None:
        try:
            payload = json.loads(raw_content)
        except JSONDecodeError:
            return None

        if not isinstance(payload, dict):
            return None

        return {
            "clarification_of_question": _as_text(payload.get("clarification_of_question"))
            or _unknown_for_language(language),
            "taswir_al_masala": _as_text(payload.get("taswir_al_masala"))
            or _unknown_for_language(language),
            "relevant_usul": _as_text_list(payload.get("relevant_usul")),
            "positions_of_scholars": _as_text_list(payload.get("positions_of_scholars")),
            "analytical_comparison": _as_text(payload.get("analytical_comparison"))
            or _unknown_for_language(language),
            "conditional_practical_implications": _as_text(
                payload.get("conditional_practical_implications")
            )
            or _unknown_for_language(language),
            "evidence_trace": payload.get("evidence_trace"),
            "research_disclaimer": _as_text(payload.get("research_disclaimer")),
        }

    def _fallback_output(
        self,
        question: str,
        extracted_evidences: list[EvidenceChunk],
        language: str,
    ) -> StructuredResearchOutput:
        unknown_text = _unknown_for_language(language)
        no_answer_text = no_citation_no_answer(language)
        return StructuredResearchOutput(
            clarification_of_question=question,
            taswir_al_masala=unknown_text,
            relevant_usul=[no_answer_text],
            extracted_evidences=extracted_evidences,
            positions_of_scholars=[unknown_text],
            analytical_comparison=unknown_text,
            conditional_practical_implications=unknown_text,
            evidence_trace=_default_evidence_trace(extracted_evidences),
            research_disclaimer=_default_disclaimer_for_language(language),
        )


def _structured_output_schema() -> dict[str, Any]:
    evidence_trace_properties = {
        key: {"type": "array", "items": {"type": "string"}} for key in _EVIDENCE_TRACE_KEYS
    }
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "clarification_of_question": {"type": "string"},
            "taswir_al_masala": {"type": "string"},
            "relevant_usul": {"type": "array", "items": {"type": "string"}},
            "positions_of_scholars": {"type": "array", "items": {"type": "string"}},
            "analytical_comparison": {"type": "string"},
            "conditional_practical_implications": {"type": "string"},
            "evidence_trace": {
                "type": "object",
                "additionalProperties": False,
                "properties": evidence_trace_properties,
                "required": list(_EVIDENCE_TRACE_KEYS),
            },
            "research_disclaimer": {"type": "string"},
        },
        "required": [
            "clarification_of_question",
            "taswir_al_masala",
            "relevant_usul",
            "positions_of_scholars",
            "analytical_comparison",
            "conditional_practical_implications",
            "evidence_trace",
            "research_disclaimer",
        ],
    }


def _default_evidence_trace(extracted_evidences: Sequence[EvidenceChunk]) -> dict[str, list[str]]:
    chunk_ids = [item.chunk_id for item in extracted_evidences]
    return {
        "taswir_al_masala": chunk_ids,
        "relevant_usul": chunk_ids,
        "positions_of_scholars": chunk_ids,
        "analytical_comparison": chunk_ids,
        "conditional_practical_implications": chunk_ids,
    }


def _as_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _as_text_list(value: Any) -> list[str]:
    if isinstance(value, str):
        cleaned = value.strip()
        return [cleaned] if cleaned else []

    if not isinstance(value, list):
        return []

    normalized: list[str] = []
    for item in value:
        text = _as_text(item)
        if text:
            normalized.append(text)
    return normalized


def _compress_quote_for_prompt(
    *,
    quoted_text: str,
    question: str,
    max_chars: int = _PROMPT_QUOTE_MAX_CHARS,
) -> str:
    cleaned_quote = " ".join(str(quoted_text).split())
    if len(cleaned_quote) <= max_chars:
        return cleaned_quote

    segments = [segment.strip() for segment in _SENTENCE_SPLIT_PATTERN.split(cleaned_quote) if segment]
    if not segments:
        return _truncate_for_prompt(cleaned_quote, max_chars=max_chars)

    question_terms = _prompt_keyword_set(question)
    best_index = _best_matching_segment_index(segments=segments, question_terms=question_terms)
    if best_index is None:
        return _truncate_for_prompt(cleaned_quote, max_chars=max_chars)

    excerpt_parts = [segments[best_index]]
    current_length = len(segments[best_index])
    next_index = best_index + 1
    while next_index < len(segments):
        candidate = segments[next_index]
        projected_length = current_length + 1 + len(candidate)
        if projected_length > max_chars:
            break
        excerpt_parts.append(candidate)
        current_length = projected_length
        next_index += 1

    return _truncate_for_prompt(" ".join(excerpt_parts), max_chars=max_chars)


def _best_matching_segment_index(
    *,
    segments: Sequence[str],
    question_terms: set[str],
) -> int | None:
    if not question_terms:
        return None

    best_index: int | None = None
    best_score = 0
    for index, segment in enumerate(segments):
        segment_terms = set(normalize_for_match(segment).split())
        overlap = len(segment_terms & question_terms)
        if overlap > best_score:
            best_index = index
            best_score = overlap

    return best_index


def _prompt_keyword_set(question: str) -> set[str]:
    normalized_question = normalize_for_match(question)
    return {
        token
        for token in normalized_question.split()
        if len(token) >= 4
    }


def _truncate_for_prompt(text: str, *, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 4].rstrip() + " ..."


def _query_expansion_cache_key(question: str) -> str:
    normalized_question = normalize_for_match(question)
    return normalized_question or question.casefold().strip()
