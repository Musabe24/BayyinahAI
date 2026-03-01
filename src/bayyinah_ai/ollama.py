"""Ollama adapters for structured, citation-backed generation."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from json import JSONDecodeError
from typing import Any
from urllib import error, request

from .agents import GenerationAgent, QueryExpansionAgent
from .language import (
    LANGUAGE_ARABIC,
    LANGUAGE_ENGLISH,
    LANGUAGE_GERMAN,
    default_disclaimer,
    detect_language,
    language_label,
    no_citation_no_answer,
    output_matches_language,
    unknown_token,
)
from .models import EvidenceChunk, RetrievedChunk, StructuredResearchOutput
from .text_normalization import normalize_for_match as _normalize_for_match_text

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
_QUERY_ANCHOR_STOPWORDS = {
    "de": {
        "sind",
        "ist",
        "war",
        "der",
        "die",
        "das",
        "den",
        "dem",
        "und",
        "oder",
        "nicht",
        "man",
        "eine",
        "einer",
        "einen",
        "darf",
        "soll",
        "muss",
    },
    "en": {
        "is",
        "are",
        "the",
        "a",
        "an",
        "and",
        "or",
        "not",
        "can",
        "should",
        "must",
    },
}


class OllamaClient:
    """Minimal client for the local Ollama HTTP API."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        timeout_seconds: float | None = 3600.0,
    ):
        self._base_url = base_url.rstrip("/")
        self._timeout_seconds = timeout_seconds

    def chat(
        self,
        model: str,
        messages: Sequence[Mapping[str, str]],
        temperature: float = 0.0,
        json_mode: bool = False,
    ) -> str:
        payload: dict[str, Any] = {
            "model": model,
            "messages": list(messages),
            "stream": False,
            "options": {"temperature": temperature},
        }
        if json_mode:
            payload["format"] = "json"

        response = self._post_json(endpoint="/api/chat", payload=payload)
        message = response.get("message")
        if not isinstance(message, dict):
            raise RuntimeError("Ollama response missing 'message' object.")

        content = message.get("content")
        if not isinstance(content, str):
            raise RuntimeError("Ollama response missing textual message content.")

        return content

    def _post_json(self, endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self._base_url}{endpoint}"
        body = json.dumps(payload).encode("utf-8")
        http_request = request.Request(
            url=url,
            data=body,
            method="POST",
            headers={"Content-Type": "application/json"},
        )

        try:
            with request.urlopen(http_request, timeout=self._timeout_seconds) as http_response:
                response_body = http_response.read().decode("utf-8")
        except TimeoutError as exc:
            timeout_text = (
                f"{self._timeout_seconds:g} seconds"
                if isinstance(self._timeout_seconds, (float, int))
                else "the configured timeout"
            )
            raise RuntimeError(
                f"Ollama request timed out after {timeout_text}. "
                "Increase --ollama-timeout-seconds for long local inference."
            ) from exc
        except error.URLError as exc:
            raise RuntimeError(
                "Could not reach Ollama. Ensure `ollama serve` is running and "
                "OLLAMA_HOST is correct."
            ) from exc

        try:
            response_payload = json.loads(response_body)
        except JSONDecodeError as exc:
            raise RuntimeError("Ollama returned non-JSON response.") from exc

        if isinstance(response_payload, dict) and response_payload.get("error"):
            raise RuntimeError(f"Ollama error: {response_payload['error']}")

        if not isinstance(response_payload, dict):
            raise RuntimeError("Unexpected Ollama response payload type.")

        return response_payload


class OllamaQueryExpansionAgent(QueryExpansionAgent):
    """Generate retrieval query expansions via Ollama JSON output."""

    def __init__(
        self,
        client: OllamaClient,
        model: str,
        temperature: float = 0.0,
    ) -> None:
        self._client = client
        self._model = model
        self._temperature = temperature

    def expand(self, question: str, max_queries: int = 6) -> Sequence[str]:
        cleaned_question = question.strip()
        if not cleaned_question or max_queries <= 0:
            return []

        language = _detect_question_language(cleaned_question)
        anchor_terms = self._extract_anchor_terms(question=cleaned_question, language=language)
        prompt = self._build_prompt(
            question=cleaned_question,
            language=language,
            max_queries=max_queries,
            anchor_terms=anchor_terms,
        )
        try:
            raw_content = self._client.chat(
                model=self._model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You generate retrieval search queries only. "
                            "Do not answer the question and do not provide rulings. "
                            "Return valid JSON only."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=self._temperature,
                json_mode=True,
            )
        except RuntimeError:
            return []

        return self._parse_queries(
            raw_content=raw_content,
            question=cleaned_question,
            max_queries=max_queries,
            language=language,
            anchor_terms=anchor_terms,
        )

    def _build_prompt(
        self,
        question: str,
        language: str,
        max_queries: int,
        anchor_terms: Sequence[str],
    ) -> str:
        anchors_text = ", ".join(anchor_terms) if anchor_terms else question
        return "\n".join(
            [
                'Return JSON with one key: "queries".',
                '"queries" must be a JSON list of short search queries (strings).',
                f"Generate between 3 and {max_queries} queries.",
                "Each query should be concise and retrieval-oriented.",
                "Include lexical variants, synonyms, domain terms, and transliterations where useful.",
                "Queries written in the same language as the question MUST include at least one anchor term.",
                f"Anchor terms: {anchors_text}",
                "No explanations. No analysis. No verdict language.",
                "Write queries in the same language as the question AND in English AND in Turkish.",
                "Ensure at least one query is in English.",
                "Ensure at least one query is in Turkish.",
                f"Question: {question}",
            ]
        )

    def _parse_queries(
        self,
        raw_content: str,
        question: str,
        max_queries: int,
        language: str,
        anchor_terms: Sequence[str],
    ) -> list[str]:
        try:
            payload = json.loads(raw_content)
        except JSONDecodeError:
            return []

        if not isinstance(payload, dict):
            return []

        raw_queries = payload.get("queries")
        if not isinstance(raw_queries, list):
            return []

        normalized_question = question.lower()
        deduped: list[str] = []
        seen: set[str] = {normalized_question}
        for item in raw_queries:
            text = _as_text(item)
            if text is None:
                continue
            if not self._is_valid_expansion_query(
                query=text,
                language=language,
                anchor_terms=anchor_terms,
            ):
                continue
            normalized = text.lower()
            if normalized in seen:
                continue
            seen.add(normalized)
            deduped.append(text)
            if len(deduped) >= max_queries:
                break
        return deduped

    def _is_valid_expansion_query(
        self,
        query: str,
        language: str,
        anchor_terms: Sequence[str],
    ) -> bool:
        del language
        del anchor_terms
        normalized_query = _normalize_for_match(query)
        tokens = re.findall(r"[a-z0-9]+", normalized_query)
        if len(tokens) < 2 or len(tokens) > 10:
            return False
        return True

    def _extract_anchor_terms(self, question: str, language: str) -> list[str]:
        normalized_question = _normalize_for_match(question)
        tokens = re.findall(r"[a-z0-9]+", normalized_question)
        stopwords = _QUERY_ANCHOR_STOPWORDS.get(language, set())
        anchors: list[str] = []
        seen: set[str] = set()
        for token in tokens:
            if len(token) < 4:
                continue
            if token in stopwords:
                continue
            if token in seen:
                continue
            seen.add(token)
            anchors.append(token)
        return anchors

    def _contains_anchor(self, tokens: Sequence[str], anchor_terms: Sequence[str]) -> bool:
        if not anchor_terms:
            return True
        prefixes = {anchor[:4] for anchor in anchor_terms if len(anchor) >= 4}
        for token in tokens:
            if len(token) < 4:
                continue
            if token in anchor_terms:
                return True
            if token[:4] in prefixes:
                return True
        return False


class OllamaGenerationAgent(GenerationAgent):
    """Generation agent that delegates analysis drafting to Ollama."""

    def __init__(
        self,
        client: OllamaClient,
        model: str,
        temperature: float = 0.0,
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
        raw_content = self._chat_for_structured_output(prompt=prompt, language=target_language)

        parsed = self._parse_json_output(raw_content, language=target_language)
        if parsed is None:
            return self._fallback_output(
                question=question,
                extracted_evidences=extracted_evidences,
                language=target_language,
            )

        if not _output_matches_language(parsed=parsed, language=target_language):
            retry_content = self._chat_for_structured_output(
                prompt=prompt,
                language=target_language,
                strict=True,
            )
            retry_parsed = self._parse_json_output(retry_content, language=target_language)
            if retry_parsed is not None and _output_matches_language(
                parsed=retry_parsed,
                language=target_language,
            ):
                parsed = retry_parsed
            else:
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

    def _chat_for_structured_output(
        self,
        prompt: str,
        language: str,
        strict: bool = False,
    ) -> str:
        strict_suffix = (
            f" Output text must be in {_language_label(language)} only."
            if strict
            else ""
        )
        return self._client.chat(
            model=self._model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are the BayyinahAI generation agent. Use ONLY provided evidence. "
                        "If evidence explicitly answers the question, state that answer directly "
                        "and do not claim ambiguity. "
                        "Do not issue fatwas or binding rulings. "
                        "Return valid JSON with the requested keys."
                        + strict_suffix
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            temperature=self._temperature,
            json_mode=True,
        )

    def _build_user_prompt(
        self,
        question: str,
        evidences: Sequence[RetrievedChunk],
        language: str,
    ) -> str:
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
            "Constraints:",
            "- Use only the listed evidences.",
            "- If a quote explicitly answers the question, state that answer directly.",
            "- Do not say 'not explicit' or 'unclear' when the text is explicit.",
            (
                "- If direct wording is missing, provide a cautious evidence-based inference "
                "and label it clearly as inference."
            ),
            f"- Use '{unknown_text}' only when no grounded inference is possible.",
            "- Mention uncertainty explicitly where needed.",
            (
                "- Do NOT claim scholarly consensus (ijma), madhhab positions, or 'the scholars agree' "
                f"unless the evidence quote explicitly states it. Otherwise write '{unknown_text}'."
            ),
            (
                "- If the question asks for a list (e.g., 'welche/which'), extract the explicit "
                "items/categories mentioned in the evidences and state clearly that the list is "
                "limited to the indexed passages."
            ),
            f"- Write every output field in {_language_label(language)}.",
            "- Include disclaimer to consult a qualified scholar for binding rulings.",
            "- evidence_trace must map each section name to a list of used chunk_id values.",
            "",
            f"Question: {question}",
            "",
            "Evidences:",
        ]

        for item in evidences:
            citation = item.evidence.citation().to_brief()
            lines.append(f"- chunk_id: {item.evidence.chunk_id}")
            lines.append(f"  citation: {citation}")
            lines.append(f"  quote: {item.evidence.quoted_text}")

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
            "conditional_practical_implications": _normalize_conditional_implications(
                payload.get("conditional_practical_implications"),
                language=language,
            ),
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


def _normalize_conditional_implications(value: Any, language: str) -> str:
    scalar_text = _as_text(value)
    if scalar_text is not None and not isinstance(value, (dict, list)):
        return scalar_text

    if isinstance(value, dict):
        formatted = _format_condition_implication(value, language=language)
        return formatted or _unknown_for_language(language)

    if not isinstance(value, list):
        return _unknown_for_language(language)

    lines: list[str] = []
    for item in value:
        if isinstance(item, dict):
            formatted = _format_condition_implication(item, language=language)
            if formatted:
                lines.append(formatted)
            continue

        text = _as_text(item)
        if text:
            lines.append(text)

    if not lines:
        return _unknown_for_language(language)
    return "\n".join(lines)


def _format_condition_implication(item: Mapping[str, Any], language: str) -> str | None:
    condition = _as_text(item.get("condition"))
    implication = _as_text(item.get("implication"))

    if language == LANGUAGE_GERMAN:
        condition_label = "Bedingung"
        implication_label = "Folge"
    elif language == LANGUAGE_ARABIC:
        condition_label = "شرط"
        implication_label = "نتيجة"
    else:
        condition_label = "Condition"
        implication_label = "Implication"

    if condition and implication:
        return f"{condition_label}: {condition} | {implication_label}: {implication}"
    if condition:
        return f"{condition_label}: {condition}"
    if implication:
        return f"{implication_label}: {implication}"
    return None


def _parse_evidence_trace(
    value: Any,
    extracted_evidences: Sequence[EvidenceChunk],
) -> dict[str, list[str]]:
    if not isinstance(value, dict):
        return _default_evidence_trace(extracted_evidences)

    retrieved_ids = {item.chunk_id for item in extracted_evidences}
    parsed: dict[str, list[str]] = {}
    for raw_section, raw_ids in value.items():
        section = _as_text(raw_section)
        if section is None:
            continue
        if not isinstance(raw_ids, list):
            continue
        normalized_ids = [
            chunk_id
            for chunk_id in (_as_text(item) for item in raw_ids)
            if chunk_id is not None and chunk_id in retrieved_ids
        ]
        if normalized_ids:
            parsed[section] = normalized_ids

    if parsed:
        return parsed
    return _default_evidence_trace(extracted_evidences)


def _default_evidence_trace(extracted_evidences: Sequence[EvidenceChunk]) -> dict[str, list[str]]:
    chunk_ids = [item.chunk_id for item in extracted_evidences]
    return {
        "taswir_al_masala": chunk_ids,
        "relevant_usul": chunk_ids,
        "positions_of_scholars": chunk_ids,
        "analytical_comparison": chunk_ids,
        "conditional_practical_implications": chunk_ids,
    }


def _detect_question_language(question: str) -> str:
    return detect_language(question)


def _language_label(language: str) -> str:
    return language_label(language)


def _unknown_for_language(language: str) -> str:
    return unknown_token(language)


def _is_unknown_text(text: str) -> bool:
    return _normalize_for_match(text) in {"unknown", "unbekannt"} or bool(
        re.search(r"[\u0600-\u06FF]", text)
    ) and text.strip() == unknown_token(LANGUAGE_ARABIC)


def _default_disclaimer_for_language(language: str) -> str:
    return default_disclaimer(language)


def _output_matches_language(parsed: Mapping[str, Any], language: str) -> bool:
    texts: list[str] = []
    scalar_fields = (
        "clarification_of_question",
        "taswir_al_masala",
        "analytical_comparison",
        "conditional_practical_implications",
        "research_disclaimer",
    )
    list_fields = ("relevant_usul", "positions_of_scholars")

    for field in scalar_fields:
        value = _as_text(parsed.get(field))
        if value:
            texts.append(value)

    for field in list_fields:
        values = parsed.get(field)
        if isinstance(values, list):
            texts.extend(item for item in (_as_text(v) for v in values) if item)

    combined_raw = " ".join(texts)
    if not combined_raw.strip():
        return True
    return output_matches_language(combined_raw, language)


def _normalize_for_match(text: str) -> str:
    return _normalize_for_match_text(text)

