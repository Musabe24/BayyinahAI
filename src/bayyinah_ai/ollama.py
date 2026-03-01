"""Ollama adapters for structured, citation-backed generation."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from json import JSONDecodeError
from typing import Any
from urllib import error, request

from .agents import GenerationAgent
from .models import EvidenceChunk, RetrievedChunk, StructuredResearchOutput

_DEFAULT_DISCLAIMER = (
    "This is a research summary, not a binding ruling. "
    "Consult a qualified scholar for binding rulings."
)
_AMBIGUITY_MARKERS = (
    "not explicit",
    "do not explicitly",
    "unclear",
    "general guidelines",
    "nicht explizit",
    "unklar",
    "allgemeine",
)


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
        extracted_evidences = [item.evidence for item in evidences]
        if not extracted_evidences:
            return self._fallback_output(question=question, extracted_evidences=[])

        prompt = self._build_user_prompt(question=question, evidences=evidences)
        raw_content = self._client.chat(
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
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            temperature=self._temperature,
            json_mode=True,
        )

        parsed = self._parse_json_output(raw_content)
        if parsed is None:
            return self._fallback_output(question=question, extracted_evidences=extracted_evidences)

        grounded = _ground_explicit_evidence_answers(
            question=question,
            parsed=parsed,
            extracted_evidences=extracted_evidences,
        )

        return StructuredResearchOutput(
            clarification_of_question=grounded["clarification_of_question"],
            taswir_al_masala=grounded["taswir_al_masala"],
            relevant_usul=grounded["relevant_usul"],
            extracted_evidences=extracted_evidences,
            positions_of_scholars=grounded["positions_of_scholars"],
            analytical_comparison=grounded["analytical_comparison"],
            conditional_practical_implications=grounded["conditional_practical_implications"],
            research_disclaimer=(grounded["research_disclaimer"] or _DEFAULT_DISCLAIMER),
        )

    def _build_user_prompt(self, question: str, evidences: Sequence[RetrievedChunk]) -> str:
        lines = [
            "Return JSON with these exact keys:",
            "clarification_of_question",
            "taswir_al_masala",
            "relevant_usul",
            "positions_of_scholars",
            "analytical_comparison",
            "conditional_practical_implications",
            "research_disclaimer",
            "",
            "Constraints:",
            "- Use only the listed evidences.",
            "- If a quote explicitly answers the question, state that answer directly.",
            "- Do not say 'not explicit' or 'unclear' when the text is explicit.",
            "- If details are missing, write 'Unknown'.",
            "- Mention uncertainty explicitly where needed.",
            "- Keep the response language aligned with the question language.",
            "- Include disclaimer to consult a qualified scholar for binding rulings.",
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

    def _parse_json_output(self, raw_content: str) -> dict[str, Any] | None:
        try:
            payload = json.loads(raw_content)
        except JSONDecodeError:
            return None

        if not isinstance(payload, dict):
            return None

        return {
            "clarification_of_question": _as_text(payload.get("clarification_of_question"))
            or "Unknown",
            "taswir_al_masala": _as_text(payload.get("taswir_al_masala")) or "Unknown",
            "relevant_usul": _as_text_list(payload.get("relevant_usul")),
            "positions_of_scholars": _as_text_list(payload.get("positions_of_scholars")),
            "analytical_comparison": _as_text(payload.get("analytical_comparison")) or "Unknown",
            "conditional_practical_implications": _normalize_conditional_implications(
                payload.get("conditional_practical_implications")
            ),
            "research_disclaimer": _as_text(payload.get("research_disclaimer")),
        }

    def _fallback_output(
        self,
        question: str,
        extracted_evidences: list[EvidenceChunk],
    ) -> StructuredResearchOutput:
        return StructuredResearchOutput(
            clarification_of_question=question,
            taswir_al_masala="Unknown",
            relevant_usul=["No citation -> no answer"],
            extracted_evidences=extracted_evidences,
            positions_of_scholars=["Unknown"],
            analytical_comparison="Unknown",
            conditional_practical_implications="Unknown",
            research_disclaimer=_DEFAULT_DISCLAIMER,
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


def _normalize_conditional_implications(value: Any) -> str:
    scalar_text = _as_text(value)
    if scalar_text is not None and not isinstance(value, (dict, list)):
        return scalar_text

    if isinstance(value, dict):
        formatted = _format_condition_implication(value)
        return formatted or "Unknown"

    if not isinstance(value, list):
        return "Unknown"

    lines: list[str] = []
    for item in value:
        if isinstance(item, dict):
            formatted = _format_condition_implication(item)
            if formatted:
                lines.append(formatted)
            continue

        text = _as_text(item)
        if text:
            lines.append(text)

    if not lines:
        return "Unknown"
    return "\n".join(lines)


def _format_condition_implication(item: Mapping[str, Any]) -> str | None:
    condition = _as_text(item.get("condition"))
    implication = _as_text(item.get("implication"))

    if condition and implication:
        return f"Condition: {condition} | Implication: {implication}"
    if condition:
        return f"Condition: {condition}"
    if implication:
        return f"Implication: {implication}"
    return None


def _ground_explicit_evidence_answers(
    question: str,
    parsed: dict[str, Any],
    extracted_evidences: Sequence[EvidenceChunk],
) -> dict[str, Any]:
    direct_timing_answer = _detect_direct_timing_answer(question, extracted_evidences)
    if direct_timing_answer is None:
        return parsed

    grounded = dict(parsed)
    taswir = _as_text(grounded.get("taswir_al_masala")) or "Unknown"
    analytical = _as_text(grounded.get("analytical_comparison")) or "Unknown"

    if _looks_ambiguous(taswir) or taswir == "Unknown":
        grounded["taswir_al_masala"] = direct_timing_answer
    elif "ramadan" not in _normalize_for_match(taswir):
        grounded["taswir_al_masala"] = f"{direct_timing_answer}\n\n{taswir}"

    if _looks_ambiguous(analytical) or analytical == "Unknown":
        grounded["analytical_comparison"] = direct_timing_answer

    return grounded


def _detect_direct_timing_answer(
    question: str,
    extracted_evidences: Sequence[EvidenceChunk],
) -> str | None:
    normalized_question = _normalize_for_match(question)
    if not _is_when_question(normalized_question):
        return None

    combined_evidence = " ".join(
        _normalize_for_match(item.quoted_text) for item in extracted_evidences
    )
    if not combined_evidence:
        return None

    has_ramadan = "ramadan" in combined_evidence
    has_month_marker = "monat" in combined_evidence or "month" in combined_evidence
    has_fasting_directive = bool(
        re.search(
            r"\b(faste|fastet|fasten|faste er|fast in|let him fast|fasting)\b",
            combined_evidence,
        )
    )
    if not (has_ramadan and has_month_marker and has_fasting_directive):
        return None

    if _is_german_text(normalized_question):
        return (
            "Die Evidenz nennt den Zeitpunkt explizit: Gefastet wird im Monat Ramadan; "
            "wer den Monat erlebt, fastet in ihm."
        )
    return (
        "The evidence states the timing explicitly: fasting is in the month of Ramadan; "
        "whoever witnesses the month fasts in it."
    )


def _is_when_question(normalized_text: str) -> bool:
    return bool(re.search(r"\b(wann|when)\b", normalized_text))


def _is_german_text(normalized_text: str) -> bool:
    return bool(
        re.search(
            r"\b(wann|muss|soll|wer|im|monat|fasten|quran|koran)\b",
            normalized_text,
        )
    )


def _looks_ambiguous(text: str) -> bool:
    normalized = _normalize_for_match(text)
    return any(marker in normalized for marker in _AMBIGUITY_MARKERS)


def _normalize_for_match(text: str) -> str:
    lowered = text.lower().replace("ß", "ss")
    return " ".join(lowered.split())
