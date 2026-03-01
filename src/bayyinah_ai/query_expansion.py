"""Query expansion helpers.

This module intentionally adds a small heuristic layer to improve recall on
common question types even when the LLM expander is weak or overly anchored.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

from .agents import QueryExpansionAgent
from .text_normalization import normalize_for_match


class HeuristicQueryExpansionAgent(QueryExpansionAgent):
    """Deterministic expansions for high-recall retrieval.

    This project prefers LLM-driven expansion, but a small deterministic layer helps
    when the expander is unavailable or overly literal (especially for short
    yes/no questions).

    The heuristic layer MUST remain retrieval-only:
    - It must not answer the question.
    - It must not inject uncited claims.
    - It may rewrite the query into a semantically equivalent retrieval form.
    """

    def expand(self, question: str, max_queries: int = 6) -> Sequence[str]:
        cleaned = str(question or "").strip()
        if not cleaned or max_queries <= 0:
            return []

        normalized = normalize_for_match(cleaned)
        expansions: list[str] = []

        expansions.extend(_expand_allowed_forbidden(cleaned, normalized))

        return _dedupe_preserve_order(expansions)[:max_queries]


class CombinedQueryExpansionAgent(QueryExpansionAgent):
    """Merge results from multiple expansion agents."""

    def __init__(self, agents: Iterable[QueryExpansionAgent]) -> None:
        self._agents = [agent for agent in agents if agent is not None]

    def expand(self, question: str, max_queries: int = 6) -> Sequence[str]:
        if max_queries <= 0 or not self._agents:
            return []

        merged: list[str] = []
        for agent in self._agents:
            try:
                merged.extend(agent.expand(question=question, max_queries=max_queries))
            except Exception:
                continue

        return _dedupe_preserve_order(merged)[:max_queries]


def _dedupe_preserve_order(items: Sequence[str]) -> list[str]:
    deduped: list[str] = []
    seen: set[str] = set()
    for item in items:
        cleaned = str(item).strip()
        if not cleaned:
            continue
        normalized = normalize_for_match(cleaned)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        deduped.append(cleaned)
    return deduped


def _expand_allowed_forbidden(question: str, normalized: str) -> list[str]:
    """Expand common "allowed/forbidden" question forms to improve recall."""

    expansions: list[str] = []
    if "erlaub" in normalized:
        replaced = _replace_first(question, replacements={"erlaubt": "verboten"})
        if replaced and normalize_for_match(replaced) != normalized:
            expansions.append(replaced)
        expansions.append("verboten")
    if "allowed" in normalized:
        replaced = _replace_first(question, replacements={"allowed": "forbidden"})
        if replaced and normalize_for_match(replaced) != normalized:
            expansions.append(replaced)
        expansions.append("forbidden")
        expansions.append("prohibited")
    if "verbot" in normalized or "haram" in normalized:
        expansions.append("erlaubt")
        expansions.append("allowed")
    return expansions


def _replace_first(text: str, replacements: dict[str, str]) -> str | None:
    """Replace the first matching token (case-insensitive) for query rewriting."""

    for source, target in replacements.items():
        match = re.search(rf"\b{re.escape(source)}\b", text, flags=re.IGNORECASE)
        if not match:
            continue
        start, end = match.span()
        return f"{text[:start]}{target}{text[end:]}"
    return None
