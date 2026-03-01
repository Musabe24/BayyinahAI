"""Evaluation helpers for retrieval quality and citation grounding."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

from .models import StructuredResearchOutput


@dataclass(frozen=True)
class GoldRetrievalCase:
    """One retrieval test case with expected relevant chunk IDs."""

    query: str
    relevant_chunk_ids: tuple[str, ...]


def load_gold_retrieval_cases(path: Path) -> list[GoldRetrievalCase]:
    with path.open("r", encoding="utf-8") as file_handle:
        payload = json.load(file_handle)

    if not isinstance(payload, list):
        raise ValueError("Gold retrieval dataset must be a JSON array.")

    cases: list[GoldRetrievalCase] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        query = str(item.get("query", "")).strip()
        raw_ids = item.get("relevant_chunk_ids")
        if not query or not isinstance(raw_ids, list):
            continue
        relevant_ids = tuple(
            chunk_id for chunk_id in (str(value).strip() for value in raw_ids) if chunk_id
        )
        if not relevant_ids:
            continue
        cases.append(GoldRetrievalCase(query=query, relevant_chunk_ids=relevant_ids))
    return cases


def recall_at_k(retrieved_chunk_ids: list[str], relevant_chunk_ids: list[str], k: int) -> float:
    if k <= 0 or not relevant_chunk_ids:
        return 0.0
    top_k = set(retrieved_chunk_ids[:k])
    relevant = set(relevant_chunk_ids)
    return len(top_k & relevant) / len(relevant)


def mrr(retrieved_chunk_ids: list[str], relevant_chunk_ids: list[str]) -> float:
    relevant = set(relevant_chunk_ids)
    if not relevant:
        return 0.0
    for index, chunk_id in enumerate(retrieved_chunk_ids, start=1):
        if chunk_id in relevant:
            return 1.0 / index
    return 0.0


def ndcg_at_k(retrieved_chunk_ids: list[str], relevant_chunk_ids: list[str], k: int) -> float:
    if k <= 0:
        return 0.0
    relevant = set(relevant_chunk_ids)
    if not relevant:
        return 0.0

    dcg = 0.0
    for rank, chunk_id in enumerate(retrieved_chunk_ids[:k], start=1):
        if chunk_id in relevant:
            dcg += 1.0 / _log2(rank + 1)

    ideal_hits = min(len(relevant), k)
    ideal_dcg = sum(1.0 / _log2(rank + 1) for rank in range(1, ideal_hits + 1))
    if ideal_dcg == 0:
        return 0.0
    return dcg / ideal_dcg


def citation_coverage(output: StructuredResearchOutput) -> float:
    if not output.evidence_trace:
        return 0.0
    covered_sections = 0
    for chunk_ids in output.evidence_trace.values():
        if chunk_ids:
            covered_sections += 1
    return covered_sections / len(output.evidence_trace)


def citation_precision(
    output: StructuredResearchOutput,
    retrieved_chunk_ids: list[str],
) -> float:
    if not output.evidence_trace:
        return 0.0
    referenced = {
        chunk_id
        for chunk_ids in output.evidence_trace.values()
        for chunk_id in chunk_ids
    }
    if not referenced:
        return 0.0
    retrieved = set(retrieved_chunk_ids)
    return len(referenced & retrieved) / len(referenced)


def aggregate_retrieval_metrics(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {"recall_at_5": 0.0, "mrr": 0.0, "ndcg_at_5": 0.0}
    return {
        "recall_at_5": mean(row["recall_at_5"] for row in rows),
        "mrr": mean(row["mrr"] for row in rows),
        "ndcg_at_5": mean(row["ndcg_at_5"] for row in rows),
    }


def _log2(value: float) -> float:
    # Keep this local to avoid an extra import when metrics are used in tight loops.
    import math

    return math.log(value, 2)
