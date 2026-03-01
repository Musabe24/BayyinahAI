from __future__ import annotations

from bayyinah_ai.evaluation import (
    aggregate_retrieval_metrics,
    citation_coverage,
    citation_precision,
    mrr,
    ndcg_at_k,
    recall_at_k,
)
from bayyinah_ai.models import StructuredResearchOutput


def test_recall_at_k() -> None:
    assert recall_at_k(["a", "b", "c"], ["c", "d"], k=3) == 0.5


def test_mrr() -> None:
    assert mrr(["a", "b", "c"], ["c"]) == 1.0 / 3.0


def test_ndcg_at_k() -> None:
    score = ndcg_at_k(["a", "b", "c"], ["b"], k=3)
    assert 0.0 < score <= 1.0


def test_citation_metrics() -> None:
    output = StructuredResearchOutput(
        clarification_of_question="Question",
        taswir_al_masala="Framed",
        relevant_usul=["No citation -> no answer"],
        extracted_evidences=[],
        positions_of_scholars=["Unknown"],
        analytical_comparison="Compared",
        conditional_practical_implications="Conditional",
        evidence_trace={
            "taswir_al_masala": ["chunk-1"],
            "analytical_comparison": ["chunk-2"],
        },
    )

    assert citation_coverage(output) == 1.0
    assert citation_precision(output, ["chunk-1", "chunk-9"]) == 0.5


def test_aggregate_metrics() -> None:
    summary = aggregate_retrieval_metrics(
        [
            {"recall_at_5": 0.5, "mrr": 0.5, "ndcg_at_5": 0.5},
            {"recall_at_5": 1.0, "mrr": 1.0, "ndcg_at_5": 1.0},
        ]
    )
    assert summary["recall_at_5"] == 0.75
    assert summary["mrr"] == 0.75
    assert summary["ndcg_at_5"] == 0.75
