from __future__ import annotations

from bayyinah_ai.query_expansion import HeuristicQueryExpansionAgent


def test_heuristic_expansion_rewrites_allowed_to_forbidden_in_german() -> None:
    agent = HeuristicQueryExpansionAgent()

    expansions = list(agent.expand("Sind Zinsen erlaubt?", max_queries=6))

    assert "Sind Zinsen verboten?" in expansions
