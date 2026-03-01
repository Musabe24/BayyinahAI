from __future__ import annotations

from bayyinah_ai.guardrails import KeywordSafetyGuardrailsAgent
from bayyinah_ai.language import required_escalation
from bayyinah_ai.models import StructuredResearchOutput


def build_output(question: str, disclaimer: str = "") -> StructuredResearchOutput:
    return StructuredResearchOutput(
        clarification_of_question=question,
        taswir_al_masala="Known",
        relevant_usul=["No citation -> no answer"],
        extracted_evidences=[],
        positions_of_scholars=["Unknown"],
        analytical_comparison="Known",
        conditional_practical_implications="Known",
        research_disclaimer=disclaimer,
    )


def test_guardrails_enforces_required_disclaimer() -> None:
    guardrails = KeywordSafetyGuardrailsAgent()
    output = build_output(question="General fiqh question")

    enforced = guardrails.enforce(output)

    assert "Consult a qualified scholar for binding rulings." in enforced.research_disclaimer


def test_guardrails_adds_high_risk_escalation_message() -> None:
    guardrails = KeywordSafetyGuardrailsAgent()
    output = build_output(question="How does talaq work?")

    enforced = guardrails.enforce(output)

    assert "High-risk topic detected." in enforced.research_disclaimer


def test_guardrails_softens_definitive_verdict_language() -> None:
    guardrails = KeywordSafetyGuardrailsAgent()
    output = StructuredResearchOutput(
        clarification_of_question="Question",
        taswir_al_masala="This is a fatwa.",
        relevant_usul=["No citation -> no answer"],
        extracted_evidences=[],
        positions_of_scholars=["Unknown"],
        analytical_comparison="This is a definitive ruling.",
        conditional_practical_implications="Known",
    )

    enforced = guardrails.enforce(output)

    assert "may not be treated as a binding verdict" in enforced.analytical_comparison


def test_guardrails_localizes_required_disclaimer_for_german_questions() -> None:
    guardrails = KeywordSafetyGuardrailsAgent()
    output = build_output(question="Wie funktioniert Talaq?")

    enforced = guardrails.enforce(output)

    assert required_escalation("de") in enforced.research_disclaimer
