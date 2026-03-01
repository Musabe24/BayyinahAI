"""Safety and hallucination guardrails for BayyinahAI outputs."""

from __future__ import annotations

from dataclasses import replace

from .agents import SafetyGuardrailsAgent
from .language import (
    default_disclaimer,
    detect_language,
    high_risk_escalation,
    output_matches_language,
    required_escalation,
    uncertainty_suffix,
    unknown_token,
)
from .models import StructuredResearchOutput
from .text_normalization import normalize_for_match

_HIGH_RISK_KEYWORDS = {
    "divorce",
    "talaq",
    "inheritance",
    "mirath",
    "hudud",
    "criminal law",
    "abortion",
    "medical harm",
    "marriage",
    "nikah",
    "khul",
    "scheidung",
    "erbe",
    "erbrecht",
    "strafrecht",
    "abtreibung",
    "heirat",
}
_DEFINITIVE_MARKERS = (
    "this is a fatwa",
    "binding ruling",
    "definitive ruling",
    "final ruling",
    "dies ist eine fatwa",
    "verbindliches urteil",
    "endgueltiges urteil",
)
_CONSENSUS_CLAIM_TOKENS = (
    "ijma",
    "konsens",
    "consensus",
    "unanimous",
    "ueberein",
    "einig",
)
_SCHOLARSHIP_CLAIM_TOKENS = _CONSENSUS_CLAIM_TOKENS + (
    "gelehrt",
    "gelehrten",
    "madhhab",
    "hanafi",
    "maliki",
    "shafii",
    "schafi",
    "hanbali",
)


class KeywordSafetyGuardrailsAgent(SafetyGuardrailsAgent):
    """Keyword-based guardrail enforcement for high-risk fiqh topics."""

    def enforce(self, output: StructuredResearchOutput) -> StructuredResearchOutput:
        language = detect_language(
            " ".join(
                [
                    output.clarification_of_question,
                    output.taswir_al_masala,
                    output.analytical_comparison,
                    output.conditional_practical_implications,
                    output.research_disclaimer,
                ]
            )
        )
        required_escalation_text = required_escalation(language)
        risk_escalation_text = high_risk_escalation(language)
        uncertainty_suffix_text = uncertainty_suffix(language)
        unknown_text = unknown_token(language)

        normalized_text = self._normalize(
            " ".join(
                [
                    output.clarification_of_question,
                    output.taswir_al_masala,
                    output.analytical_comparison,
                    output.conditional_practical_implications,
                    output.research_disclaimer,
                ]
            )
        )

        disclaimer = output.research_disclaimer.strip()
        if disclaimer and not output_matches_language(disclaimer, language):
            disclaimer = default_disclaimer(language)
        if required_escalation_text.lower() not in self._normalize(disclaimer):
            disclaimer = (
                f"{disclaimer} {required_escalation_text}".strip()
                if disclaimer
                else required_escalation_text
            )

        if self._contains_high_risk_topic(normalized_text):
            if risk_escalation_text.lower() not in self._normalize(disclaimer):
                disclaimer = f"{disclaimer} {risk_escalation_text}".strip()

        analytical_comparison = output.analytical_comparison
        if self._contains_definitive_language(normalized_text):
            if uncertainty_suffix_text.strip() not in analytical_comparison:
                analytical_comparison = f"{analytical_comparison}{uncertainty_suffix_text}"

        positions_of_scholars = self._strip_unsupported_scholarly_claims(
            output=output,
            unknown_text=unknown_text,
        )

        return replace(
            output,
            positions_of_scholars=positions_of_scholars,
            analytical_comparison=analytical_comparison,
            research_disclaimer=disclaimer,
        )

    def _contains_high_risk_topic(self, normalized_text: str) -> bool:
        return any(keyword in normalized_text for keyword in _HIGH_RISK_KEYWORDS)

    def _contains_definitive_language(self, normalized_text: str) -> bool:
        return any(marker in normalized_text for marker in _DEFINITIVE_MARKERS)

    def _normalize(self, text: str) -> str:
        return " ".join(text.lower().split())

    def _strip_unsupported_scholarly_claims(
        self,
        output: StructuredResearchOutput,
        unknown_text: str,
    ) -> list[str]:
        positions = list(output.positions_of_scholars or [])
        if not positions or not output.extracted_evidences:
            return positions or [unknown_text]

        evidence_text = normalize_for_match(
            " ".join(chunk.quoted_text for chunk in output.extracted_evidences)
        )
        evidence_tokens = set(evidence_text.split())
        evidence_has_scholarship = bool(evidence_tokens & set(_SCHOLARSHIP_CLAIM_TOKENS))

        cleaned: list[str] = []
        for position in positions:
            position_tokens = set(normalize_for_match(position).split())
            has_scholarly_claim = bool(position_tokens & set(_SCHOLARSHIP_CLAIM_TOKENS))
            if has_scholarly_claim and not evidence_has_scholarship:
                cleaned.append(unknown_text)
            else:
                cleaned.append(position)

        return cleaned or [unknown_text]
