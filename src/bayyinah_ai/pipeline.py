"""Core retrieval-first orchestration for BayyinahAI."""

from __future__ import annotations

import re
from collections.abc import Sequence

from .agents import (
    GenerationAgent,
    QueryExpansionAgent,
    RetrievalAgent,
    SafetyGuardrailsAgent,
)
from .exceptions import CitationEnforcementError, OutputSchemaValidationError
from .language import (
    default_disclaimer,
    detect_language,
    insufficient_evidence_message,
    no_citation_no_answer,
    no_evidence_message,
    unknown_token,
)
from .models import RetrievalFilters, RetrievedChunk, StructuredResearchOutput

NO_EVIDENCE_MESSAGE = "No relevant evidence found in the indexed corpus."
INSUFFICIENT_EVIDENCE_MESSAGE = "Insufficient evidence within indexed sources."
_CHUNK_ID_PATTERN = re.compile(r"\bchunk[-_][a-z0-9-]+\b", re.IGNORECASE)
_NON_REFERENCE_CHUNK_TOKENS = {"chunk-id", "chunk-ids", "chunk_id", "chunk_ids"}
_RRF_K = 20
_ORIGINAL_QUERY_WEIGHT = 1.0
_EXPANSION_QUERY_WEIGHT = 0.7
_DEFAULT_TOP_K = 10
_DEFAULT_GENERATION_EVIDENCE_LIMIT = 6


class BayyinahPipeline:
    """Coordinates retrieval and generation with citation enforcement."""

    def __init__(
        self,
        retrieval_agent: RetrievalAgent,
        generation_agent: GenerationAgent,
        safety_guardrails_agent: SafetyGuardrailsAgent | None = None,
        query_expansion_agent: QueryExpansionAgent | None = None,
        expansion_max_queries: int = 6,
        confidence_threshold: float = 0.35,
        min_evidence_count: int = 4,
        generation_evidence_limit: int = _DEFAULT_GENERATION_EVIDENCE_LIMIT,
    ) -> None:
        self._retrieval_agent = retrieval_agent
        self._generation_agent = generation_agent
        self._safety_guardrails_agent = safety_guardrails_agent
        self._query_expansion_agent = query_expansion_agent
        self._expansion_max_queries = max(expansion_max_queries, 0)
        self._confidence_threshold = confidence_threshold
        self._min_evidence_count = max(min_evidence_count, 1)
        self._generation_evidence_limit = max(generation_evidence_limit, 1)

    def answer(
        self,
        question: str,
        top_k: int = _DEFAULT_TOP_K,
        filters: RetrievalFilters | None = None,
    ) -> StructuredResearchOutput | str:
        language = detect_language(question)
        retrieved = self._retrieve_with_optional_query_expansion(
            question=question,
            top_k=top_k,
            filters=filters,
        )
        relevant_evidence = self._filter_relevant_chunks(retrieved)

        if not relevant_evidence:
            return no_evidence_message(language)

        generation_evidence = self._limit_generation_evidence(relevant_evidence)
        output = self._generation_agent.generate(question=question, evidences=generation_evidence)
        output = self._inject_default_evidence_trace(output=output, retrieved=generation_evidence)
        output = self._enforce_minimum_schema(output=output, question=question, language=language)
        try:
            output.validate_schema()
        except OutputSchemaValidationError:
            return insufficient_evidence_message(language)

        if not output.has_citations():
            return insufficient_evidence_message(language)

        try:
            self._enforce_traceability(output=output, retrieved=generation_evidence)
            self._enforce_grounded_chunk_references(output=output, retrieved=generation_evidence)
        except CitationEnforcementError:
            return insufficient_evidence_message(language)

        if self._safety_guardrails_agent is not None:
            output = self._safety_guardrails_agent.enforce(output)
        return output

    def _retrieve_with_optional_query_expansion(
        self,
        question: str,
        top_k: int,
        filters: RetrievalFilters | None,
    ) -> list[RetrievedChunk]:
        cleaned_question = question.strip()
        if not cleaned_question:
            return []

        original_ranking = list(
            self._retrieval_agent.retrieve(
                question=cleaned_question,
                top_k=top_k,
                filters=filters,
            )
        )
        if not self._should_expand_query(original_ranking):
            return original_ranking

        search_plan = self._build_search_plan(cleaned_question)
        if len(search_plan) <= 1:
            return original_ranking

        weighted_rankings: list[tuple[Sequence[RetrievedChunk], float]] = [
            (original_ranking, _ORIGINAL_QUERY_WEIGHT)
        ]
        for search_query, query_weight in search_plan[1:]:
            ranking = self._retrieval_agent.retrieve(
                question=search_query,
                top_k=top_k,
                filters=filters,
            )
            weighted_rankings.append((ranking, query_weight))

        return self._fuse_rankings(weighted_rankings=weighted_rankings, top_k=top_k)

    def _build_search_plan(self, cleaned_question: str) -> list[tuple[str, float]]:
        if not cleaned_question:
            return []

        search_plan: list[tuple[str, float]] = [(cleaned_question, _ORIGINAL_QUERY_WEIGHT)]
        if self._query_expansion_agent is None or self._expansion_max_queries <= 0:
            return search_plan

        try:
            generated_queries = self._query_expansion_agent.expand(
                question=cleaned_question,
                max_queries=self._expansion_max_queries,
            )
        except Exception:
            return search_plan

        seen = {cleaned_question.lower()}
        for raw_query in generated_queries:
            candidate = raw_query.strip()
            if not candidate:
                continue
            normalized = candidate.lower()
            if normalized in seen:
                continue
            seen.add(normalized)
            search_plan.append((candidate, _EXPANSION_QUERY_WEIGHT))
        return search_plan

    def _should_expand_query(self, ranking: Sequence[RetrievedChunk]) -> bool:
        if not ranking:
            return True

        return not any(chunk.score >= self._confidence_threshold for chunk in ranking)

    def _fuse_rankings(
        self,
        weighted_rankings: Sequence[tuple[Sequence[RetrievedChunk], float]],
        top_k: int,
    ) -> list[RetrievedChunk]:
        if top_k <= 0:
            return []

        aggregate_by_chunk_id: dict[str, dict[str, float | RetrievedChunk]] = {}
        for ranking, query_weight in weighted_rankings:
            effective_weight = max(query_weight, 0.0)
            if effective_weight == 0.0:
                continue
            for rank, chunk in enumerate(ranking, start=1):
                chunk_id = chunk.evidence.chunk_id
                rank_bonus = effective_weight / (rank + _RRF_K)
                weighted_raw_score = chunk.score * effective_weight
                aggregate = aggregate_by_chunk_id.get(chunk_id)
                if aggregate is None:
                    aggregate_by_chunk_id[chunk_id] = {
                        "item": chunk,
                        "max_raw_score": weighted_raw_score,
                        "rank_bonus": rank_bonus,
                    }
                    continue

                aggregate["rank_bonus"] = float(aggregate["rank_bonus"]) + rank_bonus
                if weighted_raw_score > float(aggregate["max_raw_score"]):
                    aggregate["item"] = chunk
                    aggregate["max_raw_score"] = weighted_raw_score

        fused: list[RetrievedChunk] = []
        for aggregate in aggregate_by_chunk_id.values():
            item = aggregate["item"]
            if not isinstance(item, RetrievedChunk):
                continue
            fused_score = float(aggregate["max_raw_score"]) + float(aggregate["rank_bonus"])
            fused.append(RetrievedChunk(evidence=item.evidence, score=fused_score))

        fused.sort(key=lambda item: item.score, reverse=True)
        return fused[:top_k]

    def _filter_relevant_chunks(
        self,
        retrieved: Sequence[RetrievedChunk],
    ) -> list[RetrievedChunk]:
        if not retrieved:
            return []

        above_threshold = [chunk for chunk in retrieved if chunk.score >= self._confidence_threshold]
        if len(above_threshold) >= self._min_evidence_count:
            return above_threshold

        # Avoid returning "no evidence" just because scores are low. If retrieval returned
        # something, keep at least a small evidence pack so generation can still ground on it.
        selected: list[RetrievedChunk] = []
        selected.extend(above_threshold)
        seen_ids = {chunk.evidence.chunk_id for chunk in selected}
        for chunk in retrieved:
            if len(selected) >= self._min_evidence_count:
                break
            if chunk.evidence.chunk_id in seen_ids:
                continue
            selected.append(chunk)
            seen_ids.add(chunk.evidence.chunk_id)

        return selected

    def _limit_generation_evidence(
        self,
        retrieved: Sequence[RetrievedChunk],
    ) -> list[RetrievedChunk]:
        return list(retrieved[: self._generation_evidence_limit])

    def _enforce_traceability(
        self,
        output: StructuredResearchOutput,
        retrieved: Sequence[RetrievedChunk],
    ) -> None:
        retrieved_ids = {chunk.evidence.chunk_id for chunk in retrieved}
        output_ids = {chunk.chunk_id for chunk in output.extracted_evidences}

        unknown_ids = output_ids - retrieved_ids
        if unknown_ids:
            joined = ", ".join(sorted(unknown_ids))
            raise CitationEnforcementError(
                f"Output contains evidence chunks that were not retrieved: {joined}"
            )

        trace_ids = {
            chunk_id
            for chunk_ids in output.evidence_trace.values()
            for chunk_id in chunk_ids
        }
        unknown_trace_ids = trace_ids - retrieved_ids
        if unknown_trace_ids:
            joined = ", ".join(sorted(unknown_trace_ids))
            raise CitationEnforcementError(
                f"Output evidence_trace contains unknown chunk IDs: {joined}"
            )

    def _enforce_grounded_chunk_references(
        self,
        output: StructuredResearchOutput,
        retrieved: Sequence[RetrievedChunk],
    ) -> None:
        retrieved_ids = {chunk.evidence.chunk_id.lower() for chunk in retrieved}
        combined_fields = " ".join(
            [
                output.taswir_al_masala,
                output.analytical_comparison,
                output.conditional_practical_implications,
                " ".join(output.positions_of_scholars),
                " ".join(output.relevant_usul),
            ]
        )
        referenced_ids = {
            match.group(0).lower()
            for match in _CHUNK_ID_PATTERN.finditer(combined_fields)
            if match.group(0).lower() not in _NON_REFERENCE_CHUNK_TOKENS
        }
        unknown_references = referenced_ids - retrieved_ids
        if unknown_references:
            joined = ", ".join(sorted(unknown_references))
            raise CitationEnforcementError(
                f"Output references non-retrieved chunk IDs in analysis text: {joined}"
            )

    def _inject_default_evidence_trace(
        self,
        output: StructuredResearchOutput,
        retrieved: Sequence[RetrievedChunk],
    ) -> StructuredResearchOutput:
        if output.evidence_trace:
            return output

        retrieved_ids = [chunk.evidence.chunk_id for chunk in retrieved]
        return StructuredResearchOutput(
            clarification_of_question=output.clarification_of_question,
            taswir_al_masala=output.taswir_al_masala,
            relevant_usul=output.relevant_usul,
            extracted_evidences=output.extracted_evidences,
            positions_of_scholars=output.positions_of_scholars,
            analytical_comparison=output.analytical_comparison,
            conditional_practical_implications=output.conditional_practical_implications,
            evidence_trace={
                "taswir_al_masala": retrieved_ids,
                "relevant_usul": retrieved_ids,
                "positions_of_scholars": retrieved_ids,
                "analytical_comparison": retrieved_ids,
                "conditional_practical_implications": retrieved_ids,
            },
            research_disclaimer=output.research_disclaimer,
        )

    def _enforce_minimum_schema(
        self,
        *,
        output: StructuredResearchOutput,
        question: str,
        language: str,
    ) -> StructuredResearchOutput:
        """Fill missing required fields with explicit placeholders.

        Some LLM backends produce syntactically valid JSON but omit required list fields
        (empty lists) or return empty strings. Failing closed on those cases causes
        false "insufficient evidence" even when retrieval succeeded.
        """

        unknown_text = unknown_token(language)

        clarification = output.clarification_of_question.strip() or question.strip() or unknown_text
        taswir = output.taswir_al_masala.strip() or unknown_text
        analytical = output.analytical_comparison.strip() or unknown_text
        conditional = output.conditional_practical_implications.strip() or unknown_text
        disclaimer = output.research_disclaimer.strip() or default_disclaimer(language)

        relevant_usul = [item.strip() for item in output.relevant_usul if item and item.strip()]
        if not relevant_usul:
            relevant_usul = [no_citation_no_answer(language)]

        positions = [
            item.strip()
            for item in output.positions_of_scholars
            if item and item.strip()
        ]
        if not positions:
            positions = [unknown_text]

        if (
            clarification == output.clarification_of_question
            and taswir == output.taswir_al_masala
            and analytical == output.analytical_comparison
            and conditional == output.conditional_practical_implications
            and disclaimer == output.research_disclaimer
            and relevant_usul == output.relevant_usul
            and positions == output.positions_of_scholars
        ):
            return output

        return StructuredResearchOutput(
            clarification_of_question=clarification,
            taswir_al_masala=taswir,
            relevant_usul=relevant_usul,
            extracted_evidences=output.extracted_evidences,
            positions_of_scholars=positions,
            analytical_comparison=analytical,
            conditional_practical_implications=conditional,
            evidence_trace=output.evidence_trace,
            research_disclaimer=disclaimer,
        )
