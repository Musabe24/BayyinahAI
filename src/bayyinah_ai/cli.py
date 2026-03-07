"""Command-line entrypoint for running BayyinahAI with local PDF sources and an LLM provider."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from .corpus import discover_pdf_sources, load_pdf_retrieved_chunks
from .guardrails import KeywordSafetyGuardrailsAgent
from .in_memory import HybridRetrievalAgent
from .language import LANGUAGE_ARABIC, LANGUAGE_GERMAN, detect_language, unknown_token
from .models import RetrievalFilters, StructuredResearchOutput
from .ollama import OllamaClient, OllamaGenerationAgent, OllamaQueryExpansionAgent
from .pipeline import BayyinahPipeline
from .query_expansion import CombinedQueryExpansionAgent, HeuristicQueryExpansionAgent

DEFAULT_SOURCE_DIR = Path("data/sources/raw/pdf")
DEFAULT_PROVIDER = "ollama"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL = "gemma3:4b"
DEFAULT_OLLAMA_TIMEOUT_SECONDS = 3600.0
DEFAULT_OPENAI_MODEL = "gpt-5-nano"
DEFAULT_OPENAI_QUERY_EXPANSION_MODEL = "gpt-5-mini"
DEFAULT_TOP_K = 10


def build_ollama_pipeline(
    source_paths: Sequence[Path],
    model: str,
    ollama_url: str,
    ollama_timeout_seconds: float | None,
    enable_query_expansion: bool,
    expansion_queries: int,
    confidence_threshold: float,
) -> BayyinahPipeline:
    retrieved_chunks = []
    for source_path in source_paths:
        retrieved_chunks.extend(load_pdf_retrieved_chunks(source_path))
    retrieval_agent = HybridRetrievalAgent(chunks=retrieved_chunks)
    ollama_client = OllamaClient(ollama_url, timeout_seconds=ollama_timeout_seconds)
    generation_agent = OllamaGenerationAgent(
        client=ollama_client,
        model=model,
    )
    query_expansion_agent = None
    if enable_query_expansion:
        llm_expander = OllamaQueryExpansionAgent(client=ollama_client, model=model)
        query_expansion_agent = CombinedQueryExpansionAgent(
            agents=[HeuristicQueryExpansionAgent(), llm_expander]
        )
    guardrails_agent = KeywordSafetyGuardrailsAgent()

    return BayyinahPipeline(
        retrieval_agent=retrieval_agent,
        generation_agent=generation_agent,
        safety_guardrails_agent=guardrails_agent,
        query_expansion_agent=query_expansion_agent,
        expansion_max_queries=expansion_queries,
        confidence_threshold=confidence_threshold,
    )


def build_openai_pipeline(
    source_paths: Sequence[Path],
    model: str,
    api_key: str | None,
    base_url: str | None,
    enable_query_expansion: bool,
    expansion_queries: int,
    confidence_threshold: float,
) -> BayyinahPipeline:
    from .openai_provider import (
        OpenAIClient,
        OpenAIGenerationAgent,
        OpenAIQueryExpansionAgent,
    )

    retrieved_chunks = []
    for source_path in source_paths:
        retrieved_chunks.extend(load_pdf_retrieved_chunks(source_path))
    retrieval_agent = HybridRetrievalAgent(chunks=retrieved_chunks)

    openai_client = OpenAIClient(api_key=api_key, base_url=base_url)
    generation_agent = OpenAIGenerationAgent(client=openai_client, model=model)
    query_expansion_agent = None
    if enable_query_expansion:
        llm_expander = OpenAIQueryExpansionAgent(
            client=openai_client,
            model=DEFAULT_OPENAI_QUERY_EXPANSION_MODEL,
        )
        query_expansion_agent = CombinedQueryExpansionAgent(
            agents=[HeuristicQueryExpansionAgent(), llm_expander]
        )

    guardrails_agent = KeywordSafetyGuardrailsAgent()
    return BayyinahPipeline(
        retrieval_agent=retrieval_agent,
        generation_agent=generation_agent,
        safety_guardrails_agent=guardrails_agent,
        query_expansion_agent=query_expansion_agent,
        expansion_max_queries=expansion_queries,
        confidence_threshold=confidence_threshold,
    )


def resolve_source_paths(explicit_source: str | None, source_dir: Path) -> list[Path]:
    if explicit_source:
        explicit_path = Path(explicit_source)
        if explicit_path.is_file():
            return [explicit_path]
        if explicit_path.is_dir():
            discovered_sources = discover_pdf_sources(explicit_path)
            if discovered_sources:
                return discovered_sources
            raise FileNotFoundError(
                f"No PDF source found under directory: {explicit_path}"
            )
        raise FileNotFoundError(f"Source path not found: {explicit_path}")

    discovered_sources = discover_pdf_sources(source_dir)
    if not discovered_sources:
        raise FileNotFoundError(
            "No PDF source found. Place files in data/sources/raw/pdf or use --source."
        )

    return discovered_sources


def print_structured_output(result: str | StructuredResearchOutput, language: str) -> None:
    if isinstance(result, str):
        _safe_print(result)
        return

    labels = _cli_section_labels(language)
    unknown_text = unknown_token(language)

    _safe_print(labels["clarification"])
    _safe_print(result.clarification_of_question)

    _safe_print(f"\n{labels['taswir']}")
    _safe_print(result.taswir_al_masala)

    _safe_print(f"\n{labels['usul']}")
    if result.relevant_usul:
        for item in result.relevant_usul:
            _safe_print(f"- {item}")
    else:
        _safe_print(f"- {unknown_text}")

    _safe_print(f"\n{labels['evidences']}")
    if result.extracted_evidences:
        for evidence in result.extracted_evidences:
            citation = evidence.citation()
            _safe_print(f"- {evidence.quoted_text}")
            _safe_print(f"  ({citation.to_brief()})")
    else:
        _safe_print(f"- {unknown_text}")

    _safe_print(f"\n{labels['positions']}")
    if result.positions_of_scholars:
        for position in result.positions_of_scholars:
            _safe_print(f"- {position}")
    else:
        _safe_print(f"- {unknown_text}")

    _safe_print(f"\n{labels['comparison']}")
    _safe_print(result.analytical_comparison)

    _safe_print(f"\n{labels['implications']}")
    _safe_print(result.conditional_practical_implications)

    _safe_print(f"\n{labels['disclaimer']}")
    _safe_print(result.research_disclaimer)


def _cli_section_labels(language: str) -> dict[str, str]:
    if language == LANGUAGE_GERMAN:
        return {
            "clarification": "1. Klaerung der Frage",
            "taswir": "2. Taswir al-Mas'ala",
            "usul": "3. Relevante Usul / Rechtsmaximen",
            "evidences": "4. Extrahierte Evidenzen",
            "positions": "5. Positionen von Gelehrten / Madhhab-Ansichten",
            "comparison": "6. Analytischer Vergleich",
            "implications": "7. Bedingte praktische Implikationen",
            "disclaimer": "8. Forschungs-Disclaimer",
        }
    if language == LANGUAGE_ARABIC:
        return {
            "clarification": "1. توضيح السؤال",
            "taswir": "2. تصوير المسألة",
            "usul": "3. الأصول/القواعد ذات الصلة",
            "evidences": "4. الأدلة المستخرجة",
            "positions": "5. أقوال العلماء / آراء المذاهب",
            "comparison": "6. مقارنة تحليلية",
            "implications": "7. آثار عملية مشروطة",
            "disclaimer": "8. تنبيه البحث",
        }
    return {
        "clarification": "1. Clarification of the Question",
        "taswir": "2. Taswir al-Mas'ala",
        "usul": "3. Relevant Usul / Legal Maxims",
        "evidences": "4. Extracted Evidences",
        "positions": "5. Positions of Scholars / Madhhab Views",
        "comparison": "6. Analytical Comparison",
        "implications": "7. Conditional Practical Implications",
        "disclaimer": "8. Research Disclaimer",
    }


def _safe_print(text: str) -> None:
    encoding = sys.stdout.encoding or "utf-8"
    safe_text = text.encode(encoding, errors="replace").decode(encoding, errors="replace")
    print(safe_text)


def normalize_timeout_seconds(raw_timeout: float) -> float | None:
    if raw_timeout <= 0:
        return None
    return raw_timeout


def main() -> None:
    parser = argparse.ArgumentParser(description="BayyinahAI CLI (PDF + Ollama/OpenAI)")
    parser.add_argument("question", type=str, help="Research question")
    parser.add_argument(
        "--provider",
        type=str,
        choices=("ollama", "openai"),
        default=DEFAULT_PROVIDER,
        help="LLM provider backend used for generation (and query expansion).",
    )
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help=(
            "Path to a specific PDF source or a directory containing PDF sources. "
            "Defaults to all PDFs under data/sources/raw/pdf."
        ),
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=DEFAULT_SOURCE_DIR,
        help="Directory scanned for PDF sources when --source is not provided.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_OLLAMA_MODEL,
        help="Ollama model name (used when --provider=ollama).",
    )
    parser.add_argument(
        "--openai-model",
        type=str,
        default=DEFAULT_OPENAI_MODEL,
        help="OpenAI model name (used when --provider=openai).",
    )
    parser.add_argument(
        "--openai-api-key",
        type=str,
        default=None,
        help="OpenAI API key (alternatively set OPENAI_API_KEY).",
    )
    parser.add_argument(
        "--openai-base-url",
        type=str,
        default=None,
        help="Override OpenAI base URL (useful for proxies/self-hosted gateways).",
    )
    parser.add_argument(
        "--ollama-url",
        type=str,
        default=DEFAULT_OLLAMA_URL,
        help="Base URL of Ollama API.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help="Maximum number of retrieved chunks passed to generation.",
    )
    parser.add_argument(
        "--ollama-timeout-seconds",
        type=float,
        default=DEFAULT_OLLAMA_TIMEOUT_SECONDS,
        help=(
            "HTTP timeout for Ollama requests in seconds. "
            "Set to 0 or negative to disable timeout."
        ),
    )
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.25,
        help="Minimum retrieval score required for evidence to be used.",
    )
    parser.add_argument(
        "--disable-query-expansion",
        action="store_true",
        help="Disable LLM-generated retrieval query expansion.",
    )
    parser.add_argument(
        "--expansion-queries",
        type=int,
        default=6,
        help="Maximum number of generated query expansions.",
    )
    parser.add_argument(
        "--madhhab",
        type=str,
        default=None,
        help="Restrict retrieval to one madhhab. Ignored in comparative mode.",
    )
    parser.add_argument(
        "--topic",
        type=str,
        default=None,
        help="Restrict retrieval by topic_category metadata.",
    )
    parser.add_argument(
        "--author",
        type=str,
        default=None,
        help="Restrict retrieval to one author metadata value.",
    )
    parser.add_argument(
        "--comparative-mode",
        action="store_true",
        help="Enable comparative retrieval across madhahib.",
    )
    parser.add_argument(
        "--strict-filters",
        action="store_true",
        help=(
            "Apply metadata filters strictly (exclude sources with missing/unknown metadata). "
            "By default, unlabeled sources remain eligible so filters do not suppress "
            "the Qur'an or other broadly applicable sources."
        ),
    )
    args = parser.parse_args()

    source_paths = resolve_source_paths(explicit_source=args.source, source_dir=args.source_dir)
    timeout_seconds = normalize_timeout_seconds(args.ollama_timeout_seconds)

    try:
        if args.provider == "openai":
            pipeline = build_openai_pipeline(
                source_paths=source_paths,
                model=args.openai_model,
                api_key=args.openai_api_key,
                base_url=args.openai_base_url,
                enable_query_expansion=not args.disable_query_expansion,
                expansion_queries=args.expansion_queries,
                confidence_threshold=args.confidence_threshold,
            )
            model_name = args.openai_model
        else:
            pipeline = build_ollama_pipeline(
                source_paths=source_paths,
                model=args.model,
                ollama_url=args.ollama_url,
                ollama_timeout_seconds=timeout_seconds,
                enable_query_expansion=not args.disable_query_expansion,
                expansion_queries=args.expansion_queries,
                confidence_threshold=args.confidence_threshold,
            )
            model_name = args.model
        filters = RetrievalFilters(
            madhhab=args.madhhab,
            topic_category=args.topic,
            author=args.author,
            comparative_mode=args.comparative_mode,
            strict_metadata=args.strict_filters,
        )
        result = pipeline.answer(question=args.question, top_k=args.top_k, filters=filters)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        raise SystemExit(f"Error: {exc}") from exc

    language = detect_language(args.question)
    if language == LANGUAGE_GERMAN:
        sources_label = "Indexierte Quellen"
        provider_label = "Provider"
        model_label = "Modell"
    elif language == LANGUAGE_ARABIC:
        sources_label = "المصادر المفهرسة"
        provider_label = "المزوّد"
        model_label = "النموذج"
    else:
        sources_label = "Sources indexed"
        provider_label = "Provider"
        model_label = "Model"

    _safe_print(f"{sources_label}: {len(source_paths)}")
    for source_path in source_paths:
        _safe_print(f"- {source_path}")
    _safe_print(f"{provider_label}: {args.provider}")
    _safe_print(f"{model_label}: {model_name}\n")
    print_structured_output(result, language=language)


if __name__ == "__main__":
    main()
