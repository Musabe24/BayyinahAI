"""Command-line entrypoint for running BayyinahAI with local PDF sources and Ollama."""

from __future__ import annotations

import argparse
from pathlib import Path

from .corpus import discover_first_pdf_source, load_pdf_retrieved_chunks
from .in_memory import TokenOverlapRetrievalAgent
from .models import StructuredResearchOutput
from .ollama import OllamaClient, OllamaGenerationAgent
from .pipeline import BayyinahPipeline

DEFAULT_SOURCE_DIR = Path("data/sources/raw/pdf")
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL = "llama3.1:8b"
DEFAULT_OLLAMA_TIMEOUT_SECONDS = 3600.0


def build_ollama_pipeline(
    source_path: Path,
    model: str,
    ollama_url: str,
    ollama_timeout_seconds: float | None,
    confidence_threshold: float,
) -> BayyinahPipeline:
    retrieved_chunks = load_pdf_retrieved_chunks(source_path)
    retrieval_agent = TokenOverlapRetrievalAgent(chunks=retrieved_chunks)
    generation_agent = OllamaGenerationAgent(
        client=OllamaClient(ollama_url, timeout_seconds=ollama_timeout_seconds),
        model=model,
    )

    return BayyinahPipeline(
        retrieval_agent=retrieval_agent,
        generation_agent=generation_agent,
        confidence_threshold=confidence_threshold,
    )


def resolve_source_path(explicit_source: str | None, source_dir: Path) -> Path:
    if explicit_source:
        explicit_path = Path(explicit_source)
        if not explicit_path.is_file():
            raise FileNotFoundError(f"Source file not found: {explicit_path}")
        return explicit_path

    discovered_source = discover_first_pdf_source(source_dir)
    if discovered_source is None:
        raise FileNotFoundError(
            "No PDF source found. Place a file in data/sources/raw/pdf or use --source."
        )

    return discovered_source


def print_structured_output(result: str | StructuredResearchOutput) -> None:
    if isinstance(result, str):
        print(result)
        return

    print("1. Clarification of the Question")
    print(result.clarification_of_question)

    print("\n2. Taswir al-Mas'ala")
    print(result.taswir_al_masala)

    print("\n3. Relevant Usul / Legal Maxims")
    if result.relevant_usul:
        for item in result.relevant_usul:
            print(f"- {item}")
    else:
        print("- Unknown")

    print("\n4. Extracted Evidences")
    if result.extracted_evidences:
        for evidence in result.extracted_evidences:
            citation = evidence.citation()
            print(f"- {evidence.quoted_text}")
            print(f"  ({citation.to_brief()})")
    else:
        print("- Unknown")

    print("\n5. Positions of Scholars / Madhhab Views")
    if result.positions_of_scholars:
        for position in result.positions_of_scholars:
            print(f"- {position}")
    else:
        print("- Unknown")

    print("\n6. Analytical Comparison")
    print(result.analytical_comparison)

    print("\n7. Conditional Practical Implications")
    print(result.conditional_practical_implications)

    print("\n8. Research Disclaimer")
    print(result.research_disclaimer)


def normalize_timeout_seconds(raw_timeout: float) -> float | None:
    if raw_timeout <= 0:
        return None
    return raw_timeout


def main() -> None:
    parser = argparse.ArgumentParser(description="BayyinahAI CLI (PDF + Ollama)")
    parser.add_argument("question", type=str, help="Research question")
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="Path to a specific PDF source. Defaults to first PDF under data/sources/raw/pdf.",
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
        help="Ollama model name, for example llama3.2 or mistral.",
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
        default=5,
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
        default=0.1,
        help="Minimum retrieval score required for evidence to be used.",
    )
    args = parser.parse_args()

    source_path = resolve_source_path(explicit_source=args.source, source_dir=args.source_dir)
    timeout_seconds = normalize_timeout_seconds(args.ollama_timeout_seconds)

    try:
        pipeline = build_ollama_pipeline(
            source_path=source_path,
            model=args.model,
            ollama_url=args.ollama_url,
            ollama_timeout_seconds=timeout_seconds,
            confidence_threshold=args.confidence_threshold,
        )
        result = pipeline.answer(question=args.question, top_k=args.top_k)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        raise SystemExit(f"Error: {exc}") from exc

    print(f"Source: {source_path}")
    print(f"Model: {args.model}\n")
    print_structured_output(result)


if __name__ == "__main__":
    main()
