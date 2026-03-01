# BayyinahAI

BayyinahAI is a Python-based Retrieval-Augmented Generation (RAG) system for structured Islamic legal research. It indexes curated fiqh sources (PDF, text, web archives) and generates citation-grounded analytical responses following traditional usul methodology.

This repository now contains an initial Python project skeleton with:

- `src` package layout (`bayyinah_ai`)
- Agent role interfaces (`ingestion`, `chunking`, `indexing`, `retrieval`, `generation`, `guardrails`)
- Citation-enforced pipeline orchestration
- Metadata domain models with validation
- Local PDF corpus loading for first-source bootstrapping
- Ollama generation adapter for local model inference
- Optional OpenAI generation adapter (API-key based)
- Hybrid retrieval (BM25 + semantic char-trigram similarity + reranking)
- LLM-guided query expansion for retrieval (with rank fusion)
- Metadata-aware retrieval filters (`madhhab`, `topic`, `author`, comparative mode)
- Safety guardrails for high-risk topics and disclaimer enforcement
- Evidence trace mapping (`section -> chunk_ids`) for stronger citation traceability
- Evaluation helpers for retrieval and citation metrics
- Initial pytest suite

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
pytest -q
```

## Run With Ollama

```bash
ollama serve
ollama pull llama3.2
bayyinah-ai "Was sagt die Quelle zu Zweifel und Gewissheit?"
```

## Run With OpenAI

Install the optional dependency and provide your API key via environment variable or CLI flag:

```bash
pip install -e '.[dev,openai]'
export OPENAI_API_KEY='...'
bayyinah-ai --provider openai --openai-model gpt-5-nano "Was sagt die Quelle zu Zweifel und Gewissheit?"
```

Alternatively:

```bash
bayyinah-ai --provider openai --openai-api-key '...' "Frage..."
```

Default behavior:

- Scans `data/sources/raw/pdf` and indexes all `.pdf` files found
- Loads optional sidecar metadata from `your-file.metadata.json`
- Extracts PDF text via `pypdf` if installed, otherwise via `pdftotext`
- Uses LLM-generated query expansion (default) to improve retrieval recall
- Retrieves top chunks (default `top_k=10`) and generates structured output with citations

Useful flags:

```bash
bayyinah-ai "Frage..." --source data/sources/raw/pdf/quran-german.pdf --model llama3.2 --top-k 6
bayyinah-ai "Frage..." --ollama-timeout-seconds 3600
bayyinah-ai "Frage..." --madhhab hanafi --topic ibadat
bayyinah-ai "Frage..." --comparative-mode --topic ibadat
bayyinah-ai "Frage..." --disable-query-expansion
bayyinah-ai "Frage..." --expansion-queries 8
```

Metadata-aware retrieval:

- `--madhhab hanafi`: restrict retrieval to one madhhab
- `--topic ibadat`: filter by `topic_category`
- `--author "Ibn Abidin"`: filter by author metadata
- `--comparative-mode`: ignore madhhab restriction for cross-madhhab comparison
- `--strict-filters`: exclude sources with missing/unknown metadata (by default, unlabeled sources remain eligible)

## Project Structure

```text
src/bayyinah_ai/
  agents.py
  cli.py
  corpus.py
  evaluation.py
  exceptions.py
  guardrails.py
  in_memory.py
  models.py
  ollama.py
  pipeline.py
tests/
  test_corpus.py
  test_evaluation.py
  test_guardrails.py
  test_models.py
  test_ollama.py
  test_pipeline.py
```
