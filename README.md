# BayyinahAI

BayyinahAI is a Python-based Retrieval-Augmented Generation (RAG) system for structured Islamic legal research. It indexes curated fiqh sources (PDF, text, web archives) and generates citation-grounded analytical responses following traditional usul methodology.

This repository now contains an initial Python project skeleton with:

- `src` package layout (`bayyinah_ai`)
- Agent role interfaces (`ingestion`, `chunking`, `indexing`, `retrieval`, `generation`, `guardrails`)
- Citation-enforced pipeline orchestration
- Metadata domain models with validation
- Local PDF corpus loading for first-source bootstrapping
- Ollama generation adapter for local model inference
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

Default behavior:

- Scans `data/sources/raw/pdf` and uses the first `.pdf` file found
- Loads optional sidecar metadata from `your-file.metadata.json`
- Extracts PDF text via `pypdf` if installed, otherwise via `pdftotext`
- Retrieves top chunks and generates structured output with citations

Useful flags:

```bash
bayyinah-ai "Frage..." --source data/sources/raw/pdf/quran-german.pdf --model llama3.2 --top-k 6
bayyinah-ai "Frage..." --ollama-timeout-seconds 3600
```

## Project Structure

```text
src/bayyinah_ai/
  agents.py
  cli.py
  corpus.py
  exceptions.py
  in_memory.py
  models.py
  ollama.py
  pipeline.py
tests/
  test_corpus.py
  test_models.py
  test_ollama.py
  test_pipeline.py
```
