# Naive RAG Complete Breakdown

Sure! Here’s a markdown-style summary:
	1.	Load documents: Read your source text.
	2.	Chunk documents: Split text into overlapping chunks.
	3.	Embed chunks: Convert chunks into vectors using the embedding model.
	4.	Store vectors: Save these vectors in a vector database.
	5.	Embed query: Convert your question into a vector.
	6.	Retrieve top-k: Find the most similar chunks to your query.
	7.	LLM prompt: Feed the question and top chunks to the LLM.
	8.	Generate answer: LLM creates a final response based on context.

Why RAG works: We retrieve the most relevant chunks (retrieval) and let the LLM generate an answer (generation). Keep embedding consistent for both chunks and queries. Tweak chunk size, top-k, and temperature for best results.

## Purpose
This document is a full technical handoff of what was implemented and debugged for the first `naive_rag` baseline in `polyrag-demo`.

Use this file as context for another AI assistant (including voice assistants) so you can ask detailed follow-up questions about each step.

## Project Context
- Repo root: `/Users/marc/dev/opensource/AIML/AIML.PolyRAGDemo`
- Naive RAG folder: `naive_rag/`
- Runtime stack: Python + `uv` + local Ollama + ChromaDB + Jupyter Notebook
- Embedding model: `nomic-embed-text:latest`
- Generation model: `llama3.1:8b`

## Final Baseline Output
- Report path: `reports/naive_v0.json`
- Metrics:
  - `correctness`: `0.3527`
  - `retrieval_hit_at_k`: `0.9`
  - `faithfulness`: `1.0`
  - `latency_ms`: `920.88`
  - `cost_usd`: `0.0`

## Main Config (`naive_rag/config.yaml`)
```yaml
project:
  name: naive_rag
  run_name: naive_v0

paths:
  docs_path: ../data/v1/docs.jsonl
  eval_path: ../eval/v1/questions.jsonl
  report_path: ../reports/naive_v0.json
  chroma_persist_dir: ./.chroma

models:
  embedding: nomic-embed-text:latest
  generation: llama3.1:8b

ollama:
  host: http://localhost:11434
  temperature: 0.0
  max_tokens: 512

chunking:
  chunk_size: 700
  chunk_overlap: 120

retrieval:
  top_k: 4

evaluation:
  cost_usd: 0.0
```

## Data and Eval Files
- Docs: `data/v1/docs.jsonl`
- Eval questions: `eval/v1/questions.jsonl`

Both are JSONL (one JSON object per line).

## Notebook Execution Map
Notebook used: `naive_rag/notebooks/naive_rag.ipynb`

### Cell 01 - Env Check
Purpose: verify notebook kernel is using the intended Python environment.

Code summary:
- `import sys`
- `print(sys.executable)`

Expected output:
- `/Users/marc/dev/opensource/AIML/AIML.PolyRAGDemo/naive_rag/.venv/bin/python`

### Cell 02 - Config Load
Purpose: load and inspect `config.yaml` and ensure path logic is correct.

Important variables:
- `project_dir`
- `config_path`
- `config`
- `naive_dir`

Behavior:
- Opens YAML config.
- Prints `models` and `paths` sections.

### Cell 03 - Docs Load
Purpose: load documents from JSONL into Python list `docs`.

Important behavior:
- Computes `docs_path` from `config["paths"]["docs_path"]`.
- Validates file exists and file size.
- Reads lines, strips blanks, parses JSON.

Output checks:
- `doc count`
- first row keys (`doc_id`, `title`, `text`)
- first text preview

### Cell 04 - Chunking
Purpose: convert each doc text into chunks for indexing.

Defined function:
- `chunk_text(text, chunk_size, chunk_overlap)`

Function behavior:
1. Validates parameters (`chunk_size > 0`, `0 <= overlap < chunk_size`).
2. Sliding-window chunking over characters.
3. Returns list of tuples:
   - `(chunk_index, start_char, end_char, chunk_text)`

Data produced:
- `all_chunks`: list of dicts with `doc_id`, `chunk_index`, `start`, `end`, `text`

Observed run:
- `docs: 10`
- `total chunks: 10`

### Cell 05 - Build Embeddings + Chroma Index
Purpose: embed chunks with Ollama and store vectors in Chroma.

Libraries used:
- `chromadb`
- `from ollama import Client`

Important variables:
- `ollama_host`
- `embed_model`
- `persist_dir`
- `collection_name = "naive_rag_chunks"`

Flow:
1. Create `Client(host=ollama_host)`.
2. Open persistent Chroma DB at `.chroma`.
3. Delete existing collection (try/except) for clean rerun.
4. Recreate collection with cosine distance.
5. Build arrays:
   - `texts`
   - `ids`
   - `metadatas`
6. Call Ollama embedding endpoint:
   - `emb = client.embed(model=embed_model, input=texts)`
7. Normalize embeddings payload.
8. `collection.add(...)` with ids, docs, metadata, embeddings.

Observed run:
- `num texts: 10`
- `num embeddings: 10`
- `embedding dim: 768`
- `collection count: 10`

### Cell 06 - Retrieve Top-K
Purpose: retrieval sanity check on one query.

Flow:
1. Embed query via `client.embed`.
2. Run vector query:
   - `collection.query(query_embeddings=[q_vector], n_results=top_k)`
3. Print ranked results with doc IDs and distances.

Observed sample query:
- Query: `What are the core steps in naive RAG?`
- Top result: `doc_001` (correct)

### Cell 07 - Generate Answer
Purpose: build grounded prompt from retrieved chunks and generate final answer.

Flow:
1. Build context blocks from retrieval output.
2. Build prompt with strict grounding instruction:
   - "Use only the context."
   - "If missing, say I don't know."
3. Call generation endpoint:
   - `client.chat(model=gen_model, messages=[...], options={...})`
4. Extract assistant text into `answer`.

Observed answer quality:
- Correctly listed naive RAG core steps.

### Cell 08 - Full Eval + Save Baseline
Purpose: run all eval questions end-to-end and persist final baseline report.

Helper functions defined:
- `norm(s: str) -> list[str]`
- `token_f1(pred: str, gold: str) -> float`
- `hit_at_k(retrieved_doc_ids, gold_doc_ids) -> float`

Per-question loop behavior:
1. Embed question.
2. Retrieve top-k chunks.
3. Build context prompt.
4. Generate predicted answer.
5. Measure latency.
6. Compute per-question:
   - `retrieval_hit`
   - `correctness_f1`

Aggregate behavior:
- Average correctness, hit@k, latency.
- Faithfulness proxy:
  - `1.0` if retrieval hit exists.
  - if no hit, answer must contain `I don't know`.

Final save:
- writes JSON report to `reports/naive_v0.json`

## Functions and Variables You Should Understand

### Core functions from notebook
- `chunk_text(...)`: chunking logic.
- `norm(...)`: text normalization for scoring.
- `token_f1(...)`: overlap-based correctness metric.
- `hit_at_k(...)`: retrieval success against gold docs.

### Core objects
- `client` (`ollama.Client`): embedding + generation API calls.
- `chroma` (`chromadb.PersistentClient`): local vector store manager.
- `collection`: vector index for chunk retrieval.
- `docs`: loaded source docs.
- `all_chunks`: chunked records for indexing.

## Troubleshooting History (What Broke and Why)

1. `ModuleNotFoundError: yaml`
- Cause: kernel env mismatch / missing dependency in active env.
- Fix: install dependencies and ensure notebook uses `naive_rag/.venv`.

2. Kernel kept switching to `/Users/marc/dev/opensource/.venv/bin/python`
- Cause: VS Code default workspace interpreter override.
- Fixes applied:
  - pinned interpreter in `.vscode/settings.json`
  - registered kernelspec (`polyrag-naive`)
  - reselected env and reloaded window

3. `uv sync` failed with missing `src/naive_rag/__init__.py`
- Cause: package scaffold removed while `pyproject.toml` still references package build.
- Fix: recreated minimal package stub:
  - `naive_rag/src/naive_rag/__init__.py`

4. `FileNotFoundError` for docs path
- Cause: docs were initially saved at repo root instead of `data/v1/`.
- Fix: moved files to:
  - `data/v1/docs.jsonl`
  - `eval/v1/questions.jsonl`

## Current State Snapshot
- Notebook-first baseline works end-to-end.
- Data, retrieval, generation, evaluation, and report export are all completed.
- Baseline report is frozen and can now be compared against future variants.

## Suggested Next Experiment (Retrieval Tuning Only)
Keep model and prompt fixed. Sweep only retrieval parameters:
- `top_k`: `3`, `4`, `6`
- `chunk_size`: `400`, `700`, `1000`
- `chunk_overlap`: fixed (`120`) for first sweep

Goal:
- improve `correctness` while preserving/raising `retrieval_hit_at_k` and keeping latency reasonable.

## Questions You Can Ask Another AI Using This File
- "Explain `chunk_text` line by line with examples of overlap."
- "Why can retrieval_hit be high while correctness is low?"
- "How does `token_f1` behave on paraphrased answers?"
- "What are weaknesses of the faithfulness proxy used here?"
- "How should I redesign eval for stricter factuality scoring?"
- "How do I refactor this notebook into modular Python files without changing behavior?"

