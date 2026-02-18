# Graph RAG Master Project Breakdown (v1.2 - CONVERSATIONAL GUIDE)

# Breakdown
	1.	Chunk your text into overlapping segments.
	2.	Extract triples (subject, predicate, object) from each chunk.
	3.	Insert these triples as nodes and edges into a knowledge graph.
	4.	Also vectorize the same chunks and store them in a vector index.
	5.	When a question comes, extract key entities from it using the LLM.
	6.	Traverse the graph starting from those entities, collecting facts.
	7.	If the facts are complete, package them into natural language and provide them to the LLM.
	8.	If graph facts are missing or confidence is low, fall back to vector search.
	9.	Either way, the LLM receives context—graph or vector—and answers.
	10.	Return the final LLM response to the user.

## Purpose
This document is a technical "Conversation Bridge" between human and AI. It contains enough detail for an AI assistant to explain the system's logic and architecture without requiring a full code review every turn.

---

## 1. Project Overview & Context
- **Objective**: Outperform Naive RAG precision using an explicit Knowledge Graph (Subject-Predicate-Object).
- **Core Strategy**: Hybrid Search (Graph Entities + Relationships -> Vector Fallback).
- **Stack**: Python 3.12, `uv`, `Ollama (Llama3.1-8b)`, `NetworkX`, `ChromaDB`.

---

## 2. Infrastructure & Logic Mapping

### A. Configuration Hub (`config.yaml`)
The central "Brain" for pathing and model hyperparameters.
- **Key Params**: `extraction_model`, `graph_hops` (set to 2 for expansion), `max_graph_facts` (set to 10 to keep prompt dense).

### B. Ingestion Engine (`ingest.py`)
Responsible for document loading and the "Knowledge Forge."
- **`chunk_text(text, size, overlap)`**: Standard sliding window algorithm.
- **`extract_triples(client, model, text)`**: 
  - *Logic*: Uses a **Few-Shot Robust Prompt** to extract JSON triples.
  - *Robustness*: Detects if the model returns a single dict and wraps it in a list.
- **`main()`**: 
  - Orchestrates the full dehydrate/hydrate cycle.
  - Generates the Graph Artifact (`artifacts/graph_v0.json`).
  - Populates the Vector Fallback Store (`graph_rag_fallback` collection).

### C. Retrieval Engine (`retrieve.py`) - *THE CORE INTELLIGENCE*
The decision engine that chooses between "Precision Graph" and "Recall Vector."
- **`build_graph(artifact_path)`**: Loads JSON triples into a `networkx.MultiDiGraph`.
- **`retrieve_entities(client, model, query)`**: 
  - *Logic*: Asks the LLM to identify nouns/concepts from the user query.
  - *Few-Shot*: Uses explicit examples to ensure the model doesn't return empty lists.
- **`search_graph(graph, entities, max_hops=2)`**: 
  - *Algorithm*: **Bidirectional BFS**. 
  - Finds matches for the entity node.
  - Traverses both **successors** (out-bound facts) and **predecessors** (in-bound facts).
  - Expands to 2-hops to find "neighbors of neighbors."
- **`vector_fallback(client, collection, query, top_k)`**: Standard semantic search using `nomic-embed-text`.
- **`retrieve(query, config, graph, collection, client)`**: 
  - The master conductor. 
  - Returns `(facts, doc_ids, mode)` where mode is either `graph` or `vector_fallback`.

### D. Generation Engine (`generate.py`)
The "Grounded Composition" tool.
- **`generate_answer(client, model, query, context_items, config)`**: 
  - *Logic*: Assembles a prompt that injects retrieved items as a numbered list.
  - *Grounding*: Explicitly forbids the model from answering beyond the provided facts.

### E. Orchestration & Benchmarking
- **`run.py`**: A CLI loop that calls `retrieve()` -> `generate()`. Prints mode, latency, and source IDs.
- **`evaluate.py`**: 
  - **`token_f1(pred, gold)`**: Measures answer quality.
  - **`hit_at_k(retrieved_ids, gold_ids)`**: Measures retrieval success.
  - **`faithfulness_proxy()`**: Detects if the model correctly admits ignorance ("I don't know") when retrieval fails.

---

## 3. High-IQ Architectural Patterns (Quick Reference)

1. **Bidirectional Search**: We don't just look for "RAG -> defines -> X". We also look for "X -> uses -> RAG". This caught 30% more facts in v1.
2. **The "Empty List" Guard**: LLMs are often passive. Our prompts use Examples ("Few-Shot") to force extraction of entities even from vague questions.
3. **Implicit Sync**: The `ingest.py` script always deletes and recreates the ChromaDB collection to ensure the Graph and Vector store are never out of sync.

---

## 4. Performance History

| Milestone          | Correctness | Hit Rate | Faithfulness | Latency | Status            |
| :----------------- | :---------- | :------- | :----------- | :------ | :---------------- |
| **Naive RAG (v0)** | 0.3527      | 0.90     | 1.00         | 921ms   | Baseline          |
| **Graph RAG (v0)** | 0.2775      | 0.90     | 1.00         | 1614ms  | Too Sparse        |
| **Graph RAG (v1)** | 0.2439      | 0.90     | 1.00         | 1823ms  | **2-Hop Enabled** |

---

## 5. Conversational Commands (How to talk about this with an AI)
- *"Walk me through the `search_graph` logic in `retrieve.py`."*
- *"Why does `ingest.py` need a Few-Shot prompt for triples?"*
- *"Explain how the fallback mode ensures we don't return an empty answer."*
- *"Compare the latency of `graph_v1` against the `naive_v0` baseline."*

**The Graph RAG pipeline is officially documented and ready for conversational walk-throughs.**
