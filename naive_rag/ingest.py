from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import chromadb
import yaml
from ollama import Client


def _resolve_path(path_value: str, base_dir: Path) -> Path:
    p = Path(path_value).expanduser()
    if p.is_absolute():
        return p
    return (base_dir / p).resolve()


def _load_docs_jsonl(docs_path: Path) -> list[dict[str, str]]:
    docs: list[dict[str, str]] = []
    with docs_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            row = json.loads(line)
            text = row.get("text") or row.get("content") or row.get("document")
            if not text:
                raise ValueError(f"Missing text/content/document in {docs_path}:{line_no}")

            doc_id = str(row.get("doc_id") or row.get("id") or f"doc-{line_no}")
            docs.append({"doc_id": doc_id, "text": text})

    if not docs:
        raise ValueError(f"No docs found in {docs_path}")
    return docs


def _chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> list[tuple[int, int, int, str]]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

    chunks: list[tuple[int, int, int, str]] = []
    start = 0
    chunk_idx = 0
    n = len(text)

    while start < n:
        end = min(start + chunk_size, n)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append((chunk_idx, start, end, chunk))
            chunk_idx += 1

        if end == n:
            break
        start = end - chunk_overlap

    return chunks


def _read_embeddings(response: Any) -> list[list[float]]:
    if isinstance(response, dict):
        raw = response.get("embeddings")
        if raw is None:
            raw = response.get("embedding")
    else:
        raw = getattr(response, "embeddings", None)
        if raw is None:
            raw = getattr(response, "embedding", None)

    if raw is None:
        raise RuntimeError("Ollama embed response missing embedding data")

    if isinstance(raw, list) and raw and isinstance(raw[0], (int, float)):
        return [[float(v) for v in raw]]

    if isinstance(raw, list) and raw and isinstance(raw[0], list):
        return [[float(v) for v in row] for row in raw]

    raise RuntimeError("Unexpected embedding shape from Ollama response")


def _embed_batch(client: Client, model: str, texts: list[str]) -> list[list[float]]:
    response = client.embed(model=model, input=texts)
    embeddings = _read_embeddings(response)

    # Fallback for any model/client mismatch in batch behavior
    if len(embeddings) != len(texts):
        out: list[list[float]] = []
        for text in texts:
            single = client.embed(model=model, input=text)
            out.append(_read_embeddings(single)[0])
        return out

    return embeddings


def build_or_load_index(
    config: dict[str, Any],
    *,
    rebuild: bool = False,
    config_dir: Path | None = None,
):
    config_dir = config_dir or Path.cwd()

    paths = config["paths"]
    models = config["models"]
    chunking = config["chunking"]
    ollama_cfg = config["ollama"]

    docs_path = _resolve_path(paths["docs_path"], config_dir)
    persist_dir = _resolve_path(paths["chroma_persist_dir"], config_dir)
    persist_dir.mkdir(parents=True, exist_ok=True)

    collection_name = (
        config.get("vector_store", {}).get("collection_name")
        or f'{config.get("project", {}).get("name", "naive_rag")}_chunks'
    )

    chroma_client = chromadb.PersistentClient(path=str(persist_dir))

    if rebuild:
        try:
            chroma_client.delete_collection(collection_name)
        except Exception:
            pass

    collection = chroma_client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    if not rebuild and collection.count() > 0:
        print(f"[ingest] Reusing existing collection '{collection_name}' ({collection.count()} chunks)")
        return collection

    docs = _load_docs_jsonl(docs_path)
    ollama_client = Client(host=ollama_cfg["host"])

    chunk_size = int(chunking["chunk_size"])
    chunk_overlap = int(chunking["chunk_overlap"])
    embedding_model = str(models["embedding"])
    batch_size = int(config.get("ingest", {}).get("batch_size", 32))

    rows: list[dict[str, Any]] = []
    for doc in docs:
        doc_id = doc["doc_id"]
        for chunk_idx, start, end, chunk_text in _chunk_text(doc["text"], chunk_size, chunk_overlap):
            raw_id = f"{doc_id}:{chunk_idx}:{start}:{end}"
            chunk_id = hashlib.sha1(raw_id.encode("utf-8")).hexdigest()
            rows.append(
                {
                    "id": chunk_id,
                    "text": chunk_text,
                    "metadata": {
                        "doc_id": doc_id,
                        "chunk_index": chunk_idx,
                        "start_char": start,
                        "end_char": end,
                    },
                }
            )

    if not rows:
        raise ValueError("No chunks generated from docs")

    print(f"[ingest] docs={len(docs)} chunks={len(rows)} model={embedding_model}")

    for i in range(0, len(rows), batch_size):
        batch = rows[i : i + batch_size]
        texts = [r["text"] for r in batch]
        embeddings = _embed_batch(ollama_client, embedding_model, texts)

        collection.add(
            ids=[r["id"] for r in batch],
            documents=texts,
            metadatas=[r["metadata"] for r in batch],
            embeddings=embeddings,
        )
        print(f"[ingest] indexed {min(i + batch_size, len(rows))}/{len(rows)} chunks")

    print(f"[ingest] done. collection='{collection_name}' total={collection.count()}")
    return collection


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build/load Chroma index for Naive RAG")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--rebuild", action="store_true", help="Recreate the Chroma collection")
    args = parser.parse_args()

    config_path = Path(args.config).expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    build_or_load_index(cfg, rebuild=args.rebuild, config_dir=config_path.parent)
