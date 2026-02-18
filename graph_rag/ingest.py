import json
import yaml
import time
import chromadb
from pathlib import Path
from ollama import Client

def load_config(path="config.yaml"):
    p = Path(path)
    if not p.exists():
        p = Path(__file__).parent / "config.yaml"
    with open(p, 'r') as f:
        return yaml.safe_load(f)

def chunk_text(text, size, overlap):
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        chunks.append(text[start:end])
        if end == len(text): break
        start = end - overlap
    return chunks

def extract_triples(client, model, text):
    prompt = f"""
    Extract a list of (subject, predicate, object) triples from the text below.
    
    Output a JSON ARRAY of objects.
    Example: [{{ "subject": "A", "predicate": "B", "object": "C" }}]
    
    TEXT: 
    "{text}"
    """
    try:
        response = client.chat(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            format="json",
            options={"temperature": 0}
        )
        data = json.loads(response['message']['content'])
        if isinstance(data, dict):
            if "subject" in data: return [data]
            for val in data.values():
                if isinstance(val, list): return val
        return data if isinstance(data, list) else []
    except:
        return []

def main():
    config = load_config()
    client = Client(host=config['ollama']['host'])
    
    # --- PHASE 1: LOAD DOCS ---
    docs_path = Path(config['paths']['docs_path'])
    if not docs_path.exists():
        # Handle relative pathing from project root
        docs_path = Path(__file__).parent / config['paths']['docs_path']

    docs = []
    with open(docs_path, 'r') as f:
        for line in f:
            if line.strip(): docs.append(json.loads(line))
        
    print(f"Ingesting {len(docs)} documents...")

    # --- PHASE 2: TRIPLE EXTRACTION ---
    all_facts = []
    all_chunks = []
    
    for i, doc in enumerate(docs):
        print(f"[{i+1}/{len(docs)}] Extracting Graph Facts: {doc['doc_id']}...")
        chunks = chunk_text(doc['text'], config['chunking']['chunk_size'], config['chunking']['chunk_overlap'])
        
        for c_idx, chunk in enumerate(chunks):
            # Save chunk for vector index
            all_chunks.append({"text": chunk, "id": f"{doc['doc_id']}_{c_idx}", "doc_id": doc['doc_id']})
            
            # Extract triples
            facts = extract_triples(client, config['models']['extraction'], chunk)
            for f in facts:
                if isinstance(f, dict) and f.get('subject') and f.get('object'):
                    f['doc_id'] = doc['doc_id']
                    all_facts.append(f)
                    
    # Save Graph Artifact
    artifact_path = Path(config['paths']['graph_artifact_path'])
    if not artifact_path.is_absolute():
        artifact_path = Path(__file__).parent / artifact_path
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    with open(artifact_path, 'w') as f:
        json.dump(all_facts, f, indent=2)

    # --- PHASE 3: VECTOR FALLBACK ---
    print(f"Building Vector Fallback Store...")
    persist_dir = config["paths"]["chroma_persist_dir"]
    if not Path(persist_dir).is_absolute():
        persist_dir = str(Path(__file__).parent / persist_dir)
        
    chroma_client = chromadb.PersistentClient(path=persist_dir)
    try:
        chroma_client.delete_collection(name="graph_rag_fallback")
    except:
        pass
        
    collection = chroma_client.get_or_create_collection(name="graph_rag_fallback")
    
    texts = [c["text"] for c in all_chunks]
    ids = [c["id"] for c in all_chunks]
    metadatas = [{"doc_id": c["doc_id"]} for c in all_chunks]
    
    emb_res = client.embed(model=config["models"]["embedding"], input=texts)
    collection.add(ids=ids, documents=texts, metadatas=metadatas, embeddings=emb_res["embeddings"])
        
    print(f"--- SUCCESS ---")
    print(f"Graph Facts: {len(all_facts)}")
    print(f"Vector Chunks: {len(all_chunks)}")

if __name__ == "__main__":
    main()