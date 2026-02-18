import time
import json
import chromadb
from ollama import Client
from pathlib import Path

# Import our modular parts from the current directory
from retrieve import load_config, build_graph, retrieve
from generate import generate_answer

def main():
    config = load_config()
    client = Client(host=config["ollama"]["host"])
    
    # 1. Load the Knowledge Graph
    print("Loading Knowledge Graph...")
    artifact_path = Path(config["paths"]["graph_artifact_path"])
    if not artifact_path.is_absolute():
        artifact_path = Path(__file__).parent / artifact_path
        
    if not artifact_path.exists():
        print(f"ERROR: Graph artifact not found at {artifact_path}. Please run 'ingest.py' first.")
        return
        
    G = build_graph(str(artifact_path))
    
    # 2. Setup Vector Fallback Collection
    persist_dir = config["paths"]["chroma_persist_dir"]
    if not Path(persist_dir).is_absolute():
        persist_dir = str(Path(__file__).parent / persist_dir)
        
    chroma_client = chromadb.PersistentClient(path=persist_dir)
    collection = chroma_client.get_or_create_collection(name="graph_rag_fallback")
    
    # 3. Interactive User Loop
    print("\n--- Graph RAG System Active ---")
    print("Type your question (or 'exit' to quit)")
    
    while True:
        try:
            query = input("\nUser: ").strip()
            if not query: continue
            if query.lower() in ["exit", "quit"]: 
                print("Exited.")
                break

            t0 = time.perf_counter()
            
            # Phase 1: Retrieval
            facts, doc_ids, mode = retrieve(query, config, G, collection, client)
            
            # Phase 2: Generation
            answer = generate_answer(client, config["models"]["generation"], query, facts, config)
            
            latency = (time.perf_counter() - t0) * 1000
            
            print(f"\nAI ({mode}): {answer}")
            print(f"Sources: {doc_ids} | Latency: {latency:.2f}ms")
            
        except KeyboardInterrupt:
            print("\nExited.")
            break
        except Exception as e:
            print(f"\nOops, an error occurred: {e}")

if __name__ == "__main__":
    main()