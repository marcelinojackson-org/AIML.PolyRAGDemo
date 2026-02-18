import json
import yaml
import time
import re
from pathlib import Path
from ollama import Client
import chromadb

# Import our modular parts
from retrieve import load_config, build_graph, retrieve
from generate import generate_answer

def norm(s: str) -> list[str]:
    s = s.lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return [t for t in s.split() if t]

def token_f1(pred: str, gold: str) -> float:
    p = norm(pred)
    g = norm(gold)
    if not p or not g:
        return 0.0
    p_set, g_set = set(p), set(g)
    inter = len(p_set & g_set)
    if inter == 0:
        return 0.0
    precision = inter / len(p_set)
    recall = inter / len(g_set)
    return 2 * precision * recall / (precision + recall)

def hit_at_k(retrieved_doc_ids, gold_doc_ids) -> float:
    return 1.0 if set(retrieved_doc_ids) & set(gold_doc_ids) else 0.0

def main():
    config = load_config()
    client = Client(host=config["ollama"]["host"])
    G = build_graph(config["paths"]["graph_artifact_path"])
    
    # Resolve persist dir similarly to run.py
    persist_dir = config["paths"]["chroma_persist_dir"]
    if not Path(persist_dir).is_absolute():
        persist_dir = str(Path(__file__).parent / persist_dir)
        
    chroma_client = chromadb.PersistentClient(path=persist_dir)
    collection = chroma_client.get_or_create_collection(name="graph_rag_fallback")
    
    # Load eval questions
    eval_path = Path(config["paths"]["eval_path"])
    if not eval_path.is_absolute():
        eval_path = Path(__file__).parent / eval_path
        
    questions = []
    with open(eval_path, "r") as f:
        for line in f:
            if line.strip(): questions.append(json.loads(line))
            
    results = []
    print(f"Starting Evaluation on {len(questions)} questions...")
    
    for q in questions:
        print(f"Evaluating QID: {q['qid']}...", end="\r")
        t0 = time.perf_counter()
        
        # 1. Retrieve
        facts, doc_ids, mode = retrieve(q["question"], config, G, collection, client)
        
        # 2. Generate
        answer = generate_answer(client, config["models"]["generation"], q["question"], facts, config)
        
        latency = (time.perf_counter() - t0) * 1000
        
        results.append({
            "qid": q["qid"],
            "question": q["question"],
            "gold_answer": q["answer"],
            "pred_answer": answer,
            "gold_doc_ids": q["gold_doc_ids"],
            "retrieved_doc_ids": doc_ids,
            "retrieval_hit": hit_at_k(doc_ids, q["gold_doc_ids"]),
            "correctness_f1": token_f1(answer, q["answer"]),
            "latency_ms": latency,
            "retrieval_mode": mode
        })

    # Aggregate Metrics
    avg_correctness = sum(r["correctness_f1"] for r in results) / len(results)
    avg_hit = sum(r["retrieval_hit"] for r in results) / len(results)
    avg_latency = sum(r["latency_ms"] for r in results) / len(results)
    
    # Simple faithfulness proxy (same as naive)
    faithfulness_flags = []
    for r in results:
        pred = r["pred_answer"].lower()
        if r["retrieval_hit"] == 1.0:
            faithfulness_flags.append(1.0)
        else:
            faithfulness_flags.append(1.0 if "i don't know" in pred else 0.0)
    avg_faithfulness = sum(faithfulness_flags) / len(faithfulness_flags)
    
    report = {
        "run_name": config["project"]["run_name"],
        "metrics": {
            "correctness": round(avg_correctness, 4),
            "retrieval_hit_at_k": round(avg_hit, 4),
            "faithfulness": round(avg_faithfulness, 4),
            "latency_ms": round(avg_latency, 2),
            "cost_usd": 0.0
        },
        "counts": {
            "num_questions": len(results),
            "num_facts_in_graph": G.number_of_edges()
        },
        "per_question": results
    }
    
    # Save Report
    report_path = Path(config["paths"]["report_path"])
    if not report_path.is_absolute():
        report_path = Path(__file__).parent / report_path
    report_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
        
    print(f"\n--- EVALUATION COMPLETE ---")
    print(f"Report saved to: {report_path}")
    print(f"Metrics: {report['metrics']}")

if __name__ == "__main__":
    main()
