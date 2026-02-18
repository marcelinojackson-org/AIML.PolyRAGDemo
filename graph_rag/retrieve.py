import json
import yaml
import networkx as nx
import chromadb
from pathlib import Path
from ollama import Client

def load_config(path="config.yaml"):
    p = Path(path)
    if not p.exists():
        p = Path(__file__).parent / "config.yaml"
    with open(p, 'r') as f:
        return yaml.safe_load(f)

def build_graph(artifact_path):
    G = nx.MultiDiGraph()
    if not Path(artifact_path).exists():
        return G
    with open(artifact_path, 'r') as f:
        facts = json.load(f)
    for f in facts:
        G.add_edge(str(f['subject']), str(f['object']), predicate=str(f['predicate']), doc_id=f['doc_id'])
    return G

def retrieve_entities(client, model, query):
    prompt = f"""
    You are an entity extractor. Identify the key concepts or nouns in the question.
    Output ONLY a JSON array of strings.
    QUESTION: {query}
    """
    try:
        response = client.chat(model=model, messages=[{"role": "user", "content": prompt}], format="json")
        data = json.loads(response['message']['content'])
        if isinstance(data, dict):
            for val in data.values():
                if isinstance(val, list): return [str(i) for i in val]
            return []
        return [str(i) for i in data] if isinstance(data, list) else []
    except:
        return []

def search_graph(graph, entities, max_hops=2):
    if not entities:
        return [], []
        
    found_facts = []
    doc_ids = set()
    visited_nodes = set()
    
    # Standardize nodes for matching
    node_map = {n.lower(): n for n in graph.nodes()}
    
    # 1. Start with initial matches
    queue = []
    for entity in entities:
        e_lower = str(entity).lower()
        matches = [node_map[n] for n in node_map if e_lower in n or n in e_lower]
        for m in matches:
            queue.append((m, 0)) # (Node, current_hop)

    # 2. Multi-Hop BFS Traversal
    while queue:
        node, hop = queue.pop(0)
        if node in visited_nodes or hop >= max_hops:
            continue
        visited_nodes.add(node)
        
        # Look at both incoming and outgoing edges (Bidirectional)
        # Check Successors (Out-edges)
        for neighbor in graph.successors(node):
            edge_data = graph.get_edge_data(node, neighbor)
            for idx in edge_data:
                d = edge_data[idx]
                found_facts.append(f"{node} {d['predicate']} {neighbor}")
                doc_ids.add(d['doc_id'])
            if hop + 1 < max_hops:
                queue.append((neighbor, hop + 1))
                
        # Check Predecessors (In-edges)
        for neighbor in graph.predecessors(node):
            edge_data = graph.get_edge_data(neighbor, node)
            for idx in edge_data:
                d = edge_data[idx]
                found_facts.append(f"{neighbor} {d['predicate']} {node}")
                doc_ids.add(d['doc_id'])
            if hop + 1 < max_hops:
                queue.append((neighbor, hop + 1))
    
    return list(set(found_facts)), list(doc_ids)

def vector_fallback(client, collection, query, top_k):
    q_emb = client.embed(model="nomic-embed-text:latest", input=[query])["embeddings"][0]
    res = collection.query(query_embeddings=[q_emb], n_results=top_k)
    docs = res["documents"][0]
    metas = res["metadatas"][0]
    unique_doc_ids = list(set([m["doc_id"] for m in metas]))
    return docs, unique_doc_ids

def retrieve(query, config, graph, collection, client):
    entities = retrieve_entities(client, config['models']['extraction'], query)
    print(f"   [Logic] Extracted Entities: {entities}")
    
    # V1 Upgrade: Use 2-hop bidirectional search
    facts, doc_ids = search_graph(graph, entities, max_hops=config.get("retrieval", {}).get("graph_hops", 2))
    
    mode = "graph"
    if not facts:
        mode = "vector_fallback"
        print("   [Logic] No graph matches. Using vector search...")
        facts, doc_ids = vector_fallback(client, collection, query, config['retrieval']['top_k'])
    else:
        # Sort and cap facts to keep prompt clean
        facts = sorted(facts)[:config["retrieval"]["max_graph_facts"]]
        
    return facts, doc_ids, mode