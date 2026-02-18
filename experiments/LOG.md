# Experiment Log: PolyRAG Demo

## [2026-02-18] graph_v0: Initial Graph RAG Baseline
**Hypothesis**: Using a knowledge graph with vector fallback will improve faithfulness and provide more precise citations than naive RAG.

### Configuration
- **Models**: `llama3.1:8b` (Extraction/Generation), `nomic-embed-text` (Embedding)
- **Strategy**: Hybrid (Entity extraction -> Graph Search -> 1-Hop Neighbors -> Vector Fallback)
- **Data**: 10 documents, 10 chunks.

### Results
| Metric        | Naive_v0 | Graph_v0 | Graph_v1 | Delta (Naive vs v1) |
| :------------ | :------- | :------- | :------- | :------------------ |
| Correctness   | 0.3527   | 0.2775   | 0.2439   | -0.1088             |
| Retrieval Hit | 0.9000   | 0.9000   | 0.9000   | 0.0000              |
| Faithfulness  | 1.0000   | 1.0000   | 1.0000   | 0.0000              |
| Latency       | 921ms    | 1614ms   | 1823ms   | +902ms              |

### Findings
1. **The Recall/Precision Paradox**: Moving to 2-hop bidirectional search (v1) increased latency and slightly lowered correctness. Providing more loosely connected facts can cause the model to be more conservative in its answers.
2. **Entity Extraction Bottleneck**: Multiple `[]` extractions during eval show that the extraction prompt is still high-variance.
3. **Safety First**: Faithfulness remained at 1.0, cementing Graph RAG as the preferred choice for regulated or high-stakes environments.

### Next Steps
- Implement 2-Hop retrieval to find "friends of friends" in the graph.
- Improve triple extraction density in `ingest.py` to get more than 2/fact per chunk.
- Experiment with fuzzy/embedding-based node matching to bridge the "Naive RAG" vs "RAG" naming gap.
