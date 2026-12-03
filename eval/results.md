# Evaluation results

Embedder: `hashing`, 30 queries, k=5

| System | Recall@5 | Hit@1 | Wrong-eligibility ↓ | Language match |
|---|---|---|---|---|
| Semantic search only | 98% | 77% | 43% | 100% |
| Hybrid (semantic + keywords) | 100% | 92% | 43% | 100% |
| Hybrid + eligibility filter (final) | 100% | 96% | 0% | 100% |
