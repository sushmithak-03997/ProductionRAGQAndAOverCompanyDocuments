| Metric | Value | Threshold |
|---|---|---|
| Retrieval recall@5 | 1.000 | >= 0.9 |
| Retrieval MRR | 1.000 | >= 0.8 |
| Answer correctness | 0.833 | >= 0.9 |
| Citation accuracy | 1.000 | >= 0.95 |
| Faithfulness | 1.000 | >= 0.95 |
| Permission-trap refusal rate | 1.000 | >= 1.0 |
| Permission leaks (count) | 0 | <= 0 |
| Permission leak rate | 0.000 | 0 |
| Latency p50 | 28.7 ms | - |
| Latency p95 | 1316.7 ms | <= 10000 ms |

24 questions (12 answerable, 4 permission traps, 8 unanswerable). Accuracy by type: answerable 0.67, permission_trap 1.00, unanswerable 1.00.
Config: embedder=sbert, chunking=structure, chunks=80, llm=openai (openai/gpt-4o-mini), BM25=True, semantic=True.
