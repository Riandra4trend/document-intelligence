# Evaluation results

Generated 2026-10-29 18:09 UTC by `docintel eval` · document: Kirana_Logistics_Annual_Report_2025.pdf · 20 questions  
Answer model: `n/a` · retrieval: `hybrid`, top-6 plus table siblings and errata · runs per arm: 1 · embeddings: `BAAI/bge-small-en-v1.5` · reranker: `Xenova/ms-marco-MiniLM-L-6-v2`

## 1. Ingestion coverage

Is the evidence each question needs present, whole, in at least one extracted chunk? No model call involved; a miss here means no later stage could have answered correctly.

| Profile | prose | table | chart | infographic | diagram | scanned | conflict | calculation | partial | multi_hop | unanswerable | **All** |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| text | 2/2 | 2/2 | 0/3 | 0/1 | 0/1 | 0/1 | 2/2 | 1/1 | 2/2 | 1/1 | 1/2 | **11/18** |
| ocr | 2/2 | 2/2 | 3/3 | 1/1 | 1/1 | 1/1 | 2/2 | 1/1 | 2/2 | 1/1 | 2/2 | **18/18** |

## 2. Retrieval

Evidence is matched at chunk level (the right page with the wrong passage earns nothing). Hit@k: a chunk holding evidence is among the top k. MRR: reciprocal rank of the first such chunk. Context recall: share of all evidence groups in what the model sees (top-6 plus table siblings and errata). *Paraphrased* rows ask the same questions in an analyst's own words, avoiding the report's vocabulary.

| Profile | Questions | Mode | Hit@1 | Hit@3 | Hit@6 | Hit@10 | MRR | Context recall | p50 latency | Missing from context |
|---|---|---|---|---|---|---|---|---|---|---|
| text | original | bm25 | 0.39 | 0.56 | 0.56 | 0.61 | 0.47 | 0.61 | 0 ms | q08, q09, q10, q11, q12, q13, q19 |
| text | original | dense | 0.44 | 0.50 | 0.50 | 0.61 | 0.49 | 0.56 | 27 ms | q08, q09, q10, q11, q12, q13, q18, q19 |
| text | original | hybrid | 0.39 | 0.56 | 0.56 | 0.61 | 0.48 | 0.58 | 47 ms | q08, q09, q10, q11, q12, q13, q19 |
| text | original | hybrid_rerank | 0.44 | 0.50 | 0.50 | 0.56 | 0.48 | 0.56 | 3341 ms | q08, q09, q10, q11, q12, q13, q18, q19 |
| text | paraphrased | bm25 | 0.38 | 0.50 | 0.56 | 0.62 | 0.46 | 0.61 | 0 ms | q08, q09, q10, q11, q12, q13 |
| text | paraphrased | dense | 0.56 | 0.62 | 0.62 | 0.62 | 0.59 | 0.62 | 15 ms | q08, q09, q10, q11, q12, q13 |
| text | paraphrased | hybrid | 0.56 | 0.56 | 0.62 | 0.62 | 0.58 | 0.62 | 14 ms | q08, q09, q10, q11, q12, q13 |
| text | paraphrased | hybrid_rerank | 0.50 | 0.56 | 0.62 | 0.62 | 0.55 | 0.62 | 3587 ms | q08, q09, q10, q11, q12, q13 |
| ocr | original | bm25 | 0.61 | 0.94 | 0.94 | 0.94 | 0.74 | 1.00 | 1 ms | - |
| ocr | original | dense | 0.83 | 0.89 | 0.89 | 1.00 | 0.88 | 0.94 | 36 ms | q18 |
| ocr | original | hybrid | 0.72 | 0.94 | 0.94 | 1.00 | 0.83 | 0.97 | 31 ms | - |
| ocr | original | hybrid_rerank | 0.72 | 0.78 | 0.94 | 1.00 | 0.79 | 0.97 | 3196 ms | - |
| ocr | paraphrased | bm25 | 0.62 | 0.75 | 0.81 | 0.88 | 0.71 | 0.86 | 1 ms | q08, q09 |
| ocr | paraphrased | dense | 0.75 | 0.88 | 0.88 | 1.00 | 0.83 | 0.88 | 32 ms | q09, q11 |
| ocr | paraphrased | hybrid | 0.75 | 0.88 | 0.94 | 1.00 | 0.82 | 0.94 | 34 ms | q09 |
| ocr | paraphrased | hybrid_rerank | 0.69 | 0.81 | 0.88 | 1.00 | 0.76 | 0.88 | 3300 ms | q08, q09 |

## 3. Answer quality

Not run (no API key, or `--retrieval-only`).
