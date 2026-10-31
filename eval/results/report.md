# Evaluation results

Generated 2026-10-31 15:50 UTC by `docintel eval` · document: Kirana_Logistics_Annual_Report_2025.pdf · 20 questions  
Answers: not run · retrieval: `hybrid`, top-6 plus table siblings, tables beside prose and errata · runs per arm: 1 · embeddings: `BAAI/bge-small-en-v1.5` · reranker: `Xenova/ms-marco-MiniLM-L-6-v2`

## 1. Ingestion coverage

Is the evidence each question needs present, whole, in at least one extracted chunk? No model call involved; a miss here means no later stage could have answered correctly.

| Profile | prose | table | chart | infographic | diagram | scanned | conflict | calculation | partial | multi_hop | unanswerable | **All** |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| text | 2/2 | 2/2 | 0/3 | 0/1 | 0/1 | 0/1 | 2/2 | 1/1 | 2/2 | 1/1 | 1/2 | **11/18** |
| ocr | 2/2 | 2/2 | 3/3 | 1/1 | 1/1 | 1/1 | 2/2 | 1/1 | 2/2 | 1/1 | 2/2 | **18/18** |

## 2. Retrieval

Evidence is matched at chunk level (the right page with the wrong passage earns nothing). Hit@k: a chunk holding evidence is among the top k. MRR: reciprocal rank of the first such chunk. Context recall: share of all evidence groups in what the model sees (top-6 plus the deterministic additions). *Paraphrased* rows ask the questions that have a paraphrase in an analyst's own words, avoiding the report's vocabulary.

| Profile | Questions (n) | Mode | Hit@1 | Hit@3 | Hit@6 | Hit@10 | MRR | Context recall | p50 latency | Missing from context |
|---|---|---|---|---|---|---|---|---|---|---|
| text | original (18) | bm25 | 0.39 | 0.56 | 0.56 | 0.61 | 0.47 | 0.61 | 0 ms | q08, q09, q10, q11, q12, q13, q19 |
| text | original (18) | dense | 0.44 | 0.50 | 0.50 | 0.61 | 0.49 | 0.56 | 11 ms | q08, q09, q10, q11, q12, q13, q18, q19 |
| text | original (18) | hybrid | 0.39 | 0.56 | 0.56 | 0.61 | 0.48 | 0.58 | 10 ms | q08, q09, q10, q11, q12, q13, q18, q19 |
| text | original (18) | hybrid_rerank | 0.44 | 0.50 | 0.50 | 0.56 | 0.48 | 0.56 | 1790 ms | q08, q09, q10, q11, q12, q13, q18, q19 |
| text | paraphrased (18) | bm25 | 0.33 | 0.44 | 0.50 | 0.61 | 0.42 | 0.54 | 0 ms | q08, q09, q10, q11, q12, q13, q16, q18, q19 |
| text | paraphrased (18) | dense | 0.50 | 0.56 | 0.56 | 0.61 | 0.53 | 0.56 | 9 ms | q08, q09, q10, q11, q12, q13, q18, q19 |
| text | paraphrased (18) | hybrid | 0.50 | 0.50 | 0.56 | 0.61 | 0.52 | 0.56 | 10 ms | q08, q09, q10, q11, q12, q13, q18, q19 |
| text | paraphrased (18) | hybrid_rerank | 0.44 | 0.50 | 0.56 | 0.61 | 0.49 | 0.56 | 1765 ms | q08, q09, q10, q11, q12, q13, q18, q19 |
| ocr | original (18) | bm25 | 0.61 | 0.94 | 0.94 | 0.94 | 0.74 | 1.00 | 0 ms | - |
| ocr | original (18) | dense | 0.83 | 0.89 | 0.89 | 1.00 | 0.88 | 0.94 | 10 ms | q18 |
| ocr | original (18) | hybrid | 0.72 | 0.94 | 0.94 | 1.00 | 0.83 | 0.97 | 10 ms | q18 |
| ocr | original (18) | hybrid_rerank | 0.72 | 0.78 | 0.94 | 1.00 | 0.79 | 0.97 | 1747 ms | q18 |
| ocr | paraphrased (18) | bm25 | 0.61 | 0.72 | 0.78 | 0.83 | 0.69 | 0.82 | 0 ms | q08, q09, q16, q18 |
| ocr | paraphrased (18) | dense | 0.67 | 0.83 | 0.83 | 0.94 | 0.76 | 0.83 | 9 ms | q09, q11, q18 |
| ocr | paraphrased (18) | hybrid | 0.67 | 0.83 | 0.89 | 0.94 | 0.76 | 0.89 | 10 ms | q09, q18 |
| ocr | paraphrased (18) | hybrid_rerank | 0.67 | 0.78 | 0.83 | 1.00 | 0.74 | 0.83 | 1764 ms | q08, q09, q18 |

## 3. Answer quality

Not run in this report (see notes).
