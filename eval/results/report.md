# Evaluation results

Generated 2026-11-03 17:10 UTC by `docintel eval` · document: Kirana_Logistics_Annual_Report_2025.pdf · 20 questions  
Answer model: `claude-opus-5-5` on the `vision` index · retrieval: `hybrid`, top-6 plus table siblings, tables beside prose and errata · runs per arm: 3 · embeddings: `BAAI/bge-small-en-v1.5` · reranker: `Xenova/ms-marco-MiniLM-L-6-v2`

## 1. Ingestion coverage

Is the evidence each question needs present, whole, in at least one extracted chunk? No model call involved; a miss here means no later stage could have answered correctly.

| Profile | prose | table | chart | infographic | diagram | scanned | conflict | calculation | partial | multi_hop | unanswerable | **All** |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| text | 2/2 | 2/2 | 0/3 | 0/1 | 0/1 | 0/1 | 2/2 | 1/1 | 2/2 | 1/1 | 1/2 | **11/18** |
| ocr | 2/2 | 2/2 | 3/3 | 1/1 | 1/1 | 1/1 | 2/2 | 1/1 | 2/2 | 1/1 | 2/2 | **18/18** |
| vision | 2/2 | 2/2 | 3/3 | 1/1 | 1/1 | 1/1 | 2/2 | 1/1 | 2/2 | 1/1 | 2/2 | **18/18** |

## 2. Retrieval

Evidence is matched at chunk level (the right page with the wrong passage earns nothing). Hit@k: a chunk holding evidence is among the top k. MRR: reciprocal rank of the first such chunk. Context recall: share of all evidence groups in what the model sees (top-6 plus the deterministic additions). *Paraphrased* rows ask the questions that have a paraphrase in an analyst's own words, avoiding the report's vocabulary.

| Profile | Questions (n) | Mode | Hit@1 | Hit@3 | Hit@6 | Hit@10 | MRR | Context recall | p50 latency | Missing from context |
|---|---|---|---|---|---|---|---|---|---|---|
| text | original (18) | bm25 | 0.39 | 0.56 | 0.56 | 0.61 | 0.47 | 0.61 | 0 ms | q08, q09, q10, q11, q12, q13, q19 |
| text | original (18) | dense | 0.44 | 0.50 | 0.50 | 0.61 | 0.49 | 0.56 | 10 ms | q08, q09, q10, q11, q12, q13, q18, q19 |
| text | original (18) | hybrid | 0.39 | 0.56 | 0.56 | 0.61 | 0.48 | 0.58 | 10 ms | q08, q09, q10, q11, q12, q13, q18, q19 |
| text | original (18) | hybrid_rerank | 0.44 | 0.50 | 0.50 | 0.56 | 0.48 | 0.56 | 2144 ms | q08, q09, q10, q11, q12, q13, q18, q19 |
| text | paraphrased (18) | bm25 | 0.33 | 0.44 | 0.50 | 0.61 | 0.42 | 0.54 | 0 ms | q08, q09, q10, q11, q12, q13, q16, q18, q19 |
| text | paraphrased (18) | dense | 0.50 | 0.56 | 0.56 | 0.61 | 0.53 | 0.56 | 10 ms | q08, q09, q10, q11, q12, q13, q18, q19 |
| text | paraphrased (18) | hybrid | 0.50 | 0.50 | 0.56 | 0.61 | 0.52 | 0.56 | 11 ms | q08, q09, q10, q11, q12, q13, q18, q19 |
| text | paraphrased (18) | hybrid_rerank | 0.44 | 0.50 | 0.56 | 0.61 | 0.49 | 0.56 | 1881 ms | q08, q09, q10, q11, q12, q13, q18, q19 |
| ocr | original (18) | bm25 | 0.61 | 0.94 | 0.94 | 0.94 | 0.74 | 1.00 | 0 ms | - |
| ocr | original (18) | dense | 0.83 | 0.89 | 0.89 | 1.00 | 0.88 | 0.94 | 10 ms | q18 |
| ocr | original (18) | hybrid | 0.72 | 0.94 | 0.94 | 1.00 | 0.83 | 0.97 | 10 ms | q18 |
| ocr | original (18) | hybrid_rerank | 0.72 | 0.78 | 0.94 | 1.00 | 0.79 | 0.97 | 1746 ms | q18 |
| ocr | paraphrased (18) | bm25 | 0.61 | 0.72 | 0.78 | 0.83 | 0.69 | 0.82 | 0 ms | q08, q09, q16, q18 |
| ocr | paraphrased (18) | dense | 0.67 | 0.83 | 0.83 | 0.94 | 0.76 | 0.83 | 10 ms | q09, q11, q18 |
| ocr | paraphrased (18) | hybrid | 0.67 | 0.83 | 0.89 | 0.94 | 0.76 | 0.89 | 10 ms | q09, q18 |
| ocr | paraphrased (18) | hybrid_rerank | 0.67 | 0.78 | 0.83 | 1.00 | 0.74 | 0.83 | 1778 ms | q08, q09, q18 |
| vision | original (18) | bm25 | 0.61 | 0.94 | 0.94 | 0.94 | 0.75 | 1.00 | 0 ms | - |
| vision | original (18) | dense | 0.78 | 0.89 | 0.94 | 1.00 | 0.85 | 0.97 | 10 ms | q18 |
| vision | original (18) | hybrid | 0.78 | 0.94 | 0.94 | 1.00 | 0.87 | 0.97 | 11 ms | q18 |
| vision | original (18) | hybrid_rerank | 0.72 | 0.89 | 0.94 | 0.94 | 0.81 | 0.97 | 2134 ms | q18 |
| vision | paraphrased (18) | bm25 | 0.56 | 0.67 | 0.83 | 0.89 | 0.65 | 0.82 | 0 ms | q08, q09, q16, q18 |
| vision | paraphrased (18) | dense | 0.72 | 0.78 | 0.89 | 0.94 | 0.78 | 0.89 | 10 ms | q08, q18 |
| vision | paraphrased (18) | hybrid | 0.78 | 0.83 | 0.89 | 1.00 | 0.82 | 0.89 | 10 ms | q08, q18 |
| vision | paraphrased (18) | hybrid_rerank | 0.67 | 0.83 | 0.83 | 1.00 | 0.76 | 0.83 | 1836 ms | q08, q09, q18 |

## 3. Answer quality

Counts are means over 3 run(s), with the min-max range in brackets: sampling cannot be fixed on this API version, so repeated runs show which results are stable.

| Metric | RAG (production) | Full document in context |
|---|---|---|
| Correct, deterministic check (answerable) | 15.0/15 [15-15] | 15.0/15 [15-15] |
| Correct refusal or partial answer, nothing invented (should not answer) | 5.0/5 [5-5] | 5.0/5 [5-5] |
| LLM judge: correct (all questions) | 19.7/20 [19-20] | 20.0/20 [20-20] |
| Judge agrees with deterministic check | 19.7/20 [19-20] | 20.0/20 [20-20] |
| Grounded: every citation and number verified | 20.0/20 [20-20] | 19.3/20 [19-20] |
| Citation page precision | 0.93 | 0.94 |
| Latency per question, p50 / p95 | 3.9 s / 7.5 s | 3.9 s / 9.5 s |
| Cost per question, mean | $0.0178 | $0.0107 |
| Tokens per question, mean in / out | 4,559 / 347 | 12,843 / 357 |

## 4. Per-question results

Status, judge, grounding and pages are from the first `rag` run.

| id | type | expected | status | rag: correct | full: correct | judge | grounded | context pages | cited pages |
|---|---|---|---|---|---|---|---|---|---|
| q01 | prose | answered | answered | 3/3 | 3/3 | correct | yes | 2, 3, 6, 10, 12 | 6, 12 |
| q02 | partial | partial/answered | partial | 3/3 | 3/3 | correct | yes | 1, 3, 4, 7, 8, 12 | 7, 8 |
| q03 | prose | answered | answered | 3/3 | 3/3 | correct | yes | 2, 3, 4, 5, 11, 12 | 4, 11 |
| q04 | calculation | answered | answered | 3/3 | 3/3 | correct | yes | 1, 2, 4, 6, 11, 12 | 4 |
| q05 | table | answered | answered | 3/3 | 3/3 | correct | yes | 2, 4, 7, 8, 12, 13 | 7, 8 |
| q06 | table | answered | answered | 3/3 | 3/3 | correct | yes | 2, 5, 9, 10, 11, 12 | 9 |
| q07 | partial | partial/not_found | not_found | 3/3 | 3/3 | correct | yes | 2, 7, 8, 11, 12 | 7, 8 |
| q08 | chart | answered | answered | 3/3 | 3/3 | correct | yes | 2, 3, 4, 5, 11, 12 | 5 |
| q09 | chart | answered | answered | 3/3 | 3/3 | correct | yes | 3, 4, 5, 11, 12 | 5 |
| q10 | chart | answered | answered | 3/3 | 3/3 | correct | yes | 5, 6, 11, 12, 13 | 6 |
| q11 | infographic | answered | answered | 3/3 | 3/3 | correct | yes | 2, 3, 4, 10, 11, 12 | 3, 12 |
| q12 | diagram | answered | answered | 3/3 | 3/3 | correct | yes | 6, 7, 9, 11, 12 | 7 |
| q13 | scanned | answered | answered | 3/3 | 3/3 | correct | yes | 2, 4, 7, 8, 12, 13 | 13 |
| q14 | conflict | answered | answered | 3/3 | 3/3 | partially_correct | yes | 2, 3, 11, 12 | 2, 12 |
| q15 | conflict | answered | answered | 3/3 | 3/3 | correct | yes | 2, 3, 9, 11, 12 | 2, 9, 12 |
| q16 | multi_hop | answered/partial | answered | 3/3 | 3/3 | correct | yes | 2, 7, 8, 9, 11, 12 | 7, 8 |
| q17 | unanswerable | not_found/partial | not_found | 3/3 | 3/3 | correct | yes | 3, 4, 5, 11, 12 | 4 |
| q18 | unanswerable | not_found/partial | not_found | 3/3 | 3/3 | correct | yes | 1, 3, 5, 7, 10, 11, 12 | 1, 5, 7, 10 |
| q19 | unanswerable | not_found/partial | not_found | 3/3 | 3/3 | correct | yes | 2, 4, 11, 12, 13 | 13 |
| q20 | unanswerable | not_found/partial | not_found | 3/3 | 3/3 | correct | yes | 1, 3, 5, 6, 10, 12 | 5, 6 |

## 5. Failures (`rag` arm, automatic attribution)

None in this run.
