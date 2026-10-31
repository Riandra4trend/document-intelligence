# Evaluation: method, loop and failures

The latest generated numbers are in [`../eval/results/report.md`](../eval/results/report.md); this page explains how
they are produced and what they mean. Reproduce them with `uv run docintel eval`. Add `--retrieval-only` to run with no
API key.

## What is measured, and why separately

The pipeline can lose a correct answer at three points, so each is measured on its own and every wrong answer is
attributed to the first stage that lost what it needed.

| Layer | Question it answers | How |
|---|---|---|
| 1. Ingestion coverage | Did the evidence survive extraction at all? | Each question lists its evidence as token groups (for example `["Q4", "2,305"]`). Coverage means every group appears whole in at least one extracted chunk. No model call. |
| 2. Retrieval | Did the evidence reach the model? | Hit@k and MRR on the ranked list. **Context recall** is the share of evidence groups in the context actually sent (top-6 plus deterministic additions). Scored at chunk level, so the right page with the wrong paragraph earns nothing. Run for 3 ingestion profiles × 4 retrieval modes, on the original wording and on paraphrases. |
| 3. Answers | Was the behaviour right? | A **deterministic** check, the headline number. A **judge** as a second opinion. Grounding, citation precision, cost and latency are reported alongside. Details below. |

The deterministic answer check requires all of these:
- the status is acceptable (answered, partial or not_found, per question);
- every key fact is present (alternatives and numeric ranges allowed);
- no invented specifics appear;
- a conflict is reported where one is required;
- for any non-refusal, at least one citation points at a chunk that holds evidence.

The **LLM judge** gets the reference answer and each question's explicit failure condition, for example "presents 96 as
the number added without the errata correction". It is reported next to the deterministic check, never instead of it,
together with their agreement rate.

Two further things are reported:
- **Full-document arm:** the same questions with the whole report in context and no retrieval, through the same prompt
  and verifier. The difference from the RAG arm is what retrieval costs or saves.
- **Repeated runs** (`--runs N`). Sampling cannot be fixed on the current API version, so the report shows the mean,
  the range, and which verdicts flip.

## The question set

[`eval/questions.yaml`](../eval/questions.yaml) holds 20 questions written from the document, each with:
- an expected answer;
- the evidence pages;
- the evidence token groups;
- key facts;
- the statuses that count as correct;
- for the hard cases, a failure condition.

Two independent reviewers checked every expected answer against its page before the first run. The only correction:
q01 can also be cited from the glossary on p12.

| Type | Questions | What makes them hard |
|---|---|---|
| Prose | q01, q03 | "capex" never appears in the report (vocabulary gap) |
| Table | q05, q06 | q05's row sits on the continuation page, which has no caption; q06 asks about "EVs", a word the report never uses |
| Chart | q08, q09, q10 | The values exist only inside images; q10 names a figure, and figures are numbered out of order |
| Infographic / diagram | q11, q12 | Image-only; "64" also appears as Hat Yai's 64% on the same page |
| Scanned page | q13, q19 | No text layer; the page is slightly skewed |
| Conflict | q14 (indirect), q15 (direct) | The CEO letter says 96 electric trucks were added, the errata says 82. q14 does not mention the conflict. |
| Calculation | q04 | Net debt / EBITDA, with the wrong-year ratios listed as invented values |
| Partial | q02, q07 | The report has 37 warehouses but Table 2 lists only 23; the watch-list rule needs quarterly data the report does not give |
| Multi-hop | q16 | The policy threshold (p7) plus rows from both pages of Table 2; Thu Duc sits exactly at 92% |
| Should not answer | q17–q20 | Out-of-range year, false premise, content the report says is excluded, wrong granularity |

Each answerable question also has a **paraphrase** in an analyst's own words. Demo users will not phrase questions
the way the report does, and the original wording flatters keyword search.

## The build → measure → improve loop

Every row was measured with `docintel eval --retrieval-only`, offline and free. Coverage and context recall are taken
over the 18 questions that need evidence.

| Step | Change | Why | Measured effect |
|---|---|---|---|
| 0 | Baseline: text layer + tables, dense retrieval | Working end to end first | Coverage 11/18. Context recall 0.56 on report wording, 0.56 on paraphrases. Every chart, infographic, diagram and scan question unanswerable. |
| 1 | + local OCR for images and the scanned page | 7 questions had no extractable evidence | Coverage **18/18**. Dense context recall 0.94 / 0.83. |
| 2 | + BM25, fused with dense by reciprocal rank fusion | Dense missed exact figures and codes; BM25 misses paraphrases | Hybrid context recall **0.97 / 0.89**, versus BM25 1.00 / 0.82 and dense 0.94 / 0.83: best on paraphrases, near-best on report wording. |
| 3 | Tried a cross-encoder reranker (MiniLM-L-6/L-12, bge-reranker-base) | The usual next step | No gain on report wording (0.97). **Worse** on paraphrases (0.83). +1.7 s per query on CPU. Off by default. |
| 4 | Context additions: errata always, table siblings, tables beside retrieved prose | q06 never reached the model's context in any mode: only the electric-fleet prose ranked, and Table 3 holds the number | q06 now in context in every hybrid and BM25 run; nothing missing from context on report wording. |
| 5 | Table scope notes | "37 warehouses, Table 2 lists only the 23 major ones" lived in a separate paragraph | Each Table 2 segment now carries the caveat (q02 tests it at answer level) |
| 6 | Vision transcription of images and scans, with an OCR cross-check | OCR keeps the numbers but loses which label they belong to | Needs an API key. Run `uv run docintel eval` to fill in the vision profile. |

The stricter, chunk-level scoring also found **three bugs in the evaluation itself**, all fixed before the numbers
above were taken:
- A fact written as "31%" matched the "31" in "31 December 2025". Facts with a % now only match percentages.
- q12's bare "64" matched Hat Yai's 64% utilisation. The evidence group now needs Cikarang, Surabaya and 64 together.
- OCR merges words differently from run to run ("ScheduleC", "notincluded"). Both spellings are listed as
  alternatives.

## Remaining failures and their likely causes

These are retrieval-level misses from the current report. Answer-level failures will be listed in section 5 of the
generated report once a run with an API key exists.

| Question | Where it fails | Likely cause | Fix it points to |
|---|---|---|---|
| q09 paraphrased ("What portion of last year's sales was generated in Indonesia?") | OCR index, hybrid (also BM25 and dense) | OCR turns the donut chart into a bare list ("Malaysia 9% Vietnam 14% …"). Nothing in it says "sales" or "share", so neither search method links it to the question. | The vision transcription adds a summary and atomic facts ("Indonesia accounted for 31% of 2025 revenue"); to be confirmed on the vision run. |
| q18 ("Why did Kirana exit Malaysia?") | Hybrid and dense keep one of its two evidence passages; BM25 keeps both on the report's wording | The evidence is two table rows, a Malaysian facility and Malaysian headcount. "Exit" relates to neither, so only one ranks. | One passage is enough to refute the false premise (the key fact accepts either). Expanding entity queries ("Malaysia") would fetch both. |
| q16 paraphrased ("Which large warehouses are running full enough …?") | BM25 only | The paraphrase avoids "utilisation", "expansion study" and "92%" | Hybrid covers it: dense links "running full" to utilisation |
| q08 paraphrased ("October to December") | BM25 and rerank | The question has no "Q4"; only dense retrieval links the months to the quarter | Hybrid already covers it; the reason not to run BM25 alone |
| q11 paraphrased ("How likely were customers to recommend Kirana …?") | Dense only | The infographic's OCR text is a list of tiles; the small embedding model does not connect "recommend" with "NPS" | Hybrid covers it |
| q08–q13, q19 | Text-only profile | The facts exist only in images and scans | This is the baseline that motivated steps 1 and 6 |

The verifier's known blind spot is tested and documented rather than hidden. A value copied from the right table but
the wrong row or column (for example 2024's EBITDA quoted as 2025's) passes, because the number does occur in the cited
table. `tests/test_verification.py` documents this explicitly. The cited row is shown to the reader, and cell-level
grounding is in the "another week" list.

## Cost and latency

Retrieval runs locally: about 10–40 ms per query for hybrid (measured), versus seconds for the reranker. Answering
takes one Claude call per question (Opus 5.5, medium effort). Input is *estimated* at 3–5k tokens: six chunks of up
to ~350 tokens, up to 1,500 tokens of additions, and the instructions. Follow-ups add one more small call to rewrite
the question. Measured cost and latency per question (p50/p95) are written to the report by `docintel eval`.
Ingestion cost is printed by `docintel ingest` and stored with each document.
