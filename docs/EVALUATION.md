# Evaluation: method, loop and failures

The generated numbers are in [`../eval/results/report.md`](../eval/results/report.md). This page
explains how they are produced, how they changed the system, and what still fails. Reproduce them
with `uv run docintel eval --runs 3`, or add `--retrieval-only` to run without an API key.

## What is measured, and why separately

A correct answer can be lost at three points, so each is measured on its own, and every wrong answer
is attributed to the first stage that lost what it needed.

| Layer | Question it answers | How |
|---|---|---|
| 1. Ingestion coverage | Did the evidence survive extraction at all? | Each question lists its evidence as token groups (for example `["Q4", "2,305"]`). Coverage means every group appears whole in at least one extracted chunk. No model call. |
| 2. Retrieval | Did the evidence reach the model? | Hit@k and MRR on the ranked list. **Context recall** is the share of evidence groups in the context actually sent (top-6 plus the deterministic additions). Scored at chunk level, so the right page with the wrong paragraph earns nothing. Run for 3 ingestion profiles × 4 retrieval modes, on the original wording and on paraphrases. |
| 3. Answers | Was the behaviour right? | A **deterministic** check, which is the headline number, and an LLM judge as a second opinion. Grounding, citation precision, cost and latency are reported alongside. |

The deterministic answer check requires all of these:
- the status is acceptable (answered, partial or not_found, per question);
- every key fact is present, starting a word (alternatives and numeric ranges allowed);
- no invented specifics appear;
- a conflict is reported where one is required;
- a should-not-answer reply is grounded, so a polite refusal that slips in an unsupported figure is
  still wrong;
- any non-refusal cites at least one chunk that holds evidence.

The **LLM judge** gets the reference answer and each question's explicit failure condition, for
example "presents 96 as the number added without the errata correction". It is reported next to the
deterministic check, never instead of it, with the agreement rate. It runs on the same model as the
answerer, which is one more reason it is not the headline.

**Failure attribution** walks the stages in order: extraction (the evidence never made it into a
chunk), then *ungrounded* (the reply behaved correctly but stated something the verifier could not
find on the cited pages), then retrieval (the evidence never reached the model), then the status (a
wrong refusal, or an answer where a refusal was due), and finally generation.

Two further things are reported:
- **Full-document arm:** the same questions with the whole report in context and no retrieval,
  through the same prompt and verifier. The difference from the RAG arm is what retrieval costs or
  saves.
- **Repeated runs** (`--runs N`). Sampling cannot be fixed on the current API version, so the report
  shows the mean, the range, and which verdicts flip.

## The question set

[`eval/questions.yaml`](../eval/questions.yaml) holds 20 questions written from the document, each
with an expected answer, the evidence pages, the evidence token groups, the key facts, the statuses
that count as correct and, for the hard cases, a failure condition. Two independent reviewers checked
every expected answer against its page before the first run. The only correction: q01 can also be
cited from the glossary on p12.

| Type | Questions | What makes them hard |
|---|---|---|
| Prose | q01, q03 | q03's paraphrase says "investment spending" for capital expenditure (vocabulary gap) |
| Table | q05, q06 | q05's row sits on the continuation page, which has no caption; q06 asks about "EVs", a word the report never uses |
| Chart | q08, q09, q10 | The values exist only inside images; q10 names a figure, and figures are numbered out of order |
| Infographic / diagram | q11, q12 | Image-only; "64" also appears as Hat Yai's 64% on the same page |
| Scanned page | q13, q19 | No text layer; the page is slightly skewed |
| Conflict | q14 (indirect), q15 (direct) | The CEO letter says 96 electric trucks were added, the errata says 82. q14 does not mention the conflict. |
| Calculation | q04 | Net debt / EBITDA, with the wrong-year ratios listed as invented values |
| Partial | q02, q07 | The report has 37 warehouses but Table 2 lists only 23; the watch-list rule needs quarterly data the report does not give |
| Multi-hop | q16 | The policy threshold (p7) plus rows from both pages of Table 2; Thu Duc sits exactly at 92% |
| Should not answer | q17–q20 | Out-of-range year, false premise, content the report says is excluded, wrong granularity |

Each answerable question also has a **paraphrase** in an analyst's own words. Demo users won't phrase
questions the way the report does, and the original wording flatters keyword search.

## The build → measure → improve loop

Steps 0 to 5 were measured with `docintel eval --retrieval-only`, offline and free. Coverage and
context recall are over the 18 questions that need evidence.

| Step | Change | Why | Measured effect |
|---|---|---|---|
| 0 | Baseline: text layer + tables, dense retrieval | Working end to end first | Coverage 11/18. Context recall 0.56 on report wording, 0.56 on paraphrases. Every chart, infographic, diagram and scan question unanswerable. |
| 1 | + local OCR for images and the scanned page | 7 questions had no extractable evidence | Coverage **18/18**. Dense context recall 0.94 / 0.83. |
| 2 | + BM25, fused with dense by reciprocal rank fusion | Dense missed exact figures and codes; BM25 misses paraphrases | Hybrid context recall **0.97 / 0.89**, versus BM25 1.00 / 0.82 and dense 0.94 / 0.83 on the OCR index. |
| 3 | Tried a cross-encoder reranker (MiniLM-L-6/L-12, bge-reranker-base) | The usual next step | No gain on report wording (0.97). **Worse** on paraphrases (0.83). About +2 s per query on CPU. Off by default. |
| 4 | Context additions: errata always, table siblings, tables beside retrieved prose | q06 never reached the model's context in any mode: only the electric-fleet prose ranked, and Table 3 holds the number | q06 now in context in every hybrid and BM25 run. |
| 5 | Table scope notes | "37 warehouses, Table 2 lists only the 23 major ones" lived in a separate paragraph | Each Table 2 segment now carries the caveat (q02 tests it at answer level). |
| 6 | Vision transcription of images and scans, with the OCR cross-check | OCR keeps the numbers but loses which label they belong to | Coverage 18/18, hybrid context recall 0.97 / 0.89. The q09 paraphrase is now found, because the transcription says "Indonesia accounted for 31% of total revenue in 2025". The q08 paraphrase is now missed (see below). |
| 7 | Live smoke test before the first answer-level run | First run against the real API | The cross-check flagged a correct value: OCR reads the p3 panel as `Warehouses,566,000sqm`, the strict number pattern skipped it, and the correct answer to "total floor area" showed "check citations". OCR evidence is now read loosely. |
| 8 | First answer-level run, 1 run per arm | | RAG: 15/15 answerable, 4/5 should-not-answer. q18's refusal was right but said "one of the four countries", a count the verifier can't find on the cited pages, and the report blamed retrieval. Added the *ungrounded* stage, and one prompt sentence: a count written in words needs `count()` too. |
| 9 | Final run, 3 runs per arm | Stability | RAG 15/15 and 5/5 in every run, 60/60 grounded. Full-document arm: the same accuracy, 58/60 grounded. |

Step 8's prompt change was made after seeing q18 fail on this set, so q18 is not a held-out result.

The stricter scoring also found bugs **in the evaluation itself**, all fixed before the numbers above
were taken:
- A fact written as "31%" matched the "31" in "31 December 2025". Facts with a % now only match
  percentages.
- q12's bare "64" matched Hat Yai's 64% utilisation. The evidence group now needs Cikarang, Surabaya
  and 64 together.
- OCR merges words differently from run to run ("ScheduleC", "notincluded"). Both spellings are
  listed as alternatives.
- q04's limit fact "2x" matched inside "1.72x". Facts in answers must now start a word.

Code review and the smoke test found these in the system, outside what the eval set exercises:
- Only the last link of a chained calculation was re-checked, so `8,420 - 7,655 = 2,305 = 2,305`
  passed. Every link is now a step.
- An exception in the OCR fallback aborted the whole ingest, and a failed cross-check threw away a
  good vision transcript.
- "Appendix C: Errata and restatements" was not recognised as errata (a word-count rule).
- A response model id without a price was costed at $0.

## Final run

`uv run docintel eval --runs 3`, answers on the vision index:

| | RAG (default) | Full document in context |
|---|---|---|
| Answerable questions correct (deterministic) | 15/15 in every run | 15/15 in every run |
| Should-not-answer questions handled correctly | 5/5 in every run | 5/5 in every run |
| Grounded (every quote and number verified) | 60/60 | 58/60 |
| LLM judge agrees with the deterministic check | 59/60 | 60/60 |
| Citation page precision | 0.93 | 0.94 |

## Remaining failures and their likely causes

| Question | Where it fails | Likely cause | Fix it points to |
|---|---|---|---|
| q08 paraphrased ("How much did Kirana bring in during October to December 2025?") | Vision index, hybrid and dense | The months in the question match the monthly on-time-delivery chart (Figure 5 lists Oct, Nov, Dec) better than the quarterly revenue chart, which only says Q4. | Have the vision prompt spell out quarter periods ("Q4, October to December"), or expand month ranges to quarters in the query. |
| q18 ("Why did Kirana exit Malaysia?") | Hybrid and dense keep one of its two evidence passages; BM25 keeps both, but only on the report's wording | The evidence is two table rows, a Malaysian facility and Malaysian headcount. "Exit" relates to neither, so only one ranks. | One passage is enough to refute the false premise (the key fact accepts either). Expanding entity queries ("Malaysia") would fetch both. |
| q14 | The judge says "partially correct" in 1 of 3 runs | The answer leaves out the starting fleet of 136, which the reference gives; the deterministic check only requires 96, 82 and the conflict | A disagreement worth a human look, not a wrong answer |
| q03, full-document arm | Ungrounded in 2 of 3 runs | The model added "2025 revenue rose 10.0%" and cited p4, which does not print 10.0% | The verifier working as intended: a true figure with the wrong citation is still marked |
| q08–q13, q19 | Text-only profile | The facts exist only in images and scans | The baseline that motivated steps 1 and 6 |

The verifier's known blind spot is tested and documented rather than hidden. A value copied from the
right table but the wrong row or column (2024's EBITDA quoted as 2025's, for example) passes,
because the number does occur in the cited table. `tests/test_verification.py` documents this. The
cited row is shown to the reader, and cell-level grounding is in the "another week" list.

## Cost and latency

Over the 60 answers per arm of the final run:

| | RAG | Full document |
|---|---|---|
| Latency, p50 / p95 | 3.9 s / 7.5 s | 3.9 s / 9.5 s |
| Cost per question | $0.0178 | $0.0107 |
| Tokens per question, in / out | 4,559 / 347 | 12,843 / 357 |

The full-document arm sends almost three times the tokens and is still cheaper, because the report is
the same in every request and comes from the prompt cache. Retrieval itself runs locally in about
10 ms. Ingesting the report costs about $0.15 in vision calls for its 8 visual regions; results are
cached on disk by image, prompt and model, so re-ingesting is free. The judge added $0.45 for the 120
graded answers, and the whole final run cost about $2.20.
