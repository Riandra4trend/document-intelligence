# docintel: grounded Q&A over annual reports

Ask a question about a company report. The answer is short, every figure carries a page citation, every
quote is checked against the document, and a question the report cannot answer gets an honest
"not in the documents" instead of a guess.

This is the devx AI Labs take-home **A1 Document Intelligence**, built on the Kirana Logistics Group Annual Report 2025.

## Run it (5 commands)

```bash
uv sync                                                               # Python 3.12 environment
cp .env.example .env                                                  # then set ANTHROPIC_API_KEY
uv run docintel ingest data/Kirana_Logistics_Annual_Report_2025.pdf  # ~1 min, prints a per-page report
uv run docintel ask "How many electric trucks did Kirana add in 2025?"
uv run docintel serve                                                 # web UI at http://127.0.0.1:8000
```

- **New PDF in the demo.** Run `uv run docintel ingest <file.pdf>`; no code changes are needed. Questions then search every ingested
  document, and `--doc <doc_id>` narrows them to one.
- **Evaluation.** Run `uv run docintel eval`, which writes [`eval/results/report.md`](eval/results/report.md).
- **No API key?** Ingestion falls back to local OCR. `ask --no-llm` shows the passages that would be sent
  to the model, and `eval --retrieval-only` still measures ingestion and retrieval.
- **Other commands.** `docintel chat` handles follow-up questions, `docintel docs` lists documents, and `docintel ask --json` prints
  the full answer object. On Windows PowerShell, use `copy` instead of `cp`.

## How it works

```mermaid
flowchart LR
  PDF --> L["Page layout (PyMuPDF)"]
  L -->|text layer| P["Paragraphs + headings"]
  L -->|vector tables| T["Tables: grid from PyMuPDF, cells from the word layer"]
  L -->|raster images, vector charts, scanned pages| V["Vision model, numbers cross-checked by local OCR"]
  P --> E["Elements: page, bbox, section, method"]
  T --> E
  V --> E
  E --> C["Structure-aware chunks"]
  C --> R["Hybrid retrieval: BM25 + dense (bge-small), RRF, top-6"]
  R --> X["Context: + table siblings, + tables beside prose, + errata"]
  X --> G["Claude: structured answer (status, [S#] citations with quotes, conflicts, calculation)"]
  G --> Y["Deterministic verifier: quotes, numbers, arithmetic"]
  Y --> A["Answer + verified citations + audit log"]
```

| Stage | Where | What it does |
|---|---|---|
| Ingestion | `ingestion/` | Routes each page region to the right extractor. Removes running headers and footers, carries the section breadcrumb across pages, links a table continued on the next page to its caption, isolates failures per page, and records a provenance (`method`) on every element |
| Chunking | `chunking.py` | Merges paragraphs within a page and section up to ~350 tokens. Tables, figures and scans stay atomic; oversized tables split by rows with the header repeated |
| Retrieval | `retrieval/` | BM25 (number- and code-aware tokenizer) plus dense (local ONNX `bge-small-en-v1.5`), fused with reciprocal rank fusion. A second report that is clearly relevant but crowded out of the top-k gets its best passage in. Deterministic context additions follow |
| Generation | `generation/` | One Claude call with a strict contract (answered / partial / not_found; `[S#]` markers; verbatim quotes; conflicts; calculations), then deterministic verification |
| Interfaces | `cli.py`, `api.py`, `web/` | CLI, FastAPI (`POST /api/ask`, upload, page images) and a one-file web UI that opens the cited page with the evidence highlighted |
| Evaluation | `evaluation/`, `eval/` | Scores ingestion coverage, retrieval and answers separately, attributes each failure to a stage, and compares RAG with a full-document baseline |

## Key decisions and trade-offs

1. **Per-content-type extraction, measured, not assumed.**
   - The text layer handles prose.
   - Tables take their grid from PyMuPDF but read cell text from the word layer, because `find_tables().extract()`
     garbles this report ("Grossprofit", `"6910\n,"` for 6,910).
   - Charts, the infographic, the network diagram and the scanned tariff page go to a vision model. OCR reads the printed
     numbers there but loses *which* bar or edge they belong to: on p5 it puts "2,305" next to the "2500" axis tick, not
     next to Q4. Local OCR stays on as the offline fallback and as a cross-check, and any number the vision model
     reports that OCR did not see is flagged.
   - Vector charts (none in this report) are detected from clusters of drawing paths. A synthetic-chart test covers them.
2. **Chunks follow the document's structure, not a fixed window.**
   - Size is ~350 tokens: one section's paragraphs. Every chunk is prefixed with "document > section > label (page)",
     so the Table 2 continuation on p8, which has no caption, stays findable.
   - There is no overlap, because no boundary cuts a sentence or a table row.
   - A chunk never crosses a page, so each citation is one page.
   - Tables split at the target size because the local embedding models stop reading at 512 tokens.
3. **Hybrid retrieval without a reranker, top-6.** Measured on the 18 evidence-bearing questions (OCR index):
   - On the report's own wording, BM25 is strong.
   - On paraphrased questions, hybrid keeps the most evidence in context (0.89) versus BM25 (0.82) and dense (0.83).
   - The cross-encoder added ~1.7 s per query on CPU and *lowered* paraphrase recall (0.83), so it is off by default
     (`--mode hybrid_rerank` to try it).
   - k=6 covers the multi-evidence questions (up to four groups) with room to spare.
4. **Deterministic context additions, for failure modes ranking gets wrong.**
   - Errata are always included, so the CEO letter's "96 electric trucks" is never quoted without the correction to 82.
   - The other segments of a retrieved table come along.
   - A table on the same page and section as a retrieved paragraph comes along. This fixed
     "How many EVs …?", where only the prose about the electric fleet ranked and Table 3 held the number.
   - Each table segment carries the sentence that introduces it ("Table 2 lists the 23 major facilities …; smaller
     satellite sites are not listed"), so scope caveats travel with the numbers.
5. **Structured output plus our own verification, instead of the API's native citations.** Native citations cannot be
   combined with structured output on this API. We need the status, conflicts and calculation fields, and we verify
   quotes ourselves:
   - each quote must occur in the source it cites, ignoring only case, spacing and punctuation, so a swapped figure or
     a dropped "not" fails;
   - every number in the answer must appear in the cited sources' own words (not a page number, not the question), or
     be the result of a calculation we re-compute from cited operands (AST evaluator, no `eval`); a count must list
     what it counts, as `count(a, b, c) = 3`;
   - a number the vision model read from an image but OCR could not confirm is flagged.

   An answer is "grounded" only if all of this holds for every citation. Anything else is shown as "check citations",
   never silently dropped.
6. **Honest behaviour is part of the contract.**
   - Three statuses: answered, partial (says what is missing), and not_found (says what the report *does* cover).
   - False premises are called out, conflicts get a dedicated field, and values read by OCR are hedged.
7. **Model: Claude Opus 5.5 at medium effort** for answers and vision, configurable in `.env`.
   - Server-side refusal fallbacks and prompt caching are on.
   - Temperature is not sent; API version 2026-10-21 rejects it.
   - Every answer is appended to `.docintel/audit.jsonl`: question, context, citations and whether they verified, model,
     cost and latency.
8. **No vector database and no RAG framework.** The report is about 35 chunks. Exact numpy search takes milliseconds,
   the indexes are JSONL plus `.npy` files you can open, and every chunking and prompting choice is explicit code
   rather than framework defaults. The swap point for a real corpus is `Retriever`.
9. **Why retrieval at all for 13 pages?** The whole report fits in one prompt, so `eval` also runs a *full-document*
   arm through the same prompt and verifier. It shows what retrieval loses or saves here. Retrieval earns its keep on
   the customer's real corpus: years of reports, presentations and transcripts.

## Evaluation

The set is [`eval/questions.yaml`](eval/questions.yaml): 20 hand-written questions, each checked against its page by
two independent reviewers before the first run.
- **Content types:** prose, tables (including a table that continues across pages), three charts, the infographic,
  the diagram, and the scanned page.
- **Hard cases:** a direct and an indirect conflict, a leverage calculation, two partial-answer traps, and a multi-hop
  rule.
- **Should-not-answer questions (four kinds):** an out-of-range year, a false premise ("Why did Kirana exit Malaysia?"),
  content the report excludes (the Schedule C discounts), and the wrong granularity (on-time delivery by country).

Retrieval is scored on evidence passages, not pages: the right page with the wrong paragraph earns nothing. Every
failure is attributed to extraction, retrieval or generation.

Measured so far (no model calls, from [`eval/results/report.md`](eval/results/report.md)):

| | Text layer only | + local OCR |
|---|---|---|
| Questions whose evidence was extracted | 11/18 | **18/18** |
| Evidence in the model's context, hybrid retrieval (report wording / paraphrased) | 0.58 / 0.56 | **0.97 / 0.89** |

**Answer-level results (correctness, refusals, judge, cost and latency per question) need an API key and have not been
run in this environment yet.** `uv run docintel eval` produces them, and the vision profile, into the same report.
The methodology, the change log of the build–measure–improve loop, and the failure analysis are in
[`docs/EVALUATION.md`](docs/EVALUATION.md).

## Known limitations

- **Wrong row or column from the right table passes the verifier.** The number does occur in the cited table. The
  cited row is shown to the reader as the safeguard, and a test documents this.
- **Layout assumptions.**
  - Two-column pages are detected with a simple rule (left column, then right); three columns or sidebars can still
    interleave. Rotated pages are normalised, and background photos under text are ignored.
  - Tables without ruling lines come out as plain text rather than tables.
  - The table-continuation rule needs the header row to repeat on the next page.
- **English only.** The retrieval models are English-only; Thai or Bahasa reports need multilingual embeddings.
- **Without a vision model, scans are weaker.** OCR merges words on the scanned page ("ScheduleC", "notincluded"),
  which weakens keyword search and puts chart values next to the wrong labels; answers from OCR-read figures are hedged.
- **Unlabelled chart values are not estimated.** Bars or points without a printed value are left out by policy.
- **Results vary slightly between runs.** Sampling cannot be fixed on this API version; `eval --runs 3` measures it.
- **The eval set has limits.** I wrote all 20 questions myself. Paraphrases test wording robustness, but they are not
  real analyst traffic.
- **Licensing.** PyMuPDF is AGPL-3.0. For a commercial deployment, buy the licence or swap in pypdfium2 + pdfplumber
  (only `ingestion/` touches it).

## With another week

1. **An approval queue for the IR team.** Analysts approve or edit each answer, and their edits become new eval cases.
   This also gives the success metric for a pilot: the share of the weekly analyst questions answered with accepted
   citations.
2. **A bigger, sturdier evaluation.** Grow it from real analyst questions, add a second annotator, and gate CI on it,
   with no regressions on should-not-answer items.
3. **Cell-level grounding.** Cite table row and column, which closes the wrong-cell gap. Add per-sentence citation
   checks.
4. **Corpus features.** Questions across report years with period-aware retrieval; multilingual models; two-column
   reading order; borderless tables.
5. **Production hardening.** A container, SSO, rate limits, OpenTelemetry traces, cost alerts and an async ingestion
   queue.

## How I used AI tools

I built this with Claude Code (Anthropic's coding agent, running Claude Opus 5.5), working as a pair programmer under
my direction. I used it to:
- read the brief and the PDF;
- write most of the code, tests and documents;
- run independent multi-agent reviews:
  - one critiquing the design before implementation;
  - one verifying every expected answer in the eval set against the PDF;
  - an adversarial code review whose confirmed findings were fixed.

Every number in this README comes from a command run in this repository. Where a result needs an API key that was not
available, the README says so. I can explain and change any part of the code.

## Repository map

```
src/docintel/
  ingestion/   layout.py · tables.py · visuals.py · transcription.py · pipeline.py
  retrieval/   bm25.py · models.py · retriever.py · context.py
  generation/  prompts.py · answerer.py · verification.py · arithmetic.py
  evaluation/  dataset.py · metrics.py · judge.py · runner.py · report.py
  config.py · models.py · llm.py · service.py · store.py · chunking.py · cli.py · api.py · web/index.html
eval/questions.yaml · eval/results/        docs/EVALUATION.md · CUSTOMER_SUMMARY.md
tests/                                     71 tests: unit, verifier mutations, LLM adapter (mocked HTTP), real-PDF integration, robustness, API, evaluation harness
```

Quality gates: `uv run pytest`, `uv run ruff check`, `uv run mypy` (strict).
