# docintel

A question-answering assistant for an investor-relations team, working from their annual report
PDF. You ask a question and get a short answer in which every figure has a page citation and a
verbatim quote. Before the answer is shown, ordinary code (not the model) checks that each quote
really is on the cited page, that each number appears there or is recomputed from numbers that do,
and that any arithmetic adds up. If the report doesn't cover the question, the answer says so.

Built for the devx AI Labs take-home A1 (Document Intelligence) on the Kirana Logistics Group Annual
Report 2025.

## Results

`uv run docintel eval --runs 3` on the 20 questions in [`eval/questions.yaml`](eval/questions.yaml).
The raw output is in [`eval/results/report.md`](eval/results/report.md); the method and the failure
analysis are in [`docs/EVALUATION.md`](docs/EVALUATION.md).

| What was measured | Result |
|---|---|
| Questions whose evidence survives extraction: text layer only / + OCR / + vision | 11/18 · 18/18 · 18/18 |
| Share of the evidence that reaches the model, report wording / paraphrased | 0.97 · 0.89 |
| Answerable questions answered correctly (deterministic check) | 15/15 in all 3 runs |
| Should-not-answer questions refused or answered partially, nothing invented | 5/5 in all 3 runs |
| Answers in which every quote and number verified | 60/60 |
| LLM judge agrees with the deterministic check | 59/60 |
| Latency per question, p50 / p95 | 3.9 s / 7.5 s |
| Cost per question | $0.018 |
| Ingesting the report (8 visual regions go to the vision model) | 40 to 80 s, about $0.15, cached on disk |

Read the answer rows with care. Twenty questions that I wrote myself make a small and friendly test:
good for catching regressions and for showing which stage loses information, not a measure of
accuracy on real analyst traffic. One prompt fix (q18, see the evaluation notes) also came from the
first run on this same set.

## Run it

```bash
uv sync                                                               # Python 3.12 environment
cp .env.example .env                                                  # then set ANTHROPIC_API_KEY or GEMINI_API_KEY
uv run docintel ingest data/Kirana_Logistics_Annual_Report_2025.pdf  # prints what each page produced
uv run docintel ask "How many electric trucks did Kirana add in 2025?"
uv run docintel serve                                                 # web UI at http://127.0.0.1:8000
```

- A new PDF needs no code changes: `uv run docintel ingest other.pdf`. Questions then search every
  ingested document, and `--doc <doc_id>` narrows them to one.
- `uv run docintel eval` rewrites `eval/results/`. `--runs 3` repeats the answers; `--retrieval-only`
  makes no API calls at all.
- Without an API key, ingestion falls back to local OCR and `ask --no-llm` shows the passages that
  would be sent to the model.
- `docintel chat` handles follow-up questions, `docintel docs` lists what is ingested, and
  `ask --json` prints the whole answer object.
- With only `GEMINI_API_KEY` set, Gemini (`gemini-4-argon`) answers, reads the visuals and judges.
  With both keys Claude stays the default; `DOCINTEL_LLM_PROVIDER=gemini` switches. Any model can be
  set on its own (`DOCINTEL_VISION_MODEL=gemini-3.8-flash`), and each request goes to the provider
  its model id belongs to. The results above were measured with Claude only; run `docintel eval`
  to measure a Gemini setup before relying on it.

## How it works

```mermaid
flowchart LR
  PDF --> L["Page layout (PyMuPDF)"]
  L -->|text layer| P["Paragraphs + headings"]
  L -->|vector tables| T["Tables: grid from PyMuPDF, cells from the word layer"]
  L -->|images, vector charts, scanned pages| V["Vision model, numbers cross-checked by local OCR"]
  P --> E["Elements: page, bbox, section, method"]
  T --> E
  V --> E
  E --> C["Structure-aware chunks"]
  C --> R["Hybrid retrieval: BM25 + dense (bge-small), RRF, top-6"]
  R --> X["Context: + table siblings, + tables beside prose, + errata"]
  X --> G["Claude or Gemini: structured answer (status, [S#] citations with quotes, conflicts, calculation)"]
  G --> Y["Deterministic verifier: quotes, numbers, arithmetic"]
  Y --> A["Answer + verified citations + audit log"]
```

### Ingestion

Each page is split into regions, and each region goes to the extractor that suits it. I checked each
choice on the real report rather than assuming it.

- Prose comes from the text layer. Running headers and footers are removed, and the section heading
  is carried across page breaks.
- Tables take their grid from PyMuPDF's `find_tables()`, but the cell text is read again from the
  word layer, because `extract()` garbles this report (`Grossprofit`, `"6910\n,"` for 6,910). A table
  that continues on the next page is linked to its caption through its repeated header row.
- Charts, the "at a glance" panel, the network diagram and the scanned tariff page go to a vision
  model with a fixed output schema: a summary, the data as a markdown table, and one sentence per
  printed value. The prompt forbids estimating anything that isn't printed.
- RapidOCR runs locally next to it. OCR reads the printed numbers but loses which bar or edge they
  belong to (on p5 it puts 2,305 next to the 2,500 axis tick, not next to Q4), so it isn't the main
  reader. It is the offline fallback and a cross-check: a number the vision model reports that OCR
  can't find on the image is flagged, and an answer that uses it is marked for checking.

Pages and figures are failure boundaries. A page whose layout analysis throws is sent whole to the
vision model, a figure whose transcription fails falls back to OCR, and if OCR fails as well the
figure is skipped with a warning while the rest of the document still goes in.

### Chunking

Chunks follow the document's structure: the paragraphs of one section on one page, up to about 350
tokens. There is no overlap because no boundary cuts a sentence or a table row, and a chunk never
crosses a page, so every citation points at a single page. Tables, figures and scans stay whole. A
large table is split by rows with its header repeated, because the local embedding model stops
reading at 512 tokens.

Every chunk starts with `document > section > label (page)`. That prefix is what keeps the
continuation of Table 2 on p8 findable, since it has no caption of its own. Each table segment also
carries the sentence that scopes it ("Table 2 lists the 23 major facilities ...; smaller satellite
sites are not listed"), so a question about all warehouses can't be answered from the table alone.

### Retrieval

BM25 and dense retrieval, fused with reciprocal rank fusion (k = 60), top 6.

- BM25 is a 125-line implementation of my own, mostly for the tokenizer: `8,420` and `8420` are one
  token, `TH-LKB` is indexed whole and by part, and plurals are folded.
- Dense retrieval uses `BAAI/bge-small-en-v1.5` through ONNX (fastembed), on CPU. With 33 chunks per
  report an exact numpy search takes about 10 ms, so there is no vector database. `Retriever` is
  where one would go.
- After ranking, three deterministic additions cover what ranking gets wrong, inside a 1,500-token
  budget: the errata section of each report behind the top hits (the CEO letter's "96 electric
  trucks" is never quoted without the correction to 82), the other segments of a retrieved table,
  and the table that sits beside a retrieved paragraph. That last rule fixed "How many EVs ...?",
  where only the prose about the fleet ranked and Table 3 held the number.

Measured on the vision index:

| Mode | Context recall, report wording | Context recall, paraphrased | MRR, paraphrased | Latency |
|---|---|---|---|---|
| BM25 | 1.00 | 0.82 | 0.65 | <1 ms |
| Dense | 0.97 | 0.89 | 0.78 | 10 ms |
| Hybrid (default) | 0.97 | 0.89 | 0.82 | 10 ms |
| Hybrid + cross-encoder | 0.97 | 0.83 | 0.76 | ~2 s |

BM25 is excellent when the question uses the report's words and weak when it doesn't. Hybrid keeps
dense retrieval's paraphrase recall and ranks the evidence higher. I tried three cross-encoder
rerankers: on CPU they cost about two seconds a query and lowered paraphrase recall, so the reranker
is off by default (`--mode hybrid_rerank` to try it).

### Answering and verification

One Claude call per question (`claude-opus-5-5`, medium effort) with structured output: a status
(`answered`, `partial` or `not_found`), the answer with `[S#]` markers, a verbatim quote for each
citation, a list of conflicts, and the calculation if there is one. I don't use the API's native
citations, because they can't be combined with structured output and the status, conflict and
calculation fields matter more here.

The verifier then checks the answer without any model:

- Each quote must occur in the source it cites. Only case, spacing and punctuation are ignored, so a
  swapped figure or a dropped "not" fails.
- Each number in the answer must occur in the cited text, or be a result the verifier recomputed
  from cited operands. The arithmetic is an AST walk that allows + - × ÷ and nothing else (no
  `eval`). Every link of a chain such as `2,310 / 1,347 = 1.715 = 1.71` is checked, and a count must
  list what it counts: `count(TH-LCB, ID-CKR, ID-CBT) = 3`.
- A number the vision model read but OCR could not confirm is flagged.

An answer is "grounded" only if all of this holds. Otherwise the CLI and the UI show it with a "check
citations" badge instead of hiding it. In the final eval run this caught two real mis-citations: in
the full-document arm the model twice cited the financial review on p4 for "revenue rose 10.0%", a
figure printed only in the CEO letter and the summary panel.

### Interfaces

A Typer CLI (`ingest`, `ask`, `chat`, `docs`, `delete`, `eval`, `serve`), a FastAPI app
(`POST /api/ask`, document upload, page images) and a one-file web UI that opens the cited page with
the passage highlighted. Every answer is appended to `.docintel/audit.jsonl` with the question, the
context that was sent, the citations and whether they verified, the model, cost and latency.

## Design decisions

Measure each extraction choice. The text layer alone holds the evidence for 11 of 18 questions.
Local OCR gets all 18 but attaches numbers to the wrong labels, which is fine for a cross-check and
bad for answers. So the vision model is the main reader for images, and its output is checked
against OCR.

Retrieval, even though this report would fit in one prompt. The eval runs a full-document arm
through the same prompt and verifier. On this 13-page report it is just as accurate and, thanks to
prompt caching, cheaper per question ($0.011 against $0.018). I kept retrieval as the default
because the IR team's real corpus (several years of reports, results decks and call transcripts)
won't fit in one prompt, and because the demo adds a second document. For a single short report,
`--mode full` is a perfectly good setting.

No RAG framework and no vector database. At this size neither buys anything, and having every
chunking and prompting choice in explicit code made it easier to measure and change. The indexes are
JSONL plus `.npy` files you can open.

Deterministic checks first, a model judge second. The LLM judge is a useful second opinion (it
marked q14 down for leaving out the starting fleet), but it is the same model that wrote the
answers. The headline number is the deterministic check, and each wrong answer is attributed to the
first stage that lost what it needed.

Nothing in `src/` knows about Kirana. The only Kirana-specific things are the sample questions in
the web UI and the default PDF of `eval`. Tests build synthetic PDFs for layouts this report doesn't
have: rotated scans, a photo behind text, KPI tiles, watermarks, two-column pages and a vector
chart. As a sanity check I also ingested an unrelated PDF (the assignment brief) without touching
the code.

## Known limitations

- A value from the right table but the wrong row or column passes the verifier, because the number
  does occur in the cited table (2024's EBITDA quoted as 2025's, say). The cited row is shown to the
  reader as the safeguard, and `tests/test_verification.py` documents the gap.
- Layout: two-column pages are read left column first, which breaks on three columns or sidebars.
  Tables without ruling lines come out as text, and the continuation rule needs the header row
  repeated on the next page.
- English only. Thai or Bahasa reports need multilingual embedding models.
- Chart values that aren't printed are not estimated, on purpose.
- Without an API key there is no vision model. Answers built on OCR-read figures are hedged, and OCR
  merges words on the scan ("ScheduleC"), which hurts keyword search.
- Answers vary a little between runs because sampling can't be fixed on this API version.
  `--runs 3` shows how much.
- PyMuPDF is AGPL-3.0. A commercial deployment needs the licence, or pypdfium2 and pdfplumber
  instead (only `ingestion/` touches it).

## With another week

1. An approval queue for the IR team: analysts approve or edit each answer, and every edit becomes
   an eval case. That also gives a pilot its success metric, the share of weekly questions answered
   with citations the team accepts.
2. A bigger eval built from real analyst questions, with a second annotator, gating CI with zero
   regressions allowed on should-not-answer items.
3. Cell-level citations (row and column), which closes the wrong-cell gap above.
4. Corpus features: period-aware retrieval across report years, multilingual models, better reading
   order, borderless tables.
5. Production basics: a container, SSO, rate limits, tracing, cost alerts and an ingestion queue.

## How I used AI tools

I built this with Claude Code (Claude Opus 5.5) as a pair programmer, under my direction, and it
wrote most of the code, tests and docs. I also used it for separate review passes: one critiquing
the design before implementation, one checking every expected answer in the eval set against the
PDF, and adversarial code reviews whose confirmed findings were fixed. Every number in this README
comes from a command run in this repository, and I can explain and change any part of the code.

## Repository map

```
src/docintel/
  ingestion/   layout.py · tables.py · visuals.py · transcription.py · pipeline.py
  retrieval/   bm25.py · models.py · retriever.py · context.py
  generation/  prompts.py · answerer.py · verification.py · arithmetic.py
  evaluation/  dataset.py · metrics.py · judge.py · runner.py · report.py
  config.py · models.py · llm.py · service.py · store.py · chunking.py · cli.py · api.py · web/index.html
eval/questions.yaml · eval/results/        docs/EVALUATION.md · CUSTOMER_SUMMARY.md
tests/                                     85 tests: unit, verifier mutations, mocked LLM adapter,
                                           real-PDF integration, synthetic layouts, API, eval harness
```

Quality gates: `uv run pytest`, `uv run ruff check`, `uv run mypy` (strict).
