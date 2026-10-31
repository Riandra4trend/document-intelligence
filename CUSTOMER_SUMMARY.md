# Report assistant for Kirana Investor Relations: one-page summary

**For:** Head of Investor Relations, Kirana Logistics Group
**About:** the first working version of the annual-report question assistant

## What we built

Your team can now ask the Annual Report 2025 a question in plain English and get a short answer. It works from a
command line or a simple web page. For example: *"How many electric trucks were added in 2025?"*

- **Every figure shows where it came from.** Each answer cites the page and the table, chart or paragraph behind it.
  One click opens that page with the passage highlighted.
- **Every answer is checked before you see it.** The system confirms that each quoted sentence really is on the cited
  page, that every number appears there, and that any calculation adds up. If a check fails, the answer is marked
  "check citations" so nobody forwards it unreviewed.
- **It says when the report does not have the answer, rather than guessing.** Asked "What dividend was declared?", or
  "Why did Kirana exit Malaysia?" (it did not), it says the report does not support that, and shows what the report
  does say.
- **It reads the whole report**, including what exists only in pictures: the quarterly revenue chart, the country split,
  the on-time-delivery chart, the network map, the "at a glance" panel and the scanned tariff page.
- **It flags contradictions.** The CEO letter says 96 electric trucks were added; the errata corrects this to 82. The
  assistant gives 82 and points out the discrepancy.
- **New reports need no rebuild.** Next year's report, or a results presentation, is added with one command.

## How well it works today

We wrote 20 test questions with known answers, covering every kind of content. Four are questions the report cannot
answer, to test honesty.

| Check | Result |
|---|---|
| The facts needed to answer are captured from the report, charts and the scanned page included | 18 of 18 questions |
| All the evidence a question needs reaches the assistant, questions in the report's own wording | 17 of 18 questions |
| The same, with questions asked in everyday words | 16 of 18 questions |
| Answer accuracy, honest refusals, cost and response time per question | To be measured in the full test run; see below |

These results were measured with the assistant's basic reading mode. The full mode adds an AI reader for charts and
scans. The answer-level test run needs the production AI service account, which was not connected in the build
environment. It takes under half an hour, and its results will replace the last row before the pilot starts.

## What it cannot do yet

- **It does not replace an analyst's judgement.** It answers from the documents it has been given, nothing else: no
  market data, share price or news.
- **Spot-check table answers.** A figure read from the right table but the wrong column would still pass the checks,
  which is why the cited row is always shown.
- **Unusual layouts read less reliably.** Two-column pages and tables without lines are read less reliably than this
  report's layout.
- **English only for now.** Thai or Bahasa reports need a language upgrade.
- **Pictures with no printed numbers are not estimated.** If a chart shows bars without values, the assistant does not
  guess them.

## What we recommend next

1. **A four-week pilot with two IR team members.** Use it on the real weekly analyst questions. Each answer is approved
   or corrected by your team before it goes out.
   - Success measure: at least 80% of questions answered with citations your team accepts, and zero unsupported figures
     sent to analysts.
2. **Load the full library.** Previous annual reports, results presentations and earnings-call transcripts, so year-on-year
   questions work.
3. **Turn every correction into a test question.** Accuracy is then measured continuously, not assumed.

Cost per question and response time will be confirmed in the full test run. The assistant runs one AI request per
question and does its searching on our own servers.
