# Report assistant for Kirana Investor Relations

**For:** Head of Investor Relations, Kirana Logistics Group · **About:** the first working version

## What we built

Your team can ask the Annual Report 2025 a question in plain English, from a simple web page or the
command line, and get a short answer in a few seconds. For example: *"How many electric trucks were
added in 2025?"*

- **Every figure shows where it came from:** the page, and the table, chart or paragraph behind it.
  One click opens that page with the passage highlighted.
- **Every answer is checked before you see it.** The system confirms that each quoted sentence is
  on the cited page, that every number appears there, and that any calculation adds up. If a check
  fails, the answer is marked "check citations" so nobody forwards it unreviewed.
- **It says when the report does not have the answer.** Asked about a dividend, or "Why did Kirana
  exit Malaysia?" (it did not), it says the report does not support that and shows what it does say.
- **It reads the whole report,** including what exists only as pictures: the quarterly revenue
  chart, the country split, the on-time delivery chart, the network map, the "at a glance" panel and
  the scanned tariff page.
- **It flags contradictions.** The CEO letter says 96 electric trucks were added; the errata corrects
  this to 82. The assistant gives 82 and points out the discrepancy.
- **New documents need no rebuild.** Next year's report or a results presentation is added with one
  command.

## How well it works today

We wrote 20 test questions with known answers, covering every kind of content in the report, five of
them questions that should not get a direct answer. Each was asked three times.

| Check | Result |
|---|---|
| Questions answered correctly | 15 of 15, every time |
| Questions it should decline or only partly answer, handled without inventing anything | 5 of 5, every time |
| Answers where every quote and number checked out against the page | 60 of 60 |
| Time to answer | about 4 seconds; 95% within 8 seconds |
| Cost per question | about 2 US cents |

These are our own questions, so treat the results as a strong first check, not a guarantee. The real
test is your team's weekly analyst questions, which is what we propose next.

## What it cannot do yet

- **It does not replace an analyst's judgement.** It answers only from the documents it has been
  given: no market data, share price or news.
- **Spot-check table answers.** A figure taken from the right table but the wrong column would still
  pass the checks, which is why the cited row is always shown.
- **Unusual layouts read less reliably.** Three-column pages and tables without lines are harder than
  this report's layout.
- **English only for now.** Thai or Bahasa reports need a language upgrade.
- **It will not estimate unprinted values.** If a chart shows bars without numbers, it says so.

## What we recommend next

1. **A four-week pilot with two IR team members** on the real weekly analyst questions, with every
   answer approved or corrected by your team before it goes out. Success means at least 80% of
   questions answered with citations your team accepts, and no unsupported figure sent to an analyst.
2. **Load the full library:** previous annual reports, results presentations and earnings-call
   transcripts, so year-on-year questions work.
3. **Turn every correction into a test question,** so accuracy is measured continuously rather than
   assumed.

Running costs are small: about 2 cents per question, plus about 15 cents to read a new report of this
size. Searching runs on our own servers; reading charts and writing answers use an AI service.
