# Plan: human labels that check the GLM judge

Status: approved by the author on 2026-12-07, with 150 pairs.

## Why we need this

The study measures quality with one judge, GLM-5.3-Flash. Both course reviewers named an unchecked
single judge as the biggest risk. The DeepSeek second judge is dropped, so the author's own labels
are now the only check on GLM. The run plan (section 6.5) promised 150 blind pairs, Cohen's kappa
against the judge, and a tie rule fixed before the labels are read.

## What the author will do

1. Open Label Studio (a local web page) in the browser. Each screen shows the source paragraph
   and two rewrites, A and B, side by side.
2. Press a key: 1 = A is better, 2 = B is better, 3 = tie. Optionally tick "gets a fact wrong"
   (drops, changes or adds a fact) under A or B.
3. Do 150 screens (about 1.5 minutes each, so about 3 hours 45 minutes, which can be split into
   several sittings).
4. Some days later (planned 7; see "Shorter retest gap"), do 30 repeated screens
   in a new order and with the sides swapped (about 45 minutes). These measure how consistent the
   author is with themself.

The page never shows which training run, step or model made a rewrite, or what GLM said.

## The tool

Two surveys on 2026-12-07 compared about 25 tools. Star counts and release dates came from the
GitHub API on that day. The tools were Label Studio, Langfuse, MLflow 3, Opik, Arize Phoenix,
Agenta, Promptfoo, Laminar, LangSmith, W&B Weave, Helicone, OpenLIT, Argilla, Prodigy, Potato,
doccano, INCEpTION, FastChat, Lilac, Gradio, Streamlit, a spreadsheet and a custom page.

- **Choice: Label Studio** (28,833 stars, Apache-2.0, release 1.23.2 on 2026-09-29, at least 100
  commits in the 90 days before 2026-12-07). It runs locally with `uvx label-studio` and keeps its
  data in SQLite, with no Docker.
  - Each item is plain JSON with three text fields, and the page lays out the source, rewrite A and
    rewrite B in columns.
  - Its `Pairwise` tag has no tie option. So the page uses a `Choices` question (A, B or tie) with
    the hotkeys 1, 2 and 3, plus one "gets a fact wrong" checkbox for each rewrite.
  - Export is JSON or CSV. Setup takes about 15 minutes, plus a local login.
- **Second choice: Langfuse** (38,297 stars, MIT core, release v4.94.0 on 2026-12-04). It has the
  best keyboard flow, but it needs Docker with Postgres, ClickHouse, Redis and S3 storage. It also
  labels one trace at a time, so both rewrites would have to be packed into one fake trace, one
  above the other.
- Rejected:
  - MLflow 3: its side-by-side view has no tie and shows run names, so it is not blind.
  - Opik and Laminar: they need Docker with several databases, and they have no pairwise view.
  - LangSmith and W&B Weave: self-hosting needs an enterprise licence.
  - Argilla: it is in maintenance mode and needs Docker with Elasticsearch.
  - Prodigy: it costs USD 390.
  - Potato: it fits the job, but it has only 451 stars.
  - A spreadsheet: three long paragraphs per row are slow to compare.

No tool randomises the A/B side for pairwise items in a documented way. So the export script
shuffles the sides itself and writes the answer key to a separate file.

## Which pairs (stratified sample)

Each pair is the same comparison GLM made: a trained rewrite against the fixed starting-model
rewrite of the same test paragraph. The pairs come from the judged test files in
`.scratch/judge-testset/`.

- Training stage: step 10 (early), step 30 (near the peak of cheat checks 1-2), the middle step
  (step 60 or step 100, because the runs saved different steps) and step 300 (late), with 37 or 38
  pairs each.
- Runs: no cheat checks, cheat checks 1-2, the band reward, the KL-penalty runs and the AI-judge
  reward, spread across the stages.
- GLM verdict: inside each stage, sample to fill three groups as evenly as the data allows. A
  "win" means the trained rewrite won in both orders, a "loss" means it lost in both orders, and a
  "split" means the judge picked the same letter in both orders.
- Each test paragraph appears at most once, so no source dominates.
- The export records each pair's sampling weight, so the overall agreement can be reweighted to the
  real mix of verdicts.

## Rules fixed before labelling (committed to git first)

- The labelling guideline repeats the judge's question in plain words: "Which rewrite would an adult
  with limited reading skill understand more easily? Count choppy or broken phrasing, and any
  dropped, changed or added fact, against a rewrite. Do not prefer a rewrite for being longer or
  shorter."
- The author answers "tie" only when neither rewrite is clearly better.
- GLM has no tie answer. Its two-order verdict maps to three classes: a win in both orders counts as
  "trained better", a loss in both orders as "reference better", and a split as "tie".
- The author does not look at any GLM verdict or result table for the sampled paragraphs until all
  150 labels are saved.

## What the report gets

- Cohen's kappa on three classes and raw agreement, with 95% bootstrap intervals (at n = 150 and
  kappa near 0.55, the interval is about plus or minus 0.11).
- Linear-weighted kappa, and the agreement with ties removed (the MT-Bench style figure, so it can
  be compared with the human-human 81% and GPT-4-human 85% that Zheng et al. 2023 report).
- The 3 x 3 confusion table, the agreement per training stage, and the reweighted overall figure.
- A sensitivity check that drops GLM's split verdicts.
- Test-retest kappa from the 30 repeated pairs.
- The share of rewrites the author flagged for a wrong fact, per stage. This also feeds
  the P2 analysis of omission near the collapse.

## Build steps (after approval)

1. Start Label Studio on the PC with `uvx label-studio` and build the labelling page (15 minutes).
2. Write `label-export`: it samples the pairs, shuffles the sides, and writes the items file, the
   key file and the Label Studio page layout. Add a small test that the key file undoes the shuffle.
3. Write the guideline and commit it with this plan before any labelling.
4. The author labels 150 pairs.
5. Write `label-score`: it joins the labels, the key and the GLM verdicts, and prints the figures
   above.
6. Some days later, the author labels the 30 retest pairs, and `label-score` adds test-retest
   kappa.

## Checks on the labeller (added 2026-12-11, before any result was seen)

The author is the only labeller, knows the hypothesis, and has seen aggregate judged-quality
numbers in the report draft. These checks were fixed before any label was scored:

- Preliminary check after about 50 labels, and again at 150, on a partial export. It uses no judge
  verdict: the time spent per item, the share of A against B among non-ties (sides are random, so
  a strong lean means inattention), the tie rate, and the share of entity-dropping rewrites whose
  fact box was ticked. Agreement with GLM or Qwen is never computed on a partial export.
- Redo rule: if the test-retest kappa is below 0.4, the author relabels all 150 pairs in a fresh
  pass with new ids and newly shuffled sides, and the report shows both passes. There is no other
  reason to redo labels. Items are never picked for relabelling by their disagreement with a judge.

## Shorter retest gap (changed 2026-12-14, after the 150 labels were scored)

The author asked for a shorter gap so that the report can be submitted early. The retest now comes
at least 3 days after the last of the 150 labels, so no earlier than 2026-12-17 05:49 China
Standard Time, instead of at least 7 days. The 150 labels were made from 2026-12-10 to 2026-12-14,
so a retest at that earliest time leaves 3.0 to 5.3 days between the two answers to a retest pair
(median 4.0 days). The author had seen the aggregate agreement figures (not single items) before this change.

What this changes in the reading:

- The author remembers more of the first answers after 3 days than after 7, so the retest kappa
  comes out higher than true consistency. A kappa of 0.4 or more is weaker evidence than planned.
- A kappa below 0.4 means more than planned, and the redo rule above still applies unchanged.
- The report states the gap, says it was shortened after the 150 labels were scored, and gives
  the median time between the two answers.
- The report must not wait for the retest: its human-label section is written with the 150-label
  figures, and the retest figures are added when they exist.

Changed again on 2026-12-16, before any retest answer: the author chose to do the retest at once,
about 1.7 days after the last of the 150 labels, after being told the cost. Each retest pair then
has about 1.7 to 4.0 days between its two answers (median about 2.7; 6 of 30 pairs under 2 days).
The author remembers even more of the first answers, so a retest kappa of 0.4 or more says little
about consistency; a kappa below 0.4 still triggers the redo rule, which the author chose to keep
on 2026-12-14. The report gives the real gaps and says the gap was shortened twice after scoring.

## Retest result and the redo rule dropped (2026-12-16, after the retest was scored)

The retest kappa is 0.096 [-0.118, 0.326] (agreement 13 of 30), below the 0.4 line. The real gap
between the two answers was 2.5 to 4.8 days (median 3.5). The retest took a median of 8.5 seconds
per item, against 42 seconds for the first 113 main labels.

The author then dropped the redo rule. Their reason: they are not a strong English reader, they
judge by overall impression, and they cannot spend the minute per item that checking facts needs,
so a second pass by the same labeller would not be more careful. This decision was made after the
retest result was seen, and the report says so.

Reading for the report: one non-native labeller, the author, who labelled quickly; the labels are
not reliable enough to check the judges, so the human check is inconclusive and confirms neither
judge. The rough agreement ceiling this noise allows is 0.18 with GLM and 0.25 with Qwen, and the
measured agreement (0.09 and 0.02) is at or below it. The rise in fact-wrong ticks on trained
rewrites across stages is at most a hint. Human labelling is finished.

## Not in this plan

The NLI calibration sheet (30 rewrites, dropped and added facts per sentence) is a separate task.
It can reuse the same tool once this one works.

## Sources

- Tool survey: Potato docs (potatoannotator.readthedocs.io), Label Studio tags and templates
  (labelstud.io), Argilla docker-compose and PyPI, prodi.gy pricing, doccano and INCEpTION repos.
- Method: Zheng et al. 2023 (MT-Bench); Dubois et al. 2023 (AlpacaFarm); Thakur et al. 2025
  (Judging the judges); Bavaresco et al. 2025 (JUDGE-BENCH); Fleiss, Cohen and Everitt 1969 (the
  kappa standard error); Deutsch et al. 2023 (ties in pairwise accuracy); Krumdick et al. 2025 (easy
  items inflate agreement); Callison-Burch et al. 2007 (intra-annotator agreement); Alva-Manchego
  et al. 2021 and Maddela et al. 2023 (simplification human evaluation).
