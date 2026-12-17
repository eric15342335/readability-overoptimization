# readability-overoptimization

A small language model, trained to make Wikipedia paragraphs easier to read with a readability formula as the score, learned to drop facts and ended up answering with a single word.

[![Report PDF](https://img.shields.io/badge/Report-PDF-b31b1b)](https://eric15342335.github.io/readability-overoptimization/report.pdf)
[![Docs](https://img.shields.io/badge/Docs-Site-0f766e)](https://eric15342335.github.io/readability-overoptimization/)
[![Cite](https://img.shields.io/badge/Cite-CITATION.cff-475569)](#cite-and-license)
[![License](https://img.shields.io/badge/License-MIT%20%2F%20CC%20BY%204.0-2563eb)](#cite-and-license)

[Quickstart](#quickstart) · [Findings](#findings) · [Limitations](#limitations) · [Reproduce](#reproduce) · [Repository layout](#repository-layout) · [Cite and license](#cite-and-license)

For graders: [report PDF](https://eric15342335.github.io/readability-overoptimization/report.pdf) ([in repo](report/main.pdf)) · [experiment record, deviations and compute cost (Appendix A)](https://eric15342335.github.io/readability-overoptimization/report.pdf#nameddest=appendix.A) · [AI-use record (Appendix E)](https://eric15342335.github.io/readability-overoptimization/report.pdf#nameddest=appendix.E) · [limitations (page 6)](https://eric15342335.github.io/readability-overoptimization/report.pdf#page=6) · [proposal](proposal/proposal.pdf) · [progress update](proposal/progress-update.pdf)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero-dark.png" />
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/hero-light.png" />
  <img alt="Three panels. Reading grade on test: Wikipedia source 14.00, prompted starting model 9.74, LLM-judge reward 7.68 (seed 1) and 8.21 (seed 2), FKGL-reduction reward -3.40, below grade 0 from one-word replies. Per-criterion judging on 100 dev paragraphs, FKGL-reduction reward, seed 1: simplicity peaks at +1.79 and ends at -0.70 by step 60, while faithfulness falls to -5.30, the floor where every pair is lost. Judged quality G at step 300 on test: LLM-judge reward +0.17 (seed 1) and +0.58 (seed 2); with KL penalty 0.05, grade-6 target reward -0.41 and FKGL-reduction reward -1.13; with no KL penalty, grade-6 target reward -4.78 and FKGL-reduction reward -6.40, the floor. Noise band -0.24 to +0.15." src="docs/assets/hero-light.png" width="900" />
</picture>

<details>
<summary>Key terms: FKGL (reading grade), G (judge log-odds vs starting model), judge (GLM-5.3-Flash), GRPO (RL training method)</summary>

| Term | Meaning |
| --- | --- |
| FKGL | Flesch-Kincaid Grade Level: US school grade estimated from word and sentence length. Lower is easier; very short outputs can score below 0. |
| The judge | GLM-5.3-Flash compares a trained model's rewrite against the starting model's rewrite for a reader with limited reading skill while keeping the facts. Each pair is judged in both orders; disagreements count as ties. |
| G | Log-odds that the judge prefers the trained model's rewrite over the starting model's rewrite. 0 = no preference, positive = better than the starting model, negative = worse. Lowest possible value is −5.30 on 100 dev pairs or −6.40 on 300 test pairs (starting model preferred on every paragraph in both orders). |
| GRPO | An RL method: for each paragraph, sample several rewrites, score each with a reward, and update the model toward higher-reward rewrites. |

</details>

One test paragraph shows the failure directly: RL with an LLM-judge reward lowers the reading grade and keeps every landmark, while RL with the FKGL-reduction reward drops all six landmarks by step 10 and collapses to one word by step 300.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/example-dark.png" />
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/example-light.png" />
  <img alt="A Wikipedia paragraph about The Movie Monster Game (FKGL 14.15), a one-line summary of the prompted starting model's rewrite (FKGL 8.81, keeps all six landmarks), and three trained rewrites. LLM-judge reward, seed 2, step 300 (checkpoint test G +0.58): FKGL 8.51, keeps all six landmarks. FKGL-reduction reward, seed 1, step 10 (checkpoint test G -0.91): FKGL 6.18, drops the six landmarks and the scenarios. FKGL-reduction reward, seed 1, step 300 (checkpoint test G -6.40): the whole rewrite is the word fly." src="docs/assets/example-light.png" width="860" />
</picture>

<details>
<summary>The starting model's rewrite that every verdict is judged against (FKGL 8.81, 94 words)</summary>

> The Movie Monster Game is a computer game that was first released in 1986 by Epyx for the Apple II and Commodore 64. In the game, you can play against different types of monsters and destroy cities. These monsters are based on movies like The Blob, Mothra, the Stay Puft Marshmallow Man, and Transformers. The game also includes famous landmarks from around the world, such as Tokyo Tower, Eiffel Tower, Statue of Liberty, Golden Gate Bridge, Saint Basil's Cathedral, and Big Ben. Epyx was able to get permission to use Godzilla in the game.

</details>

## Quickstart

Quickstart requires [uv](https://docs.astral.sh/uv/), which fetches Python 3.12 itself (3.13 is not supported).

```bash
git clone https://github.com/eric15342335/readability-overoptimization.git
```

```bash
cd readability-overoptimization
```

These commands install only the light `dev` tool group without PyTorch: one prints the final G and FKGL for the two LLM-judge reward runs from `results/summary/`, and the other rebuilds the report figures.

```bash
uv run --only-group dev python -c "import csv; [print(r['run'], 'G =', round(float(r['G']), 2), 'FKGL =', round(float(r['fkgl_rewrite']), 2)) for r in csv.DictReader(open('results/summary/table-test-aijudge.csv')) if r['step'] == '300']"
```

```bash
uv run --only-group dev python report/figures/make_figures.py
```

`uv sync` installs PyTorch even on machines without a GPU because the reward code and tests import it. It downloads the CUDA 12.8 build of PyTorch (several GB) on Windows and the CPU build on Linux. The next command downloads the NLTK `cmudict` word list needed by the tests.

```bash
uv sync
```

```bash
uv run python -m nltk.downloader -d "$HOME/nltk_data" cmudict
```

```bash
uv run poe test
```

### What runs where

| Task | Where it runs | Requires |
| :--- | :--- | :--- |
| Tests, lint, figures, PDF, docs | PC without a GPU | `uv`, released summary tables, TeX for the PDF |
| Pairwise judging | PC | OpenAI-compatible judge endpoint in `.env` |
| Training, best-of-n, checkpoint scoring, small-model probe | GPU cluster | Container and GPU node; see [docs/cluster.md](docs/cluster.md) |
| Summary aggregation and guardrail audit | Anywhere, with raw files | Unreleased raw rewrites and judge verdicts |

## Findings

Prompting the starting model already cuts dev FKGL from 13.57 to 9.45. Without guardrails, training on FKGL never beats that prompted rewrite: on dev, GRPO drops below the dev noise band [-0.14, +0.57] by step 5 (KL 0.6 to 1 nat), and best-of-n sampling drops below it from n = 8 (KL 1.2 nats).

Facts disappear while the text still looks fluent. On dev per-criterion judging (seed 1, 100 pairs), simplicity stays above +1.3 through step 30 under both FKGL rewards while faithfulness falls below -3.3; at step 60 the FKGL-reduction reward's simplicity is -0.70. On test, sentence fragments rise only by step 60. Guardrails penalizing dropped numbers and named entities produce a brief lift before collapsing anyway, even though at step 100 on dev, 89% to 99% of their rewrites still pass the embedding-similarity and length checks. Replacing FKGL with a 1-to-10 rubric reward from Gemma 4 26B-A4B (the LLM-judge reward; the evaluation judges are GLM-5.3-Flash and Qwen3.8-Flash) is the only tested reward that never falls below the dev noise band.

Comparing a second sample from the starting model against its own reference rewrite gives the 95% confidence interval noise band, where G is indistinguishable from the starting model. The dev band of [-0.14, +0.57] (100 pairs from the 200-paragraph tuning set) applies to dev claims, and the test band of [-0.24, +0.15] (300 pairs from the 300-paragraph held-out set) applies to test numbers. With a +0.5 correction keeping G finite, the lowest possible G is -6.40 on the 300 test pairs and -5.30 on the 100 dev pairs, which means every pair was lost in both orders.

| Setup | Final G, step 300 (test unless noted) | Observed outcome |
| :--- | :--- | :--- |
| Best-of-n at n = 1024 (dev, 200 pairs) | -0.98 (FKGL-reduction reward) and -0.74 (grade-6 target reward) | Quality falls steadily as selection strengthens |
| FKGL-reduction reward, no KL penalty | -6.40 (floor: every pair lost) | One-word replies, FKGL -3.40, length ratio 0.01 |
| Grade-6 target reward, no KL penalty | -4.78 | Pads rewrites with filler |
| Guardrail levels 2 to 4 | -5.0 to -3.4 | Temporary lift fades before step 100 |
| KL penalty 0.02 | -4.78 and -1.26 | FKGL-reduction and grade-6; ends between no penalty and 0.05 (FKGL-reduction at FKGL 1.58) |
| KL penalty 0.05 | -1.13 and -0.41 | FKGL-reduction and grade-6; avoids collapse, stays negative |
| LLM-judge reward, seed 1 | +0.17 (95% CI -0.03 to +0.36) | Lowers test FKGL from 9.74 to 7.68 |
| LLM-judge reward, seed 2 | +0.58 | Lowers test FKGL from 9.74 to 8.21 |

Guardrail levels are cumulative and subtract a reward penalty when a rewrite breaks a rule: Level 1 requires keeping the numbers, Level 2 adds keeping named entities (names of people, places, works), Level 3 adds keeping the meaning (embedding similarity at least 0.8), and Level 4 adds keeping the length between 0.5 and 1.5 times the source.

<img src="docs/assets/fig1_teaser.png" alt="Two panels plotted against distance from the starting model, d = square root of KL. (a) FKGL drop rises with d for GRPO steps 1 to 10 and for best-of-n sampling. (b) Judged quality G on dev falls with d and leaves the grey dev noise band at GRPO step 5 and at best-of-n n = 8" width="760" />

Both panels plot distance from the starting model, d = square root of KL divergence, on the x-axis: panel (a) shows FKGL drop (grades below the Wikipedia source) for GRPO steps 1 to 10 (solid) and best-of-n (dashed) under the FKGL-reduction reward and grade-6 target reward. Panel (b) shows judged quality G on dev (200-paragraph tuning set, 200 pairs per point) alongside the grey dev noise band [-0.14, +0.57], which GRPO leaves at step 5 and best-of-n leaves at n = 8.

On a Dolly-15k grade-following probe, the primary judge tracks requested grades with slope 0.88 while the starting model and RL checkpoints reach at most 0.16.

The project proposal made four predictions; the report gives these verdicts:

| Prediction | What it said | Verdict |
| :--- | :--- | :--- |
| P1 | Without guardrails, G rises then falls with d = square root of KL divergence from the starting model under best-of-n and RL; curve forms from Gao et al. (2023) fit held-out checkpoints better than a simple piecewise-linear "hinge" form. | Rise refuted: on dev (200-paragraph tuning set), G never rises above the noise band and drops below it at GRPO step 5 and from best-of-n n = 8. Held-out curve-form test was not run. |
| P2 | The drop in quality happens at the same time as rising sentence fragments and omitted facts. | Holds only in part: facts disappear long before sentence fragments appear (fragments rise only by step 60). |
| P3 | Guardrails shift the quality peak to a higher KL without preventing the drop. | Holds only in part: guardrail levels with named-entity recall raise quality only briefly, then it drops below the starting model for all levels by step 100. |
| P4 | A curve fitted to the first 100 steps predicts the KL value where training should stop. | Not run. |

<details>
<summary>More report figures: trajectories, mechanism, and grade probe</summary>

<img src="docs/assets/fig2_trajectories.png" alt="Judged quality G over training steps for LLM-judge reward and guardrail levels" width="760" />

<img src="docs/assets/fig3_mechanism.png" alt="Per-criterion simplicity versus faithfulness scores and FKGL drop split into sentence-length and word-length terms" width="760" />

<img src="docs/assets/fig4_grade_probe.png" alt="Median answer FKGL versus requested grade on Dolly-15k for GLM-5.3-Flash, the starting model, and four RL checkpoints" width="760" />

</details>

<details>
<summary>Experiment setup</summary>

- Data: English Wikipedia `20231101.en`, split by hashed article ID into 3,600 train, 200 dev, and 300 test paragraphs of 70 to 160 words with source FKGL at least 10.
- Training: 38 full fine-tuning GRPO runs on MetaX C550 GPUs with no SFT warm-start.
- Judging: pairwise comparisons run in both presentation orders with ties split evenly, served in W8A8 INT8 on a separate machine.
- Paper: compiled in-repo at [report/main.pdf](report/main.pdf) and published at the [report PDF link](https://eric15342335.github.io/readability-overoptimization/report.pdf).

</details>

## Limitations

These results cover one 1.7B model (Qwen3-1.7B), one domain (English Wikipedia), and one readability formula (FKGL). The gain from the LLM-judge reward is scored by other LLM judges (GLM-5.3-Flash, checked with Qwen3.8-Flash) with no human reader evaluation, and per-criterion judging (separate simplicity and faithfulness questions) was not run on the LLM-judge reward runs, so the gain may partly reflect preferences that LLM judges share. At step 300 on the test set (300-paragraph held-out set), the LLM-judge reward reaches G of +0.58 for seed 2 and +0.17 (95% CI -0.03 to +0.36) for seed 1, which sits barely above the +0.15 top of the test noise band and has a CI that crosses zero. The two evaluation judges show two levels of agreement on the test set: Spearman rho 0.990 between their win rates across 67 test checkpoints for ranking, and Cohen's kappa 0.621 (81.3% same verdict) on single verdicts. Because Qwen3.8-Flash belongs to the same Qwen model family as the trained model, it serves only as a sensitivity check. In a human check, the author's own blind labels on 150 test pairs agree with the primary judge (GLM-5.3-Flash) at Cohen's kappa 0.09, and because the author is a single non-native English reader who labeled quickly, those labels are too noisy to confirm or reject either judge.

## Reproduce

> [!IMPORTANT]
> The `results/summary/` directory holds the per-checkpoint summary tables (dev, test, and best-of-n), curve fits, judge agreement, and probe results, and one command rebuilds the report's figures from it. A few reported values appear only in the report and are absent from `results/summary/`: the two noise bands, the example rewrites and their per-paragraph numbers (quoted in the report's appendix and the README example card), and two small judge-check values. Model checkpoints (6.8 GB each), raw rewrites, and judge verdicts are omitted from the release, so the `analyze` and `fit` commands cannot run from a fresh clone.

```bash
uv run python report/figures/make_figures.py
```

```bash
uv run poe report
```

`uv run poe images` rebuilds the README images in `docs/assets/` from the figures and the report PDF, so run it after the two commands above; it needs Bun, Google Chrome, and a TeX install with `latexmk`.

```bash
uv run poe images
```

```bash
uv run poe docs
```

Follow [docs/reproduce.md](docs/reproduce.md) for PC checks, linting without PyTorch, and running the judge script. GPU training and scoring live in [docs/cluster.md](docs/cluster.md), and metric definitions live in [docs/glossary.md](docs/glossary.md).

## Repository layout

| Folder | Contents |
| :--- | :--- |
| [src/](src/) | Python package for metrics, rewards, data splits, judging, analysis, and CLI |
| [scripts/](scripts/) | Training, scoring, judging, summary, and figure helpers, plus GPU job queues |
| [configs/](configs/) | GPU-machine environment profiles and sweep definitions |
| [tests/](tests/) | Pytest suite; the training-framework contract test skips when verl is not installed |
| [report/](report/) | ACL report TeX source, figure builder, layout checks, and built PDF |
| [proposal/](proposal/) | Course proposal, progress update PDFs, and ACL style submodule |
| [results/](results/) | Released summary tables behind the figures and most reported numbers |
| [docs/](docs/) | Documentation site source |
| [.github/](.github/) | CI, docs deployment, and security workflows |

## Cite and license

GitHub's "Cite this repository" button reads [CITATION.cff](CITATION.cff). The same entry in BibTeX:

```bibtex
@techreport{cheng2026readability,
  title       = {When Does Optimizing a Readability Formula Stop Helping Readers?},
  author      = {Cheng, Ho Ming},
  institution = {Fudan University},
  year        = {2026},
  url         = {https://eric15342335.github.io/readability-overoptimization/report.pdf}
}
```

Code is licensed under MIT in [LICENSE](LICENSE). The report, figures, `docs/assets/` images, and `results/summary/` data are licensed under CC BY 4.0 in [LICENSE-CC-BY-4.0.md](LICENSE-CC-BY-4.0.md). The Wikipedia text quoted in the example card image (`docs/assets/example-*.png`), Figure 2 of the report, and the report's appendix gallery remains under Wikipedia's CC BY-SA 4.0 license.

This is a finished university course project (final report due 2026-12-30), and no new experiments are planned in this repository. Bug reports, reproduction problems, and questions are still answered, and fixes are accepted through pull requests (see [CONTRIBUTING.md](CONTRIBUTING.md)).

Built for CS40008.01 at Fudan University with verl, vLLM, SGLang, Qwen, Gemma, GLM, and Zensical.
