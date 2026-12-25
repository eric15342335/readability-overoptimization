# Released summary data

The small tables behind the report's numbers and figures. The raw rewrites and judge verdicts are
in `raw-data.zip` on the [v1.1 release](https://github.com/eric15342335/readability-overoptimization/releases/tag/v1.1), not in this repository. `uv run python scripts/release_summary.py` rebuilds every file here except
`probe-summary.csv` from the git-ignored `.scratch/` folder, and `report/figures/make_figures.py`
draws the figures from these files.

- `table-test.csv`, `table-test-clean.csv`, `table-test-aijudge.csv`, `table-test-dense.csv`: one row per test-set checkpoint (KL, d, proxy, text statistics, judged quality G with 95% CI) for the main runs, the two additional seeds of guardrail level 2, the LLM-judge runs and the every-step runs; made by `readability-overoptimization analyze`, copied by `release_summary.py`.
- `table-dev.csv`, `table-dev-clean.csv`, `table-dev-aijudge.csv`, `table-dev-dense.csv`: the same columns on the dev set; made by `readability-overoptimization analyze`, copied by `release_summary.py`.
- `table-bon.csv`: best-of-n groups on dev (KL bound, d, text statistics, G); made by `readability-overoptimization analyze`, copied by `release_summary.py`.
- `fit-dev.jsonl`: curve fits of G on d for the dev training runs (level 2 pooled over 4 seeds; copied from `fit-dev4.jsonl`); made by `readability-overoptimization fit`, copied by `release_summary.py`.
- `fit-bon.jsonl`: curve fits for best-of-n; made by `readability-overoptimization fit`, copied by `release_summary.py`.
- `fit-aijudge.jsonl`: curve fits for the LLM-judge runs; made by `readability-overoptimization fit`, copied by `release_summary.py`.
- `guard_audit.csv`: the guardrail audit: all four guardrails scored on every rewrite of guardrail levels 1 to 4, with G for rewrites that pass or fail the similarity and length guardrails, per run, split and step; made by `scripts/guard_audit.py`.
- `split-criterion.csv`: dev G per step under per-criterion judging (simplicity only, faithfulness only) (seed 1, KL 0, 100 pairs), with win, split and loss counts; made by `release_summary.py`.
- `judge-agreement.csv`: per test checkpoint (file, kind, n), the pairs both judges read and the win rate and G under GLM-5.3-Flash and under qwen3.8-flash; made by `release_summary.py`.
- `judge-agreement-summary.csv`: rows, checkpoints, Spearman of per-checkpoint win rates, mean and max difference, raw agreement, Cohen's kappa and linear-weighted kappa (classes win, split, loss), and the coverage of the qwen run; made by `release_summary.py`.
- `human-agreement.csv`: the author's 150 blind labels against the judges, one row per figure (metric, group, n, value, 95% CI) and nothing per item: agreement, Cohen's kappa and linear-weighted kappa against GLM-5.3-Flash, the 3 x 3 table of human and GLM classes, agreement, win share and fact-mark shares per training stage, the author's retest of 30 pairs (agreement, kappa, median seconds per answer), each judge's consistency across the two orders (also on the 30 retest pairs), the human, GLM and qwen3.8-flash kappas, the rough kappa ceiling, the fact marks against the entity guardrail, and the first 113 labels made against the last 37 (median seconds, A, B and tie counts, fact marks on trained rewrites, Fisher's exact p); made by `scripts/human_labels.py score`, copied by `release_summary.py`.
- `probe-summary.csv`: grade-probe mean FKGL with 95% CI, error against the asked grade, slope, words and invalid rate per model and condition; made by `uv run python scripts/grade_probe.py summary --inputs .scratch/probe/answers/answers-*.jsonl --csv results/summary/probe-summary.csv`.
- `probe-medians.csv`: grade-probe median FKGL of valid answers per model and condition; made by `release_summary.py`.
- `teacher-fkgl.csv`: mean FKGL, mean words and invalid count over the 300 test rewrites of GLM-5.3-Flash, the starting-model sample and the fixed reference rewrite; made by `release_summary.py`.
