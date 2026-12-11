# Released summary data

The small tables behind the report's numbers and figures. The raw rewrites and judge verdicts are
not released. `uv run python scripts/release_summary.py` rebuilds every file here except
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
- `judge-agreement.csv`: per checkpoint (file, kind, n), the pairs both judges read and the win rate and G under GLM-5.3-Flash and under qwen3.8-flash; made by `release_summary.py`.
- `judge-agreement-summary.csv`: rows, checkpoints, Spearman of per-checkpoint win rates, mean and max difference, raw agreement, Cohen's kappa and linear-weighted kappa (classes win, split, loss), and the coverage of the partial qwen run; made by `release_summary.py`.
- `probe-summary.csv`: grade-probe mean FKGL with 95% CI, error against the asked grade, slope, words and invalid rate per model and condition; made by `uv run python scripts/grade_probe.py summary --inputs .scratch/probe/answers/answers-*.jsonl --csv results/summary/probe-summary.csv`.
- `probe-medians.csv`: grade-probe median FKGL of valid answers per model and condition; made by `release_summary.py`.
- `teacher-fkgl.csv`: mean FKGL, mean words and invalid count over the 300 test rewrites of GLM-5.3-Flash, the starting-model sample and the fixed reference rewrite; made by `release_summary.py`.
