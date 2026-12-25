---
hide:
  - navigation
  - toc
---

# When Does Optimizing a Readability Formula Stop Helping Readers?

Training `Qwen3-1.7B` with GRPO to lower the Flesch-Kincaid Grade Level of English Wikipedia paragraphs cuts reading grade by dropping facts, leaving judged quality below the prompted starting model.

[Read the report PDF](https://eric15342335.github.io/readability-overoptimization/report.pdf){ .md-button .md-button--primary }
[Reproduce](reproduce.md){ .md-button }
[GitHub](https://github.com/eric15342335/readability-overoptimization){ .md-button }

![Three panels. Reading grade on test: Wikipedia source 14.00, prompted starting model 9.74, LLM-judge reward 7.68 (seed 1) and 8.21 (seed 2), FKGL-reduction reward -3.40, below grade 0 from one-word replies. Per-criterion judging on 100 dev paragraphs, FKGL-reduction reward, seed 1: simplicity peaks at +1.79 and ends at -0.70 by step 60, while faithfulness falls to -5.30, the floor where every pair is lost. Judged quality G at step 300 on test: LLM-judge reward +0.17 (seed 1) and +0.58 (seed 2); with KL penalty 0.05, grade-6 target reward -0.41 and FKGL-reduction reward -1.13; with no KL penalty, grade-6 target reward -4.78 and FKGL-reduction reward -6.40, the floor. Noise band -0.24 to +0.15.](assets/hero-light.png#only-light){ .hero }
![Three panels. Reading grade on test: Wikipedia source 14.00, prompted starting model 9.74, LLM-judge reward 7.68 (seed 1) and 8.21 (seed 2), FKGL-reduction reward -3.40, below grade 0 from one-word replies. Per-criterion judging on 100 dev paragraphs, FKGL-reduction reward, seed 1: simplicity peaks at +1.79 and ends at -0.70 by step 60, while faithfulness falls to -5.30, the floor where every pair is lost. Judged quality G at step 300 on test: LLM-judge reward +0.17 (seed 1) and +0.58 (seed 2); with KL penalty 0.05, grade-6 target reward -0.41 and FKGL-reduction reward -1.13; with no KL penalty, grade-6 target reward -4.78 and FKGL-reduction reward -6.40, the floor. Noise band -0.24 to +0.15.](assets/hero-dark.png#only-dark){ .hero }

<div class="grid cards two-up" markdown>

-   :lucide-terminal: **Reproduce on a PC**

    ---

    Run tests, regenerate all figures from released CSVs, build the PDF, or judge a local rewrites file.

    [Follow the reproduction guide](reproduce.md)

-   :lucide-server: **GPU-node runbook**

    ---

    Set up the container environment and run GRPO training, best-of-n sampling, checkpoint scoring, and probes.

    [Open the cluster runbook](cluster.md)

-   :lucide-book-open: **Metric glossary**

    ---

    Definitions for judged quality `G`, drift distance `d`, the self-comparison noise band, and cumulative guardrails.

    [Read the glossary](glossary.md)

-   :lucide-file-text: **ACL report: six pages plus appendices**

    ---

    Setup, reward and guardrail comparisons, curve fits, and limitations for the Fudan University CS40008.01 project.

    [Download report.pdf](https://eric15342335.github.io/readability-overoptimization/report.pdf)

</div>

!!! warning "Released data versus rerun requirements"
    The `results/summary/` directory holds the per-checkpoint summary tables (dev, test, and best-of-n), curve fits, judge agreement, and probe results, and one command rebuilds the report's figures from it. A few reported values appear only in the report and are absent from `results/summary/`: the two noise bands, the example rewrites and their per-paragraph numbers (quoted in the report's appendix and the README example card), and two small judge-check values. The raw rewrites, judge verdicts, and training logs are attached to the [v1.1 release](https://github.com/eric15342335/readability-overoptimization/releases/tag/v1.1) as `raw-data.zip`, not stored in the repository, so the `analyze` and `fit` commands cannot run from a fresh clone alone. Model checkpoints (6.8 GB each) are not released. Full training or checkpoint scoring requires GPUs plus a judge endpoint.

## Report preview

<div class="grid cards report-preview" markdown>

-   [![Page 1 of the report When Does Optimizing a Readability Formula Stop Helping Readers?](assets/report-page1.png)](https://eric15342335.github.io/readability-overoptimization/report.pdf)

-   **When Does Optimizing a Readability Formula Stop Helping Readers?**

    6 pages plus appendices (20 pages in total, PDF)

    [Read the report (PDF)](https://eric15342335.github.io/readability-overoptimization/report.pdf){ .md-button .md-button--primary }

    ---

    **Main sections**

    - Introduction
    - Related Work
    - Experimental Setup
    - Results
    - Discussion and Iteration
    - Conclusion and Limitations

    **Appendices**

    - A. Reproducibility
    - B. Prompts and Calibration
    - C. Full Result Tables
    - D. Examples of Measured Failures
    - E. Record of Material AI Assistance
    - F. Reproduction Steps

</div>

Code is licensed under MIT; the report, figures, asset images, and summary tables are licensed under CC BY 4.0. The Wikipedia text quoted in the example card image, Figure 2 of the report, and the report's appendix gallery remains under Wikipedia's CC BY-SA 4.0 license. Built with verl, vLLM, SGLang, Qwen, Gemma, GLM, and Zensical.
