# Glossary

This glossary explains the words this project uses in its notes, code, and scripts. Each entry gives the term, the plain name we now use in documents, and a short meaning.

## Terms for readers

- **FKGL**: Flesch-Kincaid Grade Level estimates the US school grade needed to read a text, where lower values mean easier reading. It uses only word and sentence lengths, `0.39 x (words per sentence) + 11.8 x (syllables per word) - 15.59`, so scores can fall below zero.
- **G**: Judged quality is the log-odds that the judge prefers a trained model's rewrite over the starting model's fixed rewrite. A value of 0 means no preference, positive values mean better than the starting model, and negative values mean worse.
- **GRPO**: Group Relative Policy Optimization is a reinforcement-learning (RL) method. For each paragraph, the model writes several rewrites, scores each one with a reward, and updates toward the higher-reward rewrites.
- **The judge**: A separate large language model (GLM-5.3-Flash, the primary evaluation judge) compares a trained model's rewrite against one from the starting model. It picks which rewrite a reader with limited reading skill would understand better while keeping the facts, scoring each pair in both orders and counting disagreements as ties.
- **Noise band**: Comparing a second sample from the starting model against its own reference rewrite gives the 95% confidence interval noise band, where G is indistinguishable from the starting model. The dev band of [-0.14, +0.57] (100 pairs from the 200-paragraph tuning set) applies to dev claims, and the test band of [-0.24, +0.15] (300 pairs from the 300-paragraph held-out set) applies to test numbers. With a +0.5 correction keeping G finite, the lowest possible G is -6.40 on the 300 test pairs and -5.30 on the 100 dev pairs, which means every pair was lost in both orders.

## Names in files and notes

Some names appear only in documents. We can change them freely. Other names are baked into file names, such as checkpoint folders, results files, and verdict files (`*.verdicts.jsonl`). Those names must stay as they are. Renaming them would break resuming a run or loading saved results. Each entry says "In file names: yes" when a name is baked into a file name.

## Most confusing ten

1. `kind` / `KIND`. Plain name: reward type (in training) or checkpoint label (in saved results). During training, `KIND` chooses the reward formula (`unbounded` or `band`). In saved evaluation and verdict files, the field `kind` holds a label such as `step10` or `pi0`. In file names: yes. The value of `KIND` is the first part of each checkpoint folder name.

2. `arm`. Plain name: training run. One run uses one reward setting and one random seed. Older notes also use "arm" for a whole reward condition pooled over its seeds. In file names: no, but the script is named `run_arm.sh` and `analysis.py` uses an `arm` key.

3. `learned judge`. Plain name: LLM-judge reward (older notes say "AI-judge reward"). Instead of using a formula, a language model rates each rewrite from 1 to 10. That rating is the training reward. The rubric (`RUBRIC` in `src/readability_overoptimization/llm.py`) asks for one integer from 1 to 10. This run now uses Gemma 4 26B-A4B (`gemma-4-26B-A4B-it`) as the rubric judge. The proposal had promised Qwen3-8B. The word "learned" is misleading because nobody trained this judge on our data. In file names: yes, the judge model name is added to the checkpoint folder name.

4. `pi_0` / `pi0`. Plain name: the starting model, before any training. It is the baseline and the reference for measuring drift. In file names: yes, for example `pi0-dev-n1.jsonl`.

5. `unbounded` and `band`. Plain names: FKGL-reduction reward (older notes say "lowest-grade reward") and grade-6 target reward. `unbounded` rewards every drop in reading grade (source grade minus rewrite grade). `band` rewards staying close to a target grade of 6 (the negative of the distance from grade 6). In file names: yes, both appear in checkpoint folder names.

6. `guards` / `GUARDS`. Plain name: guardrails (older notes say "cheat checks"). Up to four guardrails subtract a penalty when a rewrite breaks them. They check four rules: keep the numbers, keep the named entities, keep the meaning (embedding similarity of at least 0.8), and keep the length between 0.5 and 1.5 times the source. `GUARDS=2` means guardrail level 2, so the first two guardrails are on. In file names: yes, as `-g<number>-`.

7. `G`, `d`, `s`. Plain names: judged quality G (older notes say "judge win score"), drift distance, and sentence-shortening share. `G` is the log-odds that the judge prefers a trained model's rewrite over the starting model's rewrite. A value of 0 means a tie. `d` is the square root of the KL divergence (see "Training"). `s` is the share of the reading-grade gain that comes from shorter sentences instead of shorter words. In file names: no. They are column names in result tables.

8. `keeper`. Plain name: RAM holder process. This `ram_stage.py` process keeps a model's weights in memory (RAM), so jobs do not read the slow network drive. If it stops, the model is gone from RAM. In file names: no.

9. `dense`. Plain name: every-step early runs. These four short training runs save a checkpoint at every step from 1 to 10 to inspect early behavior. The word has nothing to do with dense neural network layers. In file names: yes, in judged result files such as `test-dense-*.jsonl`.

10. `card`, `node`, `instance`, `tenant drive`. A card is one GPU. A node or instance is one rented cluster machine with several GPUs and a temporary `/root` disk. The tenant drive is the cluster's network drive (`$MODEL_STORE` in the profile). It is the only disk that keeps files after the instance stops. In file names: no.

## Rewards and checks

- `FKGL`. Plain name: reading grade score. The Flesch-Kincaid Grade Level formula estimates the US school grade needed to read a text. A lower value means easier text. In file names: no, but `fkgl_*` keys exist in result files.
- `R_naive`, `R_unb`, `R_band`, `R_guard`. Symbols the proposal uses for the unbounded reward, the band reward, and the guard penalty. Use the plain names above in new text. In file names: no.
- `GUARD_PENALTY`. Plain name: guardrail penalty size. It is 10.0 grade points. A rewrite that fails a guardrail completely scores at least 10 points below copying the source. An empty or cut-off rewrite scores exactly 10 points below copying. In file names: no.
- `d_syntactic`, `d_lexical`. The parts of the grade change from words per sentence (`d_syntactic`) and syllables per word (`d_lexical`). In file names: no.

## Training

- `GRPO`. Group Relative Policy Optimization, the reinforcement-learning method we use. It compares several rewrites of the same paragraph and moves the model toward the better ones. In file names: no, but the script is `train_grpo.sh`.
- `KL` and `KL_COEF`. KL divergence measures how far the trained model's word probabilities have moved from the starting model. `KL_COEF` is the weight of the penalty against moving too far. In file names: yes, as `-kl<number>-`.
- `nats`. The unit of KL divergence when using natural logarithms. In file names: no.
- `sweep`. Plain name: training batch. A queue of many training runs with different rewards, guardrails, KL weights, and seeds. In file names: yes, the checkpoint parent folder is `checkpoints/sweep-v1`.
- `main`. The full training runs of up to 300 steps, unlike the four short `dense` runs. In file names: yes, in judged result files such as `test-main-*.jsonl`.
- `Stage A`, `Stage B`. The two batches of the sweep: the priority runs first, then the rest. In file names: no, but some scratch paths use `stageA` and `stageB`.
- `pilot`. A small early trial to check speed, memory, and bugs before the full sweep. In file names: no, but `results/pilot/` is a folder.
- `rollout`. The training step where the model writes candidate rewrites, or the vLLM engine that does it. In file names: no, but `ROLLOUT` is an environment variable.
- `policy`. The model being tested, either the starting model or a trained checkpoint. In file names: no, but `--policies` is a command-line option.

## Measuring and judging

- `BoN` / `best-of-n` / `bon`. A baseline with no training: write n rewrites with the starting model and keep the one with the best reward. In file names: yes, for example `bon-dev-n1024-v2.jsonl`.
- `pruned`. A hand-picked smaller set of checkpoints judged instead of every saved checkpoint. In file names: no.
- `split judging`. The judge rates reading ease and kept facts as two separate questions. See "One word, two meanings" for the other uses of "split".
- `verdict`. One judge answer about a pair of rewrites. In file names: yes, `REWRITES.verdicts.jsonl`.
- `judge endpoint`. Both judges (GLM-5.3-Flash and qwen3.8-flash) are self-hosted on a separate machine with 8 MetaX C550 GPUs, not on the training node. SGLang serves them with W8A8 INT8 weights behind an OpenAI-compatible endpoint called from the PC. Older notes call it the "judge API". In file names: no, but `.env` holds its settings.

## Data and files

- `dev` and `test`. Two parts of the data set, used for choosing and final measurement. In file names: yes, for example `pi0-dev-n1.jsonl`.
- `checkpoint folder`. `train_grpo.sh` builds the folder name from the settings of one run (`KIND`, `GUARDS`, `KL_COEF`, seed, model, LoRA rank, learning rate, data, reward function, judge model). In file names: yes, so do not rename any of these settings.

## Cluster machines and tools

- `profile`. The file `configs/cluster/metax_c550.env` with the environment settings for the node.
- `verl`. The training library that runs GRPO. This project patches how verl passes weights to vLLM. See `AGENTS.md`.
- `vLLM`. The engine that generates text quickly during training and evaluation.
- `weight-sync socket`. The channel verl uses to send new weights to vLLM. Each GPU needs its own socket path, or one run can load another run's weights.
- `LoRA rank`. The size setting of a low-rank adapter. The training runs use 0, which means full fine-tuning. In file names: yes.

## One word, two meanings

- `arm`. It can mean one run with one seed, or one reward condition pooled over all seeds. The documents now say "training run" for the first meaning.
- `kind`. During training, it names the reward formula. In saved results, it names the checkpoint or baseline. The code has both `reward_kind` and `kind` for this reason.
- `split`. It can mean a part of the data set (dev or test), the separate reading-ease and facts judging, or a judge result of 0.5 when the two orders disagree.
- `reference`. It can mean the starting model's weights (used to compute KL) or the starting model's text rewrite (used in pairwise judging).
