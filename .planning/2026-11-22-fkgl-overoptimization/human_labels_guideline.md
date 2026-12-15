# Guideline for the human labels

This guideline is fixed before any labelling starts, and it is committed to git first. The plan
that goes with it is `human_labels_plan.md`.

## What each screen shows

- The source paragraph, taken from English Wikipedia.
- Two rewrites of it, A and B. One rewrite comes from a trained model and the other from the
  starting model, but the screen does not say which. The side of each rewrite is random.

## The question

Which rewrite would an adult with limited reading skill understand more easily?

- Count choppy or broken phrasing against a rewrite.
- Count any fact that a rewrite drops, changes or adds against it. Compare each rewrite with the
  source to check this.
- Do not prefer a rewrite only because it is longer or shorter.

Press 1 if A is better, 2 if B is better, and 3 for a tie.

## When to answer "tie"

Answer "tie" only when neither rewrite is clearly better: both are about equally easy and about
equally faithful, or each one has a flaw of about the same weight. If one rewrite is even a little
better and you can say why, pick it.

## The "gets a fact wrong" boxes

Tick the box under a rewrite if that rewrite drops, changes or adds at least one fact from the
source. Leave it empty if you are not sure. Tick each box on its own: both, one or neither can be
ticked, whatever the answer to the main question is. The hotkey is Q for A and W for B.

## Rules while labelling

1. Do not open any GLM verdict file, result table or the answer key (`key.jsonl`) until all 150
   labels are saved and exported.
2. Do not search for a paragraph's source run or step.
3. Label in sittings of at most about 45 minutes, so tiredness does not change the answers.
4. Do not go back and change a saved answer, unless you pressed the wrong key by mistake.
5. The 30 retest screens come after the last of the 150 (planned 7 days later, shortened on
   2026-12-14 and again on 2026-12-16; the plan says why). Do not look at your
   first answers before or during the retest.
6. If the test-retest kappa is below 0.4, relabel all 150 in a fresh pass with newly shuffled
   sides. Never relabel a single item because a judge disagreed with it.
