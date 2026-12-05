#!/usr/bin/env bash
# Judge rewrites on the PC against the judge API that .env describes (see .env.example):
#   scripts/judge.sh REWRITES.jsonl [more cli.py judge options, such as --limit-per-group 100]
# The verdicts go to REWRITES.verdicts.jsonl, where `analyze` and `fit` look for them. Every judge
# thinks at the API's highest effort ("max" in its reasoning_effort list). The reasoning comes back
# apart from the answer, so the letter parser sees only the answer; the token cap covers both.
# These two settings shape the verdicts, so they live here and not in .env.
set -euo pipefail
in=${1:?pass a rewrites .jsonl file}
shift
root=$(cd "$(dirname "$0")/.." && pwd)
set -a
# shellcheck source=/dev/null
source "$root/.env"
set +a
: "${JUDGE_API_KEY:?set it in .env}" "${JUDGE_BASE_URL:?set it in .env}"
: "${JUDGE_MODELS:?set it in .env}" "${JUDGE_MAX_CONCURRENCY:?set it in .env}"
args=()
for model in $JUDGE_MODELS; do
    args+=(--judge "$JUDGE_BASE_URL" "$model" --judge-extra-body "$model" '{"reasoning_effort": "max"}')
done
uv run --project "$root" --frozen readability-overoptimization judge "${args[@]}" \
    --workers "$JUDGE_MAX_CONCURRENCY" --max-tokens 16384 --verdicts "${in%.jsonl}.verdicts.jsonl" "$@" "$in"
