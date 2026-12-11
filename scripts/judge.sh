#!/usr/bin/env bash
# Judge rewrites on the PC against the judge API that .env describes; verdicts go beside the input.
#   scripts/judge.sh REWRITES.jsonl [more judge options, such as --limit-per-group 100]
# See docs/cluster.md#judge-rewrites-on-the-pc.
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
# reasoning_effort and --max-tokens shape the verdicts, so they live here and not in .env.
args=()
for model in $JUDGE_MODELS; do
    args+=(--judge "$JUDGE_BASE_URL" "$model" --judge-extra-body "$model" '{"reasoning_effort": "max"}')
done
uv run --project "$root" --frozen readability-overoptimization judge "${args[@]}" \
    --workers "$JUDGE_MAX_CONCURRENCY" --max-tokens 16384 --verdicts "${in%.jsonl}.verdicts.jsonl" "$@" "$in"
