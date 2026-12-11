#!/usr/bin/env bash
# Install this package into the image's Python and fail if any vendor package changed.
#   bash scripts/cluster/bootstrap.sh configs/cluster/PROFILE.env
# The constraint file pins every version already in the image; the before/after comparison catches
# what constraints cannot (direct-URL and editable vendor installs, same-version rebuilds).
set -euo pipefail
# shellcheck source=/dev/null
source "${1:?pass a profile, for example configs/cluster/metax_c550.env}"
cd "$WORK"
state=$WORK/.provision
mkdir -p "$state"
# Capture the image's own package list once and keep it. Re-freezing on a later run would take the
# baseline from an environment this script may already have changed, and the comparison below would
# then call a replaced vendor build clean.
[[ -f $state/vendor-before.txt ]] || python3 -m pip freeze > "$state/vendor-before.txt"
grep -v -e ' @ ' -e '^-e ' "$state/vendor-before.txt" > "$state/vendor-constraints.txt" || true
# pip cannot read the uv-only URL source for the spaCy model, so install that wheel by URL first.
# Nodes that cannot reach GitHub release downloads take the wheel from SPACY_WHEEL instead.
python3 -m pip install -c "$state/vendor-constraints.txt" \
    "${SPACY_WHEEL:-https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl}"
# Our extras cannot be resolved as a whole on an image whose own datasets build conflicts with its
# fsspec (MetaX verl 0.9.0: datasets 5.0.1 wants fsspec <= 2026.6.0, the image has 2026.9.0). So
# install the third-party packages the image lacks, leaving its datasets alone, then this package.
python3 -m pip install -c "$state/vendor-constraints.txt" \
    "openai>=1.100" "scipy>=1.14" "spacy>=3.8" "textstat>=0.7.10" "sentence-transformers>=5.0" \
    "peft>=0.17" "transformers>=4.56" pytest
python3 -m pip install -c "$state/vendor-constraints.txt" --no-deps -e .
python3 -m pip freeze > "$state/vendor-after.txt"
changed=$(comm -23 <(sort "$state/vendor-before.txt") <(sort "$state/vendor-after.txt") |
    { grep -v -i -e 'readability.overoptimization' -e 'readability_overoptimization' || [[ $? == 1 ]]; })
if [[ -n $changed ]]; then
    echo "Vendor packages changed or removed:"
    echo "$changed"
    exit 1
fi
python3 -m pip check || echo "pip check lists the conflicts above; compare with the image before acting"
python3 -c "from readability_overoptimization.rewards import score; print(score('An extraordinarily complicated sentence about 1854.', 'It was 1854.', 'band'))"
