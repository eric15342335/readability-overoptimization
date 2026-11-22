#!/usr/bin/env bash
# Install this package into the image's Python and fail if any vendor package changed.
#   bash scripts/cluster/bootstrap.sh configs/cluster/PROFILE.env
# The constraint file pins every version already in the image; the before/after comparison catches
# what constraints cannot (direct-URL and editable vendor installs, same-version rebuilds).
set -euo pipefail
# shellcheck source=/dev/null
source "$1"
cd "$WORK"
if [[ -f toolkit/server-packages.sh ]]; then bash toolkit/server-packages.sh; fi
python3 -m pip freeze > /tmp/vendor-before.txt
grep -v -e ' @ ' -e '^-e ' /tmp/vendor-before.txt > /tmp/vendor-constraints.txt || true
# pip cannot read the uv-only URL source for the spaCy model, so install that wheel by URL first.
python3 -m pip install -c /tmp/vendor-constraints.txt \
    "https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"
python3 -m pip install -c /tmp/vendor-constraints.txt -e ".[models]" pytest
python3 -m pip freeze > /tmp/vendor-after.txt
changed=$(comm -23 <(sort /tmp/vendor-before.txt) <(sort /tmp/vendor-after.txt) | grep -v -i '^-e .*readability' || true)
if [[ -n $changed ]]; then
    echo "Vendor packages changed or removed:"
    echo "$changed"
    exit 1
fi
python3 -m pip check || echo "pip check lists the conflicts above; compare with the image before acting"
python3 -c "from readability_overoptimization.rewards import score; print(score('An extraordinarily complicated sentence about 1854.', 'It was 1854.', 'band'))"
