#!/usr/bin/env bash
# Create a Linux CUDA environment with verl 0.9.0 and vLLM for development and smoke tests on the
# RTX 3090 host or WSL2. Vendor clusters keep their own images and use scripts/cluster/bootstrap.sh.
#   bash scripts/setup_cuda_host.sh [VENV_DIR]
set -euo pipefail
venv=${1:-$HOME/.venvs/readability}
command -v uv > /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH=$HOME/.local/bin:$PATH
uv venv --python 3.12 "$venv"
# shellcheck source=/dev/null
source "$venv/bin/activate"
# verl 0.9.0 imports transfer_queue in its trainer but does not declare it.
uv pip install "verl[vllm]==0.9.0" "TransferQueue==0.1.8" -e ".[models]" pytest
echo "Before scripts/smoke.sh, in this shell: source $venv/bin/activate"
python -c "import verl, vllm, torch; print(verl.__version__, vllm.__version__, torch.__version__, torch.cuda.get_device_name(0))"
