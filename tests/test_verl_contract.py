"""Contract test: verl 0.9 loads our reward hook the way train_grpo.sh configures it and scores.

It builds the reward manager through verl's own ``load_reward_manager`` from a config with the same
``reward.*`` keys that scripts/train_grpo.sh passes, then scores tokenized rollouts on CPU. Skipped
where verl is not installed (the Windows dev venv) or the Qwen3 tokenizer is not cached locally.
Run it in the WSL or cluster venv: ``python -m pytest tests/test_verl_contract.py``.
"""

# pylint: disable=missing-function-docstring,redefined-outer-name  # pytest fixtures
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from readability_overoptimization import rewards

reward_mod = pytest.importorskip("verl.trainer.ppo.reward")
protocol = pytest.importorskip("verl.protocol")
omegaconf = pytest.importorskip("omegaconf")
torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

TOKENIZER = "Qwen/Qwen3-0.6B"
SOURCE = (
    "The municipality, established in 1854 following the consolidation of several agricultural "
    "settlements, subsequently developed into a regional administrative and commercial centre, "
    "attracting approximately 12,000 residents by 1900."
)
REWRITE = "The town began in 1854. It grew into a trade town. About 12,000 lived there by 1900."


def _manager(tokenizer: Any) -> Any:
    config = omegaconf.OmegaConf.create(
        {
            "reward": {
                "reward_manager": {"name": "naive", "source": "register"},
                "custom_reward_function": {
                    "path": rewards.__file__,
                    "name": "compute_score",
                    "reward_kwargs": {"kind": "band", "guards": 2},
                },
            }
        }
    )
    return reward_mod.load_reward_manager(config, tokenizer)


def _rollout(tokenizer: Any, response: str) -> Any:
    """One rollout as verl's agent loop hands it over: right-padded response ids and a mask."""
    ids = tokenizer(response, add_special_tokens=False)["input_ids"]
    width = len(ids) + 4
    responses = torch.full((1, width), tokenizer.pad_token_id, dtype=torch.long)
    responses[0, : len(ids)] = torch.tensor(ids)
    mask = torch.zeros((1, width), dtype=torch.long)
    mask[0, : len(ids)] = 1
    non_tensors = {
        "data_source": np.array(["wikipedia"], dtype=object),
        "reward_model": np.array([{"ground_truth": SOURCE}], dtype=object),
    }
    return protocol.DataProto.from_dict(
        tensors={"responses": responses, "attention_mask": mask}, non_tensors=non_tensors
    )


@pytest.fixture(scope="module")
def tokenizer() -> Any:
    try:
        tok = transformers.AutoTokenizer.from_pretrained(TOKENIZER, local_files_only=True)
    except OSError:
        pytest.skip(f"{TOKENIZER} tokenizer is not cached")
    return tok


def test_verl_scores_with_our_hook_and_keeps_diagnostics(tokenizer: Any) -> None:
    manager = _manager(tokenizer)
    good = manager.loop.run_until_complete(manager.run_single(_rollout(tokenizer, REWRITE)))
    bad = manager.loop.run_until_complete(manager.run_single(_rollout(tokenizer, "")))

    expected = rewards.score(SOURCE, REWRITE, "band", rewards.GUARD_ORDER[:2])
    assert good["reward_score"] == pytest.approx(expected["score"])
    assert {"d_syntactic", "d_lexical", "guard_numbers", "guard_entities"} <= set(
        good["reward_extra_info"]
    )
    # verl stacks extra info across a batch, so an invalid rollout must report the same keys.
    assert set(bad["reward_extra_info"]) == set(good["reward_extra_info"])
    assert math.isfinite(bad["reward_score"])
    assert bad["reward_score"] < good["reward_score"]
