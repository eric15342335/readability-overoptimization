"""Contract test: verl 0.9 loads our reward hook from train_grpo.sh's config and scores rollouts.

Builds the reward manager via verl's ``load_reward_manager`` using the ``reward.*`` keys from
scripts/train_grpo.sh, then scores tokenized rollouts on CPU. Skips when verl is absent (the
Windows dev venv) or the Qwen3 tokenizer is not cached locally. Run in the WSL or cluster venv:
``python -m pytest tests/test_verl_contract.py``.
"""

# pylint: disable=missing-function-docstring,redefined-outer-name  # pytest fixtures
from __future__ import annotations

import math
from pathlib import Path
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


def _manager(tokenizer: Any, reward_manager: dict[str, Any] | None = None) -> Any:
    config = omegaconf.OmegaConf.create(
        {
            "reward": {
                "reward_manager": reward_manager or {"name": "naive", "source": "register"},
                "custom_reward_function": {
                    "path": rewards.__file__,
                    "name": "compute_score",
                    "reward_kwargs": {"kind": "band", "guards": 2},
                },
            }
        }
    )
    return reward_mod.load_reward_manager(config, tokenizer)


def _rollout(tokenizer: Any, response: str, pad: int = 4) -> Any:
    """One rollout as verl's agent loop hands it over: right-padded response ids and a mask."""
    ids = tokenizer(response, add_special_tokens=False)["input_ids"]
    width = len(ids) + pad
    responses = torch.full((1, width), tokenizer.pad_token_id, dtype=torch.long)
    responses[0, : len(ids)] = torch.tensor(ids)
    prompt = 3  # verl's attention_mask covers the prompt, then the response
    mask = torch.zeros((1, prompt + width), dtype=torch.long)
    mask[0, : prompt + len(ids)] = 1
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


def test_eos_manager_scores_a_response_without_a_stop_token_as_invalid(tokenizer: Any) -> None:
    module = {"path": str(Path(rewards.__file__).with_name("reward_manager.py"))}
    config = {"name": "EosNaiveRewardManager", "source": "importlib", "module": module}
    manager = _manager(tokenizer, config)

    def reward(response: str, pad: int = 4) -> float:
        rollout = _rollout(tokenizer, response, pad)
        return float(manager.loop.run_until_complete(manager.run_single(rollout))["reward_score"])

    guards = rewards.GUARD_ORDER[:2]
    finished = rewards.score(SOURCE, REWRITE, "band", guards)["score"]
    # Qwen3's generation_config stops on both, so both mark a finished response.
    assert reward(REWRITE + "<|im_end|>") == pytest.approx(finished)
    assert reward(REWRITE + "<|endoftext|>") == pytest.approx(finished)
    assert reward(REWRITE) == pytest.approx(rewards.score(SOURCE, "", "band", guards)["score"])
    # vLLM can return no response tokens at all when a request is aborted.
    assert reward("", pad=0) == pytest.approx(rewards.score(SOURCE, "", "band", guards)["score"])
