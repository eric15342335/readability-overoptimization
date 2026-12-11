"""verl 0.9 reward manager that tells ``compute_score`` when a response hit the length cap.

verl's ``naive`` manager decodes without special tokens and vLLM reports 'length' and 'stop' alike
as completed, so ``compute_score`` cannot tell a cut-off response from a finished one.

verl ships only in the cluster image, so mypy and pylint skip its imports on the PC.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from transformers import GenerationConfig
from verl import DataProto  # type: ignore[import-not-found]  # pylint: disable=import-error
from verl.experimental.reward_loop.reward_manager.naive import (  # type: ignore[import-not-found]  # pylint: disable=import-error
    NaiveRewardManager,
)


class EosNaiveRewardManager(NaiveRewardManager):  # type: ignore[misc]  # verl base is untyped
    """``naive``, plus ``extra_info["truncated"]``: the response ends without a stop token."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:  # noqa: ANN401  # verl passes these on
        """Collect the ids vLLM stops on; Qwen3 lists <|endoftext|> beside <|im_end|>."""
        super().__init__(*args, **kwargs)
        eos = GenerationConfig.from_pretrained(self.tokenizer.name_or_path).eos_token_id
        self.stop_ids = {self.tokenizer.eos_token_id, *np.atleast_1d(eos).tolist()}

    async def run_single(self, data: DataProto) -> dict[str, Any]:
        """Score the last sequence of ``data`` as ``naive`` does, with the truncation flag."""
        data = data[-1:]  # a new DataProto, so replacing its extra_info below stays local
        item = data[0]
        mask = item.batch["attention_mask"]
        # Not mask[-width:]: an empty response (vLLM returns none on abort) would take it whole.
        length = int(mask[len(mask) - item.batch["responses"].shape[-1] :].sum())
        finished = length > 0 and int(item.batch["responses"][length - 1]) in self.stop_ids
        # A copy: the rollouts of one prompt share a single extra_info dict.
        extra = dict(item.non_tensor_batch.get("extra_info", {})) | {"truncated": not finished}
        data.non_tensor_batch["extra_info"] = np.array([extra], dtype=object)
        result: dict[str, Any] = await super().run_single(data)
        return result
