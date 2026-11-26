"""Write an untrained LoRA adapter with small random weights for a base model.

The smoke test serves it next to the base model to check LoRA serving and the KL estimate end to
end without a training run: the base model against itself should give a KL near 0, and this
adapter a clearly positive one.

    python scripts/make_random_lora.py MODEL OUT_DIR [--rank 8]
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    """Parse the arguments and save the adapter (adapter_config.json, adapter_model.safetensors)."""
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("model")
    p.add_argument("out", type=Path)
    p.add_argument("--rank", type=int, default=8)
    args = p.parse_args()

    base = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype="auto")
    # init_lora_weights=False draws both LoRA matrices at random (PEFT's default zeroes one, which
    # would leave the model unchanged). lora_alpha=1 scales the update down so the text stays
    # readable while the token distribution still moves.
    config = LoraConfig(
        r=args.rank, lora_alpha=1, target_modules="all-linear", init_lora_weights=False
    )
    get_peft_model(base, config).save_pretrained(args.out)
    print(f"random LoRA adapter (rank {args.rank}) saved to {args.out}")


if __name__ == "__main__":
    main()
