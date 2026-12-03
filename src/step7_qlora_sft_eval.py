"""Step 7 — QLoRA Instruction Fine-Tuning & Comparative Evaluation (Part B2 & B3, 3 Marks).

Responsibilities (to be implemented by Worker 7 per PLAN.md):
- Load the Step 4 CPT checkpoint in 4-bit NF4 quantization (``bitsandbytes``) with dynamic
  compute dtype (``bf16`` if supported else ``fp16``).
- Attach the profile's LoRA adapter (Adapter B on ``t4_kaggle``; Adapter C on ``a100_bits``) and
  fine-tune with ``trl.SFTTrainer`` formatted via the model's chat template on the 80% SFT train set.
- Evaluate the trained QLoRA adapter on the 3 locked ``benchmark_prompts`` (and held-out SFT eval)
  and save Base vs. CPT vs. QLoRA-SFT comparison tables and plots under ``evidence/``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

DEFAULT_CONFIG_PATH = Path("configs/run_config.yaml")
VALID_PROFILES = ("t4_kaggle", "a100_bits")


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for Step 7."""
    parser = argparse.ArgumentParser(
        description="Step 7: Fine-tune CPT checkpoint with QLoRA and run comparative evaluation."
    )
    parser.add_argument(
        "--profile",
        choices=VALID_PROFILES,
        default="t4_kaggle",
        help="Hardware/model execution profile defined in configs/run_config.yaml.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to run_config.yaml.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint stub for Step 7."""
    args = build_parser().parse_args(argv)
    raise NotImplementedError(
        f"step7_qlora_sft_eval is a bootstrap stub (profile={args.profile}, config={args.config}). "
        "Implement on a dedicated feat/* Worker branch per PLAN.md."
    )


if __name__ == "__main__":
    main()
