"""Step 4 — Continual Pre-Training (CPT) Loop & Loss Analysis (Part A, 2 Marks).

Responsibilities (to be implemented by Worker 4 per PLAN.md):
- Wrap ``data/packed_train.parquet`` in a PyTorch Dataset and configure Hugging Face ``Trainer``
  using the active hardware profile (``t4_kaggle`` or ``a100_bits``) with dynamic bf16/fp16 dtype.
- Attach a custom ``TrainerCallback`` to record step-level training loss, verify starting loss
  is within the pretrained regime (~2-4), and plot loss vs. step to ``evidence/``.
- Save the final CPT model checkpoint and unmodified tokenizer under ``checkpoints/``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

DEFAULT_CONFIG_PATH = Path("configs/run_config.yaml")
VALID_PROFILES = ("t4_kaggle", "a100_bits")


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for Step 4."""
    parser = argparse.ArgumentParser(
        description="Step 4: Run Continual Pre-Training (CPT) and record loss curves."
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
    """CLI entrypoint stub for Step 4."""
    args = build_parser().parse_args(argv)
    raise NotImplementedError(
        f"step4_cpt_train is a bootstrap stub (profile={args.profile}, config={args.config}). "
        "Implement on a dedicated feat/* Worker branch per PLAN.md."
    )


if __name__ == "__main__":
    main()
