"""Step 2 — Document-Level Splitting, Tokenization & Sequence Packing (Part A, 2 Marks).

Responsibilities (to be implemented by Worker 2 per PLAN.md):
- Split cleaned ``domain_corpus/*.txt`` documents at the WHOLE-DOCUMENT level (90% train / 10% eval)
  BEFORE tokenization and packing to guarantee zero document overlap between train and eval sets.
- Load ONLY the pretrained tokenizer of the profile's model (never train/modify vocabulary).
- Wrap each document with BOS/EOS boundary tokens, concatenate into flat streams, and slice into
  fixed-length ``block_size`` chunks.
- Persist packed datasets to ``data/packed_train.parquet`` and ``data/packed_eval.parquet`` and
  emit token/sequence audit statistics to ``evidence/``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

DEFAULT_CONFIG_PATH = Path("configs/run_config.yaml")
VALID_PROFILES = ("t4_kaggle", "a100_bits")


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for Step 2."""
    parser = argparse.ArgumentParser(
        description="Step 2: Document-level split, tokenize, and pack CPT sequences to Parquet."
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
    """CLI entrypoint stub for Step 2."""
    args = build_parser().parse_args(argv)
    raise NotImplementedError(
        f"step2_tokenize_pack is a bootstrap stub (profile={args.profile}, config={args.config}). "
        "Implement on a dedicated feat/* Worker branch per PLAN.md."
    )


if __name__ == "__main__":
    main()
