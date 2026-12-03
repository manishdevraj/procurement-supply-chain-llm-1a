"""Step 6B — Automated SFT Dataset Quality Audit & SME Spot-Check Sampling (Part B1 Guardrail).

Responsibilities (to be implemented by Worker 6 per PLAN.md):
- Validate ``data/instruction_dataset.jsonl`` against Variant 6 thresholds in ``configs/run_config.yaml``:
  - >= 40 pairs (target 200), 80/20 train/eval split
  - >= 30 words and <= 3 sentences per response
  - <= 20% question template share
  - <= 8 max verbatim n-gram overlap and <= 0.55 ROUGE-L precision against source chunks
- Export a stratified 15-sample SME spot-check markdown worksheet and machine-readable audit JSON
  under ``evidence/``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

DEFAULT_CONFIG_PATH = Path("configs/run_config.yaml")
VALID_PROFILES = ("t4_kaggle", "a100_bits")


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for Step 6B."""
    parser = argparse.ArgumentParser(
        description="Step 6B: Audit SFT dataset quality gates and sample SME spot-check items."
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
    """CLI entrypoint stub for Step 6B."""
    args = build_parser().parse_args(argv)
    raise NotImplementedError(
        f"step6b_audit_sft_dataset is a bootstrap stub (profile={args.profile}, config={args.config}). "
        "Implement on a dedicated feat/* Worker branch per PLAN.md."
    )


if __name__ == "__main__":
    main()
