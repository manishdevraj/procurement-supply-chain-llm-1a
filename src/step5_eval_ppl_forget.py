"""Step 5 — CPT Evaluation: Domain Perplexity & Catastrophic Forgetting (Part A, 2 Marks).

Responsibilities (to be implemented by Worker 5 per PLAN.md):
- Step 5A: Evaluate cross-entropy loss (no grad) on the held-out 10% domain eval set
  (``data/packed_eval.parquet``) for both Base and CPT models; compute PPL and % reduction.
- Step 5B: Run Base vs. CPT inference on the 3 ``general_forgetting_prompts`` and the 3 locked
  ``benchmark_prompts``; emit side-by-side comparison artifacts with Retained/Degraded verdicts
  into ``evidence/``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

DEFAULT_CONFIG_PATH = Path("configs/run_config.yaml")
VALID_PROFILES = ("t4_kaggle", "a100_bits")


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for Step 5."""
    parser = argparse.ArgumentParser(
        description="Step 5: Evaluate domain perplexity reduction and catastrophic forgetting."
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
    """CLI entrypoint stub for Step 5."""
    args = build_parser().parse_args(argv)
    raise NotImplementedError(
        f"step5_eval_ppl_forget is a bootstrap stub (profile={args.profile}, config={args.config}). "
        "Implement on a dedicated feat/* Worker branch per PLAN.md."
    )


if __name__ == "__main__":
    main()
