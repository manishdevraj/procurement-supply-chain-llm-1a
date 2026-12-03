"""Step 3 — Model Loading, Architecture Audit & Baseline Inference (Part A, 2 Marks).

Responsibilities (to be implemented by Worker 3 per PLAN.md):
- Load the profile's pretrained causal LM via ``AutoModelForCausalLM.from_pretrained()`` using
  dynamic dtype selection (``bf16`` if ``torch.cuda.is_bf16_supported()`` else ``fp16``).
- Audit total trainable parameters, decoder layer count, attention heads, hidden size, head dim,
  and assert ``lm_head.out_features == model.config.vocab_size``.
- Run baseline generation on the 3 locked domain ``benchmark_prompts`` from ``configs/run_config.yaml``
  and persist the architecture audit and baseline outputs under ``evidence/``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

DEFAULT_CONFIG_PATH = Path("configs/run_config.yaml")
VALID_PROFILES = ("t4_kaggle", "a100_bits")


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for Step 3."""
    parser = argparse.ArgumentParser(
        description="Step 3: Audit pretrained base model architecture and record baseline inferences."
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
    """CLI entrypoint stub for Step 3."""
    args = build_parser().parse_args(argv)
    raise NotImplementedError(
        f"step3_audit_baseline is a bootstrap stub (profile={args.profile}, config={args.config}). "
        "Implement on a dedicated feat/* Worker branch per PLAN.md."
    )


if __name__ == "__main__":
    main()
