"""Step 6 — Synthetic Instruction Dataset Generation via Gemini (Part B1, 2 Marks).

Responsibilities (to be implemented by Worker 6 per PLAN.md):
- Generate grounded instruction-response pairs from ``domain_corpus/*.txt`` via ``google-genai``.
- Enforce the mandatory prompt directive verbatim:
  "Each response must be a concise 1–3 sentence answer in your own words. Do not copy text verbatim."
- Write final JSONL deliverable to ``data/instruction_dataset.jsonl`` (``instruction``, ``response``)
  and provenance metadata (source doc_id, chunk, split, prompt template) to
  ``data/instruction_metadata.jsonl`` with an 80% train / 20% eval split.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

DEFAULT_CONFIG_PATH = Path("configs/run_config.yaml")
VALID_PROFILES = ("t4_kaggle", "a100_bits")


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for Step 6."""
    parser = argparse.ArgumentParser(
        description="Step 6: Generate synthetic procurement/supply chain SFT pairs with Gemini."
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
    """CLI entrypoint stub for Step 6."""
    args = build_parser().parse_args(argv)
    raise NotImplementedError(
        f"step6_gen_sft_gemini is a bootstrap stub (profile={args.profile}, config={args.config}). "
        "Implement on a dedicated feat/* Worker branch per PLAN.md."
    )


if __name__ == "__main__":
    main()
