"""Step 1 — Data Collection, PDF Extraction & Text Cleaning (Part A, 2 Marks).

Responsibilities (to be implemented by Worker 1 per PLAN.md):
- Extract page-by-page text from raw domain PDFs in ``data/raw_pdfs/`` using PyMuPDF.
- Apply length filtering, deduplication, and English-only language filtering (``langdetect``).
- Save cleaned per-document ``.txt`` deliverables into ``domain_corpus/`` (>= 300 cleaned PDF pages).
- Log before/after counts per cleaning stage and identify the highest-impact filter in ``evidence/``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

DEFAULT_CONFIG_PATH = Path("configs/run_config.yaml")
VALID_PROFILES = ("t4_kaggle", "a100_bits")


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for Step 1."""
    parser = argparse.ArgumentParser(
        description="Step 1: Extract and clean procurement/supply chain PDFs into domain_corpus/."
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
    """CLI entrypoint stub for Step 1."""
    args = build_parser().parse_args(argv)
    raise NotImplementedError(
        f"step1_extract_clean is a bootstrap stub (profile={args.profile}, config={args.config}). "
        "Implement on a dedicated feat/* Worker branch per PLAN.md."
    )


if __name__ == "__main__":
    main()
