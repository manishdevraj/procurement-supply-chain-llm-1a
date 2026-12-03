#!/usr/bin/env python3
"""Download and validate Variant 6 raw corpus PDFs listed in data/pdf_manifest.csv.

Uses ``urllib.request`` to fetch any missing PDFs into ``data/raw_pdfs/<doc_id>.pdf``,
validates each PDF opens cleanly with PyMuPDF (``fitz``) and has ``page_count > 0``,
and updates the ``raw_pages`` column in ``data/pdf_manifest.csv``.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Sequence

DEFAULT_MANIFEST_PATH = Path("data/pdf_manifest.csv")
DEFAULT_OUT_DIR = Path("data/raw_pdfs")
DEFAULT_TIMEOUT_SEC = 60
DEFAULT_RETRIES = 3
MANIFEST_FIELDNAMES = ["doc_id", "source_portal", "title", "url", "raw_pages", "notes"]
USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36 "
    "ProcurementSupplyChainLLM/1.0"
)


def validate_pdf_pages(pdf_path: Path) -> int:
    """Open a PDF with PyMuPDF (fitz) and return its verified page count."""
    try:
        import fitz  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError(
            "PyMuPDF ('fitz') is required to validate PDFs. "
            "Install dependencies via: pip install pymupdf"
        ) from exc

    if not pdf_path.is_file() or pdf_path.stat().st_size == 0:
        raise ValueError(f"PDF file missing or empty: {pdf_path}")

    with fitz.open(pdf_path) as doc:
        if doc.is_encrypted and not doc.authenticate(""):
            raise ValueError(f"PDF is password-protected and cannot be read: {pdf_path}")
        page_count = int(doc.page_count)
        if page_count <= 0:
            raise ValueError(f"PDF contains 0 pages: {pdf_path}")
        # Touch first page to verify structure is readable
        _ = doc.load_page(0)
        return page_count


def download_file(
    url: str,
    dest_path: Path,
    timeout: int = DEFAULT_TIMEOUT_SEC,
    retries: int = DEFAULT_RETRIES,
) -> None:
    """Download a remote PDF atomically into dest_path with retries."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(".pdf.part")

    last_exc: Exception | None = None
    for attempt in range(1, max(1, retries) + 1):
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent": USER_AGENT,
                    "Accept": "application/pdf,application/octet-stream;q=0.9,*/*;q=0.8",
                },
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp, tmp_path.open("wb") as out_fh:
                shutil.copyfileobj(resp, out_fh)

            # Confirm header magic bytes look like a PDF before finalizing
            with tmp_path.open("rb") as check_fh:
                header = check_fh.read(1024)
            if b"%PDF-" not in header:
                raise ValueError(
                    f"Downloaded payload from {url} does not appear to be a valid PDF (missing %PDF- header)."
                )

            tmp_path.replace(dest_path)
            return
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            last_exc = exc
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            if attempt < retries:
                sleep_sec = min(2**attempt, 10)
                print(
                    f"  [WARN] Attempt {attempt}/{retries} failed for {url}: {exc}. "
                    f"Retrying in {sleep_sec}s...",
                    file=sys.stderr,
                )
                time.sleep(sleep_sec)

    raise RuntimeError(f"Failed to download {url} after {retries} attempts: {last_exc}")


def load_manifest(manifest_path: Path) -> list[dict[str, str]]:
    """Read rows from data/pdf_manifest.csv."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest CSV not found: {manifest_path}")
    with manifest_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames != MANIFEST_FIELDNAMES:
            raise ValueError(
                f"Unexpected manifest header {reader.fieldnames}; expected {MANIFEST_FIELDNAMES}"
            )
        return list(reader)


def save_manifest(manifest_path: Path, rows: list[dict[str, str]]) -> None:
    """Write updated rows back to data/pdf_manifest.csv atomically."""
    tmp_path = manifest_path.with_suffix(".csv.tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    tmp_path.replace(manifest_path)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for the corpus downloader."""
    parser = argparse.ArgumentParser(
        description="Download missing Variant 6 PDFs into data/raw_pdfs/ and update raw_pages in data/pdf_manifest.csv."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help="Path to pdf_manifest.csv (default: data/pdf_manifest.csv).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for raw PDFs (default: data/raw_pdfs).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_TIMEOUT_SEC,
        help=f"Per-request HTTP timeout in seconds (default: {DEFAULT_TIMEOUT_SEC}).",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=DEFAULT_RETRIES,
        help=f"Max download retries per PDF (default: {DEFAULT_RETRIES}).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download PDFs even if they already exist locally.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Do not download; validate existing local PDFs and refresh raw_pages.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned download actions without fetching files or modifying the manifest.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for downloading and validating raw PDFs."""
    args = build_parser().parse_args(argv)
    rows = load_manifest(args.manifest)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    total_pages = 0
    succeeded = 0
    failed: list[tuple[str, str]] = []

    print(f"[INFO] Loaded {len(rows)} entries from {args.manifest}")
    for row in rows:
        doc_id = row["doc_id"].strip()
        url = row["url"].strip()
        dest_path = args.out_dir / f"{doc_id}.pdf"

        if args.dry_run:
            status = "EXISTS" if dest_path.is_file() else "WOULD DOWNLOAD"
            print(f"  [DRY-RUN] {doc_id}: {status} -> {dest_path} ({url})")
            continue

        try:
            need_download = args.force or not dest_path.is_file()
            if need_download and not args.validate_only:
                print(f"[DOWNLOAD] {doc_id} <- {url}")
                download_file(url, dest_path, timeout=args.timeout, retries=args.retries)
            elif not dest_path.is_file():
                raise FileNotFoundError(f"Missing local PDF (validate-only mode): {dest_path}")
            else:
                print(f"[CACHED]   {doc_id} -> {dest_path}")

            pages = validate_pdf_pages(dest_path)
            row["raw_pages"] = str(pages)
            total_pages += pages
            succeeded += 1
            print(f"  [OK] {doc_id}: {pages} pages verified")
        except Exception as exc:  # noqa: BLE001
            failed.append((doc_id, str(exc)))
            print(f"  [FAIL] {doc_id}: {exc}", file=sys.stderr)

    if args.dry_run:
        return 0

    save_manifest(args.manifest, rows)
    print(
        f"\n[SUMMARY] Verified {succeeded}/{len(rows)} PDFs | "
        f"Total raw pages: {total_pages} | Updated: {args.manifest}"
    )

    if failed:
        print("[ERROR] Failed documents:", file=sys.stderr)
        for doc_id, err in failed:
            print(f"  - {doc_id}: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
