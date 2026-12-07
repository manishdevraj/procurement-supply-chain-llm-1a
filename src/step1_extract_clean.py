"""Step 1 — Data Collection, PDF Extraction & Text Cleaning (Part A, 2 Marks).

Extracts text page-by-page from raw domain PDFs in ``data/raw_pdfs/`` via PyMuPDF (``fitz``),
applies 4 deterministic cleaning filters, writes cleaned UTF-8 per-document deliverables to
``domain_corpus/<doc_id>.txt``, logs before/after document & page counts to
``evidence/cleaning_audit.json`` and ``evidence/step1_cleaning_summary.csv``, plots the
retention funnel to ``evidence/cleaning_retention_curve.png``, and asserts
``total_retained_pages >= thresholds.min_cleaned_pages`` (300).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import heapq
import json
import re
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import yaml

DEFAULT_CONFIG_PATH = Path("configs/run_config.yaml")
VALID_PROFILES = ("t4_kaggle", "a100_bits")

MIN_PAGE_WORDS = 50
MIN_DOC_WORDS = 300
NEAR_DUP_NGRAM = 5
NEAR_DUP_JACCARD_THRESHOLD = 0.85
MINHASH_BOTTOM_K = 64

PAGE_NUM_RE = re.compile(
    r"^\s*(?:page\s*\d+(?:\s*(?:of|/)\s*\d+)?|[-–—]?\s*\d+\s*[-–—]?|\d+\s*/\s*\d+)\s*$",
    re.IGNORECASE,
)


def load_config(config_path: Path) -> dict[str, Any]:
    """Load run_config.yaml."""
    with config_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_manifest(manifest_path: Path) -> list[dict[str, str]]:
    """Read document metadata rows from data/pdf_manifest.csv."""
    with manifest_path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def extract_pdf_pages(pdf_path: Path) -> list[str]:
    """Extract raw text page-by-page from a single PDF using PyMuPDF (fitz)."""
    import fitz  # type: ignore[import-untyped]

    pages: list[str] = []
    with fitz.open(pdf_path) as doc:
        for page in doc:
            pages.append(page.get_text("text") or "")
    return pages


def _normalize_single_page(text: str, repeated_edges: set[str]) -> str:
    """Normalize unicode, strip repeating headers/footers/page numbers, and de-hyphenate."""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00ad", "")

    cleaned_lines: list[str] = []
    for raw_line in text.split("\n"):
        line = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", raw_line).strip()
        if not line:
            cleaned_lines.append("")
            continue
        norm_key = re.sub(r"\s+", " ", line).lower()
        if norm_key in repeated_edges:
            continue
        if PAGE_NUM_RE.match(line):
            continue
        cleaned_lines.append(line)

    joined = "\n".join(cleaned_lines)
    # Rejoin line-break hyphenated words (e.g. "pro-\ncurement" -> "procurement")
    joined = re.sub(r"([A-Za-z])-\s*\n\s*([a-z])", r"\1\2", joined)
    # Collapse excessive whitespace while keeping paragraph breaks
    joined = re.sub(r"[ \t]+", " ", joined)
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()


def filter_normalize_headers_hyphens(
    docs_pages: dict[str, list[str]],
) -> dict[str, list[str]]:
    """Filter (a): Strip repeated headers/footers, page numbers, and fix hyphenation."""
    out: dict[str, list[str]] = {}
    for doc_id, pages in docs_pages.items():
        repeated_edges: set[str] = set()
        if len(pages) >= 5:
            edge_counter: Counter[str] = Counter()
            for page_text in pages:
                non_empty = [
                    re.sub(r"\s+", " ", ln.strip()).lower()
                    for ln in page_text.splitlines()
                    if ln.strip()
                ]
                edge_candidates = set(non_empty[:2] + non_empty[-2:])
                for cand in edge_candidates:
                    if len(cand) <= 140:
                        edge_counter[cand] += 1
            min_freq = max(3, int(len(pages) * 0.40))
            repeated_edges = {k for k, v in edge_counter.items() if v >= min_freq}

        cleaned = [_normalize_single_page(p, repeated_edges) for p in pages]
        cleaned = [p for p in cleaned if p]
        if cleaned:
            out[doc_id] = cleaned
    return out


def word_count(text: str) -> int:
    """Count whitespace-delimited words."""
    return len(text.split())


def filter_by_length(
    docs_pages: dict[str, list[str]],
    min_page_words: int = MIN_PAGE_WORDS,
    min_doc_words: int = MIN_DOC_WORDS,
) -> dict[str, list[str]]:
    """Filter (b): Drop pages with < min_page_words and docs with < min_doc_words."""
    out: dict[str, list[str]] = {}
    for doc_id, pages in docs_pages.items():
        kept_pages = [p for p in pages if word_count(p) >= min_page_words]
        total_words = sum(word_count(p) for p in kept_pages)
        if kept_pages and total_words >= min_doc_words:
            out[doc_id] = kept_pages
    return out


def _alnum_tokens(text: str) -> list[str]:
    """Lowercase alphanumeric word sequence for exact & near-duplicate hashing."""
    return re.findall(r"[a-z0-9]+", text.lower())


def _five_grams(tokens: list[str], n: int = NEAR_DUP_NGRAM) -> frozenset[tuple[str, ...]]:
    """Build deterministic set of contiguous n-grams."""
    if len(tokens) < n:
        return frozenset([tuple(tokens)]) if tokens else frozenset()
    return frozenset(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def minhash_bottom_k_signature(
    grams: frozenset[tuple[str, ...]],
    k: int = MINHASH_BOTTOM_K,
) -> tuple[int, ...]:
    """Compute a deterministic, shift-invariant bottom-k MinHash signature over n-grams.

    Each n-gram is mapped to a 64-bit BLAKE2b hash and the ``k`` smallest hash
    values are retained. Unlike stride sampling (``sorted(grams)[::step]``),
    inserting or deleting a single early-sorted n-gram cannot shift all selected
    keys and miss near-duplicates.
    """
    if not grams:
        return ()
    hashes = (
        int.from_bytes(
            hashlib.blake2b(" ".join(g).encode("utf-8"), digest_size=8).digest(),
            "big",
        )
        for g in grams
    )
    return tuple(heapq.nsmallest(k, hashes))


def filter_deduplicate(
    docs_pages: dict[str, list[str]],
    ngram_size: int = NEAR_DUP_NGRAM,
    jaccard_threshold: float = NEAR_DUP_JACCARD_THRESHOLD,
    bottom_k: int = MINHASH_BOTTOM_K,
) -> tuple[dict[str, list[str]], dict[str, int]]:
    """Filter (c): Exact SHA-256 + bottom-k MinHash shortlisted exact 5-gram Jaccard (> 0.85) dedup."""
    seen_hashes: set[str] = set()
    retained_grams: list[frozenset[tuple[str, ...]]] = []
    # Map bottom-k 64-bit MinHash values to candidate retained page indices
    inverted_index: dict[int, list[int]] = {}

    exact_dropped = 0
    near_dropped = 0
    out: dict[str, list[str]] = {}

    for doc_id in sorted(docs_pages.keys()):
        kept_pages: list[str] = []
        for page in docs_pages[doc_id]:
            tokens = _alnum_tokens(page)
            norm_str = " ".join(tokens)
            digest = hashlib.sha256(norm_str.encode("utf-8")).hexdigest()
            if digest in seen_hashes:
                exact_dropped += 1
                continue

            grams = _five_grams(tokens, n=ngram_size)
            n_grams = len(grams)
            signature = minhash_bottom_k_signature(grams, k=bottom_k)
            is_near_dup = False

            if n_grams > 0 and retained_grams:
                candidate_ids: set[int] = set()
                for h_val in signature:
                    for idx in inverted_index.get(h_val, ()):
                        candidate_ids.add(idx)

                for idx in candidate_ids:
                    other = retained_grams[idx]
                    n_other = len(other)
                    # Upper bound on Jaccard based on set sizes
                    if min(n_grams, n_other) / max(n_grams, n_other) <= jaccard_threshold:
                        continue
                    inter = len(grams & other)
                    union = n_grams + n_other - inter
                    if union > 0 and (inter / union) > jaccard_threshold:
                        is_near_dup = True
                        break

            if is_near_dup:
                near_dropped += 1
                continue

            seen_hashes.add(digest)
            new_idx = len(retained_grams)
            retained_grams.append(grams)
            for h_val in signature:
                inverted_index.setdefault(h_val, []).append(new_idx)
            kept_pages.append(page)

        if kept_pages:
            out[doc_id] = kept_pages

    return out, {"exact_sha256_dropped": exact_dropped, "near_jaccard_dropped": near_dropped}


def filter_english_only(
    docs_pages: dict[str, list[str]],
    seed: int = 42,
) -> dict[str, list[str]]:
    """Filter (d): Deterministic English-only language filter via langdetect."""
    from langdetect import DetectorFactory, LangDetectException, detect  # type: ignore[import-untyped]

    DetectorFactory.seed = seed
    out: dict[str, list[str]] = {}

    for doc_id, pages in docs_pages.items():
        kept_pages: list[str] = []
        for page in pages:
            sample = page[:4000]
            try:
                lang = detect(sample)
            except LangDetectException:
                lang = "unknown"
            if lang == "en":
                kept_pages.append(page)
        if kept_pages:
            out[doc_id] = kept_pages
    return out


def _count_docs_pages(docs_pages: dict[str, list[str]]) -> tuple[int, int]:
    """Return (doc_count, page_count)."""
    return len(docs_pages), sum(len(v) for v in docs_pages.values())


def plot_retention_funnel(audit: dict[str, Any], out_path: Path) -> None:
    """Generate a funnel bar chart of retained pages and documents across cleaning filters."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    stage_labels = [
        "Raw\nExtracted",
        "(a) Header/Hyphen\nNormalization",
        "(b) Length\nFilter",
        "(c) Exact+Near\nDeduplication",
        "(d) English\nFilter",
    ]
    stages = audit["stages"]
    pages_vals = [
        audit["total_pages_raw"],
        stages["normalization"]["pages_after"],
        stages["length_filter"]["pages_after"],
        stages["deduplication"]["pages_after"],
        stages["language_filter"]["pages_after"],
    ]
    docs_vals = [
        audit["total_docs_raw"],
        stages["normalization"]["docs_after"],
        stages["length_filter"]["docs_after"],
        stages["deduplication"]["docs_after"],
        stages["language_filter"]["docs_after"],
    ]

    fig, ax1 = plt.subplots(figsize=(10.5, 5.5), dpi=150)
    x = list(range(len(stage_labels)))
    colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B3", "#CCB974"]
    bars = ax1.bar(x, pages_vals, width=0.55, color=colors, edgecolor="#222222", alpha=0.9)

    threshold = audit["min_cleaned_pages_threshold"]
    ax1.axhline(
        threshold,
        color="#D62728",
        linestyle="--",
        linewidth=1.6,
        label=f"Variant 6 Gate (>= {threshold} pages)",
    )
    ax1.set_ylabel("Retained Pages", fontsize=11, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(stage_labels, fontsize=9.5)
    ax1.set_ylim(0, max(pages_vals + [threshold]) * 1.18)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    for bar, p_cnt, d_cnt in zip(bars, pages_vals, docs_vals):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(pages_vals) * 0.02,
            f"{p_cnt} pp\n({d_cnt} docs)",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    highest = audit["highest_impact_stage"]
    highest_drop = stages[highest]["pages_dropped"]
    ax1.set_title(
        f"Variant 6 Corpus Cleaning Retention Funnel — Highest Impact: {highest} (-{highest_drop} pages)",
        fontsize=11.5,
        fontweight="bold",
        pad=14,
    )
    ax1.legend(loc="upper right", frameon=True)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path)
    plt.close(fig)


def run_cleaning_pipeline(
    config: dict[str, Any],
    profile: str,
    repo_root: Path = Path("."),
) -> dict[str, Any]:
    """Execute Step 1 end-to-end and persist domain_corpus/*.txt + evidence/ artifacts."""
    seed = int(config.get("seed", 42))
    paths = config["paths"]
    thresholds = config["thresholds"]
    min_cleaned_pages = int(thresholds["min_cleaned_pages"])

    raw_pdfs_dir = repo_root / paths["raw_pdfs_dir"]
    manifest_path = repo_root / paths["pdf_manifest_csv"]
    corpus_dir = repo_root / paths["domain_corpus_dir"]
    evidence_dir = repo_root / paths["evidence_dir"]

    manifest_rows = load_manifest(manifest_path)
    portal_by_doc = {r["doc_id"].strip(): r["source_portal"].strip() for r in manifest_rows}

    raw_docs_pages: dict[str, list[str]] = {}
    missing_docs: list[str] = []

    for row in manifest_rows:
        doc_id = row["doc_id"].strip()
        pdf_path = raw_pdfs_dir / f"{doc_id}.pdf"
        if not pdf_path.is_file():
            missing_docs.append(doc_id)
            print(f"[WARN] Skipping missing PDF: {pdf_path}")
            continue
        raw_docs_pages[doc_id] = extract_pdf_pages(pdf_path)

    if not raw_docs_pages:
        raise FileNotFoundError(
            f"No valid PDFs found in {raw_pdfs_dir}. Run: python scripts/download_corpus.py"
        )

    raw_docs_cnt, raw_pages_cnt = _count_docs_pages(raw_docs_pages)

    # Filter (a): Header/footer/hyphen normalization
    norm_docs_pages = filter_normalize_headers_hyphens(raw_docs_pages)
    norm_docs_cnt, norm_pages_cnt = _count_docs_pages(norm_docs_pages)

    # Filter (b): Length filter (< 50 words/page, < 300 words/doc)
    len_docs_pages = filter_by_length(
        norm_docs_pages, min_page_words=MIN_PAGE_WORDS, min_doc_words=MIN_DOC_WORDS
    )
    len_docs_cnt, len_pages_cnt = _count_docs_pages(len_docs_pages)

    # Filter (c): Exact SHA-256 + Near-duplicate 5-gram Jaccard (> 0.85)
    dedup_docs_pages, dedup_breakdown = filter_deduplicate(
        len_docs_pages,
        ngram_size=NEAR_DUP_NGRAM,
        jaccard_threshold=NEAR_DUP_JACCARD_THRESHOLD,
    )
    dedup_docs_cnt, dedup_pages_cnt = _count_docs_pages(dedup_docs_pages)

    # Filter (d): Deterministic English-only langdetect
    lang_docs_pages = filter_english_only(dedup_docs_pages, seed=seed)
    lang_docs_cnt, lang_pages_cnt = _count_docs_pages(lang_docs_pages)

    stages: dict[str, dict[str, Any]] = {
        "normalization": {
            "docs_before": raw_docs_cnt,
            "docs_after": norm_docs_cnt,
            "docs_dropped": raw_docs_cnt - norm_docs_cnt,
            "pages_before": raw_pages_cnt,
            "pages_after": norm_pages_cnt,
            "pages_dropped": raw_pages_cnt - norm_pages_cnt,
        },
        "length_filter": {
            "docs_before": norm_docs_cnt,
            "docs_after": len_docs_cnt,
            "docs_dropped": norm_docs_cnt - len_docs_cnt,
            "pages_before": norm_pages_cnt,
            "pages_after": len_pages_cnt,
            "pages_dropped": norm_pages_cnt - len_pages_cnt,
            "min_page_words": MIN_PAGE_WORDS,
            "min_doc_words": MIN_DOC_WORDS,
        },
        "deduplication": {
            "docs_before": len_docs_cnt,
            "docs_after": dedup_docs_cnt,
            "docs_dropped": len_docs_cnt - dedup_docs_cnt,
            "pages_before": len_pages_cnt,
            "pages_after": dedup_pages_cnt,
            "pages_dropped": len_pages_cnt - dedup_pages_cnt,
            "ngram_size": NEAR_DUP_NGRAM,
            "jaccard_threshold": NEAR_DUP_JACCARD_THRESHOLD,
            **dedup_breakdown,
        },
        "language_filter": {
            "docs_before": dedup_docs_cnt,
            "docs_after": lang_docs_cnt,
            "docs_dropped": dedup_docs_cnt - lang_docs_cnt,
            "pages_before": dedup_pages_cnt,
            "pages_after": lang_pages_cnt,
            "pages_dropped": dedup_pages_cnt - lang_pages_cnt,
            "langdetect_seed": seed,
        },
    }

    highest_impact_stage = max(
        stages.keys(), key=lambda name: stages[name]["pages_dropped"]
    )

    # Write cleaned UTF-8 deliverables into domain_corpus/<doc_id>.txt
    corpus_dir.mkdir(parents=True, exist_ok=True)
    for stale_txt in corpus_dir.glob("*.txt"):
        stale_txt.unlink()

    summary_rows: list[dict[str, Any]] = []
    for doc_id in sorted(raw_docs_pages.keys()):
        retained_pages_list = lang_docs_pages.get(doc_id, [])
        if retained_pages_list:
            doc_text = "\n\n".join(retained_pages_list) + "\n"
            (corpus_dir / f"{doc_id}.txt").write_text(doc_text, encoding="utf-8")
            retained_chars = len(doc_text)
            retained_words = word_count(doc_text)
            status = "retained"
        else:
            retained_chars = 0
            retained_words = 0
            status = "dropped"

        summary_rows.append(
            {
                "doc_id": doc_id,
                "source_portal": portal_by_doc.get(doc_id, "unknown"),
                "raw_pages": len(raw_docs_pages[doc_id]),
                "after_norm_pages": len(norm_docs_pages.get(doc_id, [])),
                "after_length_pages": len(len_docs_pages.get(doc_id, [])),
                "after_dedup_pages": len(dedup_docs_pages.get(doc_id, [])),
                "retained_pages": len(retained_pages_list),
                "retained_chars": retained_chars,
                "retained_words": retained_words,
                "status": status,
            }
        )

    evidence_dir.mkdir(parents=True, exist_ok=True)
    summary_csv_path = evidence_dir / "step1_cleaning_summary.csv"
    fieldnames = [
        "doc_id",
        "source_portal",
        "raw_pages",
        "after_norm_pages",
        "after_length_pages",
        "after_dedup_pages",
        "retained_pages",
        "retained_chars",
        "retained_words",
        "status",
    ]
    with summary_csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    audit: dict[str, Any] = {
        "profile": profile,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": seed,
        "missing_pdfs": missing_docs,
        "total_docs_raw": raw_docs_cnt,
        "total_pages_raw": raw_pages_cnt,
        "stages": stages,
        "highest_impact_stage": highest_impact_stage,
        "total_retained_docs": lang_docs_cnt,
        "total_retained_pages": lang_pages_cnt,
        "total_retained_words": sum(r["retained_words"] for r in summary_rows),
        "min_cleaned_pages_threshold": min_cleaned_pages,
        "gate_pass": lang_pages_cnt >= min_cleaned_pages,
        "per_doc_summary": summary_rows,
    }

    audit_path = evidence_dir / "cleaning_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    funnel_png_path = evidence_dir / "cleaning_retention_curve.png"
    plot_retention_funnel(audit, funnel_png_path)

    print(
        f"[STEP 1] Retained {lang_docs_cnt}/{raw_docs_cnt} docs | "
        f"{lang_pages_cnt}/{raw_pages_cnt} pages | "
        f"Highest impact filter: {highest_impact_stage} "
        f"(-{stages[highest_impact_stage]['pages_dropped']} pages)"
    )
    print(f"[STEP 1] Audit JSON: {audit_path}")
    print(f"[STEP 1] Summary CSV: {summary_csv_path}")
    print(f"[STEP 1] Funnel PNG: {funnel_png_path}")

    assert lang_pages_cnt >= min_cleaned_pages, (
        f"Variant 6 Gate 4 FAILED: retained {lang_pages_cnt} pages < required {min_cleaned_pages} pages."
    )
    return audit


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
    """CLI entrypoint for Step 1."""
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    run_cleaning_pipeline(config=config, profile=args.profile)


if __name__ == "__main__":
    main()
