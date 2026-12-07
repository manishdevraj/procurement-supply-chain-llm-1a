"""Step 2 — Document-Level Splitting, Tokenization & Sequence Packing (Part A, 2 Marks).

Loads the active profile's pretrained tokenizer without altering vocabulary size, performs
a whole-document 90% train / 10% eval split stratified by ``source_portal`` BEFORE
concatenating tokens (guaranteeing zero document overlap), wraps each document with
BOS/EOS boundary tokens (documenting fallback to ``eos_token_id`` when ``bos_token_id``
is ``None``), slices flat streams into fixed ``block_size`` chunks dropping incomplete
tails, writes ``data/packed_train.parquet`` and ``data/packed_eval.parquet``, and logs
split/token audits to ``evidence/split_manifest.json``, ``evidence/token_stats.json``,
and ``evidence/step2_doc_split_manifest.csv``.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import yaml

DEFAULT_CONFIG_PATH = Path("configs/run_config.yaml")
VALID_PROFILES = ("t4_kaggle", "a100_bits")

MEGA_DOC_WORD_SHARE_THRESHOLD = 0.15
TARGET_SECTION_WORDS = 18000
BODY_CHAPTER_RE = re.compile(r"(?m)^\s*Chapter\s+(\d+)\s*[:\-–]\s*(.+)$")


def load_config(config_path: Path) -> dict[str, Any]:
    """Load run_config.yaml."""
    with config_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_portal_map(manifest_path: Path) -> dict[str, str]:
    """Build doc_id -> source_portal mapping from data/pdf_manifest.csv."""
    with manifest_path.open("r", encoding="utf-8", newline="") as fh:
        return {
            row["doc_id"].strip(): row["source_portal"].strip()
            for row in csv.DictReader(fh)
        }


def _split_text_into_logical_sections(
    doc_id: str,
    text: str,
    target_section_words: int = TARGET_SECTION_WORDS,
) -> list[tuple[str, str]]:
    """Split a mega-document cleanly at logical Chapter headings or paragraph boundaries.

    1. First detects body-level ``Chapter N: ...`` headings (ignoring TOC lines
       in the leading 10% of the file and deduplicating running page headers by
       keeping the first body occurrence of each chapter number).
    2. If fewer than 3 body chapters are detected, partitions cleanly along
       ``\\n\\n`` paragraph boundaries into contiguous ~``target_section_words``
       sections without splitting mid-paragraph.
    """
    min_body_pos = int(len(text) * 0.05)
    first_body_pos: dict[int, int] = {}
    for match in BODY_CHAPTER_RE.finditer(text):
        ch_num = int(match.group(1))
        pos = match.start()
        if pos >= min_body_pos and ch_num not in first_body_pos:
            # Skip tightly clustered TOC lines (< 1500 chars apart)
            if first_body_pos and (pos - max(first_body_pos.values())) < 1500:
                continue
            first_body_pos[ch_num] = pos

    ordered_chapters = sorted(first_body_pos.items(), key=lambda kv: kv[1])
    if len(ordered_chapters) >= 3:
        sections: list[tuple[str, str]] = []
        for idx, (ch_num, start_pos) in enumerate(ordered_chapters):
            slice_start = 0 if idx == 0 else start_pos
            slice_end = ordered_chapters[idx + 1][1] if idx + 1 < len(ordered_chapters) else len(text)
            chunk = text[slice_start:slice_end].strip()
            if chunk:
                sections.append((f"{doc_id}__ch{ch_num:02d}", chunk))
        if len(sections) >= 2:
            return sections

    # Fallback: contiguous paragraph-boundary partitioning
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    if not paragraphs:
        return [(doc_id, text)]

    total_words = sum(len(p.split()) for p in paragraphs)
    n_parts = max(2, int(round(total_words / max(1, target_section_words))))
    words_per_part = max(1, total_words / n_parts)

    parts: list[tuple[str, str]] = []
    buf: list[str] = []
    buf_words = 0
    for para in paragraphs:
        p_words = len(para.split())
        if buf and (buf_words + p_words) > words_per_part and len(parts) < (n_parts - 1):
            parts.append((f"{doc_id}__sec{len(parts) + 1:02d}", "\n\n".join(buf)))
            buf = [para]
            buf_words = p_words
        else:
            buf.append(para)
            buf_words += p_words
    if buf:
        parts.append((f"{doc_id}__sec{len(parts) + 1:02d}", "\n\n".join(buf)))
    return parts if len(parts) >= 2 else [(doc_id, text)]


def partition_mega_documents(
    raw_docs: dict[str, str],
    portal_by_doc: dict[str, str],
    max_doc_share: float = MEGA_DOC_WORD_SHARE_THRESHOLD,
    target_section_words: int = TARGET_SECTION_WORDS,
) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    """Partition oversized mega-manuals into logical chapter/section units before splitting.

    Prevents a single giant portal manual (e.g., GFR 2017 or DoE Goods Manual)
    from exceeding the entire 10% eval budget and forcing its portal to 0% eval
    representation. Normal-sized documents remain untouched as single units.
    """
    word_counts = {doc_id: len(txt.split()) for doc_id, txt in raw_docs.items()}
    total_words = max(1, sum(word_counts.values()))

    unit_texts: dict[str, str] = {}
    unit_portals: dict[str, str] = {}
    parent_by_unit: dict[str, str] = {}

    for doc_id in sorted(raw_docs.keys()):
        txt = raw_docs[doc_id]
        portal = portal_by_doc.get(doc_id, "unknown")
        share = word_counts[doc_id] / total_words
        if share > max_doc_share and word_counts[doc_id] >= target_section_words * 2:
            sections = _split_text_into_logical_sections(
                doc_id, txt, target_section_words=target_section_words
            )
            for unit_id, unit_txt in sections:
                unit_texts[unit_id] = unit_txt
                unit_portals[unit_id] = portal
                parent_by_unit[unit_id] = doc_id
        else:
            unit_texts[doc_id] = txt
            unit_portals[doc_id] = portal
            parent_by_unit[doc_id] = doc_id

    return unit_texts, unit_portals, parent_by_unit


def stratified_whole_doc_split(
    doc_ids: list[str],
    portal_by_doc: dict[str, str],
    doc_token_counts: dict[str, int],
    eval_ratio: float = 0.10,
    seed: int = 42,
    block_size: int = 512,
) -> tuple[list[str], list[str], dict[str, dict[str, int]]]:
    """Perform a whole-unit train/eval split stratified across every source_portal.

    Guarantees:
    - Zero overlap between train and eval units.
    - Every eligible portal (>= 2 units) is represented in BOTH train AND eval,
      prioritizing portals by token volume so dominant portals (e.g.,
      ``india_doe_gem``) are never excluded from eval.
    - Each eligible portal contributes ~``eval_ratio`` (~10%) of its tokens
      (minimum 1 unit, always leaving >= 1 unit in train).
    """
    if len(doc_ids) < 2:
        raise ValueError(f"Need at least 2 documents to split train/eval; got {len(doc_ids)}.")

    rng = random.Random(seed)
    by_portal: dict[str, list[str]] = defaultdict(list)
    for d in sorted(doc_ids):
        by_portal[portal_by_doc.get(d, "unknown")].append(d)

    for portal in sorted(by_portal.keys()):
        rng.shuffle(by_portal[portal])

    # Eligible portals have >= 2 units so every portal remains represented in train & eval
    eligible_portals = [p for p in sorted(by_portal.keys()) if len(by_portal[p]) >= 2]
    # Order eligible portals by total token volume descending (largest portal first)
    eligible_portals.sort(
        key=lambda p: (-sum(doc_token_counts[d] for d in by_portal[p]), p)
    )

    eval_docs: list[str] = []

    for portal in eligible_portals:
        candidates = list(by_portal[portal])
        portal_tokens = sum(doc_token_counts[d] for d in candidates)
        portal_eval_target = max(block_size, int(round(portal_tokens * eval_ratio)))

        # Pick 1+ units (leaving >= 1 unit in train) closest to portal_eval_target
        chosen_for_portal: list[str] = []
        chosen_tokens = 0
        remaining = list(candidates)

        # First pick: single unit closest to portal_eval_target (preferring units <= 50% of portal)
        feasible_first = [d for d in remaining if doc_token_counts[d] <= portal_tokens * 0.55]
        pool = feasible_first if feasible_first else remaining
        first_doc = min(
            pool,
            key=lambda d: (abs(doc_token_counts[d] - portal_eval_target), doc_token_counts[d], d),
        )
        chosen_for_portal.append(first_doc)
        chosen_tokens += doc_token_counts[first_doc]
        remaining.remove(first_doc)

        # Optional additional picks for large multi-chapter portals if still well below portal target
        while len(remaining) >= 2 and chosen_tokens < portal_eval_target * 0.70:
            deficit = portal_eval_target - chosen_tokens
            next_doc = min(
                remaining,
                key=lambda d: (abs(doc_token_counts[d] - deficit), doc_token_counts[d], d),
            )
            # Only add if doing so gets us closer to portal_eval_target
            if abs((chosen_tokens + doc_token_counts[next_doc]) - portal_eval_target) < abs(
                chosen_tokens - portal_eval_target
            ):
                chosen_for_portal.append(next_doc)
                chosen_tokens += doc_token_counts[next_doc]
                remaining.remove(next_doc)
            else:
                break

        eval_docs.extend(chosen_for_portal)

    # Fallback if no portal had >= 2 units
    if not eval_docs:
        smallest_doc = min(doc_ids, key=lambda d: (doc_token_counts[d], d))
        eval_docs.append(smallest_doc)

    eval_set = set(eval_docs)
    train_docs = sorted([d for d in doc_ids if d not in eval_set])
    eval_docs = sorted(eval_docs)

    assert set(train_docs).isdisjoint(set(eval_docs)), "Train/eval doc overlap detected!"

    portal_summary: dict[str, dict[str, int]] = {}
    for portal in sorted(by_portal.keys()):
        p_train = [d for d in train_docs if portal_by_doc.get(d, "unknown") == portal]
        p_eval = [d for d in eval_docs if portal_by_doc.get(d, "unknown") == portal]
        portal_summary[portal] = {
            "train_docs": len(p_train),
            "eval_docs": len(p_eval),
            "train_tokens": sum(doc_token_counts[d] for d in p_train),
            "eval_tokens": sum(doc_token_counts[d] for d in p_eval),
        }

    return train_docs, eval_docs, portal_summary


def pack_token_stream(
    doc_ids: list[str],
    tokenized_docs: dict[str, list[int]],
    bos_id: int,
    eos_id: int,
    block_size: int,
    split_name: str,
) -> tuple[Any, int, int]:
    """Wrap each doc with [bos_id] + tokens + [eos_id], concatenate, and slice into block_size chunks."""
    import pandas as pd

    flat_stream: list[int] = []
    for doc_id in doc_ids:
        flat_stream.append(bos_id)
        flat_stream.extend(tokenized_docs[doc_id])
        flat_stream.append(eos_id)

    total_stream_tokens = len(flat_stream)
    n_chunks = total_stream_tokens // block_size
    dropped_tail_tokens = total_stream_tokens % block_size

    rows = []
    for i in range(n_chunks):
        chunk = flat_stream[i * block_size : (i + 1) * block_size]
        rows.append(
            {
                "input_ids": chunk,
                "attention_mask": [1] * block_size,
                "split": split_name,
                "block_size": block_size,
            }
        )

    df = pd.DataFrame(rows, columns=["input_ids", "attention_mask", "split", "block_size"])
    return df, total_stream_tokens, dropped_tail_tokens


def run_tokenize_and_pack(
    config: dict[str, Any],
    profile: str,
    repo_root: Path = Path("."),
    tokenizer: Any | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Execute Step 2 end-to-end and write Parquet datasets + evidence JSON/CSV audits."""
    seed = int(config.get("seed", 42))
    paths = config["paths"]
    eval_ratio = float(config["splits"]["cpt_eval_ratio"])
    prof_cfg = config["profiles"][profile]
    model_name = str(prof_cfg["model_name"])
    block_size = int(prof_cfg["block_size"])

    corpus_dir = repo_root / paths["domain_corpus_dir"]
    manifest_path = repo_root / paths["pdf_manifest_csv"]
    packed_train_path = repo_root / paths["packed_train_parquet"]
    packed_eval_path = repo_root / paths["packed_eval_parquet"]
    evidence_dir = repo_root / paths["evidence_dir"]

    txt_files = sorted(corpus_dir.glob("*.txt"))
    if not txt_files:
        raise FileNotFoundError(
            f"No cleaned .txt files found in {corpus_dir}. Run Step 1 first."
        )

    if tokenizer is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)

    vocab_size = int(len(tokenizer))
    eos_id = tokenizer.eos_token_id
    if eos_id is None:
        raise ValueError(f"Tokenizer for '{model_name}' does not define eos_token_id.")
    eos_id = int(eos_id)

    if tokenizer.bos_token_id is not None:
        bos_id = int(tokenizer.bos_token_id)
        bos_fallback_used = False
        bos_fallback_note = "Used pretrained tokenizer bos_token_id."
    else:
        bos_id = eos_id
        bos_fallback_used = True
        bos_fallback_note = (
            "Pretrained tokenizer bos_token_id is None; fell back to eos_token_id "
            "as BOS document boundary marker without altering tokenizer vocabulary."
        )

    portal_by_doc = load_portal_map(manifest_path)

    raw_docs: dict[str, str] = {
        txt_path.stem: txt_path.read_text(encoding="utf-8") for txt_path in txt_files
    }
    unit_texts, unit_portals, parent_by_unit = partition_mega_documents(
        raw_docs=raw_docs,
        portal_by_doc=portal_by_doc,
    )

    tokenized_docs: dict[str, list[int]] = {}
    doc_token_counts: dict[str, int] = {}
    for unit_id in sorted(unit_texts.keys()):
        ids = tokenizer.encode(unit_texts[unit_id], add_special_tokens=False)
        tokenized_docs[unit_id] = [int(t) for t in ids]
        # Include the 2 boundary tokens (BOS + EOS) in per-unit token accounting
        doc_token_counts[unit_id] = len(ids) + 2

    # Confirm pretrained tokenizer vocab remained completely untouched
    assert len(tokenizer) == vocab_size, "Tokenizer vocabulary size changed unexpectedly!"

    doc_ids = sorted(tokenized_docs.keys())
    train_docs, eval_docs, portal_summary = stratified_whole_doc_split(
        doc_ids=doc_ids,
        portal_by_doc=unit_portals,
        doc_token_counts=doc_token_counts,
        eval_ratio=eval_ratio,
        seed=seed,
        block_size=block_size,
    )

    overlap_doc_ids = sorted(set(train_docs) & set(eval_docs))
    assert overlap_doc_ids == [], f"Document leakage detected: {overlap_doc_ids}"

    train_df, train_stream_tokens, train_dropped_tail = pack_token_stream(
        doc_ids=train_docs,
        tokenized_docs=tokenized_docs,
        bos_id=bos_id,
        eos_id=eos_id,
        block_size=block_size,
        split_name="train",
    )
    eval_df, eval_stream_tokens, eval_dropped_tail = pack_token_stream(
        doc_ids=eval_docs,
        tokenized_docs=tokenized_docs,
        bos_id=bos_id,
        eos_id=eos_id,
        block_size=block_size,
        split_name="eval",
    )

    assert len(train_df) > 0, "Packed training set produced 0 sequences!"
    assert len(eval_df) > 0, "Packed eval set produced 0 sequences!"

    packed_train_path.parent.mkdir(parents=True, exist_ok=True)
    train_df.to_parquet(packed_train_path, index=False)
    eval_df.to_parquet(packed_eval_path, index=False)

    import numpy as np

    total_tokens = train_stream_tokens + eval_stream_tokens
    doc_lengths_arr = np.array([doc_token_counts[d] for d in doc_ids], dtype=np.float64)

    partitioned_parents = sorted(
        {
            parent
            for unit_id, parent in parent_by_unit.items()
            if unit_id != parent
        }
    )

    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    split_manifest: dict[str, Any] = {
        "profile": profile,
        "timestamp_utc": timestamp,
        "seed": seed,
        "cpt_eval_ratio_target": eval_ratio,
        "stratification_key": "source_portal",
        "source_doc_count": len(raw_docs),
        "split_unit_count": len(doc_ids),
        "mega_docs_partitioned": partitioned_parents,
        "train_docs": train_docs,
        "eval_docs": eval_docs,
        "overlap_doc_ids": overlap_doc_ids,
        "train_doc_count": len(train_docs),
        "eval_doc_count": len(eval_docs),
        "train_token_share": round(train_stream_tokens / total_tokens, 4),
        "eval_token_share": round(eval_stream_tokens / total_tokens, 4),
        "portal_split_summary": portal_summary,
    }

    token_stats: dict[str, Any] = {
        "profile": profile,
        "timestamp_utc": timestamp,
        "model_name": model_name,
        "tokenizer_vocab_size": vocab_size,
        "bos_token_id": bos_id,
        "eos_token_id": eos_id,
        "bos_fallback_used": bos_fallback_used,
        "bos_fallback_note": bos_fallback_note,
        "seed": seed,
        "block_size": block_size,
        "source_docs": len(raw_docs),
        "total_docs": len(doc_ids),
        "total_tokens": total_tokens,
        "train_tokens": train_stream_tokens,
        "eval_tokens": eval_stream_tokens,
        "avg_doc_tokens": round(float(np.mean(doc_lengths_arr)), 2),
        "median_doc_tokens": round(float(np.median(doc_lengths_arr)), 2),
        "p95_doc_tokens": round(float(np.percentile(doc_lengths_arr, 95)), 2),
        "min_doc_tokens": int(np.min(doc_lengths_arr)),
        "max_doc_tokens": int(np.max(doc_lengths_arr)),
        "dropped_tail_tokens": {
            "train": train_dropped_tail,
            "eval": eval_dropped_tail,
            "total": train_dropped_tail + eval_dropped_tail,
        },
        "packed_train_sequences": int(len(train_df)),
        "packed_eval_sequences": int(len(eval_df)),
        "total_packed_sequences": int(len(train_df) + len(eval_df)),
        "packed_train_parquet": str(paths["packed_train_parquet"]),
        "packed_eval_parquet": str(paths["packed_eval_parquet"]),
    }

    evidence_dir.mkdir(parents=True, exist_ok=True)
    split_manifest_path = evidence_dir / "split_manifest.json"
    token_stats_path = evidence_dir / "token_stats.json"
    split_csv_path = evidence_dir / "step2_doc_split_manifest.csv"

    split_manifest_path.write_text(json.dumps(split_manifest, indent=2) + "\n", encoding="utf-8")
    token_stats_path.write_text(json.dumps(token_stats, indent=2) + "\n", encoding="utf-8")

    eval_set = set(eval_docs)
    with split_csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["doc_id", "parent_doc_id", "source_portal", "split", "token_count"]
        )
        writer.writeheader()
        for d in doc_ids:
            writer.writerow(
                {
                    "doc_id": d,
                    "parent_doc_id": parent_by_unit.get(d, d),
                    "source_portal": unit_portals.get(d, "unknown"),
                    "split": "eval" if d in eval_set else "train",
                    "token_count": doc_token_counts[d],
                }
            )

    print(
        f"[STEP 2] Profile={profile} ({model_name}, block_size={block_size}) | "
        f"Total tokens={total_tokens:,} | Avg/Med/P95 doc tokens="
        f"{token_stats['avg_doc_tokens']:.1f}/{token_stats['median_doc_tokens']:.1f}/{token_stats['p95_doc_tokens']:.1f}"
    )
    print(
        f"[STEP 2] Train={len(train_docs)} docs ({len(train_df)} seqs, tail={train_dropped_tail}) | "
        f"Eval={len(eval_docs)} docs ({len(eval_df)} seqs, tail={eval_dropped_tail}) | "
        f"Overlap={len(overlap_doc_ids)}"
    )
    print(f"[STEP 2] Split manifest: {split_manifest_path}")
    print(f"[STEP 2] Token stats:    {token_stats_path}")
    return split_manifest, token_stats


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
    """CLI entrypoint for Step 2."""
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    run_tokenize_and_pack(config=config, profile=args.profile)


if __name__ == "__main__":
    main()
