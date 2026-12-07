"""Step 6B — Automated SFT Dataset Quality Audit & SME Spot-Check Sampling (Part B1 Guardrail).

Enforces all Assignment 1A Variant 6 quality gates on ``data/instruction_metadata.jsonl``:
- Length & sentence gate: ``>= 30`` words and ``<= 3`` sentences per response.
- Opening template cap: computes normalized opening 3-gram + WH-pattern shares, asserts
  ``max_template_share <= 0.20``, and plots ``evidence/sft_template_distribution.png``
  with a red 20% threshold line.
- Coverage matrix: cross-tabulates ``source_doc x question_type`` proving factual,
  procedural, and comparative coverage across sources into ``evidence/sft_coverage_matrix.csv``.
- Anti-verbatim check: flags any pair with ``>= 8`` consecutive shared words or ROUGE-L
  precision ``> 0.55`` into ``evidence/verbatim_flags.csv``.
- 15-pair SME spot-check sampler (``seed=42``): exports ``evidence/sme_spot_check_audit.md``.
- Exports clean deliverable ``data/instruction_dataset.jsonl`` (strictly ``instruction``
  and ``response`` keys), stratified 80/20 splits ``data/instruction_train.jsonl`` and
  ``data/instruction_eval.jsonl``, and ``evidence/sft_audit_report.json``.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_CONFIG_PATH = Path("configs/run_config.yaml")
VALID_PROFILES = ("t4_kaggle", "a100_bits")
QUESTION_TYPES = ("factual", "procedural", "comparative")


def load_config(config_path: Path) -> dict[str, Any]:
    """Load run_config.yaml."""
    with config_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def normalize_words(text: str) -> list[str]:
    """Extract lowercase alphanumeric word tokens."""
    return re.findall(r"[a-z0-9]+", text.lower())


def count_words(text: str) -> int:
    """Count whitespace-delimited words."""
    return len(text.strip().split())


def count_sentences(text: str) -> int:
    """Count sentences while protecting common abbreviations and dotted clause numbers."""
    cleaned = text.strip()
    if not cleaned:
        return 0
    protected = re.sub(
        r"\b(?:No|Sec|Art|Ch|Rule|Clause|Rs|Dr|Mr|Ms|vs|etc|e\.g|i\.e|v\d)\.",
        "ABBR",
        cleaned,
        flags=re.IGNORECASE,
    )
    protected = re.sub(r"(?<=\d)\.(?=\d)", "DOT", protected)
    parts = [p.strip() for p in re.split(r"[.!?]+(?:\s+|$)", protected) if p.strip()]
    return max(1, len(parts))


def longest_consecutive_shared_words(response: str, source_chunk: str) -> int:
    """Exact word-level longest contiguous common substring length."""
    r_words = normalize_words(response)
    s_words = normalize_words(source_chunk)
    if not r_words or not s_words:
        return 0
    prev = [0] * (len(s_words) + 1)
    best = 0
    for rw in r_words:
        curr = [0] * (len(s_words) + 1)
        for j, sw in enumerate(s_words, start=1):
            if rw == sw:
                val = prev[j - 1] + 1
                curr[j] = val
                if val > best:
                    best = val
        prev = curr
    return best


def compute_rougel_precision(response: str, source_chunk: str) -> float:
    """Compute ROUGE-L precision of response relative to source_chunk."""
    if not response.strip() or not source_chunk.strip():
        return 0.0
    from rouge_score import rouge_scorer  # type: ignore[import-untyped]

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
    return float(scorer.score(source_chunk, response)["rougeL"].precision)


def opening_3gram(instruction: str) -> str:
    """Normalized first 3 word tokens of an instruction."""
    words = normalize_words(instruction)
    return " ".join(words[:3]) if words else "empty"


def classify_wh_pattern(instruction: str) -> str:
    """Classify the instruction's structural opening pattern into fine-grained template buckets."""
    words = normalize_words(instruction)
    if not words:
        return "other"
    w0 = words[0]
    w01 = " ".join(words[:2]) if len(words) >= 2 else w0

    if w01 in ("what is", "what are"):
        return "what_is_are"
    if w0 == "what":
        return "what_other"
    if w01 in ("how does", "how do"):
        return "how_does_do"
    if w0 == "how":
        return "how_should_other"
    if w0 == "when":
        return "when_condition"
    if w0 == "which":
        return "which_spec"
    if w0 == "why":
        return "why_rationale"
    if w0 == "under":
        return "under_policy"
    if w0 == "according":
        return "according_to"
    if w0 in ("compare", "contrast", "distinguish"):
        return f"imperative_{w0}"
    if w0 in ("explain", "describe", "outline", "identify", "evaluate", "assess", "walk"):
        return f"imperative_{w0}"
    if w0 in ("in", "before", "during", "after", "for"):
        return f"prep_{w0}"
    return "other"


def compute_template_shares(
    instructions: Sequence[str],
) -> tuple[dict[str, float], dict[str, float], float, str]:
    """Compute opening 3-gram and WH-pattern shares, returning (3gram_shares, wh_shares, max_share, max_label)."""
    total = len(instructions)
    if total == 0:
        return {}, {}, 0.0, "none"

    c_3gram = Counter(opening_3gram(inst) for inst in instructions)
    c_wh = Counter(classify_wh_pattern(inst) for inst in instructions)

    shares_3gram = {k: round(v / total, 4) for k, v in c_3gram.most_common()}
    shares_wh = {k: round(v / total, 4) for k, v in c_wh.most_common()}

    top_3g_k, top_3g_v = c_3gram.most_common(1)[0]
    top_wh_k, top_wh_v = c_wh.most_common(1)[0]

    s_3g = top_3g_v / total
    s_wh = top_wh_v / total
    if s_3g >= s_wh:
        return shares_3gram, shares_wh, round(s_3g, 4), f"3gram:{top_3g_k}"
    return shares_3gram, shares_wh, round(s_wh, 4), f"wh:{top_wh_k}"


def rebalance_template_cap(
    records: list[dict[str, Any]],
    max_template_share: float = 0.20,
    min_pairs: int = 40,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Deterministically trim over-represented opening templates if any exceeds max_template_share."""
    if not records:
        return records
    _, _, max_share, _ = compute_template_shares([r["instruction"] for r in records])
    if max_share <= max_template_share:
        return records

    rng = random.Random(seed)
    pool = list(records)
    rng.shuffle(pool)

    # Iteratively drop one item from whichever WH-pattern or 3-gram exceeds cap (preferring largest docs)
    doc_counts = Counter(r["doc_id"] for r in pool)
    while len(pool) > min_pairs:
        total = len(pool)
        max_allowed = max(1, int(total * max_template_share))
        c_3g = Counter(opening_3gram(r["instruction"]) for r in pool)
        c_wh = Counter(classify_wh_pattern(r["instruction"]) for r in pool)

        top_3g_k, top_3g_v = c_3g.most_common(1)[0]
        top_wh_k, top_wh_v = c_wh.most_common(1)[0]

        if top_3g_v <= max_allowed and top_wh_v <= max_allowed:
            break

        if top_3g_v >= top_wh_v:
            candidates = [r for r in pool if opening_3gram(r["instruction"]) == top_3g_k]
        else:
            candidates = [r for r in pool if classify_wh_pattern(r["instruction"]) == top_wh_k]

        # Drop from the doc with the most remaining pairs so no source loses coverage
        victim = max(candidates, key=lambda r: (doc_counts[r["doc_id"]], r["pair_id"]))
        pool.remove(victim)
        doc_counts[victim["doc_id"]] -= 1

    # Restore stable deterministic order
    pool.sort(key=lambda r: r["pair_id"])
    return pool


def stratified_train_eval_split(
    records: list[dict[str, Any]],
    eval_ratio: float = 0.20,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Stratified 80/20 split by (source_portal, question_type) with deterministic seed."""
    rng = random.Random(seed)
    strata: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        key = (str(rec.get("source_portal", "unknown")), str(rec.get("question_type", "factual")))
        strata[key].append(rec)

    train_recs: list[dict[str, Any]] = []
    eval_recs: list[dict[str, Any]] = []

    for key in sorted(strata.keys()):
        bucket = list(strata[key])
        rng.shuffle(bucket)
        n_eval = int(round(len(bucket) * eval_ratio))
        if len(bucket) >= 2:
            n_eval = max(1, min(len(bucket) - 1, n_eval))
        eval_recs.extend(bucket[:n_eval])
        train_recs.extend(bucket[n_eval:])

    # Fine-tune exact overall ratio if rounding drifted slightly
    target_eval = max(1, int(round(len(records) * eval_ratio)))
    while len(eval_recs) > target_eval and len(eval_recs) > 1:
        moved = eval_recs.pop()
        train_recs.append(moved)
    while len(eval_recs) < target_eval and len(train_recs) > 1:
        moved = train_recs.pop()
        eval_recs.append(moved)

    train_recs.sort(key=lambda r: r["pair_id"])
    eval_recs.sort(key=lambda r: r["pair_id"])
    return train_recs, eval_recs


def sample_sme_spot_check(
    records: list[dict[str, Any]],
    sample_size: int = 15,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Deterministically draw stratified 15-pair SME spot-check sample (seed=42)."""
    rng = random.Random(seed)
    by_stratum: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_stratum[(rec["source_portal"], rec["question_type"])].append(rec)
    for k in sorted(by_stratum.keys()):
        rng.shuffle(by_stratum[k])

    selected: list[dict[str, Any]] = []
    keys = sorted(by_stratum.keys())
    cursors = {k: 0 for k in keys}
    limit = min(sample_size, len(records))
    while len(selected) < limit:
        progressed = False
        for k in keys:
            if len(selected) >= limit:
                break
            if cursors[k] < len(by_stratum[k]):
                selected.append(by_stratum[k][cursors[k]])
                cursors[k] += 1
                progressed = True
        if not progressed:
            break
    return selected


def write_sme_spot_check_markdown(
    samples: list[dict[str, Any]],
    out_path: Path,
    seed: int,
    preserve_completed: bool = True,
) -> bool:
    """Write a clean, ready-to-fill human SME spot-check Markdown review table.

    Returns ``True`` if the file was written/updated, or ``False`` if an existing
    file with completed or in-progress SME reviews was preserved untouched.
    """
    if preserve_completed and out_path.is_file():
        existing_text = out_path.read_text(encoding="utf-8")
        pending_count = existing_text.count("_Pending SME_")
        # If any row has been reviewed by an SME (fewer pending markers than sampled rows),
        # preserve human verdicts instead of wiping them on notebook re-runs.
        if pending_count < len(samples):
            print(
                f"[STEP 6B] Preserving existing SME reviews in {out_path} "
                f"(pending_rows={pending_count}/{len(samples)}; pass --overwrite-sme to reset)."
            )
            return False

    lines = [
        "# Supply Chain SME Spot-Check Audit (15-Pair Stratified Sample)",
        "",
        f"- **Sampling Seed:** `{seed}`",
        f"- **Sample Size:** `{len(samples)}` pairs (stratified across `source_portal` and `question_type`)",
        "- **Instructions for Supply Chain SMEs:** Verify each pair against the authoritative procurement/supply chain standard. Mark **PASS** or **FAIL** in `SME Verdict` and record factual/domain accuracy notes in `SME Notes`. *(Never auto-fill human SME verdicts.)*",
        "",
        "| # | Pair ID | Portal | Source Doc | Type | Instruction | Response | SME Verdict (PASS/FAIL) | SME Notes |",
        "| :-: | :--- | :--- | :--- | :---: | :--- | :--- | :---: | :--- |",
    ]
    for idx, rec in enumerate(samples, start=1):
        instr = rec["instruction"].replace("|", "\\|").replace("\n", " ")
        resp = rec["response"].replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| {idx} | `{rec['pair_id']}` | `{rec['source_portal']}` | `{rec['doc_id']}` | "
            f"`{rec['question_type']}` | {instr} | {resp} | _Pending SME_ | _Pending SME review_ |"
        )
    lines.append("")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return True


def plot_template_distribution(
    wh_shares: dict[str, float],
    shares_3gram: dict[str, float],
    max_threshold: float,
    out_path: Path,
) -> None:
    """Plot opening WH-pattern and top opening 3-gram shares with red 20% threshold line."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    top_wh = list(wh_shares.items())[:10]
    top_3g = list(shares_3gram.items())[:10]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=150)

    # Panel 1: WH-pattern shares
    wh_labels = [k for k, _ in top_wh]
    wh_vals = [v * 100.0 for _, v in top_wh]
    bars1 = ax1.barh(wh_labels[::-1], wh_vals[::-1], color="#4C72B0", edgecolor="#222222")
    ax1.axvline(
        max_threshold * 100.0,
        color="#D62728",
        linestyle="--",
        linewidth=1.8,
        label=f"Cap ({max_threshold * 100:.0f}%)",
    )
    ax1.set_title("Instruction Opening WH-Pattern Share (%)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Share of Dataset (%)")
    ax1.set_xlim(0, max(wh_vals + [max_threshold * 100.0]) * 1.25)
    for bar, v in zip(bars1, wh_vals[::-1]):
        ax1.text(v + 0.4, bar.get_y() + bar.get_height() / 2.0, f"{v:.1f}%", va="center", fontsize=8.5)
    ax1.grid(axis="x", linestyle=":", alpha=0.5)
    ax1.legend(loc="lower right")

    # Panel 2: Opening 3-gram shares
    g_labels = [k for k, _ in top_3g]
    g_vals = [v * 100.0 for _, v in top_3g]
    bars2 = ax2.barh(g_labels[::-1], g_vals[::-1], color="#55A868", edgecolor="#222222")
    ax2.axvline(
        max_threshold * 100.0,
        color="#D62728",
        linestyle="--",
        linewidth=1.8,
        label=f"Cap ({max_threshold * 100:.0f}%)",
    )
    ax2.set_title("Top Opening 3-Gram Share (%)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Share of Dataset (%)")
    ax2.set_xlim(0, max(g_vals + [max_threshold * 100.0]) * 1.25)
    for bar, v in zip(bars2, g_vals[::-1]):
        ax2.text(v + 0.4, bar.get_y() + bar.get_height() / 2.0, f"{v:.1f}%", va="center", fontsize=8.5)
    ax2.grid(axis="x", linestyle=":", alpha=0.5)
    ax2.legend(loc="lower right")

    fig.suptitle(
        "Variant 6 SFT Instruction Opening Diversity Audit (<= 20% Template Cap)",
        fontsize=12.5,
        fontweight="bold",
    )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path)
    plt.close(fig)


def run_sft_audit(
    config: dict[str, Any],
    profile: str,
    repo_root: Path = Path("."),
    overwrite_sme: bool = False,
) -> dict[str, Any]:
    """Execute Step 6B SFT compliance audit and export clean JSONL deliverables + evidence."""
    seed = int(config.get("seed", 42))
    paths = config["paths"]
    thresholds = config["thresholds"]
    eval_ratio = float(config["splits"]["sft_eval_ratio"])

    min_pairs = int(thresholds["min_sft_pairs"])
    min_words = int(thresholds["min_response_words"])
    max_sentences = int(thresholds["max_response_sentences"])
    max_template_share = float(thresholds["max_template_share"])
    max_ngram = int(thresholds["max_verbatim_ngram"])
    max_rougel = float(thresholds["max_rougel_precision"])
    spot_check_n = int(thresholds["spot_check_sample_size"])

    metadata_path = repo_root / paths["instruction_metadata_jsonl"]
    dataset_out_path = repo_root / paths["instruction_dataset_jsonl"]
    train_out_path = repo_root / "data" / "instruction_train.jsonl"
    eval_out_path = repo_root / "data" / "instruction_eval.jsonl"
    evidence_dir = repo_root / paths["evidence_dir"]

    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Missing {metadata_path}. Run Step 6 (src/step6_gen_sft_gemini.py) first."
        )

    raw_records: list[dict[str, Any]] = []
    with metadata_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                raw_records.append(json.loads(line))

    if not raw_records:
        raise ValueError(f"{metadata_path} contains 0 records.")

    # Evaluate length, sentence, and anti-verbatim checks on every candidate
    verbatim_flags: list[dict[str, Any]] = []
    length_rejected = 0
    clean_records: list[dict[str, Any]] = []

    for rec in raw_records:
        instr = str(rec["instruction"]).strip()
        resp = str(rec["response"]).strip()
        src_chunk = str(rec.get("source_chunk", ""))

        wc = count_words(resp)
        sc = count_sentences(resp)
        lcs_words = longest_consecutive_shared_words(resp, src_chunk) if src_chunk else 0
        rougel_p = compute_rougel_precision(resp, src_chunk) if src_chunk else 0.0

        rec["word_count"] = wc
        rec["sentence_count"] = sc
        rec["max_consecutive_shared_words"] = lcs_words
        rec["rougel_precision"] = round(rougel_p, 4)

        is_verbatim = (lcs_words >= max_ngram) or (rougel_p > max_rougel)
        if is_verbatim:
            verbatim_flags.append(
                {
                    "pair_id": rec.get("pair_id", ""),
                    "doc_id": rec.get("doc_id", ""),
                    "source_portal": rec.get("source_portal", ""),
                    "question_type": rec.get("question_type", ""),
                    "max_consecutive_shared_words": lcs_words,
                    "rougel_precision": round(rougel_p, 4),
                    "reason": (
                        f"lcs={lcs_words} (>={max_ngram})"
                        if lcs_words >= max_ngram
                        else f"rougel_p={rougel_p:.3f} (>{max_rougel})"
                    ),
                }
            )
            continue

        if wc < min_words or sc > max_sentences:
            length_rejected += 1
            continue

        clean_records.append(rec)

    # Rebalance if any opening template exceeds 20% cap
    clean_records = rebalance_template_cap(
        clean_records,
        max_template_share=max_template_share,
        min_pairs=min_pairs,
        seed=seed,
    )

    # Re-index pair_ids cleanly after filtering
    for i, rec in enumerate(clean_records, start=1):
        rec["pair_id"] = f"sft_{i:04d}"

    # Compute final diversity metrics
    shares_3gram, shares_wh, observed_max_share, max_template_label = compute_template_shares(
        [r["instruction"] for r in clean_records]
    )

    # Build coverage matrix (source_doc x question_type)
    cov_counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    portal_counts: Counter[str] = Counter()
    type_counts: Counter[str] = Counter()
    for rec in clean_records:
        cov_counts[(rec["doc_id"], rec["source_portal"])][rec["question_type"]] += 1
        portal_counts[rec["source_portal"]] += 1
        type_counts[rec["question_type"]] += 1

    evidence_dir.mkdir(parents=True, exist_ok=True)
    cov_csv_path = evidence_dir / "sft_coverage_matrix.csv"
    with cov_csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["doc_id", "source_portal", "factual", "procedural", "comparative", "total"]
        )
        writer.writeheader()
        for (doc_id, portal) in sorted(cov_counts.keys()):
            c = cov_counts[(doc_id, portal)]
            f_cnt, p_cnt, cmp_cnt = c["factual"], c["procedural"], c["comparative"]
            writer.writerow(
                {
                    "doc_id": doc_id,
                    "source_portal": portal,
                    "factual": f_cnt,
                    "procedural": p_cnt,
                    "comparative": cmp_cnt,
                    "total": f_cnt + p_cnt + cmp_cnt,
                }
            )

    # Write verbatim flags CSV (always written even when 0 flagged pairs)
    flags_csv_path = evidence_dir / "verbatim_flags.csv"
    with flags_csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "pair_id",
                "doc_id",
                "source_portal",
                "question_type",
                "max_consecutive_shared_words",
                "rougel_precision",
                "reason",
            ],
        )
        writer.writeheader()
        writer.writerows(verbatim_flags)

    # Plot template distribution with red 20% threshold line
    template_png_path = evidence_dir / "sft_template_distribution.png"
    plot_template_distribution(shares_wh, shares_3gram, max_template_share, template_png_path)

    # Export 15-pair SME spot-check Markdown review table (seed=42), preserving completed reviews
    sme_samples = sample_sme_spot_check(clean_records, sample_size=spot_check_n, seed=seed)
    sme_md_path = evidence_dir / "sme_spot_check_audit.md"
    write_sme_spot_check_markdown(
        sme_samples,
        sme_md_path,
        seed=seed,
        preserve_completed=not overwrite_sme,
    )

    # Stratified 80/20 split and export clean deliverables
    train_recs, eval_recs = stratified_train_eval_split(
        clean_records, eval_ratio=eval_ratio, seed=seed
    )
    eval_ids = {r["pair_id"] for r in eval_recs}
    for rec in clean_records:
        rec["split"] = "eval" if rec["pair_id"] in eval_ids else "train"

    def _write_clean_jsonl(path: Path, recs: list[dict[str, Any]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            for r in recs:
                fh.write(
                    json.dumps(
                        {"instruction": r["instruction"], "response": r["response"]},
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    _write_clean_jsonl(dataset_out_path, clean_records)
    _write_clean_jsonl(train_out_path, train_recs)
    _write_clean_jsonl(eval_out_path, eval_recs)

    # Persist cleaned & split-tagged metadata back to data/instruction_metadata.jsonl
    with metadata_path.open("w", encoding="utf-8") as fh:
        for rec in clean_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    min_wc_obs = min(r["word_count"] for r in clean_records) if clean_records else 0
    max_sc_obs = max(r["sentence_count"] for r in clean_records) if clean_records else 0
    max_lcs_obs = (
        max(r["max_consecutive_shared_words"] for r in clean_records) if clean_records else 0
    )
    max_rl_obs = max(r["rougel_precision"] for r in clean_records) if clean_records else 0.0

    gate_checks = {
        "min_sft_pairs": len(clean_records) >= min_pairs,
        "min_response_words": min_wc_obs >= min_words,
        "max_response_sentences": max_sc_obs <= max_sentences,
        "max_template_share": observed_max_share <= max_template_share,
        "max_verbatim_ngram": max_lcs_obs < max_ngram,
        "max_rougel_precision": max_rl_obs <= max_rougel,
        "all_3_question_types_present": all(type_counts[q] > 0 for q in QUESTION_TYPES),
        "sme_spot_check_exported": len(sme_samples) == min(spot_check_n, len(clean_records)),
    }
    all_gates_pass = all(gate_checks.values())

    report: dict[str, Any] = {
        "profile": profile,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": seed,
        "raw_candidates_audited": len(raw_records),
        "flagged_verbatim_removed": len(verbatim_flags),
        "rejected_length_sentence": length_rejected,
        "total_pairs": len(clean_records),
        "train_pairs": len(train_recs),
        "eval_pairs": len(eval_recs),
        "train_share": round(len(train_recs) / len(clean_records), 4),
        "eval_share": round(len(eval_recs) / len(clean_records), 4),
        "min_response_words_observed": min_wc_obs,
        "max_response_sentences_observed": max_sc_obs,
        "max_template_share_observed": observed_max_share,
        "max_template_label": max_template_label,
        "wh_pattern_shares": shares_wh,
        "top_opening_3gram_shares": dict(list(shares_3gram.items())[:15]),
        "max_consecutive_shared_words_observed": max_lcs_obs,
        "max_rougel_precision_observed": round(max_rl_obs, 4),
        "portal_counts": dict(sorted(portal_counts.items())),
        "question_type_counts": dict(sorted(type_counts.items())),
        "source_docs_covered": len(cov_counts),
        "spot_check_sample_size": len(sme_samples),
        "spot_check_seed": seed,
        "gate_checks": gate_checks,
        "all_gates_pass": all_gates_pass,
        "artifacts": {
            "instruction_dataset_jsonl": str(paths["instruction_dataset_jsonl"]),
            "instruction_train_jsonl": "data/instruction_train.jsonl",
            "instruction_eval_jsonl": "data/instruction_eval.jsonl",
            "template_distribution_png": "evidence/sft_template_distribution.png",
            "coverage_matrix_csv": "evidence/sft_coverage_matrix.csv",
            "verbatim_flags_csv": "evidence/verbatim_flags.csv",
            "sme_spot_check_md": "evidence/sme_spot_check_audit.md",
        },
    }

    report_path = evidence_dir / "sft_audit_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(
        f"[STEP 6B] Audited {len(raw_records)} -> {len(clean_records)} clean pairs "
        f"(Train={len(train_recs)}, Eval={len(eval_recs)}) | "
        f"Min words={min_wc_obs} | Max sents={max_sc_obs} | "
        f"Max template={observed_max_share:.1%} ({max_template_label}) | "
        f"Max LCS={max_lcs_obs}w | Max ROUGE-L={max_rl_obs:.3f}"
    )
    print(f"[STEP 6B] Audit report: {report_path}")
    print(f"[STEP 6B] SME spot-check ({len(sme_samples)} pairs): {sme_md_path}")

    assert all_gates_pass, f"Step 6B SFT Compliance Gate FAILED: {gate_checks}"
    return report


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
    parser.add_argument(
        "--overwrite-sme",
        action="store_true",
        help="Reset evidence/sme_spot_check_audit.md even if SME reviews have been filled in.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for Step 6B."""
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    run_sft_audit(config=config, profile=args.profile, overwrite_sme=args.overwrite_sme)


if __name__ == "__main__":
    main()
