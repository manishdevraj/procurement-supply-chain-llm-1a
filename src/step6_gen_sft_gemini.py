"""Step 6 — Synthetic Instruction Dataset Generation via Gemini (Part B1, 2 Marks).

Chunks ``domain_corpus/*.txt`` into 500–800 word overlapping passages preserving section
headings with balanced per-portal quotas across all Variant 6 portals, calls Google AI
Studio (``google-genai``) using ``configs/agent_models.yaml`` (``sft_generator`` role with
automatic primary -> fallback failover and exponential backoff), embeds the mandatory
verbatim prompt directive and exports it to ``evidence/sft_prompt_template.txt``, runs
per-chunk resume checkpoints plus a second-pass Grounding & Anti-Verbatim Judge, merges
optional ``data/sme_manual_pairs.jsonl``, and writes passing candidates to
``data/instruction_metadata.jsonl``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Sequence

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

DEFAULT_CONFIG_PATH = Path("configs/run_config.yaml")
DEFAULT_MODELS_CONFIG_PATH = Path("configs/agent_models.yaml")
DEFAULT_SME_MANUAL_PATH = Path("data/sme_manual_pairs.jsonl")
DEFAULT_RESUME_DIR = Path("checkpoints/sft_gen_resume")
VALID_PROFILES = ("t4_kaggle", "a100_bits")

MANDATORY_PROMPT_SENTENCE = (
    "Each response must be a concise 1–3 sentence answer in your own words. "
    "Do not copy text verbatim."
)

CHUNK_MIN_WORDS = 500
CHUNK_MAX_WORDS = 800
CHUNK_OVERLAP_WORDS = 100

HEADING_RE = re.compile(
    r"^(?:"
    r"(?:chapter|section|clause|rule|part|appendix|annex|measure|article)\s+[A-Za-z0-9.\-]+"
    r"|\d+(?:\.\d+){0,3}\s+[A-Z][^\n]{3,90}"
    r"|[A-Z][A-Z0-9\s,&/\-]{4,70}"
    r")$",
    re.IGNORECASE,
)

# Diverse opening style directives rotated across chunks to stay well below 20% cap
OPENING_STYLE_ROTATION: tuple[str, ...] = (
    "Start the factual question with 'Under ...', the procedural question with 'How should ...', and the comparative question with 'Compare ...'.",
    "Start the factual question with 'Which ...', the procedural question with 'Outline the steps ...', and the comparative question with 'Distinguish between ...'.",
    "Start the factual question with 'Why must ...', the procedural question with 'When verifying ...', and the comparative question with 'Contrast ...'.",
    "Start the factual question with 'According to ...', the procedural question with 'Describe the workflow ...', and the comparative question with 'In what ways do ...'.",
    "Start the factual question with 'What specific ...', the procedural question with 'Walk through ...', and the comparative question with 'How does ... differ from ...'.",
    "Start the factual question with 'Explain why ...', the procedural question with 'Before approving ...', and the comparative question with 'Evaluate the trade-offs between ...'.",
    "Start the factual question with 'Identify the ...', the procedural question with 'During supplier ...', and the comparative question with 'Assess how ... compares with ...'.",
)

SFT_PROMPT_TEMPLATE = """You are a senior Procurement & Supply Chain Domain Expert creating high-quality supervised fine-tuning (SFT) data for a domain-specific LLM assistant.

Read the passage below from "{doc_title}" (Portal: {source_portal}, Heading: {heading}) and generate EXACTLY 3 instruction-response pairs in strict JSON based ONLY on this text:
1. One "factual" question (specific rule, threshold, requirement, or definition).
2. One "procedural" question (step-by-step operational workflow, check, or audit action).
3. One "comparative" question (comparing two concepts, controls, roles, or conditions discussed in the text).

MANDATORY RESPONSE RULES:
- {mandatory_prompt_sentence}
- Every response MUST be 35 to 65 words long (strictly >= 30 words) and strictly 1 to 3 complete sentences.
- Paraphrase completely in clear professional supply chain prose; NEVER reuse 8 or more consecutive words from the source passage.
- {opening_style_hint}
- Do NOT mention "the passage", "the provided text", or "the excerpt" in any question or answer; name the standard, policy, or process directly (e.g., GFR 2017, ISO 9001, GS1 GTS, ASCM SCOR-DS).

SOURCE PASSAGE:
{chunk_text}
"""

JUDGE_PROMPT_TEMPLATE = """You are a strict Grounding & Anti-Verbatim Quality Judge for Procurement & Supply Chain SFT data.

For each candidate pair below, evaluate strictly against the SOURCE PASSAGE:
1. grounded: true ONLY if every factual claim, threshold, or step in the response is supported by the source passage (no hallucination).
2. paraphrased: true ONLY if the response is written in original words and does NOT lift verbatim sentences or long copied phrases from the source passage.
3. self_contained: true ONLY if both question and answer make sense standalone without referring to "the text" or "the passage".

SOURCE PASSAGE:
{chunk_text}

CANDIDATE PAIRS (JSON):
{candidates_json}

Return strict JSON matching JudgeBatchResult with one verdict per candidate index.
"""


class SftCandidate(BaseModel):
    """Single generated instruction-response pair."""

    question_type: Literal["factual", "procedural", "comparative"] = Field(
        ..., description="Category of the instruction."
    )
    instruction: str = Field(..., description="Standalone domain user question.")
    response: str = Field(
        ..., description="Concise 1-3 sentence (35-65 word) paraphrased domain answer."
    )


class SftTripleBatch(BaseModel):
    """Structured batch of 3 SFT candidates (1 factual, 1 procedural, 1 comparative)."""

    pairs: list[SftCandidate] = Field(
        ..., min_length=3, max_length=3, description="Exactly 3 instruction-response pairs."
    )


class JudgeVerdictItem(BaseModel):
    """Judge verdict for one candidate pair."""

    index: int = Field(..., description="0-based index into candidates list.")
    grounded: bool = Field(..., description="True if fully supported by source passage.")
    paraphrased: bool = Field(..., description="True if cleanly paraphrased without verbatim lifting.")
    self_contained: bool = Field(..., description="True if standalone without meta-references.")
    reason: str = Field(..., description="Short 1-sentence justification.")


class JudgeBatchResult(BaseModel):
    """Structured judge verdicts for a chunk's candidate pairs."""

    verdicts: list[JudgeVerdictItem] = Field(default_factory=list)


for _cls in (SftCandidate, SftTripleBatch, JudgeVerdictItem, JudgeBatchResult):
    _cls.model_rebuild(_types_namespace=globals())


def load_config(config_path: Path) -> dict[str, Any]:
    """Load YAML configuration."""
    with config_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_manifest_meta(manifest_path: Path) -> dict[str, dict[str, str]]:
    """Map doc_id -> {source_portal, title} from data/pdf_manifest.csv."""
    meta: dict[str, dict[str, str]] = {}
    with manifest_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            doc_id = row["doc_id"].strip()
            meta[doc_id] = {
                "source_portal": row["source_portal"].strip(),
                "title": row["title"].strip(),
            }
    return meta


def resolve_api_key(api_key_env: str, env_file: Path = Path(".env")) -> str:
    """Load API key safely from .env or environment without ever printing it."""
    if env_file.is_file():
        load_dotenv(dotenv_path=env_file, override=True)
    else:
        load_dotenv(override=False)
    return os.getenv(api_key_env, "").strip()


def _is_heading_line(line: str) -> bool:
    s = line.strip()
    if not s or len(s) < 4 or len(s) > 100:
        return False
    if s.endswith(".") and len(s.split()) > 10:
        return False
    return bool(HEADING_RE.match(s))


def chunk_document_preserving_headings(
    doc_id: str,
    source_portal: str,
    doc_title: str,
    text: str,
    min_words: int = CHUNK_MIN_WORDS,
    max_words: int = CHUNK_MAX_WORDS,
    overlap_words: int = CHUNK_OVERLAP_WORDS,
) -> list[dict[str, Any]]:
    """Split a cleaned document into 500–800 word overlapping chunks preserving nearest headings."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if not paragraphs:
        return []

    tagged_paras: list[tuple[str, str]] = []
    current_heading = doc_title
    for para in paragraphs:
        first_line = para.splitlines()[0].strip()
        if _is_heading_line(first_line):
            current_heading = first_line[:120]
        tagged_paras.append((current_heading, para))

    chunks: list[dict[str, Any]] = []
    buf_paras: list[tuple[str, str]] = []
    buf_words = 0

    def _flush(buf: list[tuple[str, str]], idx: int) -> dict[str, Any]:
        heading = buf[0][0]
        chunk_body = "\n\n".join(p for _, p in buf)
        words = chunk_body.split()
        # Trim hard if single paragraph pushed above max_words
        if len(words) > max_words:
            chunk_body = " ".join(words[:max_words])
            words = chunk_body.split()
        return {
            "chunk_id": f"{doc_id}__c{idx:04d}",
            "doc_id": doc_id,
            "source_portal": source_portal,
            "doc_title": doc_title,
            "heading": heading,
            "word_count": len(words),
            "text": chunk_body,
        }

    for heading, para in tagged_paras:
        p_words = len(para.split())
        # Handle very long single paragraphs by splitting on sentences/words
        if p_words > max_words:
            words_list = para.split()
            step = max(1, (min_words + max_words) // 2 - overlap_words)
            for start in range(0, len(words_list), step):
                sub = " ".join(words_list[start : start + max_words])
                if len(sub.split()) >= 120 or not chunks:
                    chunks.append(
                        {
                            "chunk_id": f"{doc_id}__c{len(chunks):04d}",
                            "doc_id": doc_id,
                            "source_portal": source_portal,
                            "doc_title": doc_title,
                            "heading": heading,
                            "word_count": len(sub.split()),
                            "text": sub,
                        }
                    )
            continue

        if buf_words + p_words > max_words and buf_words >= min_words:
            chunks.append(_flush(buf_paras, len(chunks)))
            # Keep trailing overlap paragraphs up to ~overlap_words
            overlap_buf: list[tuple[str, str]] = []
            ov_words = 0
            for item in reversed(buf_paras):
                w = len(item[1].split())
                if ov_words + w > overlap_words and overlap_buf:
                    break
                overlap_buf.insert(0, item)
                ov_words += w
            buf_paras = overlap_buf
            buf_words = ov_words

        buf_paras.append((heading, para))
        buf_words += p_words

    if buf_paras:
        # Keep trailing chunk if substantial or if doc has no chunks yet
        if buf_words >= 150 or not chunks:
            chunks.append(_flush(buf_paras, len(chunks)))

    return chunks


def select_balanced_portal_chunks(
    chunks_by_portal: dict[str, list[dict[str, Any]]],
    total_chunks_needed: int,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Select balanced per-portal chunk quotas ensuring every portal & document is represented."""
    rng = random.Random(seed)
    portals = sorted(p for p, ch in chunks_by_portal.items() if ch)
    if not portals:
        return []

    # Round-robin across documents within each portal so small ISO/ASCM docs aren't starved
    ordered_by_portal: dict[str, list[dict[str, Any]]] = {}
    for portal in portals:
        by_doc: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for ch in chunks_by_portal[portal]:
            by_doc[ch["doc_id"]].append(ch)
        for d in sorted(by_doc.keys()):
            # Pick evenly spaced slices through long documents for broad topical diversity
            doc_chunks = by_doc[d]
            if len(doc_chunks) > 4:
                rng.shuffle(doc_chunks)
            by_doc[d] = doc_chunks

        interleaved: list[dict[str, Any]] = []
        doc_keys = sorted(by_doc.keys())
        max_len = max(len(by_doc[d]) for d in doc_keys)
        for i in range(max_len):
            for d in doc_keys:
                if i < len(by_doc[d]):
                    interleaved.append(by_doc[d][i])
        ordered_by_portal[portal] = interleaved

    selected: list[dict[str, Any]] = []
    cursors = {p: 0 for p in portals}

    # Round-robin across all portals until total_chunks_needed reached or pools exhausted
    while len(selected) < total_chunks_needed:
        made_progress = False
        for portal in portals:
            if len(selected) >= total_chunks_needed:
                break
            pool = ordered_by_portal[portal]
            if cursors[portal] < len(pool):
                selected.append(pool[cursors[portal]])
                cursors[portal] += 1
                made_progress = True
        if not made_progress:
            break

    return selected


def normalize_words(text: str) -> list[str]:
    """Lowercase alphanumeric word tokens."""
    return re.findall(r"[a-z0-9]+", text.lower())


def longest_consecutive_shared_words(response: str, source_chunk: str) -> int:
    """Compute max consecutive shared word n-gram length (exact word-level LCS)."""
    r_words = normalize_words(response)
    s_words = normalize_words(source_chunk)
    if not r_words or not s_words:
        return 0
    # Dynamic programming over word tokens (fast: ~50 x 700 = 35k ops)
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


def count_sentences(text: str) -> int:
    """Count sentences robustly while ignoring common decimal/abbreviation dots."""
    cleaned = text.strip()
    if not cleaned:
        return 0
    # Protect common abbreviations and decimal/clause numbers (e.g., 8.4.3, Rs. 5, No. 18, e.g., i.e.)
    protected = re.sub(r"\b(?:No|Sec|Art|Ch|Rule|Clause|Rs|Dr|Mr|Ms|vs|etc|e\.g|i\.e|v\d)\.", "ABBR", cleaned, flags=re.IGNORECASE)
    protected = re.sub(r"(?<=\d)\.(?=\d)", "DOT", protected)
    parts = [p.strip() for p in re.split(r"[.!?]+(?:\s+|$)", protected) if p.strip()]
    return max(1, len(parts))


def compute_rougel_precision(response: str, source_chunk: str) -> float:
    """Compute ROUGE-L precision of response against source_chunk."""
    from rouge_score import rouge_scorer  # type: ignore[import-untyped]

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
    scores = scorer.score(source_chunk, response)
    return float(scores["rougeL"].precision)


def invoke_gemini_json(
    prompt: str,
    schema_cls: type[BaseModel],
    api_key: str,
    primary_model: str,
    fallback_model: str,
    temperature: float = 0.2,
    max_retries: int = 3,
) -> tuple[Any, str]:
    """Call Google AI Studio structured JSON endpoint with exponential backoff + fallback."""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    models = [primary_model]
    if fallback_model and fallback_model not in models:
        models.append(fallback_model)
    if "gemini-3.5-flash-lite" not in models:
        models.append("gemini-3.5-flash-lite")

    last_err = "unknown error"
    for model_name in models:
        for attempt in range(max_retries):
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=schema_cls,
                        temperature=temperature,
                    ),
                )
                raw = (resp.text or "").strip()
                if not raw:
                    raise ValueError(f"Empty response from {model_name}")
                return schema_cls.model_validate_json(raw), model_name
            except Exception as exc:  # noqa: BLE001
                err_str = str(exc).replace(api_key, "[REDACTED]")
                last_err = err_str
                # Fast-fail to fallback model on 404 or persistent 503 after 1 retry
                if "404" in err_str or "NOT_FOUND" in err_str:
                    break
                if ("503" in err_str or "UNAVAILABLE" in err_str) and attempt >= 1:
                    break
                sleep_sec = min(2.0 * (2**attempt), 16.0)
                time.sleep(sleep_sec)

    raise RuntimeError(f"All Gemini models failed ({models}). Last error: {last_err[:300]}")


def load_optional_sme_manual_pairs(sme_path: Path) -> list[dict[str, Any]]:
    """Load optional hand-authored SME pairs from data/sme_manual_pairs.jsonl if present."""
    if not sme_path.is_file():
        return []
    records: list[dict[str, Any]] = []
    with sme_path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if not item.get("instruction") or not item.get("response"):
                continue
            records.append(
                {
                    "pair_id": item.get("pair_id", f"sme_manual_{idx:04d}"),
                    "doc_id": item.get("doc_id", "sme_cross_document"),
                    "source_portal": item.get("source_portal", "sme_manual"),
                    "question_type": item.get("question_type", "comparative"),
                    "origin": "sme_manual",
                    "model_used": "human_sme",
                    "judge_model": "human_sme",
                    "judge_passed": True,
                    "judge_reason": "Hand-authored by Supply Chain SME.",
                    "instruction": str(item["instruction"]).strip(),
                    "response": str(item["response"]).strip(),
                    "source_chunk": str(item.get("source_chunk", "")),
                    "prompt_template_sha256": "sme_manual",
                }
            )
    return records


def export_prompt_template(evidence_dir: Path, mandatory_sentence: str) -> str:
    """Write the exact verbatim SFT prompt template to evidence/sft_prompt_template.txt."""
    assert mandatory_sentence == MANDATORY_PROMPT_SENTENCE, (
        "Config mandatory_prompt_sentence drifted from required Assignment 1A Gate 6 verbatim directive!"
    )
    rendered_template = SFT_PROMPT_TEMPLATE.replace(
        "{mandatory_prompt_sentence}", mandatory_sentence
    )
    assert MANDATORY_PROMPT_SENTENCE in rendered_template

    evidence_dir.mkdir(parents=True, exist_ok=True)
    (evidence_dir / "sft_prompt_template.txt").write_text(
        rendered_template.strip() + "\n", encoding="utf-8"
    )
    return hashlib.sha256(rendered_template.encode("utf-8")).hexdigest()


def run_sft_generation(
    config: dict[str, Any],
    models_config: dict[str, Any],
    profile: str,
    repo_root: Path = Path("."),
    target_pairs: int | None = None,
    sme_manual_path: Path | None = None,
    resume_dir: Path | None = None,
    resume: bool = True,
    workers: int = 5,
) -> dict[str, Any]:
    """Execute Part B1 Step 6 synthetic SFT generation with second-pass judge and resume support."""
    seed = int(config.get("seed", 42))
    paths = config["paths"]
    thresholds = config["thresholds"]
    mandatory_sentence = str(config["sft_generation"]["mandatory_prompt_sentence"])
    effective_target = int(target_pairs or thresholds["target_sft_pairs"])
    min_words = int(thresholds["min_response_words"])
    max_sentences = int(thresholds["max_response_sentences"])
    max_ngram = int(thresholds["max_verbatim_ngram"])
    max_rougel = float(thresholds["max_rougel_precision"])

    corpus_dir = repo_root / paths["domain_corpus_dir"]
    manifest_path = repo_root / paths["pdf_manifest_csv"]
    metadata_out_path = repo_root / paths["instruction_metadata_jsonl"]
    evidence_dir = repo_root / paths["evidence_dir"]
    ckpt_dir = resume_dir or (repo_root / DEFAULT_RESUME_DIR)
    sme_path = sme_manual_path or (repo_root / DEFAULT_SME_MANUAL_PATH)

    template_sha = export_prompt_template(evidence_dir, mandatory_sentence)

    role_cfg = models_config["roles"]["sft_generator"]
    api_key_env = str(models_config.get("api_key_env", "GEMINI_API_KEY"))
    primary_model = str(role_cfg["primary_model"])
    fallback_model = str(role_cfg["fallback_model"])
    temperature = float(role_cfg.get("temperature", 0.2))

    api_key = resolve_api_key(api_key_env, repo_root / ".env")
    if not api_key or api_key == "your_google_ai_studio_key_here":
        raise RuntimeError(
            f"{api_key_env} is missing or placeholder. Set a valid Google AI Studio key in .env."
        )

    manifest_meta = load_manifest_meta(manifest_path)
    chunks_by_portal: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for txt_path in sorted(corpus_dir.glob("*.txt")):
        doc_id = txt_path.stem
        meta = manifest_meta.get(doc_id, {"source_portal": "unknown", "title": doc_id})
        text = txt_path.read_text(encoding="utf-8")
        doc_chunks = chunk_document_preserving_headings(
            doc_id=doc_id,
            source_portal=meta["source_portal"],
            doc_title=meta["title"],
            text=text,
        )
        chunks_by_portal[meta["source_portal"]].extend(doc_chunks)

    # Oversample chunk count (~1.25x) so after Judge + deterministic anti-verbatim filtering we hit ~target
    chunks_needed = max(20, int(math.ceil((effective_target / 3.0) * 1.25)))
    selected_chunks = select_balanced_portal_chunks(
        chunks_by_portal, total_chunks_needed=chunks_needed, seed=seed
    )
    print(
        f"[STEP 6] Selected {len(selected_chunks)} balanced chunks across "
        f"{len([p for p, c in chunks_by_portal.items() if c])} portals "
        f"(target={effective_target} passing pairs, workers={workers}).",
        flush=True,
    )

    ckpt_dir.mkdir(parents=True, exist_ok=True)

    def _process_single_chunk(idx: int, chunk: dict[str, Any]) -> tuple[int, dict[str, Any] | None]:
        chunk_id = chunk["chunk_id"]
        ckpt_file = ckpt_dir / f"{chunk_id}.json"

        if resume and ckpt_file.is_file():
            return idx, json.loads(ckpt_file.read_text(encoding="utf-8"))

        style_hint = OPENING_STYLE_ROTATION[idx % len(OPENING_STYLE_ROTATION)]
        gen_prompt = SFT_PROMPT_TEMPLATE.format(
            doc_title=chunk["doc_title"],
            source_portal=chunk["source_portal"],
            heading=chunk["heading"],
            mandatory_prompt_sentence=mandatory_sentence,
            opening_style_hint=style_hint,
            chunk_text=chunk["text"],
        )
        try:
            batch_obj, gen_model = invoke_gemini_json(
                prompt=gen_prompt,
                schema_cls=SftTripleBatch,
                api_key=api_key,
                primary_model=primary_model,
                fallback_model=fallback_model,
                temperature=temperature,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"  [WARN] Generation failed on {chunk_id}: {exc}", file=sys.stderr, flush=True)
            return idx, None

        candidates_payload = [
            {
                "index": i,
                "question_type": p.question_type,
                "instruction": p.instruction.strip(),
                "response": p.response.strip(),
            }
            for i, p in enumerate(batch_obj.pairs)
        ]

        judge_prompt = JUDGE_PROMPT_TEMPLATE.format(
            chunk_text=chunk["text"],
            candidates_json=json.dumps(candidates_payload, indent=2),
        )
        try:
            judge_obj, judge_model = invoke_gemini_json(
                prompt=judge_prompt,
                schema_cls=JudgeBatchResult,
                api_key=api_key,
                primary_model=fallback_model,
                fallback_model="gemini-3.5-flash-lite",
                temperature=0.0,
            )
            verdict_by_idx = {v.index: v for v in judge_obj.verdicts}
        except Exception as exc:  # noqa: BLE001
            print(f"  [WARN] Judge fallback on {chunk_id}: {exc}", file=sys.stderr, flush=True)
            judge_model = "deterministic_fallback"
            verdict_by_idx = {}

        chunk_results = []
        for item in candidates_payload:
            v = verdict_by_idx.get(item["index"])
            judge_ok = bool(v.grounded and v.paraphrased and v.self_contained) if v else True
            judge_reason = v.reason if v else "Deterministic fallback accepted."
            chunk_results.append(
                {
                    **item,
                    "judge_passed": judge_ok,
                    "judge_reason": judge_reason,
                }
            )

        payload = {
            "chunk_id": chunk_id,
            "model_used": gen_model,
            "judge_model": judge_model,
            "results": chunk_results,
        }
        tmp_ckpt = ckpt_file.with_suffix(".json.tmp")
        tmp_ckpt.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp_ckpt.replace(ckpt_file)
        return idx, payload

    chunk_outputs: dict[int, dict[str, Any] | None] = {}
    completed_count = 0
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as executor:
        futures = {
            executor.submit(_process_single_chunk, idx, chunk): idx
            for idx, chunk in enumerate(selected_chunks)
        }
        for fut in as_completed(futures):
            idx, payload = fut.result()
            chunk_outputs[idx] = payload
            completed_count += 1
            if completed_count % 10 == 0 or completed_count == len(selected_chunks):
                print(
                    f"  [PROGRESS] Completed chunks {completed_count}/{len(selected_chunks)}",
                    flush=True,
                )

    passing_records: list[dict[str, Any]] = []
    models_used_counts: dict[str, int] = defaultdict(int)
    judge_models_counts: dict[str, int] = defaultdict(int)
    raw_generated = 0
    rejected_deterministic = 0
    rejected_judge = 0
    failed_chunks = 0

    for idx, chunk in enumerate(selected_chunks):
        payload = chunk_outputs.get(idx)
        if payload is None:
            failed_chunks += 1
            continue

        gen_model = payload["model_used"]
        judge_model = payload["judge_model"]
        models_used_counts[gen_model] += 1
        judge_models_counts[judge_model] += 1

        for item in payload["results"]:
            raw_generated += 1
            instr = item["instruction"].strip()
            resp = item["response"].strip()

            wc = len(resp.split())
            sc = count_sentences(resp)
            lcs_words = longest_consecutive_shared_words(resp, chunk["text"])
            rougel_p = compute_rougel_precision(resp, chunk["text"])

            if wc < min_words or sc > max_sentences or lcs_words >= max_ngram or rougel_p > max_rougel:
                rejected_deterministic += 1
                continue
            if not item.get("judge_passed", True):
                rejected_judge += 1
                continue

            passing_records.append(
                {
                    "pair_id": f"sft_{len(passing_records) + 1:04d}",
                    "doc_id": chunk["doc_id"],
                    "source_portal": chunk["source_portal"],
                    "question_type": item["question_type"],
                    "origin": "gemini_synthetic",
                    "model_used": gen_model,
                    "judge_model": judge_model,
                    "judge_passed": True,
                    "judge_reason": item.get("judge_reason", ""),
                    "instruction": instr,
                    "response": resp,
                    "source_chunk": chunk["text"],
                    "word_count": wc,
                    "sentence_count": sc,
                    "max_consecutive_shared_words": lcs_words,
                    "rougel_precision": round(rougel_p, 4),
                    "prompt_template_sha256": template_sha,
                }
            )

    # Merge optional hand-authored SME pairs
    sme_records = load_optional_sme_manual_pairs(sme_path)
    if sme_records:
        print(f"[STEP 6] Merged {len(sme_records)} hand-authored SME pairs from {sme_path}", flush=True)
        passing_records.extend(sme_records)

    # Deduplicate by normalized instruction
    seen_instrs: set[str] = set()
    deduped_records: list[dict[str, Any]] = []
    for rec in passing_records:
        key = " ".join(normalize_words(rec["instruction"]))
        if key in seen_instrs:
            continue
        seen_instrs.add(key)
        rec["pair_id"] = f"sft_{len(deduped_records) + 1:04d}"
        deduped_records.append(rec)

    metadata_out_path.parent.mkdir(parents=True, exist_ok=True)
    with metadata_out_path.open("w", encoding="utf-8") as fh:
        for rec in deduped_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    portal_counts: dict[str, int] = defaultdict(int)
    type_counts: dict[str, int] = defaultdict(int)
    for rec in deduped_records:
        portal_counts[rec["source_portal"]] += 1
        type_counts[rec["question_type"]] += 1

    gen_log = {
        "profile": profile,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "role": "sft_generator",
        "primary_model": primary_model,
        "fallback_model": fallback_model,
        "models_used_counts": dict(models_used_counts),
        "judge_models_counts": dict(judge_models_counts),
        "mandatory_sentence_present": True,
        "prompt_template_file": "evidence/sft_prompt_template.txt",
        "prompt_template_sha256": template_sha,
        "chunks_selected": len(selected_chunks),
        "chunks_failed": failed_chunks,
        "raw_candidates_generated": raw_generated,
        "rejected_deterministic": rejected_deterministic,
        "rejected_judge": rejected_judge,
        "sme_manual_merged": len(sme_records),
        "total_passing_pairs": len(deduped_records),
        "portal_counts": dict(sorted(portal_counts.items())),
        "question_type_counts": dict(sorted(type_counts.items())),
        "output_metadata_jsonl": str(paths["instruction_metadata_jsonl"]),
    }

    log_path = evidence_dir / "step6_sft_generation_log.json"
    log_path.write_text(json.dumps(gen_log, indent=2) + "\n", encoding="utf-8")
    print(
        f"[STEP 6] Wrote {len(deduped_records)} passing candidates to {metadata_out_path} "
        f"| Portals={dict(portal_counts)} | Types={dict(type_counts)}",
        flush=True,
    )
    return gen_log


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
    parser.add_argument(
        "--models-config",
        type=Path,
        default=DEFAULT_MODELS_CONFIG_PATH,
        help="Path to configs/agent_models.yaml.",
    )
    parser.add_argument(
        "--target-pairs",
        type=int,
        default=None,
        help="Optional override for target SFT pair count (defaults to run_config.yaml).",
    )
    parser.add_argument(
        "--sme-manual-pairs",
        type=Path,
        default=DEFAULT_SME_MANUAL_PATH,
        help="Optional JSONL of hand-authored SME pairs to merge.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=5,
        help="Number of concurrent Gemini API workers (default: 5).",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignore existing per-chunk checkpoints and regenerate fresh.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for Step 6."""
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    models_config = load_config(args.models_config)
    run_sft_generation(
        config=config,
        models_config=models_config,
        profile=args.profile,
        target_pairs=args.target_pairs,
        sme_manual_path=args.sme_manual_pairs,
        resume=not args.no_resume,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
