# Assignment 1A — Variant 6 Persistent Workspace Rules & Rubric Gates

Every agent (Planner, Worker, Verifier) operating in this repository **MUST** obey the following non-negotiable gates. Any violation is an automatic **REJECT** during Stage 3 verification.

---

## Gate 1 — Pretrained Tokenizer Immutability & Vocab Alignment
- **NEVER** train a custom tokenizer, resize token embeddings unnecessarily, or alter the pretrained tokenizer vocabulary.
- Use the exact pretrained tokenizer of the active profile's model (`Qwen/Qwen2.5-1.5B` on `t4_kaggle`; `Qwen/Qwen2.5-3B` on `a100_bits`) consistently across Steps 2 through 7.
- Explicitly verify and log `model.lm_head.out_features == model.config.vocab_size` during Step 3 architecture inspection.

## Gate 2 — Document-Level Train/Eval Split BEFORE Sequence Packing
- Split the cleaned domain corpus (`domain_corpus/*.txt`) into **90% CPT training** and **10% held-out CPT evaluation** strictly at the **whole-document level BEFORE** BOS/EOS wrapping, concatenation, and fixed-length chunk packing.
- Zero document IDs may appear in both `data/packed_train.parquet` and `data/packed_eval.parquet`.
- Persist the document split manifest in `evidence/` so `tests/test_pipeline_checks.py` can prove zero leakage.

## Gate 3 — Dynamic Compute Dtype Selection (`bf16` vs `fp16`)
- **NEVER** hardcode `bf16=True` or `torch.bfloat16` unconditionally (Kaggle/BITS T4 GPUs lack native `bf16` tensor core support and will fail or silently degrade).
- Always select compute precision dynamically at runtime:
  ```python
  use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
  compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
  ```
- Respect profile-specific memory settings in `configs/run_config.yaml` (e.g., `gradient_checkpointing: true` and `paged_adamw_8bit` for `t4_kaggle`).

## Gate 4 — Domain Corpus Volume & Cleaning Audit
- Commit cleaned per-document `.txt` files to `domain_corpus/` covering **>= 300 cleaned PDF pages** (`thresholds.min_cleaned_pages: 300`), cataloged in `data/pdf_manifest.csv`.
- Apply and log before/after document & page counts for every cleaning stage (length filter, deduplication, English language filter) and explicitly identify which step had the greatest impact on corpus size.
- Raw PDFs (`data/raw_pdfs/`) and packed Parquet files (`data/*.parquet`) must remain git-ignored.

## Gate 5 — CPT Sanity, Perplexity & Catastrophic Forgetting
- Record training loss at every logging step via a custom `TrainerCallback` and export a loss-vs-step plot to `evidence/`.
- Starting CPT loss must be in the pretrained range (**~2–4**); a starting loss near ~10.8 indicates random initialization and is an immediate blocker.
- Evaluate Base vs. CPT perplexity on the held-out 10% domain evaluation split (no gradients) and report percentage PPL reduction.
- Evaluate Base vs. CPT on all **3 locked domain `benchmark_prompts`** and all **3 `general_forgetting_prompts`** from `configs/run_config.yaml`, presenting side-by-side tables with a `Retained / Degraded` verdict.

## Gate 6 — SFT Synthetic Prompt Mandate & Anti-Verbatim Quality Gates
- Every LLM prompt used in `src/step6_gen_sft_gemini.py` to synthesize instruction-response pairs **MUST** contain the following sentence verbatim:
  > `Each response must be a concise 1–3 sentence answer in your own words. Do not copy text verbatim.`
- Document the exact prompt template used in both `data/instruction_metadata.jsonl` and `evidence/`.
- Enforce all Variant 6 SFT quality thresholds from `configs/run_config.yaml` via `src/step6b_audit_sft_dataset.py`:
  - Total pairs: `>= 40` (target `200`), split **80% train / 20% eval**.
  - Response length: `>= 30` words and `<= 3` sentences per response.
  - Diversity: `<= 20%` (`0.20`) maximum share of any single question template.
  - Anti-verbatim: max verbatim n-gram overlap `<= 8` tokens and ROUGE-L precision `<= 0.55` against source chunks.
  - Human SME spot-check: sample `15` pairs (`spot_check_sample_size: 15`) into `evidence/` for SME sign-off.

## Gate 7 — Zero Fabrication & Mandatory Human SME Inferences
- **NEVER** fabricate metrics, synthesize fake loss curves/PPL tables, stub out evaluation outputs, or bypass human SME inferences and observations.
- Every numerical metric, plot, audit JSON, and log under `evidence/` must originate from genuine execution on real data/checkpoints.
- Qualitative inferences, domain accuracy checks, and final notebook narrative must be reviewed and signed off by the Supply Chain SMEs.

## Gate 8 — Branch Isolation, Git Hygiene & P-W-V Verification
- Workers must implement changes exclusively on feature branches (`feat/*`), scoped strictly to their assigned modules and tests in `PLAN.md`.
- Never commit `.env`, raw PDFs, Parquet files, or model weight binaries (`*.safetensors`, `*.bin`, `*.pt`, `*.ckpt`).
- Before any PR merges to `main`, both `pytest tests/test_pipeline_checks.py -v` and `python scripts/agent_team_reviewer.py --base main` must pass with verdict `APPROVE` recorded in `evidence/VERIFICATION_REPORT.md`.
