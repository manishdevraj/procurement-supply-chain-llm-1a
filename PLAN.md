# PLAN.md — BITS Pilani Assignment 1A (Variant 6) Execution Blueprint

> **Domain:** Procurement & Supply Chain Intelligence Assistant (CPT + QLoRA SFT)  
> **Governance:** [.agent/rules/assignment_gates.md](.agent/rules/assignment_gates.md) · [.agent/workflows/runworkflow.md](.agent/workflows/runworkflow.md)  
> **Configuration:** [configs/run_config.yaml](configs/run_config.yaml) · [configs/agent_models.yaml](configs/agent_models.yaml)  
> **Corpus Catalog:** [data/pdf_manifest.csv](data/pdf_manifest.csv) (13 verified PDFs across 5 authoritative portals)

---

## 1. Global Architecture, CLI & Hardware Contracts

### 1.1 Shared CLI Interface (`src/step1` – `src/step7`)
Every pipeline module under `src/` **MUST** expose a `build_parser()` + `main(argv=None)` entrypoint accepting:
```bash
python src/<step_module>.py \
  --profile {t4_kaggle|a100_bits} \
  --config configs/run_config.yaml
```
- `--profile` defaults to `t4_kaggle` and selects all model, sequence packing, optimizer, and LoRA settings from `configs/run_config.yaml`.
- `--config` defaults to `configs/run_config.yaml`.
- `src/step6_gen_sft_gemini.py` additionally accepts `--models-config configs/agent_models.yaml` (default) to resolve the `sft_generator` role (`gemini-3.8-flash` → fallback `gemini-3.5-flash-lite`, `temperature: 0.2`) and reads `GEMINI_API_KEY` from `.env` via `python-dotenv`.
- All random operations **MUST** be seeded with `seed: 42` (`random`, `numpy`, `torch`).

### 1.2 Hardware Profiles & Dynamic Precision Rule (Gate 3)
| Parameter | `t4_kaggle` (Pre-BITS Dry Run) | `a100_bits` (BITS Final Run) |
| :--- | :--- | :--- |
| Base Model | `Qwen/Qwen2.5-1.5B` | `Qwen/Qwen2.5-3B` |
| `block_size` | `512` | `1024` |
| CPT LR / Epochs | `2.0e-5` / `2` | `2.0e-5` / `2` |
| CPT Batch × Grad Accum | `1 × 16` (eff. `16`) | `4 × 8` (eff. `32`) |
| CPT Optimizer | `paged_adamw_8bit` | `adamw_torch` |
| Gradient Checkpointing | `true` | `false` |
| QLoRA Adapter | Adapter B (`r=16, alpha=32`, `[q_proj, v_proj]`) | Adapter C (`r=32, alpha=32`, `[q_proj, v_proj, o_proj]`) |
| SFT LR / Epochs | `2.0e-4` / `3` | `2.0e-4` / `3` |

**Mandatory Dynamic Dtype Helper (never hardcode `bf16=True`):**
```python
use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
```

### 1.3 Authoritative 5-Portal Corpus (`data/pdf_manifest.csv`)
| Portal Key (`source_portal`) | Documents | Coverage Focus |
| :--- | :---: | :--- |
| `india_doe_gem` | 2 | GFR 2017 (updated Jan 2026), Manual for Procurement of Goods (2024) — MSE 45-day payment, LTE vs. ATE, bid/performance security |
| `gs1` | 2 | GS1 Global Traceability Standard (Issue 2), GS1 Global Traceability Compliance Criteria Standard (Rel. 4.1) — GTIN/GLN/SSCC, control points |
| `un_cefact` | 2 | UN/CEFACT Recommendation No. 18, Buy-Ship-Pay Reference Data Model (BSP-RDM) BRS v1.0 — trade facilitation, cross-border order-to-pay |
| `iso_9001` | 5 | ISO 9001:2015 How to Use It + 4 ISO APG PDFs (External Providers Clause 8.4, Measurement Traceability, Nonconformity Review & Closing, Internal Audits) |
| `ascm_scor` | 2 | ASCM SCOR Digital Standard 2025 (v14.0 Intro & Front Matter), SCOR-DS Quick Reference Guide — Orchestrate/Plan/Order/Source/Transform/Fulfill/Return |

Raw PDFs are fetched locally via `python scripts/download_corpus.py` into git-ignored `data/raw_pdfs/<doc_id>.pdf` and validated with PyMuPDF (`fitz`).

---

## 2. Step-by-Step Contracts & `evidence/` Schemas

### Branch 1: `feat/corpus-curation` (SMEs + Worker 1)

#### Step 1 — `src/step1_extract_clean.py` (Part A, 2 Marks)
- **CLI:** `python src/step1_extract_clean.py --profile {t4_kaggle|a100_bits} [--config configs/run_config.yaml]`
- **Inputs:** `data/pdf_manifest.csv`, `data/raw_pdfs/<doc_id>.pdf`, `configs/run_config.yaml` (`thresholds.min_cleaned_pages: 300`).
- **Outputs (Committed):** `domain_corpus/<doc_id>.txt` (UTF-8 cleaned text, one file per retained document, page boundaries preserved via `\n\n` after per-page filtering).
- **Cleaning Pipeline (in exact order, reporting before/after counts per stage):**
  1. Page-by-page extraction via `fitz` (PyMuPDF) + whitespace/control-char/hyphenation normalization.
  2. **Length filter:** drop boilerplate/empty/TOC pages below minimum character/word floor (e.g., `< 150` chars or `< 25` words).
  3. **Deduplication:** drop exact and normalized near-duplicate pages (SHA-256 on lowercased alphanumeric text) and strip repeated running headers/footers.
  4. **Language filter:** retain English-only pages (`langdetect` returning `"en"`, deterministic seed `DetectorFactory.seed = 42`).
- **`evidence/` Deliverables & Exact Schemas:**
  - `evidence/step1_cleaning_audit.json`:
    ```json
    {
      "profile": "t4_kaggle",
      "timestamp_utc": "2026-12-03T00:00:00Z",
      "total_docs_raw": 13,
      "total_pages_raw": 650,
      "stages": {
        "length_filter": {"pages_before": 650, "pages_after": 590, "pages_dropped": 60, "docs_after": 13},
        "deduplication": {"pages_before": 590, "pages_after": 560, "pages_dropped": 30, "docs_after": 13},
        "language_filter": {"pages_before": 560, "pages_after": 555, "pages_dropped": 5, "docs_after": 13}
      },
      "highest_impact_stage": "length_filter",
      "total_retained_docs": 13,
      "total_retained_pages": 555,
      "min_cleaned_pages_threshold": 300,
      "gate_pass": true
    }
    ```
  - `evidence/step1_cleaning_summary.csv`:
    `doc_id,source_portal,raw_pages,after_length_pages,after_dedup_pages,retained_pages,retained_chars,retained_words,status`

#### Step 2 — `src/step2_tokenize_pack.py` (Part A, 2 Marks)
- **CLI:** `python src/step2_tokenize_pack.py --profile {t4_kaggle|a100_bits} [--config configs/run_config.yaml]`
- **Inputs:** `domain_corpus/*.txt`, `data/pdf_manifest.csv`, `configs/run_config.yaml`.
- **Outputs (Git-ignored):**
  - `data/packed_train.parquet` — columns: `input_ids: list[int]`, `attention_mask: list[int]`, `split: str` (`"train"`), `block_size: int`.
  - `data/packed_eval.parquet` — columns: `input_ids: list[int]`, `attention_mask: list[int]`, `split: str` (`"eval"`), `block_size: int`.
- **Invariants (Gates 1 & 2):**
  - Split documents at the **WHOLE-DOCUMENT level** (`90%` train / `10%` eval by token/doc budget with `seed=42`, guaranteeing `>= 1` held-out eval document and **zero** doc ID overlap) **BEFORE** tokenization and sequence packing.
  - Load ONLY `AutoTokenizer.from_pretrained(profile.model_name)` — never train or resize vocabulary.
  - Wrap every document with `[bos_id] + doc_ids + [eos_id]` (falling back cleanly to `eos_token_id` when `bos_token_id is None`, documenting explicitly in audit JSON), concatenate per split into a flat stream, and slice into non-overlapping `block_size` chunks (discarding trailing remainder `< block_size`).
- **`evidence/` Deliverables & Exact Schemas:**
  - `evidence/step2_packing_audit.json`:
    ```json
    {
      "profile": "t4_kaggle",
      "model_name": "Qwen/Qwen2.5-1.5B",
      "tokenizer_vocab_size": 151936,
      "bos_token_id": 151643,
      "eos_token_id": 151643,
      "seed": 42,
      "block_size": 512,
      "cpt_eval_ratio": 0.10,
      "train_doc_ids": ["doe_gfr2017_jan2026", "..."],
      "eval_doc_ids": ["gs1_gtc_compliance_criteria", "..."],
      "overlap_doc_ids": [],
      "total_tokens": 350000,
      "train_tokens": 315000,
      "eval_tokens": 35000,
      "avg_doc_tokens": 26923.1,
      "packed_train_sequences": 615,
      "packed_eval_sequences": 68
    }
    ```
  - `evidence/step2_doc_split_manifest.csv`:
    `doc_id,source_portal,split,token_count`

---

### Branch 2: `feat/cpt-pipeline` (Worker 2)

#### Step 3 — `src/step3_audit_baseline.py` (Part A, 2 Marks)
- **CLI:** `python src/step3_audit_baseline.py --profile {t4_kaggle|a100_bits} [--config configs/run_config.yaml]`
- **Inputs:** Pretrained HF model (`profile.model_name`), `configs/run_config.yaml` (`benchmark_prompts`).
- **Outputs:** Audit & baseline generation files in `evidence/` only (no checkpoint written).
- **Invariants (Gates 1 & 3):**
  - Load via `AutoModelForCausalLM.from_pretrained()` using dynamic `bf16`/`fp16` precision; enable `gradient_checkpointing_enable()` when `profile.gradient_checkpointing` is `true`.
  - Assert `model.lm_head.out_features == model.config.vocab_size`.
  - Generate deterministic baseline answers (`do_sample=False` or fixed `seed=42`, `max_new_tokens=256`) on all 3 locked `benchmark_prompts`.
- **`evidence/` Deliverables & Exact Schemas:**
  - `evidence/step3_arch_audit.json`:
    ```json
    {
      "profile": "t4_kaggle",
      "model_name": "Qwen/Qwen2.5-1.5B",
      "device": "cuda:0",
      "bf16_supported": false,
      "compute_dtype": "float16",
      "total_params": 1543714304,
      "trainable_params": 1543714304,
      "num_hidden_layers": 28,
      "num_attention_heads": 12,
      "num_key_value_heads": 2,
      "hidden_size": 1536,
      "head_dim": 128,
      "vocab_size": 151936,
      "lm_head_out_features": 151936,
      "lm_head_matches_vocab": true,
      "gradient_checkpointing_enabled": true
    }
    ```
  - `evidence/step3_baseline_outputs.json`:
    ```json
    {
      "profile": "t4_kaggle",
      "model_name": "Qwen/Qwen2.5-1.5B",
      "stage": "base",
      "generation_config": {"max_new_tokens": 256, "do_sample": false, "seed": 42},
      "results": [
        {"id": "factual_gfr_msmed_payment", "category": "factual", "prompt": "...", "response": "...", "output_tokens": 120, "latency_sec": 3.4}
      ]
    }
    ```

#### Step 4 — `src/step4_cpt_train.py` (Part A, 2 Marks)
- **CLI:** `python src/step4_cpt_train.py --profile {t4_kaggle|a100_bits} [--config configs/run_config.yaml]`
- **Inputs:** `data/packed_train.parquet`, `data/packed_eval.parquet`, `configs/run_config.yaml`.
- **Outputs (Git-ignored):** `checkpoints/cpt_final/` (saved CPT model weights + unmodified pretrained tokenizer).
- **Invariants (Gates 1, 3, 5):**
  - Wrap Parquet rows in a PyTorch `Dataset` returning `{"input_ids": ..., "attention_mask": ..., "labels": input_ids.clone()}`.
  - Attach a custom `TrainerCallback` (`LossHistoryCallback`) capturing `step`, `epoch`, `loss`, `learning_rate`, `grad_norm` at every logging step (`logging_steps=1` or `<= 5`).
  - Verify starting CPT loss satisfies `1.5 <= starting_loss <= 5.0` (fail fast if near `~10.8` random init).
  - Save loss curve PNG with annotated starting loss, minimum loss, and plateau step.
- **`evidence/` Deliverables & Exact Schemas:**
  - `evidence/step4_cpt_loss_history.csv`: `step,epoch,loss,learning_rate,grad_norm`
  - `evidence/step4_cpt_training_audit.json`:
    ```json
    {
      "profile": "t4_kaggle",
      "model_name": "Qwen/Qwen2.5-1.5B",
      "compute_dtype": "float16",
      "bf16_supported": false,
      "optim": "paged_adamw_8bit",
      "block_size": 512,
      "cpt_lr": 2e-05,
      "cpt_epochs": 2,
      "effective_batch_size": 16,
      "starting_loss": 2.45,
      "final_loss": 1.82,
      "min_loss": 1.79,
      "plateau_step": 60,
      "starting_loss_in_range": true,
      "total_steps": 76,
      "runtime_sec": 420.5,
      "checkpoint_dir": "checkpoints/cpt_final"
    }
    ```
  - `evidence/step4_cpt_loss_curve.png`

#### Step 5 — `src/step5_eval_ppl_forget.py` (Part A, 2 Marks)
- **CLI:** `python src/step5_eval_ppl_forget.py --profile {t4_kaggle|a100_bits} [--config configs/run_config.yaml]`
- **Inputs:** Pretrained base model, `checkpoints/cpt_final/`, `data/packed_eval.parquet`, `configs/run_config.yaml`.
- **Invariants (Gate 5):**
  - Step 5A: Compute **token-weighted** cross-entropy NLL (`sum(loss * valid_tokens) / sum(valid_tokens)`, `torch.no_grad()`, no training) on `data/packed_eval.parquet` for both Base and CPT models; `ppl = math.exp(mean_nll)`; `ppl_reduction_pct = ((base_ppl - cpt_ppl) / base_ppl) * 100`.
  - Step 5B: Run Base vs. CPT generation on all 3 `general_forgetting_prompts` and produce a side-by-side table with `verdict` (`"Retained"` | `"Degraded"`).
  - Also run CPT model inference on the 3 locked `benchmark_prompts` for Step 7's 3-stage comparison.
- **`evidence/` Deliverables & Exact Schemas:**
  - `evidence/step5_ppl_audit.json`:
    ```json
    {
      "profile": "t4_kaggle",
      "model_name": "Qwen/Qwen2.5-1.5B",
      "eval_sequences": 68,
      "total_eval_tokens": 34748,
      "weighting_method": "token_weighted",
      "base_nll": 2.38,
      "cpt_nll": 2.01,
      "base_ppl": 10.80,
      "cpt_ppl": 7.46,
      "ppl_reduction_pct": 30.93
    }
    ```
  - `evidence/step5_forgetting_comparison.csv`: `id,prompt,expected_fact,base_response,cpt_response,verdict`
  - `evidence/step5_cpt_benchmark_outputs.json` (same schema as `step3_baseline_outputs.json` with `"stage": "cpt"`)
  - `evidence/step5_ppl_comparison.png`

---

### Branch 3: `feat/sft-dataset-audit` (SMEs + Worker 3)

#### Step 6 — `src/step6_gen_sft_gemini.py` (Part B1, 2 Marks)
- **CLI:** `python src/step6_gen_sft_gemini.py --profile {t4_kaggle|a100_bits} [--config configs/run_config.yaml] [--models-config configs/agent_models.yaml]`
- **Inputs:** `domain_corpus/*.txt`, `data/pdf_manifest.csv`, `configs/run_config.yaml`, `configs/agent_models.yaml` (`roles.sft_generator`), `.env` (`GEMINI_API_KEY`).
- **Outputs (Committed):**
  - `data/instruction_dataset.jsonl` — each line strictly:
    ```json
    {"instruction": "...", "response": "..."}
    ```
  - `data/instruction_metadata.jsonl` — 1-to-1 aligned provenance per line:
    ```json
    {"pair_id": "sft_0001", "doc_id": "doe_gfr2017_jan2026", "source_portal": "india_doe_gem", "category": "factual", "split": "train", "model_used": "gemini-3.8-flash", "source_chunk": "...", "prompt_template_sha256": "..."}
    ```
- **Invariants (Gate 6):**
  - Prompt template **MUST** include verbatim:  
    `"Each response must be a concise 1–3 sentence answer in your own words. Do not copy text verbatim."`
  - Target **180–240 pairs** (minimum `>= 40`), balanced across all 3 categories (`factual`, `procedural`, `comparative`) and covering **all 5 source portals** (`india_doe_gem`, `gs1`, `un_cefact`, `iso_9001`, `ascm_scor`).
  - Stratified **80% train / 20% eval** split (`seed=42`).
  - Automatic fallback from `sft_generator.primary_model` (`gemini-3.8-flash`) to `sft_generator.fallback_model` (`gemini-3.5-flash-lite`) with retry/backoff.
- **`evidence/` Deliverables & Exact Schemas:**
  - `evidence/step6_sft_prompt_template.md` (exact prompt template used, verbatim).
  - `evidence/step6_sft_generation_log.json`:
    ```json
    {
      "timestamp_utc": "2026-12-03T00:00:00Z",
      "role": "sft_generator",
      "primary_model": "gemini-3.8-flash",
      "fallback_model": "gemini-3.5-flash-lite",
      "models_used_counts": {"gemini-3.8-flash": 200},
      "mandatory_sentence_present": true,
      "total_pairs": 200,
      "train_pairs": 160,
      "eval_pairs": 40,
      "portal_counts": {"india_doe_gem": 45, "gs1": 35, "un_cefact": 35, "iso_9001": 50, "ascm_scor": 35},
      "category_counts": {"factual": 68, "procedural": 66, "comparative": 66}
    }
    ```

#### Step 6B — `src/step6b_audit_sft_dataset.py` (Part B1 Automated Quality Gate)
- **CLI:** `python src/step6b_audit_sft_dataset.py --profile {t4_kaggle|a100_bits} [--config configs/run_config.yaml]`
- **Inputs:** `data/instruction_dataset.jsonl`, `data/instruction_metadata.jsonl`, `configs/run_config.yaml`.
- **Audits Computed:**
  - Pair count (`>= 40`; target `180–240`) & exact `80/20` train/eval split counts.
  - Per-response word count (`100%` of responses `>= 30` words) and sentence count (`100%` of responses `<= 3` sentences).
  - Opening-template diversity: extract normalized 3-word instruction opening stems; assert `max_opening_template_share <= 0.20` (`20%`).
  - Coverage balance across `factual` / `procedural` / `comparative` and all 5 portals (`india_doe_gem`, `gs1`, `un_cefact`, `iso_9001`, `ascm_scor`).
  - Anti-verbatim checks against `source_chunk` in `instruction_metadata.jsonl`: word-level Longest Common Substring (LCS) `< 8` words (contiguous n-gram overlap `< 8`) AND `rougeL` precision `<= 0.55`.
  - Deterministic `seed=42` stratified sample of **15 pairs** exported for human Supply Chain SME review.
- **`evidence/` Deliverables & Exact Schemas:**
  - `evidence/step6b_sft_audit.json`:
    ```json
    {
      "total_pairs": 200,
      "train_pairs": 160,
      "eval_pairs": 40,
      "min_response_words_observed": 32,
      "max_response_sentences_observed": 3,
      "pct_responses_ge_30_words": 1.0,
      "pct_responses_le_3_sentences": 1.0,
      "max_opening_template_share": 0.14,
      "top_opening_templates": [{"stem": "under gfr 2017", "count": 28, "share": 0.14}],
      "max_verbatim_lcs_words": 7,
      "max_rougel_precision": 0.48,
      "portal_counts": {"india_doe_gem": 45, "gs1": 35, "un_cefact": 35, "iso_9001": 50, "ascm_scor": 35},
      "category_counts": {"factual": 68, "procedural": 66, "comparative": 66},
      "all_5_portals_covered": true,
      "spot_check_sample_size": 15,
      "spot_check_seed": 42,
      "all_gates_pass": true
    }
    ```
  - `evidence/step6b_sme_spot_check.md` (15-row Markdown table with `pair_id | source_portal | category | instruction | response | SME Verdict (PASS/FAIL) | SME Notes` — human SMEs fill verdict/notes directly; agents must never fabricate sign-off).

---

### Branch 4: `feat/qlora-eval` (Worker 4)

#### Step 7 — `src/step7_qlora_sft_eval.py` (Part B2 & B3, 3 Marks)
- **CLI:** `python src/step7_qlora_sft_eval.py --profile {t4_kaggle|a100_bits} [--config configs/run_config.yaml]`
- **Inputs:**
  - `checkpoints/cpt_final/` (**MUST** load the Step 4 CPT checkpoint — **NEVER** raw pretrained base model)
  - `data/instruction_dataset.jsonl` + `data/instruction_metadata.jsonl` (80% train / 20% eval split)
  - `evidence/step3_baseline_outputs.json` + `evidence/step5_cpt_benchmark_outputs.json`
  - `configs/run_config.yaml`
- **Outputs (Git-ignored):** `checkpoints/qlora_sft_adapter/` (PEFT adapter + unmodified tokenizer).
- **Invariants (Gates 1, 3, 7):**
  - 4-bit quantization via `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=compute_dtype)`.
  - LoRA config from active profile (`t4_kaggle`: Adapter B `r=16, alpha=32, [q_proj, v_proj]`; `a100_bits`: Adapter C `r=32, alpha=32, [q_proj, v_proj, o_proj]`).
  - Format SFT examples using the **same pretrained tokenizer** (`checkpoints/cpt_final/`) with the **ChatML** chat template (`<|im_start|>system/user/assistant...<|im_end|>`).
  - Train via `trl.SFTTrainer` for `sft_epochs: 3`, `sft_lr: 2.0e-4`, `seed: 42`.
  - Evaluate the trained QLoRA adapter on the 3 locked `benchmark_prompts` and assemble the 3-stage comparison table (`Base` vs. `CPT` vs. `QLoRA SFT`).
- **`evidence/` & Submission Deliverables:**
  - `evidence/step7_qlora_training_audit.json`:
    ```json
    {
      "profile": "t4_kaggle",
      "base_cpt_checkpoint": "checkpoints/cpt_final",
      "loaded_from_cpt_checkpoint": true,
      "quant_type": "nf4",
      "bnb_4bit_use_double_quant": true,
      "bnb_4bit_compute_dtype": "float16",
      "adapter_label": "Adapter B (Balanced)",
      "lora_r": 16,
      "lora_alpha": 32,
      "lora_targets": ["q_proj", "v_proj"],
      "tokenizer_vocab_size": 151936,
      "chat_template_format": "ChatML",
      "sft_train_pairs": 160,
      "sft_eval_pairs": 40,
      "sft_lr": 0.0002,
      "sft_epochs": 3,
      "trainable_params": 4358144,
      "total_params": 1548072448,
      "trainable_pct": 0.2815,
      "final_train_loss": 1.12,
      "eval_loss": 1.24
    }
    ```
  - `evidence/step7_qlora_loss_history.csv`: `step,epoch,loss,eval_loss,learning_rate`
  - `evidence/step7_qlora_loss_curve.png`
  - `evidence/step7_3stage_benchmark_comparison.csv`: `id,category,prompt,base_response,cpt_response,qlora_sft_response`
  - `evidence/step7_3stage_benchmark_comparison.md` (with dedicated SME qualitative inference block)
  - `notebooks/assignment_1a_variant6.ipynb` + exported `notebooks/assignment_1a_variant6.html` (all outputs visible, with SME inferences).

---

## 3. Exact `pytest` Assertions to Un-Skip per Feature Branch

Each Worker branch **MUST** un-skip and implement the exact assertions below in [tests/test_pipeline_checks.py](tests/test_pipeline_checks.py) without breaking any previously passing test:

| Feature Branch | Tests to Un-Skip / Enable in `tests/test_pipeline_checks.py` | Mandatory Assertions |
| :--- | :--- | :--- |
| **`feat/corpus-curation`** | `test_gate_min_300_cleaned_pages`<br>`test_gate_zero_train_eval_doc_overlap` | • `evidence/step1_cleaning_audit.json` exists and `total_retained_pages >= 300`<br>• `domain_corpus/*.txt` contains non-empty `.txt` files matching `total_retained_docs`<br>• `evidence/step2_packing_audit.json` has `set(train_doc_ids).isdisjoint(set(eval_doc_ids))` and `overlap_doc_ids == []` and `len(eval_doc_ids) >= 1` |
| **`feat/cpt-pipeline`** | `test_gate_lm_head_equals_vocab_size`<br>`test_gate_cpt_loss_and_ppl_reduction` | • `evidence/step3_arch_audit.json` has `lm_head_out_features == vocab_size` and `lm_head_matches_vocab is True`<br>• Dynamic dtype check: `compute_dtype == ("bfloat16" if bf16_supported else "float16")`<br>• `evidence/step4_cpt_training_audit.json` has `1.5 <= starting_loss <= 5.0` and `final_loss < starting_loss`<br>• `evidence/step5_ppl_audit.json` has `weighting_method == "token_weighted"`, `cpt_ppl < base_ppl`, `ppl_reduction_pct > 0`<br>• `evidence/step5_forgetting_comparison.csv` has all 3 `general_forgetting_prompts` with non-empty `base_response`, `cpt_response`, and valid `verdict in {"Retained", "Degraded"}` |
| **`feat/sft-dataset-audit`** | `test_gate_sft_min_30_words_per_response`<br>`test_gate_sft_max_20_percent_template_share`<br>`test_gate_sft_anti_verbatim_and_rougel_bounds` | • `data/instruction_dataset.jsonl` has `>= 40` pairs (target `180–240`) with strict `{"instruction", "response"}` keys<br>• `100%` of responses have `>= 30` words and `<= 3` sentences<br>• `max_opening_template_share <= 0.20`<br>• Balanced coverage across `factual`, `procedural`, `comparative` AND all 5 portals (`india_doe_gem`, `gs1`, `un_cefact`, `iso_9001`, `ascm_scor`) present<br>• Anti-verbatim: `max_verbatim_lcs_words < 8` AND `max_rougel_precision <= 0.55`<br>• `evidence/step6b_sme_spot_check.md` exists with 15 sampled rows (`spot_check_seed == 42`) and `evidence/step6_sft_prompt_template.md` contains the mandatory prompt sentence verbatim |
| **`feat/qlora-eval`** | `test_gate_qlora_sft_comparative_eval_complete` | • `evidence/step7_qlora_training_audit.json` confirms `base_cpt_checkpoint == "checkpoints/cpt_final"` and `loaded_from_cpt_checkpoint is True` (never raw base model)<br>• `quant_type == "nf4"` and `bnb_4bit_use_double_quant is True`<br>• `chat_template_format == "ChatML"` and `tokenizer_vocab_size` matches Step 2/3<br>• `evidence/step7_3stage_benchmark_comparison.csv` contains all 3 locked `benchmark_prompts` IDs with non-empty `base_response`, `cpt_response`, and `qlora_sft_response` |

---

## 4. CPU / Local Smoke Tests vs. GPU Execution Commands

### 4.1 CPU / Local Verification (Antigravity VM — No GPU Required)
Workers develop and verify logic on CPU before spending GPU quota:
1. **Unit & Mock Smoke Tests (per branch):**
   - `feat/corpus-curation`: test cleaning filters (length, dedup, English langdetect) on synthetic multi-page fixtures in `tmp_path`; test whole-document splitter on 10 mock docs verifying `0` overlap and exact `block_size` chunk shapes.
   - `feat/cpt-pipeline`: unit-test dynamic dtype helper (`bf16` vs `fp16` via `monkeypatch`), `LossHistoryCallback`, token-weighted NLL math (`math.exp(sum(loss*tokens)/sum(tokens))`), and starting-loss bounds validator (`1.5 <= loss <= 5.0`).
   - `feat/sft-dataset-audit`: unit-test response word/sentence counters, 3-word opening template share calculator, word-LCS `< 8` detector, ROUGE-L precision calculator, and deterministic `seed=42` 15-item sampler on fixture JSONLs.
   - `feat/qlora-eval`: unit-test `BitsAndBytesConfig` factory (`nf4` + double quant + dynamic dtype), CPT checkpoint path guard (raises `ValueError` if pointed at a raw HF Hub ID instead of `checkpoints/cpt_final`), and ChatML formatting helper.
2. **Local Test & Reviewer Commands:**
   ```bash
   # Fast bootstrap + enabled branch gate checks
   pytest tests/test_pipeline_checks.py -v | tee evidence/pytest_latest.log

   # Fast Worker diff sanity check (uses gemini-4-hydrogen -> gemini-3.5-flash-lite)
   python scripts/agent_team_reviewer.py --role worker_diff_check --base main --pytest-log evidence/pytest_latest.log

   # Strict Stage 3 Verifier gate before PR merge (uses gemini-3.8-flash -> gemini-3.5-flash-lite)
   python scripts/agent_team_reviewer.py --role verifier_gate --base main --pytest-log evidence/pytest_latest.log
   ```

### 4.2 Pre-BITS GPU Execution — Kaggle T4 (16GB VRAM, `--profile t4_kaggle`)
```bash
export PROFILE=t4_kaggle

# 0. Fetch & validate all 13 Variant 6 PDFs into data/raw_pdfs/
python scripts/download_corpus.py

# Part A — Continual Pre-Training (Qwen/Qwen2.5-1.5B, block_size=512, paged_adamw_8bit, fp16)
python src/step1_extract_clean.py      --profile "$PROFILE"
python src/step2_tokenize_pack.py      --profile "$PROFILE"
python src/step3_audit_baseline.py     --profile "$PROFILE"
python src/step4_cpt_train.py          --profile "$PROFILE"
python src/step5_eval_ppl_forget.py    --profile "$PROFILE"

# Part B — Synthetic SFT & QLoRA Fine-Tuning (Adapter B: r=16, alpha=32, q_proj/v_proj)
python src/step6_gen_sft_gemini.py     --profile "$PROFILE" --models-config configs/agent_models.yaml
python src/step6b_audit_sft_dataset.py --profile "$PROFILE"
# --> Human Supply Chain SMEs complete evidence/step6b_sme_spot_check.md before final SFT sign-off
python src/step7_qlora_sft_eval.py     --profile "$PROFILE"

# Verify all rubric gates
pytest tests/test_pipeline_checks.py -v | tee evidence/pytest_t4_kaggle.log
```

### 4.3 BITS Pilani Final GPU Execution — A100 40/80GB (`--profile a100_bits`)
> If the BITS lab instance assigns a T4 GPU instead of an A100, run with `PROFILE=t4_kaggle`.

```bash
export PROFILE=a100_bits

# 0. Fetch & validate all 13 Variant 6 PDFs into data/raw_pdfs/
python scripts/download_corpus.py

# Part A — Continual Pre-Training (Qwen/Qwen2.5-3B, block_size=1024, adamw_torch, bf16)
python src/step1_extract_clean.py      --profile "$PROFILE"
python src/step2_tokenize_pack.py      --profile "$PROFILE"
python src/step3_audit_baseline.py     --profile "$PROFILE"
python src/step4_cpt_train.py          --profile "$PROFILE"
python src/step5_eval_ppl_forget.py    --profile "$PROFILE"

# Part B — Synthetic SFT & QLoRA Fine-Tuning (Adapter C: r=32, alpha=32, q_proj/v_proj/o_proj)
python src/step6_gen_sft_gemini.py     --profile "$PROFILE" --models-config configs/agent_models.yaml
python src/step6b_audit_sft_dataset.py --profile "$PROFILE"
python src/step7_qlora_sft_eval.py     --profile "$PROFILE"

# Verify all rubric gates & export final submission deliverables
pytest tests/test_pipeline_checks.py -v | tee evidence/pytest_a100_bits.log
python scripts/agent_team_reviewer.py --role verifier_gate --base main --pytest-log evidence/pytest_a100_bits.log
jupyter nbconvert --to html --execute notebooks/assignment_1a_variant6.ipynb
```

---

## 5. Merge Order & Coordination Rules
1. `feat/corpus-curation` → PR + Stage 3 `APPROVE` → merge to `main` (locks `domain_corpus/*.txt` & split manifest).
2. Rebase/merge `main` into `feat/cpt-pipeline` and `feat/sft-dataset-audit` (these two can execute in parallel once `domain_corpus/` is merged).
3. Merge `feat/cpt-pipeline` (produces `checkpoints/cpt_final/` & `step3`/`step5` evidence) and `feat/sft-dataset-audit` (produces `data/instruction_dataset.jsonl`, `data/instruction_metadata.jsonl`, & SME spot-check).
4. Rebase/merge `main` into `feat/qlora-eval` → run Step 7 QLoRA + 3-stage evaluation + final notebook/HTML export → PR + Stage 3 `APPROVE` → final merge to `main`.
