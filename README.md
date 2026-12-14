# Procurement & Supply Chain Intelligence Assistant (BITS Pilani Assignment 1A — Variant 6)

End-to-end **Continual Pre-Training (CPT)** and **QLoRA Instruction Fine-Tuning (SFT)** pipeline enabling procurement buyers and supply chain analysts to query procurement policies (GFR 2017, MSMED Act), supplier quality standards (ISO 9001 Clause 8.4.3), logistics SOPs, and tender guidelines in natural language.

This repository is engineered with a **Planner–Worker–Verifier (P-W-V)** harness so all data cleaning, tokenization, CPT, SFT generation, and QLoRA evaluation stages remain reproducible, auditable, and rubric-compliant across both **Kaggle T4** (pre-BITS dry run) and **BITS Pilani A100/T4** (final run) environments.

---

## Repository Structure

```text
procurement-supply-chain-llm-1a/
├── .agent/
│   ├── rules/assignment_gates.md     # Non-negotiable rubric & MLOps guardrails
│   └── workflows/runworkflow.md      # Repeatable /runworkflow P-W-V SOP
├── configs/
│   └── run_config.yaml               # Variant 6 thresholds, locked prompts, t4_kaggle & a100_bits profiles
├── data/
│   ├── raw_pdfs/                     # Git-ignored raw source PDFs
│   ├── pdf_manifest.csv              # Committed catalog of source PDFs & raw page counts
│   ├── instruction_dataset.jsonl     # Committed SFT deliverable (generated in Step 6)
│   └── instruction_metadata.jsonl    # Committed SFT provenance & split metadata (generated in Step 6)
├── domain_corpus/                    # Committed cleaned .txt files (>= 300 PDF pages)
├── evidence/                         # Committed audit JSONs, CSVs, plots, logs & SME spot-checks
├── notebooks/                        # Final submission .ipynb & exported HTML with outputs
├── scripts/
│   └── agent_team_reviewer.py        # Stage 3 Gemini verifier (gemini-3.8-flash -> gemini-3.5-flash-lite)
├── src/
│   ├── step1_extract_clean.py        # Part A Step 1: PDF extraction & text cleaning
│   ├── step2_tokenize_pack.py        # Part A Step 2: Whole-doc split, tokenization & sequence packing
│   ├── step3_audit_baseline.py       # Part A Step 3: Architecture audit & base model inference
│   ├── step4_cpt_train.py            # Part A Step 4: CPT training loop & loss curve
│   ├── step5_eval_ppl_forget.py      # Part A Step 5: Domain perplexity & catastrophic forgetting
│   ├── step6_gen_sft_gemini.py       # Part B1: Synthetic SFT generation via Gemini
│   ├── step6b_audit_sft_dataset.py   # Part B1: Automated quality gates & 15-sample SME spot-check
│   └── step7_qlora_sft_eval.py       # Part B2 & B3: QLoRA SFT training & 3-prompt comparative eval
├── tests/
│   └── test_pipeline_checks.py       # Bootstrap sanity checks + Worker rubric gate tests
├── .env.example                      # Environment variable template (GEMINI_API_KEY, HF_TOKEN)
├── .gitignore                        # Hardened ignore rules preserving committed deliverables
└── requirements.txt                  # Python dependencies
```

---

## Quickstart Setup

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 3. Configure local API credentials (never commit .env)
cp .env.example .env
# Edit .env and set GEMINI_API_KEY=<your_google_ai_studio_key>

# 4. Run baseline verification tests
pytest tests/test_pipeline_checks.py -v
```

---

## Team Role Split (2 Supply Chain SMEs + ML Engineering)

| Role | Primary Ownership | Key Deliverables |
| :--- | :--- | :--- |
| **Supply Chain SME 1 (Policy & Compliance)** | Curating authoritative procurement PDFs (GFR 2017, MSMED Act, Manual for Procurement of Goods, CPPP/GeM guidelines), logging `data/pdf_manifest.csv`, validating factual/comparative benchmark outputs. | Source PDFs (>= 300 pages combined), `data/pdf_manifest.csv`, SME review notes in `evidence/`. |
| **Supply Chain SME 2 (Quality, Logistics & SOPs)** | Curating ISO 9001 Clause 8.4.3 / supplier QA / GRN / warehousing SOP PDFs, auditing the 15-sample SFT spot-check worksheet (`evidence/`), writing domain-grounded inferences for Base vs. CPT vs. QLoRA SFT. | SOP corpus PDFs, signed-off 15-item SME spot-check markdown, notebook qualitative inferences. |
| **ML Engineering (MLOps & LLM Pipeline)** | Maintaining `configs/run_config.yaml`, implementing `src/step1`–`src/step7` via isolated `feat/*` Worker branches, executing Kaggle T4 dry runs and BITS A100 production runs, exporting final notebook + HTML deliverables. | Clean Python modules, `evidence/` audit JSONs/plots/logs, `notebooks/` `.ipynb` + `.html`. |

---

## Planner–Worker–Verifier (`/runworkflow`) Process

All implementation follows `.agent/workflows/runworkflow.md` and `.agent/rules/assignment_gates.md`:

1. **Stage 1 — Planner:** Reads `.agent/rules/assignment_gates.md` and `configs/run_config.yaml`, then writes/updates `PLAN.md` with exact schemas, step contracts, and Worker acceptance criteria.
2. **Stage 2 — Worker:** Checks out an isolated feature branch (`git checkout -b feat/<step>`), implements only assigned modules + enables corresponding tests in `tests/test_pipeline_checks.py`, runs `pytest`, and saves genuine execution artifacts to `evidence/`.
3. **Stage 3 — Verifier:** Runs automated pytest checks and the Google AI Studio P-W-V PR reviewer (which always executes deterministic secret/boundary checks before Gemini) before merging any PR to `main`:
   ```bash
   pytest tests/test_pipeline_checks.py -v | tee evidence/pytest_latest.log

   # Fast CI audit (deterministic security/boundary checks + VERIFIER_MODEL)
   python scripts/agent_team_reviewer.py --mode ci-verify --base main --pytest-log evidence/pytest_latest.log

   # Full 3-stage audit (PLANNER_MODEL -> WORKER_MODEL -> VERIFIER_MODEL + deterministic checks)
   python scripts/agent_team_reviewer.py --mode full --base main --pytest-log evidence/pytest_latest.log
   ```
   Review `evidence/VERIFICATION_REPORT.md` — PRs merge only on `APPROVE` (exit code `0`).

---

## What a Member Needs to Do Before Raising a PR

Teammates **do not** need to run an AI Planner/Worker/Verifier prompt to edit a branch or open a Pull Request—any member can edit code/docs manually on their feature branch (`feat/*`) and open a PR into `main`. However, because `main` is protected by **GitHub Branch Protection** + the **`P-W-V PR Verifier`** GitHub Action, every PR **must** pass all automated deterministic checks, `pytest`, the Gemini verifier, and `1` teammate review before GitHub allows merging.

Run these exact steps on your feature branch before opening (or updating) a PR:

### 1. Sync Your Feature Branch with Latest `main`
Branch protection requires your branch to be up to date with `main`:
```bash
git fetch origin
git checkout feat/<your-branch>
git merge origin/main
```

### 2. Verify Git Hygiene (No Secrets, Raw PDFs, Parquets, or Weights)
Confirm `.env`, `data/raw_pdfs/*.pdf`, `data/*.parquet`, `checkpoints/`, and model binaries (`*.safetensors`, `*.bin`, `*.pt`, `*.ckpt`) are **not** staged:
```bash
git status
```
Committed deliverables that **should** be included when updated: `domain_corpus/*.txt`, `data/pdf_manifest.csv`, `data/instruction_dataset.jsonl`, `data/instruction_metadata.jsonl`, `evidence/**`.

### 3. Run Automated Rubric & Sanity Tests (`pytest`)
Un-skip/update any tests in `tests/test_pipeline_checks.py` for your branch scope (see `PLAN.md`), then run:
```bash
pytest tests/test_pipeline_checks.py -v | tee evidence/pytest_latest.log
```
All active tests must **PASS** (0 failures, 0 errors).

### 4. Run Deterministic Security & Boundary Checks (Works Even Without an API Key)
Always runs locally in ~1 second with zero API cost—catches secret leaks, tracked `.env`, forbidden artifacts, hardcoded `bf16=True`, tokenizer mutations, and pytest failures:
```bash
python scripts/agent_team_reviewer.py \
  --mode ci-verify \
  --base origin/main \
  --pytest-log evidence/pytest_latest.log \
  --deterministic-only
```

### 5. (Recommended) Run Full Local Pre-PR Gemini Audit Before Pushing
If you have `GEMINI_API_KEY` set in your local `.env`, pre-check the exact verifier that GitHub Actions will run (or use `--mode full` for a 3-stage Planner → Worker → Verifier review):
```bash
python scripts/agent_team_reviewer.py \
  --mode ci-verify \
  --base origin/main \
  --pytest-log evidence/pytest_latest.log
```
Confirm `evidence/VERIFICATION_REPORT.md` reports `Verdict: APPROVE` (exit code `0`).

### 6. Commit, Push & Open the Pull Request
```bash
git add <your-files>
git commit -m "feat(<scope>): concise summary of your change"
git push origin feat/<your-branch>
```
Then open a Pull Request into `main` on GitHub:
- GitHub Actions automatically runs **`P-W-V PR Verifier`** and posts `VERIFICATION_REPORT.md` as a PR comment.
- Fix any `REJECT` findings on your branch and push again—the check re-runs automatically.
- Once **`P-W-V PR Verifier`** is green and `1` teammate approves the PR, merge into `main`.

---

## Execution Pipeline: Pre-BITS (Kaggle T4) → BITS (A100/T4)

Every step script accepts `--profile` (`t4_kaggle` or `a100_bits`) and reads all hyperparameters, thresholds, and locked prompts from `configs/run_config.yaml`.

### Phase 1 — Pre-BITS Dry Run (Kaggle T4 16GB: `Qwen/Qwen2.5-1.5B`, Adapter B)

```bash
export PROFILE=t4_kaggle

python src/step1_extract_clean.py      --profile "$PROFILE"
python src/step2_tokenize_pack.py      --profile "$PROFILE"
python src/step3_audit_baseline.py     --profile "$PROFILE"
python src/step4_cpt_train.py          --profile "$PROFILE"
python src/step5_eval_ppl_forget.py    --profile "$PROFILE"
python src/step6_gen_sft_gemini.py     --profile "$PROFILE"
python src/step6b_audit_sft_dataset.py --profile "$PROFILE"
python src/step7_qlora_sft_eval.py     --profile "$PROFILE"
```

### Phase 2 — BITS Pilani Production Run (A100 40GB/80GB: `Qwen/Qwen2.5-3B`, Adapter C)

> If your BITS lab instance is provisioned with a T4 GPU instead of an A100, switch `PROFILE=t4_kaggle` — dynamic `bf16`/`fp16` precision selection is enforced automatically by Gate 3.

```bash
export PROFILE=a100_bits

python src/step1_extract_clean.py      --profile "$PROFILE"
python src/step2_tokenize_pack.py      --profile "$PROFILE"
python src/step3_audit_baseline.py     --profile "$PROFILE"
python src/step4_cpt_train.py          --profile "$PROFILE"
python src/step5_eval_ppl_forget.py    --profile "$PROFILE"
python src/step6_gen_sft_gemini.py     --profile "$PROFILE"
python src/step6b_audit_sft_dataset.py --profile "$PROFILE"
python src/step7_qlora_sft_eval.py     --profile "$PROFILE"
```

### Final Submission Export

After executing all cells on GPU and completing the `[TEAM / SME INFERENCE REQUIRED]` markdown cells and `evidence/sme_spot_check_audit.md`, save the notebook and export a self-contained HTML copy (with all plots embedded):

```bash
jupyter nbconvert --to html --embed-images notebooks/Assignment_1A_Final.ipynb
```
