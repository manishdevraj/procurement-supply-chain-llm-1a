---
description: Repeatable Planner-Worker-Verifier (P-W-V) execution workflow for BITS Pilani Assignment 1A (Variant 6)
---

# `/runworkflow` — Planner-Worker-Verifier (P-W-V) Procedure

Use this three-stage workflow for every milestone in `procurement-supply-chain-llm-1a`. Never skip directly from prompt to `main` without passing Stage 3 verification.

---

## Stage 1 — Planner (Architecture & Acceptance Specification)

**Owner:** Planner Agent (on `main` or `docs/plan-*` branch)

1. Read `.agent/rules/assignment_gates.md` and `configs/run_config.yaml` in full.
2. Inspect current repository status, completed artifacts in `evidence/`, and open `@pytest.mark.skip` gates in `tests/test_pipeline_checks.py`.
3. Create or update `PLAN.md` at the repository root containing:
   - Exact input/output file paths and JSON/JSONL/CSV/Parquet schemas for each step (`step1` through `step7`).
   - Concrete Worker task assignments (1 Worker = 1 cohesive feature branch `feat/<scope>`).
   - Explicit acceptance criteria mapped 1-to-1 to `.agent/rules/assignment_gates.md` and the specific tests in `tests/test_pipeline_checks.py` that the Worker must un-skip and pass.
   - Required `evidence/` deliverables (audit JSONs, plots, CSVs, logs, and SME spot-check templates).
4. Confirm zero production training logic is written during the planning stage; hand off `PLAN.md` to Stage 2.

---

## Stage 2 — Worker (Isolated Feature Branch Implementation)

**Owner:** Worker Agent (strictly on an isolated `feat/*` branch)

1. Branch cleanly from up-to-date `main`:
   ```bash
   git checkout main && git pull origin main
   git checkout -b feat/<step-or-milestone>
   ```
2. Read `PLAN.md`, `.agent/rules/assignment_gates.md`, and `configs/run_config.yaml`.
3. Implement **ONLY** the assigned module(s) under `src/` and any helper utilities specified in `PLAN.md`. Do not modify unrelated steps or loosen rubric thresholds in `configs/run_config.yaml`.
4. Un-skip and implement/enable the corresponding gate test(s) in `tests/test_pipeline_checks.py` for the assigned milestone.
5. Execute the step with the target hardware profile (`--profile t4_kaggle` or `--profile a100_bits`), saving real execution logs, plots, and audit JSONs under `evidence/`.
6. Run unit and gate checks locally:
   ```bash
   pytest tests/test_pipeline_checks.py -v | tee evidence/pytest_latest.log
   ```
7. Verify git hygiene (`git status`) to confirm no `.env`, raw PDFs, `.parquet`, or model weights are staged, while committed deliverables (`domain_corpus/*.txt`, `data/instruction_dataset.jsonl`, `data/instruction_metadata.jsonl`, `data/pdf_manifest.csv`, `evidence/**`) are included.

---

## Stage 3 — Verifier (Automated Gate & AI Reviewer Sign-Off)

**Owner:** Verifier Agent (before PR merge to `main`)

1. Run the full automated test suite and capture the log:
   ```bash
   pytest tests/test_pipeline_checks.py -v | tee evidence/pytest_latest.log
   ```
2. Run the Google AI Studio Planner-Worker-Verifier reviewer against `main`:
   ```bash
   # Fast CI audit (deterministic security/boundary checks + VERIFIER_MODEL)
   python scripts/agent_team_reviewer.py \
     --mode ci-verify \
     --base main \
     --pytest-log evidence/pytest_latest.log \
     --output evidence/VERIFICATION_REPORT.md

   # Full 3-stage PR audit (Planner -> Worker -> Verifier + deterministic checks)
   python scripts/agent_team_reviewer.py \
     --mode full \
     --base main \
     --pytest-log evidence/pytest_latest.log \
     --output evidence/VERIFICATION_REPORT.md
   ```
3. Inspect `evidence/VERIFICATION_REPORT.md`:
   - Confirm every applicable rubric gate shows **PASS** and overall verdict is **APPROVE** (exit code `0`).
   - Confirm human SME spot-check/inference artifacts are genuinely completed (never fabricated) when applicable.
4. **Gate Decision:**
   - **If `APPROVE` (exit code `0`) and `pytest` passed:** Commit `evidence/VERIFICATION_REPORT.md`, open/update the PR against `main`, and merge after human review.
   - **If `REJECT` (exit code `1`) or any `pytest` failure:** Do **NOT** merge. Return the `blocking_issues` from `evidence/VERIFICATION_REPORT.md` to Stage 2 (Worker) to remediate on the same `feat/*` branch, then re-run Stage 3.
