#!/usr/bin/env python3
"""Google AI Studio Planner-Worker-Verifier PR Reviewer for Assignment 1A (Variant 6).

Supports two execution modes:
- ``full``: 3-stage Planner (``PLANNER_MODEL``) -> Worker (``WORKER_MODEL``) -> Verifier (``VERIFIER_MODEL``).
- ``ci-verify``: Fast CI audit combining deterministic security/boundary checks with ``VERIFIER_MODEL``.

Security & Boundary Guarantees:
- Never prints raw API keys or secret matches (all outputs and errors are redacted).
- Never relies solely on the LLM for secret or repository-boundary enforcement:
  deterministic checks always execute first and unconditionally force ``REJECT`` on
  any security, secret-leak, forbidden-artifact, rubric-boundary, or pytest failure.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Sequence, TypeVar

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

# Module defaults (overridable via configs/agent_models.yaml, env vars, or CLI flags)
PRIMARY_MODEL = "gemini-3.8-flash"
FALLBACK_MODEL = "gemini-3.5-flash-lite"
PLANNER_MODEL = os.getenv("PLANNER_MODEL", "gemini-3.8-flash")
WORKER_MODEL = os.getenv("WORKER_MODEL", "gemini-4-hydrogen")
VERIFIER_MODEL = os.getenv("VERIFIER_MODEL", "gemini-3.8-flash")
DEFAULT_TEMPERATURE = 0.0

DEFAULT_BASE_BRANCH = "main"
DEFAULT_MODE = "ci-verify"
VALID_MODES = ("full", "ci-verify")
DEFAULT_ROLE = "verifier_gate"
VALID_REVIEWER_ROLES = ("planner_audit", "worker_diff_check", "verifier_gate")

DEFAULT_MODELS_CONFIG_PATH = Path("configs/agent_models.yaml")
DEFAULT_RULES_PATH = Path(".agent/rules/assignment_gates.md")
DEFAULT_PLAN_PATH = Path("PLAN.md")
DEFAULT_RUN_CONFIG_PATH = Path("configs/run_config.yaml")
DEFAULT_EVIDENCE_DIR = Path("evidence")
DEFAULT_OUTPUT_PATH = Path("evidence/VERIFICATION_REPORT.md")
DEFAULT_MAX_DIFF_CHARS = 60_000
DEFAULT_MAX_LOG_CHARS = 20_000

MANDATORY_SFT_SENTENCE = (
    "Each response must be a concise 1–3 sentence answer in your own words. "
    "Do not copy text verbatim."
)

# Deterministic secret detection patterns (NEVER print matched values!)
SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("google_ai_api_key", re.compile(r"AIza[0-9A-Za-z\-_]{20,}")),
    ("huggingface_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("github_pat", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("github_fine_grained_pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("private_key_block", re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH )?PRIVATE KEY-----")),
    (
        "hardcoded_gemini_key",
        re.compile(
            r"""GEMINI_API_KEY\s*=\s*["']?(?!your_google_ai_studio_key_here|<|\$\{)[A-Za-z0-9_\-]{16,}["']?"""
        ),
    ),
]

FORBIDDEN_COMMIT_PATTERNS: tuple[str, ...] = (
    ".env",
    "**/.env",
    "checkpoints/*",
    "checkpoints/**",
    "data/raw_pdfs/*.pdf",
    "data/raw_pdfs/**/*.pdf",
    "data/*.parquet",
    "*.safetensors",
    "**/*.safetensors",
    "*.bin",
    "**/*.bin",
    "*.pt",
    "**/*.pt",
    "*.ckpt",
    "**/*.ckpt",
)

TModel = TypeVar("TModel", bound=BaseModel)


# =============================================================================
# STRUCTURED SCHEMAS (DETERMINISTIC + 3-STAGE P-W-V)
# =============================================================================


class DeterministicCheck(BaseModel):
    """Result of a single non-LLM deterministic security or boundary check."""

    check: str = Field(..., description="Unique identifier for the deterministic check.")
    status: Literal["PASS", "FAIL"] = Field(..., description="PASS or FAIL.")
    details: str = Field(..., description="Redacted, evidence-backed explanation.")


class GateResult(BaseModel):
    """Evaluation outcome for a single workspace rubric or security gate."""

    gate: str = Field(..., description="Short identifier or title of the rubric gate.")
    status: Literal["PASS", "FAIL", "N/A"] = Field(
        ..., description="Gate audit verdict: PASS, FAIL, or N/A if out of scope for this diff."
    )
    evidence: str = Field(..., description="Concrete file paths, code lines, or test outputs checked.")
    notes: str = Field(..., description="Concise engineering justification for the status.")


class PlannerAudit(BaseModel):
    """Stage 1 (Planner) structured checklist output for ``full`` mode."""

    applicable_gates: list[str] = Field(
        default_factory=list,
        description="Assignment gates from assignment_gates.md applicable to this PR.",
    )
    expected_deliverables: list[str] = Field(
        default_factory=list,
        description="Expected code, tests, and evidence/ files per PLAN.md.",
    )
    high_risk_areas: list[str] = Field(
        default_factory=list,
        description="High-risk areas the Worker and Verifier must inspect closely.",
    )
    review_focus: str = Field(..., description="Concise guidance for Stage 2 Worker inspection.")


class WorkerDiffCheck(BaseModel):
    """Stage 2 (Worker) structured code & test inspection output for ``full`` mode."""

    diff_findings: list[str] = Field(
        default_factory=list,
        description="Concrete code-level observations referencing files/symbols in the diff.",
    )
    test_coverage_assessment: str = Field(
        ..., description="Evaluation of pytest coverage and un-skipped rubric gates."
    )
    suspected_regressions: list[str] = Field(
        default_factory=list,
        description="Potential bugs, rubric violations, or missing artifacts spotted.",
    )
    ready_for_verifier: bool = Field(
        ..., description="True if diff appears complete enough for Verifier approval."
    )


class ReviewVerdict(BaseModel):
    """Stage 3 (Verifier) strict structured JSON verdict."""

    verdict: Literal["APPROVE", "REJECT"] = Field(
        ..., description="Overall PR verification verdict."
    )
    gate_results: list[GateResult] = Field(
        default_factory=list,
        description="Per-gate PASS/FAIL/N/A audit table entries.",
    )
    blocking_issues: list[str] = Field(
        default_factory=list,
        description="Concrete blocking issues that must be resolved before merge.",
    )
    summary: str = Field(..., description="Executive summary of the verification audit.")


for _schema_cls in (
    DeterministicCheck,
    GateResult,
    PlannerAudit,
    WorkerDiffCheck,
    ReviewVerdict,
):
    _schema_cls.model_rebuild(_types_namespace=globals())


# =============================================================================
# SECRET REDACTION & CONFIGURATION HELPERS
# =============================================================================


def redact_secrets(text: str, extra_secrets: Sequence[str] = ()) -> str:
    """Redact any known API key/token patterns or runtime secret values from text."""
    redacted = text
    for secret in extra_secrets:
        if secret and len(secret) >= 8:
            redacted = redacted.replace(secret, "[REDACTED_API_KEY]")
    for name, pattern in SECRET_PATTERNS:
        redacted = pattern.sub(f"[REDACTED:{name}]", redacted)
    return redacted


def load_role_model_config(models_config_path: Path, role: str) -> dict[str, Any]:
    """Load API env var name and role-specific model parameters from agent_models.yaml."""
    if not models_config_path.is_file():
        raise FileNotFoundError(
            f"Agent models config not found at '{models_config_path}'. "
            "Expected configs/agent_models.yaml."
        )

    with models_config_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}

    roles = cfg.get("roles")
    if not isinstance(roles, dict) or role not in roles:
        available = ", ".join(sorted(roles.keys())) if isinstance(roles, dict) else "(none)"
        raise KeyError(
            f"Role '{role}' not found in '{models_config_path}'. Available roles: {available}"
        )

    role_cfg = roles[role]
    env_override_map = {
        "planner_audit": "PLANNER_MODEL",
        "worker_diff_check": "WORKER_MODEL",
        "verifier_gate": "VERIFIER_MODEL",
    }
    env_var = env_override_map.get(role)
    primary = (os.getenv(env_var, "").strip() if env_var else "") or str(
        role_cfg.get("primary_model", PRIMARY_MODEL)
    )
    fallback = str(role_cfg.get("fallback_model", FALLBACK_MODEL))

    return {
        "api_key_env": str(cfg.get("api_key_env", "GEMINI_API_KEY")),
        "role": role,
        "primary_model": primary,
        "fallback_model": fallback,
        "temperature": float(role_cfg.get("temperature", DEFAULT_TEMPERATURE)),
        "purpose": str(role_cfg.get("purpose", "")),
    }


def resolve_api_key(api_key_env: str, env_file: Path = Path(".env")) -> str:
    """Load API key safely from .env (if present) or shell environment without printing it."""
    if env_file.is_file():
        # Prefer explicit local .env over stale shell vars when user created .env locally
        load_dotenv(dotenv_path=env_file, override=True)
    else:
        load_dotenv(override=False)
    return os.getenv(api_key_env, "").strip()


# =============================================================================
# GIT & REPOSITORY CONTEXT COLLECTION
# =============================================================================


def run_git_command(args: list[str], cwd: Path) -> tuple[int, str, str]:
    """Execute a git command safely without raising on non-zero return codes."""
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode, proc.stdout.strip(), proc.stderr.strip()


def collect_git_context(base: str, repo_root: Path, max_diff_chars: int) -> dict[str, Any]:
    """Collect branch, commit, changed file paths, tracked files, and diff against base."""
    _, branch, _ = run_git_command(["rev-parse", "--abbrev-ref", "HEAD"], repo_root)
    _, head_sha, _ = run_git_command(["rev-parse", "--short", "HEAD"], repo_root)
    _, tracked_raw, _ = run_git_command(["ls-files"], repo_root)
    tracked_files = [line.strip() for line in tracked_raw.splitlines() if line.strip()]

    diff_spec = f"{base}...HEAD"
    code, diff_text, diff_err = run_git_command(["diff", diff_spec], repo_root)
    _, stat_text, _ = run_git_command(["diff", "--stat", diff_spec], repo_root)
    _, changed_raw, _ = run_git_command(["diff", "--name-only", diff_spec], repo_root)

    if code != 0:
        diff_spec = "HEAD (working tree fallback)"
        _, diff_text, _ = run_git_command(["diff"], repo_root)
        _, stat_text, _ = run_git_command(["status", "--short"], repo_root)
        _, changed_raw, _ = run_git_command(["diff", "--name-only"], repo_root)
        if diff_err:
            stat_text = f"[Note: git diff {base}...HEAD failed: {diff_err}]\n{stat_text}"

    changed_files = [line.strip() for line in changed_raw.splitlines() if line.strip()]

    full_diff_text = diff_text
    truncated = False
    if len(diff_text) > max_diff_chars:
        diff_text = (
            diff_text[:max_diff_chars]
            + f"\n\n... [DIFF TRUNCATED at {max_diff_chars} chars; review full diff locally] ..."
        )
        truncated = True

    return {
        "branch": branch or "unknown",
        "head_sha": head_sha or "unknown",
        "diff_spec": diff_spec,
        "stat": stat_text or "(no changed files)",
        "diff": diff_text or "(empty diff)",
        "full_diff": full_diff_text,
        "changed_files": changed_files,
        "tracked_files": tracked_files,
        "truncated": str(truncated),
    }


def list_evidence_files(evidence_dir: Path) -> list[str]:
    """Recursively enumerate files in the evidence directory with human-readable byte sizes."""
    if not evidence_dir.exists():
        return []
    entries: list[str] = []
    for path in sorted(evidence_dir.rglob("*")):
        if path.is_file():
            rel = path.relative_to(evidence_dir).as_posix()
            size = path.stat().st_size
            entries.append(f"{rel} ({size:,} bytes)")
    return entries


def read_text_safely(path: Path, max_chars: int | None = None) -> str:
    """Read UTF-8 text from a file, returning a clear notice if missing."""
    if not path.exists():
        return f"(File not found: {path})"
    content = path.read_text(encoding="utf-8", errors="replace")
    if max_chars is not None and len(content) > max_chars:
        return (
            content[:max_chars]
            + f"\n\n... [CONTENT TRUNCATED at {max_chars} chars] ..."
        )
    return content


# =============================================================================
# DETERMINISTIC SECURITY & ASSIGNMENT BOUNDARY CHECKS (NON-LLM HARD GATES)
# =============================================================================


def _matches_forbidden_pattern(rel_path: str) -> str | None:
    """Return matching forbidden artifact pattern if rel_path is disallowed in git."""
    norm = rel_path.replace("\\", "/").lstrip("./")
    if norm.endswith("/.gitkeep") or norm == ".gitkeep":
        return None
    for pattern in FORBIDDEN_COMMIT_PATTERNS:
        if fnmatch.fnmatch(norm, pattern):
            return pattern
    return None


_IPYNB_BASE64_IMAGE_RE = re.compile(
    r'^\s*"image/(?:png|jpeg|jpg|gif)"\s*:\s*"(?:iVBORw0KGgo|/9j/|R0lGOD)[A-Za-z0-9+/=\\n\s]+"?,?\s*$'
)
_HTML_BASE64_IMAGE_RE = re.compile(
    r'^\s*<img\b[^>]*\bsrc="data:image/(?:png|jpeg|jpg|gif);base64,(?:iVBORw0KGgo|/9j/|R0lGOD)[A-Za-z0-9+/=\s]+(?:"\s*/?>)?\s*$'
)


def _is_ipynb_base64_image_line(filename: str, line: str) -> bool:
    """Return True if line is a base64-encoded PNG/JPEG/GIF payload in a notebook or exported HTML."""
    lower = filename.lower()
    if lower.endswith(".ipynb"):
        return bool(_IPYNB_BASE64_IMAGE_RE.match(line))
    if lower.endswith(".html"):
        return bool(_HTML_BASE64_IMAGE_RE.match(line))
    return False


def scan_diff_for_secrets(full_diff: str) -> list[str]:
    """Scan added lines in a unified git diff for leaked secrets (redacting all matches)."""
    findings: list[str] = []
    current_file = "<diff>"
    line_num = 0
    for raw_line in full_diff.splitlines():
        if raw_line.startswith("+++ b/"):
            current_file = raw_line[6:].strip()
            line_num = 0
            continue
        if raw_line.startswith("@@"):
            m = re.search(r"\+(\d+)", raw_line)
            line_num = int(m.group(1)) - 1 if m else 0
            continue
        if raw_line.startswith("+") and not raw_line.startswith("+++"):
            line_num += 1
            added_text = raw_line[1:]
            # Ignore documentation/test regex definitions inside reviewer/test files themselves
            if current_file in {
                "scripts/agent_team_reviewer.py",
                "tests/test_pipeline_checks.py",
                ".env.example",
            }:
                continue
            if _is_ipynb_base64_image_line(current_file, added_text):
                continue
            for pat_name, regex in SECRET_PATTERNS:
                if regex.search(added_text):
                    findings.append(f"{current_file}:{line_num} matched {pat_name} [REDACTED]")
        elif not raw_line.startswith("-"):
            line_num += 1
    return findings


def scan_tracked_files_for_secrets(repo_root: Path, tracked_files: list[str]) -> list[str]:
    """Scan tracked text files for leaked API keys/tokens (never printing raw secret values)."""
    findings: list[str] = []
    skip_files = {
        "scripts/agent_team_reviewer.py",
        "tests/test_pipeline_checks.py",
        ".env.example",
    }
    text_exts = {".py", ".yaml", ".yml", ".json", ".jsonl", ".md", ".txt", ".csv", ".sh", ".ipynb", ".env"}
    for rel in tracked_files:
        if rel in skip_files:
            continue
        path = repo_root / rel
        if not path.is_file() or path.suffix.lower() not in text_exts:
            continue
        try:
            content = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for idx, line in enumerate(content.splitlines(), start=1):
            if _is_ipynb_base64_image_line(rel, line):
                continue
            for pat_name, regex in SECRET_PATTERNS:
                if regex.search(line):
                    findings.append(f"{rel}:{idx} matched {pat_name} [REDACTED]")
    return findings


def scan_src_rubric_boundaries(repo_root: Path) -> list[DeterministicCheck]:
    """Deterministically check src/ modules for hard Assignment 1A rubric boundary violations."""
    checks: list[DeterministicCheck] = []
    src_dir = repo_root / "src"
    py_files = sorted(src_dir.rglob("*.py")) if src_dir.is_dir() else []

    # 1. Dynamic dtype guard (Gate 3): no hardcoded bf16=True or unconditional torch.bfloat16
    dtype_violations: list[str] = []
    for path in py_files:
        rel = path.relative_to(repo_root).as_posix()
        text = path.read_text(encoding="utf-8", errors="ignore")
        has_dynamic_guard = "is_bf16_supported" in text
        for idx, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            if re.search(r"\bbf16\s*=\s*True\b", stripped):
                dtype_violations.append(f"{rel}:{idx} hardcodes bf16=True")
            if "torch.bfloat16" in stripped and not has_dynamic_guard:
                dtype_violations.append(
                    f"{rel}:{idx} uses torch.bfloat16 without is_bf16_supported() guard"
                )
    checks.append(
        DeterministicCheck(
            check="boundary_dynamic_dtype_gate3",
            status="FAIL" if dtype_violations else "PASS",
            details="; ".join(dtype_violations)
            if dtype_violations
            else "No hardcoded bf16=True or unguarded torch.bfloat16 detected in src/.",
        )
    )

    # 2. Tokenizer immutability guard (Gate 1)
    tok_violations: list[str] = []
    forbidden_tok_calls = ("train_new_from_iterator", "resize_token_embeddings", "add_tokens")
    for path in py_files:
        rel = path.relative_to(repo_root).as_posix()
        text = path.read_text(encoding="utf-8", errors="ignore")
        for idx, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            for call in forbidden_tok_calls:
                if f"{call}(" in stripped:
                    tok_violations.append(f"{rel}:{idx} calls forbidden tokenizer API {call}()")
    checks.append(
        DeterministicCheck(
            check="boundary_tokenizer_immutability_gate1",
            status="FAIL" if tok_violations else "PASS",
            details="; ".join(tok_violations)
            if tok_violations
            else "No tokenizer retraining or vocabulary mutation calls detected in src/.",
        )
    )

    # 3. Step 6 mandatory SFT prompt sentence guard (Gate 6 — active once non-stub)
    step6 = src_dir / "step6_gen_sft_gemini.py"
    if step6.is_file():
        text6 = step6.read_text(encoding="utf-8", errors="ignore")
        is_stub6 = "is a bootstrap stub" in text6
        if not is_stub6:
            has_sentence = (
                MANDATORY_SFT_SENTENCE in text6 or "mandatory_prompt_sentence" in text6
            )
            checks.append(
                DeterministicCheck(
                    check="boundary_sft_prompt_mandate_gate6",
                    status="PASS" if has_sentence else "FAIL",
                    details=(
                        "src/step6_gen_sft_gemini.py enforces the mandatory SFT prompt directive."
                        if has_sentence
                        else "src/step6_gen_sft_gemini.py is missing the mandatory SFT prompt sentence."
                    ),
                )
            )
        else:
            checks.append(
                DeterministicCheck(
                    check="boundary_sft_prompt_mandate_gate6",
                    status="PASS",
                    details="src/step6_gen_sft_gemini.py is still a bootstrap stub (checked on Worker implementation).",
                )
            )

    # 4. Step 7 CPT checkpoint loading guard (Gate 7 — active once non-stub)
    step7 = src_dir / "step7_qlora_sft_eval.py"
    if step7.is_file():
        text7 = step7.read_text(encoding="utf-8", errors="ignore")
        is_stub7 = "is a bootstrap stub" in text7
        if not is_stub7:
            has_cpt_ref = "cpt_final" in text7
            checks.append(
                DeterministicCheck(
                    check="boundary_qlora_cpt_checkpoint_gate7",
                    status="PASS" if has_cpt_ref else "FAIL",
                    details=(
                        "src/step7_qlora_sft_eval.py references checkpoints/cpt_final."
                        if has_cpt_ref
                        else "src/step7_qlora_sft_eval.py does not reference checkpoints/cpt_final (must not train QLoRA on raw base model)."
                    ),
                )
            )
        else:
            checks.append(
                DeterministicCheck(
                    check="boundary_qlora_cpt_checkpoint_gate7",
                    status="PASS",
                    details="src/step7_qlora_sft_eval.py is still a bootstrap stub (checked on Worker implementation).",
                )
            )

    return checks


def check_pytest_log_deterministic(pytest_log: str | None) -> DeterministicCheck:
    """Deterministically detect test failures or collection errors in a pytest log."""
    if pytest_log is None:
        return DeterministicCheck(
            check="pytest_log_gate",
            status="PASS",
            details="No --pytest-log supplied; skipping deterministic pytest log check.",
        )

    failure_patterns = [
        re.compile(r"\b\d+\s+failed\b", re.IGNORECASE),
        re.compile(r"\b\d+\s+errors?\b", re.IGNORECASE),
        re.compile(r"^FAILED\s+", re.MULTILINE),
        re.compile(r"^ERROR\s+", re.MULTILINE),
        re.compile(r"ERRORS during collection", re.IGNORECASE),
    ]
    matched = [p.pattern for p in failure_patterns if p.search(pytest_log)]
    if matched:
        return DeterministicCheck(
            check="pytest_log_gate",
            status="FAIL",
            details="Pytest log indicates test failures or collection errors; all enabled tests must pass.",
        )
    return DeterministicCheck(
        check="pytest_log_gate",
        status="PASS",
        details="Pytest log shows zero failures and zero collection errors.",
    )


def run_deterministic_checks(
    repo_root: Path,
    git_ctx: dict[str, Any],
    pytest_log: str | None,
) -> list[DeterministicCheck]:
    """Run all deterministic security, secret-leak, artifact, rubric, and pytest checks."""
    results: list[DeterministicCheck] = []

    # 1. Secret leak scan (diff + tracked files)
    secret_hits = scan_diff_for_secrets(git_ctx["full_diff"]) + scan_tracked_files_for_secrets(
        repo_root, git_ctx["tracked_files"]
    )
    unique_secret_hits = sorted(set(secret_hits))
    results.append(
        DeterministicCheck(
            check="security_secret_leak_scan",
            status="FAIL" if unique_secret_hits else "PASS",
            details="; ".join(unique_secret_hits)
            if unique_secret_hits
            else "Zero API keys, tokens, or private keys detected in diff or tracked files.",
        )
    )

    # 2. .env never tracked or staged in git
    env_tracked = [
        f
        for f in set(git_ctx["tracked_files"]) | set(git_ctx["changed_files"])
        if f == ".env" or f.endswith("/.env")
    ]
    results.append(
        DeterministicCheck(
            check="security_dotenv_not_tracked",
            status="FAIL" if env_tracked else "PASS",
            details=f"Forbidden .env file tracked/staged in git: {', '.join(env_tracked)}"
            if env_tracked
            else ".env is not tracked or included in the PR diff.",
        )
    )

    # 3. Forbidden binary / raw PDF / Parquet / checkpoint artifacts boundary
    forbidden_hits: list[str] = []
    for rel in sorted(set(git_ctx["tracked_files"]) | set(git_ctx["changed_files"])):
        pat = _matches_forbidden_pattern(rel)
        if pat is not None and rel not in env_tracked:
            forbidden_hits.append(f"{rel} (matches {pat})")
    results.append(
        DeterministicCheck(
            check="boundary_forbidden_artifacts",
            status="FAIL" if forbidden_hits else "PASS",
            details="; ".join(forbidden_hits)
            if forbidden_hits
            else "No raw PDFs, Parquet datasets, checkpoints, or weight binaries tracked in git.",
        )
    )

    # 4. Assignment rubric code boundaries in src/
    results.extend(scan_src_rubric_boundaries(repo_root))

    # 5. Pytest log check
    results.append(check_pytest_log_deterministic(pytest_log))

    return results


def enforce_deterministic_gates(
    verdict: ReviewVerdict,
    det_checks: list[DeterministicCheck],
) -> ReviewVerdict:
    """Hard-enforce deterministic failures so the LLM can never approve a broken boundary."""
    failed = [c for c in det_checks if c.status == "FAIL"]
    det_gate_rows = [
        GateResult(
            gate=f"[Deterministic] {c.check}",
            status=c.status,
            evidence="Deterministic static/security scanner",
            notes=redact_secrets(c.details),
        )
        for c in det_checks
    ]

    merged_gates = det_gate_rows + list(verdict.gate_results)
    blocking = list(verdict.blocking_issues)
    final_verdict = verdict.verdict
    summary = verdict.summary

    if failed:
        final_verdict = "REJECT"
        det_blockers = [
            f"[DETERMINISTIC FAIL] {c.check}: {redact_secrets(c.details)}" for c in failed
        ]
        blocking = det_blockers + [b for b in blocking if b not in det_blockers]
        summary = (
            f"Hard-rejected by {len(failed)} deterministic security/boundary check(s). "
            + summary
        )

    return ReviewVerdict(
        verdict=final_verdict,
        gate_results=merged_gates,
        blocking_issues=[redact_secrets(b) for b in blocking],
        summary=redact_secrets(summary),
    )


# =============================================================================
# GEMINI STRUCTURED INVOCATION WITH AUTOMATIC FALLBACK & 503 RETRY
# =============================================================================


def build_model_chain(primary_model: str, fallback_model: str) -> list[str]:
    """Build ordered, deduplicated Gemini model fallback chain ending at flash-lite."""
    chain: list[str] = []
    for candidate in (primary_model, fallback_model, FALLBACK_MODEL):
        if candidate and candidate not in chain:
            chain.append(candidate)
    return chain


def invoke_gemini_structured(
    prompt: str,
    schema_cls: type[TModel],
    api_key: str,
    primary_model: str,
    fallback_model: str,
    temperature: float,
) -> tuple[TModel, str]:
    """Invoke Google AI Studio via google-genai with automatic fallback and redacted errors."""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    models_to_try = build_model_chain(primary_model, fallback_model)

    last_error = "unknown error"
    for idx, model_name in enumerate(models_to_try):
        # Allow 1 short retry on transient 503 UNAVAILABLE before falling back
        for attempt in range(2):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=schema_cls,
                        temperature=temperature,
                    ),
                )
                raw_text = (response.text or "").strip()
                if not raw_text:
                    raise ValueError(f"Empty JSON response returned by model '{model_name}'.")
                parsed = schema_cls.model_validate_json(raw_text)
                return parsed, model_name
            except Exception as exc:  # noqa: BLE001
                safe_err = redact_secrets(str(exc), extra_secrets=(api_key,))
                last_error = safe_err
                if "503" in safe_err and attempt == 0:
                    time.sleep(1.5)
                    continue
                if idx + 1 < len(models_to_try):
                    print(
                        f"[WARN] Model '{model_name}' failed ({safe_err[:180]}). "
                        f"Falling back to '{models_to_try[idx + 1]}'...",
                        file=sys.stderr,
                    )
                break

    raise RuntimeError(f"All Gemini models failed ({models_to_try}). Last error: {last_error}")


# =============================================================================
# PROMPT BUILDERS (CI-VERIFY & 3-STAGE FULL P-W-V)
# =============================================================================


def format_det_checks_block(det_checks: list[DeterministicCheck]) -> str:
    """Format deterministic checks for inclusion in LLM prompts."""
    return "\n".join(f"- [{c.status}] {c.check}: {c.details}" for c in det_checks)


def build_planner_prompt(
    rules_text: str,
    plan_text: str,
    run_config_text: str,
    git_ctx: dict[str, Any],
    evidence_files: list[str],
) -> str:
    """Stage 1 (Planner) prompt for ``full`` mode."""
    evidence_block = "\n".join(f"- {item}" for item in evidence_files) or "- (none)"
    return f"""You are Stage 1 (PLANNER) of a 3-stage Planner-Worker-Verifier PR reviewer for BITS Pilani Assignment 1A (Variant 6: Procurement & Supply Chain Intelligence Assistant).

Analyze the changed files, PLAN.md, run_config.yaml, and workspace rubric gates to construct a crisp, actionable review checklist for Stage 2 (Worker) and Stage 3 (Verifier).

=== WORKSPACE RULES & RUBRIC GATES ===
{rules_text}

=== PLAN.MD (EXCERPT) ===
{plan_text}

=== RUN_CONFIG.YAML ===
{run_config_text}

=== PR CONTEXT ===
Branch: {git_ctx['branch']} ({git_ctx['head_sha']}) | Diff: {git_ctx['diff_spec']}
Changed Files Summary:
{git_ctx['stat']}

=== EVIDENCE INVENTORY ===
{evidence_block}

Return strict JSON matching PlannerAudit (applicable_gates, expected_deliverables, high_risk_areas, review_focus).
"""


def build_worker_prompt(
    planner_audit: PlannerAudit,
    det_checks: list[DeterministicCheck],
    git_ctx: dict[str, Any],
    pytest_log: str | None,
) -> str:
    """Stage 2 (Worker) prompt for ``full`` mode."""
    pytest_block = pytest_log if pytest_log is not None else "(No --pytest-log supplied)"
    return f"""You are Stage 2 (WORKER DIFF INSPECTOR) of a 3-stage Planner-Worker-Verifier PR reviewer for BITS Pilani Assignment 1A (Variant 6).

Inspect the code diff, pytest log, and deterministic security/boundary findings strictly against Stage 1 Planner's checklist.

=== STAGE 1 PLANNER CHECKLIST ===
{json.dumps(planner_audit.model_dump(), indent=2)}

=== DETERMINISTIC SECURITY & BOUNDARY CHECKS ===
{format_det_checks_block(det_checks)}

=== PYTEST LOG ===
{pytest_block}

=== GIT DIFF ({git_ctx['diff_spec']}) ===
{redact_secrets(git_ctx['diff'])}

Return strict JSON matching WorkerDiffCheck (diff_findings, test_coverage_assessment, suspected_regressions, ready_for_verifier).
"""


def build_verifier_prompt(
    rules_text: str,
    det_checks: list[DeterministicCheck],
    git_ctx: dict[str, Any],
    evidence_files: list[str],
    pytest_log: str | None,
    mode: str,
    role: str,
    role_purpose: str,
    planner_audit: PlannerAudit | None = None,
    worker_check: WorkerDiffCheck | None = None,
) -> str:
    """Stage 3 (Verifier) prompt for both ``ci-verify`` and ``full`` modes."""
    evidence_block = "\n".join(f"- {item}" for item in evidence_files) or "- (none)"
    pytest_block = pytest_log if pytest_log is not None else "(No --pytest-log supplied)"
    purpose_line = f"Role Purpose: {role_purpose}\n" if role_purpose else ""

    pw_context = ""
    if planner_audit is not None and worker_check is not None:
        pw_context = f"""
=== STAGE 1 PLANNER CHECKLIST ===
{json.dumps(planner_audit.model_dump(), indent=2)}

=== STAGE 2 WORKER DIFF FINDINGS ===
{json.dumps(worker_check.model_dump(), indent=2)}
"""

    return f"""You are the Principal AI Systems VERIFIER (mode='{mode}', role='{role}') for BITS Pilani Assignment 1A (Variant 6: Procurement & Supply Chain Intelligence Assistant — CPT + QLoRA SFT).
{purpose_line}
Audit the proposed branch changes strictly against the Workspace Rules & Rubric Gates and Deterministic Security/Boundary Checks below.
Be rigorous, evidence-driven, and conservative:
- If ANY deterministic security/boundary check is FAIL, you MUST output verdict "REJECT".
- Mark a gate as PASS only when the diff, pytest log, or evidence inventory clearly supports compliance.
- Mark a gate as FAIL if a rule is violated, metrics appear fabricated, tokenizer/split/dtype/SFT/CPT-checkpoint guardrails are broken, or required tests fail.
- Mark a gate as N/A only if the PR diff is clearly scoped to an earlier stage that does not touch that gate.
- Set overall verdict to "REJECT" if ANY gate is FAIL or any blocking issue exists; otherwise "APPROVE".

=== DETERMINISTIC SECURITY & BOUNDARY CHECKS (HARD GATES) ===
{format_det_checks_block(det_checks)}

=== WORKSPACE RULES & RUBRIC GATES ===
{rules_text}
{pw_context}
=== GIT CONTEXT ===
Branch: {git_ctx['branch']}
HEAD: {git_ctx['head_sha']}
Diff Spec: {git_ctx['diff_spec']}
Changed Files Summary:
{git_ctx['stat']}

=== EVIDENCE DIRECTORY INVENTORY ===
{evidence_block}

=== PYTEST LOG ===
{pytest_block}

=== GIT DIFF ===
{redact_secrets(git_ctx['diff'])}

Return ONLY valid JSON matching ReviewVerdict ("verdict", "gate_results", "blocking_issues", "summary").
"""


# =============================================================================
# MARKDOWN REPORT RENDERER
# =============================================================================


def render_markdown_report(
    verdict: ReviewVerdict,
    model_used: str,
    git_ctx: dict[str, Any],
    evidence_files: list[str],
    base_branch: str,
    pytest_log_path: Path | None,
    role: str = DEFAULT_ROLE,
    role_purpose: str = "",
    mode: str = DEFAULT_MODE,
    stage_models: dict[str, str] | None = None,
    planner_audit: PlannerAudit | None = None,
    worker_check: WorkerDiffCheck | None = None,
) -> str:
    """Format the verification outcome into a clean, redacted Markdown report."""
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    badge = "APPROVE" if verdict.verdict == "APPROVE" else "REJECT"

    lines = [
        "# Verification Report — Assignment 1A (Variant 6)",
        "",
        f"- **Verdict:** `{badge}`",
        f"- **Mode:** `{mode}`",
        f"- **Reviewed At:** {timestamp}",
        f"- **Reviewer Role:** `{role}`" + (f" — {role_purpose}" if role_purpose else ""),
        f"- **Verifier Model Used:** `{model_used}`",
    ]
    if stage_models:
        stages_str = ", ".join(f"{k}=`{v}`" for k, v in stage_models.items())
        lines.append(f"- **Stage Models:** {stages_str}")
    lines.extend(
        [
            f"- **Branch / Commit:** `{git_ctx['branch']}` (`{git_ctx['head_sha']}`)",
            f"- **Base Branch:** `{base_branch}` (`{git_ctx['diff_spec']}`)",
            f"- **Pytest Log:** `{pytest_log_path}`"
            if pytest_log_path
            else "- **Pytest Log:** *(not provided)*",
            "",
            "## Executive Summary",
            "",
            redact_secrets(verdict.summary.strip()),
            "",
            "## Rubric & Deterministic Gate Results",
            "",
            "| Gate | Status | Evidence Checked | Notes |",
            "| :--- | :---: | :--- | :--- |",
        ]
    )

    if verdict.gate_results:
        for item in verdict.gate_results:
            gate = redact_secrets(item.gate).replace("|", "\\|")
            evidence = redact_secrets(item.evidence).replace("|", "\\|")
            notes = redact_secrets(item.notes).replace("|", "\\|")
            lines.append(f"| {gate} | **{item.status}** | {evidence} | {notes} |")
    else:
        lines.append("| *(No individual gates returned)* | **N/A** | - | - |")

    if planner_audit is not None:
        lines.extend(
            [
                "",
                "## Stage 1 — Planner Checklist",
                "",
                f"- **Review Focus:** {redact_secrets(planner_audit.review_focus)}",
                "- **Applicable Gates:** "
                + (", ".join(planner_audit.applicable_gates) or "*(none)*"),
                "- **Expected Deliverables:** "
                + (", ".join(planner_audit.expected_deliverables) or "*(none)*"),
                "- **High-Risk Areas:** "
                + (", ".join(planner_audit.high_risk_areas) or "*(none)*"),
            ]
        )

    if worker_check is not None:
        lines.extend(
            [
                "",
                "## Stage 2 — Worker Diff Inspection",
                "",
                f"- **Ready for Verifier:** `{worker_check.ready_for_verifier}`",
                f"- **Test Coverage Assessment:** {redact_secrets(worker_check.test_coverage_assessment)}",
                "- **Diff Findings:**",
            ]
        )
        for finding in worker_check.diff_findings or ["*(none)*"]:
            lines.append(f"  - {redact_secrets(finding)}")
        if worker_check.suspected_regressions:
            lines.append("- **Suspected Regressions:**")
            for reg in worker_check.suspected_regressions:
                lines.append(f"  - {redact_secrets(reg)}")

    lines.extend(["", "## Blocking Issues", ""])
    if verdict.blocking_issues:
        for issue in verdict.blocking_issues:
            lines.append(f"- {redact_secrets(issue)}")
    else:
        lines.append("- None.")

    lines.extend(["", "## Evidence Inventory Audited", ""])
    if evidence_files:
        for item in evidence_files:
            lines.append(f"- `{item}`")
    else:
        lines.append("- *(No files present in `evidence/`)*")

    lines.extend(
        [
            "",
            "## Raw Structured Verdict (JSON)",
            "",
            "```json",
            redact_secrets(json.dumps(verdict.model_dump(), indent=2)),
            "```",
            "",
        ]
    )
    return "\n".join(lines)


# =============================================================================
# CLI ENTRYPOINT
# =============================================================================


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for the P-W-V PR reviewer."""
    parser = argparse.ArgumentParser(
        description=(
            "Google AI Studio Planner-Worker-Verifier PR reviewer for Assignment 1A (Variant 6). "
            "Supports 'full' (3-stage P->W->V) and 'ci-verify' (fast deterministic + Verifier) modes."
        )
    )
    parser.add_argument(
        "--mode",
        choices=VALID_MODES,
        default=DEFAULT_MODE,
        help="Execution mode: 'full' (Planner->Worker->Verifier) or 'ci-verify' (default).",
    )
    parser.add_argument(
        "--base",
        default=DEFAULT_BASE_BRANCH,
        help="Git base branch or ref to diff against (default: main).",
    )
    parser.add_argument(
        "--role",
        choices=VALID_REVIEWER_ROLES,
        default=DEFAULT_ROLE,
        help="Role config in ci-verify mode (default: verifier_gate; ignored in full mode).",
    )
    parser.add_argument(
        "--models-config",
        type=Path,
        default=DEFAULT_MODELS_CONFIG_PATH,
        help="Path to configs/agent_models.yaml.",
    )
    parser.add_argument(
        "--pytest-log",
        type=Path,
        default=None,
        help="Optional path to a pytest execution log to include and deterministically verify.",
    )
    parser.add_argument(
        "--rules",
        type=Path,
        default=DEFAULT_RULES_PATH,
        help="Path to workspace assignment gates markdown file.",
    )
    parser.add_argument(
        "--plan",
        type=Path,
        default=DEFAULT_PLAN_PATH,
        help="Path to PLAN.md (used by Stage 1 Planner in full mode).",
    )
    parser.add_argument(
        "--run-config",
        type=Path,
        default=DEFAULT_RUN_CONFIG_PATH,
        help="Path to configs/run_config.yaml (used by Stage 1 Planner in full mode).",
    )
    parser.add_argument(
        "--evidence-dir",
        type=Path,
        default=DEFAULT_EVIDENCE_DIR,
        help="Directory containing audit evidence files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Destination path for VERIFICATION_REPORT.md.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Optional override for primary Verifier (or role) model ID.",
    )
    parser.add_argument(
        "--fallback-model",
        default=None,
        help="Optional override for fallback Gemini model ID.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Optional override for sampling temperature.",
    )
    parser.add_argument(
        "--max-diff-chars",
        type=int,
        default=DEFAULT_MAX_DIFF_CHARS,
        help="Maximum characters of git diff sent to Gemini.",
    )
    parser.add_argument(
        "--deterministic-only",
        action="store_true",
        help="Run ONLY deterministic security/boundary checks without calling Gemini API.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``full`` and ``ci-verify`` PR review modes."""
    args = build_parser().parse_args(argv)
    repo_root = Path.cwd()

    git_ctx = collect_git_context(args.base, repo_root, args.max_diff_chars)
    evidence_files = list_evidence_files(args.evidence_dir)
    rules_text = read_text_safely(args.rules)
    pytest_log = (
        read_text_safely(args.pytest_log, max_chars=DEFAULT_MAX_LOG_CHARS)
        if args.pytest_log is not None
        else None
    )

    # Always run deterministic security & boundary checks first (never rely solely on LLM)
    det_checks = run_deterministic_checks(repo_root, git_ctx, pytest_log)
    det_failed = [c for c in det_checks if c.status == "FAIL"]
    print(
        f"[INFO] Deterministic checks: {len(det_checks) - len(det_failed)}/{len(det_checks)} passed"
    )
    for chk in det_failed:
        print(f"  [FAIL] {chk.check}: {redact_secrets(chk.details)}", file=sys.stderr)

    if args.deterministic_only:
        base_verdict = ReviewVerdict(
            verdict="REJECT" if det_failed else "APPROVE",
            gate_results=[],
            blocking_issues=[],
            summary=(
                "Deterministic-only security & boundary audit completed (LLM stage skipped)."
            ),
        )
        final_verdict = enforce_deterministic_gates(base_verdict, det_checks)
        report_md = render_markdown_report(
            verdict=final_verdict,
            model_used="deterministic-only",
            git_ctx=git_ctx,
            evidence_files=evidence_files,
            base_branch=args.base,
            pytest_log_path=args.pytest_log,
            role=args.role,
            role_purpose="Deterministic security and boundary audit only",
            mode=args.mode,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report_md, encoding="utf-8")
        print(f"[INFO] Verification report written to {args.output}")
        print(f"[INFO] Mode: {args.mode} (deterministic-only) | Verdict: {final_verdict.verdict}")
        return 0 if final_verdict.verdict == "APPROVE" else 1

    try:
        verifier_cfg = load_role_model_config(
            args.models_config,
            "verifier_gate" if args.mode == "full" else args.role,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[ERROR] Failed to load agent model config: {exc}", file=sys.stderr)
        return 1

    api_key_env = verifier_cfg["api_key_env"]
    api_key = resolve_api_key(api_key_env, repo_root / ".env")
    if not api_key or api_key == "your_google_ai_studio_key_here":
        print(
            f"[ERROR] {api_key_env} is missing or still set to the placeholder value.\n"
            "Set a valid Google AI Studio API key in your local .env file (see .env.example) "
            "or shell environment and re-run:\n"
            f"  python scripts/agent_team_reviewer.py --mode {args.mode} --base {args.base}",
            file=sys.stderr,
        )
        return 1

    stage_models: dict[str, str] = {}
    planner_audit: PlannerAudit | None = None
    worker_check: WorkerDiffCheck | None = None

    try:
        if args.mode == "full":
            planner_cfg = load_role_model_config(args.models_config, "planner_audit")
            worker_cfg = load_role_model_config(args.models_config, "worker_diff_check")

            print("[STAGE 1/3] Running Planner audit...")
            planner_prompt = build_planner_prompt(
                rules_text=rules_text,
                plan_text=read_text_safely(args.plan, max_chars=24_000),
                run_config_text=read_text_safely(args.run_config, max_chars=12_000),
                git_ctx=git_ctx,
                evidence_files=evidence_files,
            )
            planner_audit, planner_model_used = invoke_gemini_structured(
                prompt=planner_prompt,
                schema_cls=PlannerAudit,
                api_key=api_key,
                primary_model=planner_cfg["primary_model"],
                fallback_model=planner_cfg["fallback_model"],
                temperature=planner_cfg["temperature"],
            )
            stage_models["planner"] = planner_model_used

            print("[STAGE 2/3] Running Worker diff inspection...")
            worker_prompt = build_worker_prompt(
                planner_audit=planner_audit,
                det_checks=det_checks,
                git_ctx=git_ctx,
                pytest_log=pytest_log,
            )
            worker_check, worker_model_used = invoke_gemini_structured(
                prompt=worker_prompt,
                schema_cls=WorkerDiffCheck,
                api_key=api_key,
                primary_model=worker_cfg["primary_model"],
                fallback_model=worker_cfg["fallback_model"],
                temperature=worker_cfg["temperature"],
            )
            stage_models["worker"] = worker_model_used
            print("[STAGE 3/3] Running Verifier final gate...")
        else:
            print(f"[CI-VERIFY] Running fast deterministic + Verifier ({args.role}) audit...")

        primary_verifier = args.model or verifier_cfg["primary_model"]
        fallback_verifier = args.fallback_model or verifier_cfg["fallback_model"]
        verifier_temp = (
            args.temperature if args.temperature is not None else verifier_cfg["temperature"]
        )

        verifier_prompt = build_verifier_prompt(
            rules_text=rules_text,
            det_checks=det_checks,
            git_ctx=git_ctx,
            evidence_files=evidence_files,
            pytest_log=pytest_log,
            mode=args.mode,
            role=verifier_cfg["role"],
            role_purpose=verifier_cfg["purpose"],
            planner_audit=planner_audit,
            worker_check=worker_check,
        )
        llm_verdict, verifier_model_used = invoke_gemini_structured(
            prompt=verifier_prompt,
            schema_cls=ReviewVerdict,
            api_key=api_key,
            primary_model=primary_verifier,
            fallback_model=fallback_verifier,
            temperature=verifier_temp,
        )
        stage_models["verifier"] = verifier_model_used
    except Exception as exc:  # noqa: BLE001
        safe_exc = redact_secrets(str(exc), extra_secrets=(api_key,))
        print(f"[ERROR] Reviewer execution failed: {safe_exc}", file=sys.stderr)
        return 1

    # Hard-enforce deterministic security/boundary gates over LLM output
    final_verdict = enforce_deterministic_gates(llm_verdict, det_checks)

    report_md = render_markdown_report(
        verdict=final_verdict,
        model_used=verifier_model_used,
        git_ctx=git_ctx,
        evidence_files=evidence_files,
        base_branch=args.base,
        pytest_log_path=args.pytest_log,
        role=verifier_cfg["role"],
        role_purpose=verifier_cfg["purpose"],
        mode=args.mode,
        stage_models=stage_models,
        planner_audit=planner_audit,
        worker_check=worker_check,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report_md, encoding="utf-8")

    print(f"[INFO] Verification report written to {args.output}")
    print(
        f"[INFO] Mode: {args.mode} | Models: {stage_models} | Verdict: {final_verdict.verdict}"
    )
    if final_verdict.blocking_issues:
        print("[INFO] Blocking issues:")
        for issue in final_verdict.blocking_issues:
            print(f"  - {redact_secrets(issue)}")

    return 0 if final_verdict.verdict == "APPROVE" else 1


if __name__ == "__main__":
    sys.exit(main())
