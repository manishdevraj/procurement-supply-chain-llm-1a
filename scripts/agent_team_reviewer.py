#!/usr/bin/env python3
"""Stage 3 Verifier — Gemini-powered Agent Team Reviewer for Assignment 1A (Variant 6).

Loads role-based Google AI Studio model settings from ``configs/agent_models.yaml``
(supporting ``--role planner_audit | worker_diff_check | verifier_gate``), reads
``GEMINI_API_KEY`` via ``python-dotenv``, collects ``git diff <base>...HEAD``,
enumerates ``evidence/``, reads ``.agent/rules/assignment_gates.md``, and optionally
ingests a ``--pytest-log`` file. Calls the modern ``google-genai`` SDK with automatic
fallback from ``primary_model`` to ``fallback_model``, writes
``evidence/VERIFICATION_REPORT.md``, and exits 0 on APPROVE or 1 on REJECT/error.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Sequence

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

PRIMARY_MODEL = "gemini-3.8-flash"
FALLBACK_MODEL = "gemini-3.5-flash-lite"
DEFAULT_TEMPERATURE = 0.0

DEFAULT_BASE_BRANCH = "main"
DEFAULT_ROLE = "verifier_gate"
VALID_REVIEWER_ROLES = ("planner_audit", "worker_diff_check", "verifier_gate")
DEFAULT_MODELS_CONFIG_PATH = Path("configs/agent_models.yaml")
DEFAULT_RULES_PATH = Path(".agent/rules/assignment_gates.md")
DEFAULT_EVIDENCE_DIR = Path("evidence")
DEFAULT_OUTPUT_PATH = Path("evidence/VERIFICATION_REPORT.md")
DEFAULT_MAX_DIFF_CHARS = 60_000
DEFAULT_MAX_LOG_CHARS = 20_000


class GateResult(BaseModel):
    """Evaluation outcome for a single workspace rubric gate."""

    gate: str = Field(..., description="Short identifier or title of the rubric gate.")
    status: Literal["PASS", "FAIL", "N/A"] = Field(
        ..., description="Gate audit verdict: PASS, FAIL, or N/A if out of scope for this diff."
    )
    evidence: str = Field(..., description="Concrete file paths, code lines, or test outputs checked.")
    notes: str = Field(..., description="Concise engineering justification for the status.")


class ReviewVerdict(BaseModel):
    """Strict structured JSON schema returned by Gemini reviewer."""

    verdict: Literal["APPROVE", "REJECT"] = Field(
        ..., description="Overall PR verification verdict."
    )
    gate_results: list[GateResult] = Field(
        default_factory=list,
        description="Per-gate PASS/FAIL/N/A audit table entries.",
    )
    blocking_issues: list[str] = Field(
        default_factory=list,
        description="List of concrete blocking issues that must be resolved before merge.",
    )
    summary: str = Field(..., description="Executive summary of the verification audit.")


def load_role_model_config(
    models_config_path: Path,
    role: str,
) -> dict[str, Any]:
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
    return {
        "api_key_env": str(cfg.get("api_key_env", "GEMINI_API_KEY")),
        "role": role,
        "primary_model": str(role_cfg.get("primary_model", PRIMARY_MODEL)),
        "fallback_model": str(role_cfg.get("fallback_model", FALLBACK_MODEL)),
        "temperature": float(role_cfg.get("temperature", DEFAULT_TEMPERATURE)),
        "purpose": str(role_cfg.get("purpose", "")),
    }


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


def collect_git_context(base: str, repo_root: Path, max_diff_chars: int) -> dict[str, str]:
    """Collect current branch, HEAD commit, changed files, and git diff against base."""
    _, branch, _ = run_git_command(["rev-parse", "--abbrev-ref", "HEAD"], repo_root)
    _, head_sha, _ = run_git_command(["rev-parse", "--short", "HEAD"], repo_root)

    diff_spec = f"{base}...HEAD"
    code, diff_text, diff_err = run_git_command(["diff", diff_spec], repo_root)
    _, stat_text, _ = run_git_command(["diff", "--stat", diff_spec], repo_root)

    if code != 0:
        # Fallback for repositories where base ref does not exist yet or reviewing working tree
        diff_spec = "HEAD (working tree fallback)"
        _, diff_text, _ = run_git_command(["diff"], repo_root)
        _, stat_text, _ = run_git_command(["status", "--short"], repo_root)
        if diff_err:
            stat_text = f"[Note: git diff {base}...HEAD failed: {diff_err}]\n{stat_text}"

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


def build_audit_prompt(
    rules_text: str,
    git_ctx: dict[str, str],
    evidence_files: list[str],
    pytest_log: str | None,
    role: str = DEFAULT_ROLE,
    role_purpose: str = "",
) -> str:
    """Construct the structured audit prompt for Gemini verification."""
    evidence_block = "\n".join(f"- {item}" for item in evidence_files) or "- (none)"
    pytest_block = pytest_log if pytest_log is not None else "(No --pytest-log supplied)"
    purpose_line = f"Role Purpose: {role_purpose}\n" if role_purpose else ""

    return f"""You are the Principal AI Systems Reviewer acting in role '{role}' for BITS Pilani Assignment 1A (Variant 6: Procurement & Supply Chain Intelligence Assistant — CPT + QLoRA SFT).
{purpose_line}
Audit the proposed branch changes strictly against the Workspace Rules & Rubric Gates below.
Be rigorous, evidence-driven, and conservative:
- Mark a gate as PASS only when the diff, pytest log, or evidence inventory clearly supports compliance.
- Mark a gate as FAIL if a rule is violated, metrics look fabricated, tokenizer/split/dtype/SFT guardrails are broken, or required tests fail.
- Mark a gate as N/A only if the current feature branch diff is clearly scoped to an earlier/different stage that does not touch that gate.
- Set overall verdict to "REJECT" if ANY gate is FAIL, if pytest failed, or if any blocking issue exists. Otherwise set verdict to "APPROVE".

=== WORKSPACE RULES & RUBRIC GATES ===
{rules_text}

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
{git_ctx['diff']}

Return ONLY a valid JSON object matching the required schema with keys:
"verdict" ("APPROVE" | "REJECT"), "gate_results" (list of {{gate, status, evidence, notes}}), "blocking_issues" (list of strings), and "summary" (string).
"""


def invoke_gemini_reviewer(
    prompt: str,
    api_key: str,
    primary_model: str = PRIMARY_MODEL,
    fallback_model: str = FALLBACK_MODEL,
    temperature: float = DEFAULT_TEMPERATURE,
) -> tuple[ReviewVerdict, str]:
    """Call Gemini via google-genai SDK with automatic fallback on quota/model errors."""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    models_to_try = [primary_model]
    if fallback_model and fallback_model != primary_model:
        models_to_try.append(fallback_model)

    last_error: Exception | None = None
    for idx, model_name in enumerate(models_to_try):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=ReviewVerdict,
                    temperature=temperature,
                ),
            )
            raw_text = (response.text or "").strip()
            if not raw_text:
                raise ValueError(f"Empty JSON response returned by model '{model_name}'.")
            parsed = ReviewVerdict.model_validate_json(raw_text)
            return parsed, model_name
        except Exception as exc:  # noqa: BLE001 - intentional fallback across quota/model/API errors
            last_error = exc
            if idx + 1 < len(models_to_try):
                print(
                    f"[WARN] Primary model '{model_name}' failed ({exc}). "
                    f"Falling back to '{models_to_try[idx + 1]}'...",
                    file=sys.stderr,
                )

    raise RuntimeError(f"All Gemini reviewer models failed. Last error: {last_error}")


def render_markdown_report(
    verdict: ReviewVerdict,
    model_used: str,
    git_ctx: dict[str, str],
    evidence_files: list[str],
    base_branch: str,
    pytest_log_path: Path | None,
    role: str = DEFAULT_ROLE,
    role_purpose: str = "",
) -> str:
    """Format the structured ReviewVerdict into a readable Markdown report."""
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    badge = "APPROVE" if verdict.verdict == "APPROVE" else "REJECT"

    lines = [
        "# Verification Report — Assignment 1A (Variant 6)",
        "",
        f"- **Verdict:** `{badge}`",
        f"- **Reviewed At:** {timestamp}",
        f"- **Reviewer Role:** `{role}`" + (f" — {role_purpose}" if role_purpose else ""),
        f"- **Reviewer Model:** `{model_used}`",
        f"- **Branch / Commit:** `{git_ctx['branch']}` (`{git_ctx['head_sha']}`)",
        f"- **Base Branch:** `{base_branch}` (`{git_ctx['diff_spec']}`)",
        f"- **Pytest Log:** `{pytest_log_path}`" if pytest_log_path else "- **Pytest Log:** *(not provided)*",
        "",
        "## Executive Summary",
        "",
        verdict.summary.strip(),
        "",
        "## Rubric Gate Results",
        "",
        "| Gate | Status | Evidence Checked | Notes |",
        "| :--- | :---: | :--- | :--- |",
    ]

    if verdict.gate_results:
        for item in verdict.gate_results:
            gate = item.gate.replace("|", "\\|")
            evidence = item.evidence.replace("|", "\\|")
            notes = item.notes.replace("|", "\\|")
            lines.append(f"| {gate} | **{item.status}** | {evidence} | {notes} |")
    else:
        lines.append("| *(No individual gates returned)* | **N/A** | - | - |")

    lines.extend(["", "## Blocking Issues", ""])
    if verdict.blocking_issues:
        for issue in verdict.blocking_issues:
            lines.append(f"- {issue}")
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
            json.dumps(verdict.model_dump(), indent=2),
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for the agent team reviewer."""
    parser = argparse.ArgumentParser(
        description="Audit branch changes against Assignment 1A rubric gates using Gemini."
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
        help="Reviewer role profile from configs/agent_models.yaml (default: verifier_gate).",
    )
    parser.add_argument(
        "--models-config",
        type=Path,
        default=DEFAULT_MODELS_CONFIG_PATH,
        help="Path to central agent_models.yaml configuration.",
    )
    parser.add_argument(
        "--pytest-log",
        type=Path,
        default=None,
        help="Optional path to a pytest execution log to include in the audit.",
    )
    parser.add_argument(
        "--rules",
        type=Path,
        default=DEFAULT_RULES_PATH,
        help="Path to workspace assignment gates markdown file.",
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
        help="Destination path for the generated VERIFICATION_REPORT.md.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Optional override for primary Gemini model ID (defaults to role's primary_model).",
    )
    parser.add_argument(
        "--fallback-model",
        default=None,
        help="Optional override for fallback Gemini model ID (defaults to role's fallback_model).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Optional override for sampling temperature (defaults to role's temperature).",
    )
    parser.add_argument(
        "--max-diff-chars",
        type=int,
        default=DEFAULT_MAX_DIFF_CHARS,
        help="Maximum characters of git diff sent to Gemini.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for agent team verification."""
    load_dotenv()
    args = build_parser().parse_args(argv)
    repo_root = Path.cwd()

    try:
        role_cfg = load_role_model_config(args.models_config, args.role)
    except Exception as exc:  # noqa: BLE001
        print(f"[ERROR] Failed to load agent model config: {exc}", file=sys.stderr)
        return 1

    api_key_env = role_cfg["api_key_env"]
    primary_model = args.model or role_cfg["primary_model"]
    fallback_model = args.fallback_model or role_cfg["fallback_model"]
    temperature = (
        args.temperature if args.temperature is not None else role_cfg["temperature"]
    )
    role_purpose = role_cfg["purpose"]

    api_key = os.getenv(api_key_env, "").strip()
    if not api_key or api_key == "your_google_ai_studio_key_here":
        print(
            f"[ERROR] {api_key_env} is missing or still set to the placeholder value.\n"
            "Set a valid Google AI Studio API key in your environment or local .env file "
            "(see .env.example) and re-run:\n"
            f"  python scripts/agent_team_reviewer.py --base {args.base} --role {args.role}",
            file=sys.stderr,
        )
        return 1

    rules_text = read_text_safely(args.rules)
    git_ctx = collect_git_context(args.base, repo_root, args.max_diff_chars)
    evidence_files = list_evidence_files(args.evidence_dir)
    pytest_log = (
        read_text_safely(args.pytest_log, max_chars=DEFAULT_MAX_LOG_CHARS)
        if args.pytest_log is not None
        else None
    )

    prompt = build_audit_prompt(
        rules_text=rules_text,
        git_ctx=git_ctx,
        evidence_files=evidence_files,
        pytest_log=pytest_log,
        role=args.role,
        role_purpose=role_purpose,
    )

    try:
        verdict, model_used = invoke_gemini_reviewer(
            prompt=prompt,
            api_key=api_key,
            primary_model=primary_model,
            fallback_model=fallback_model,
            temperature=temperature,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[ERROR] Reviewer execution failed: {exc}", file=sys.stderr)
        return 1

    report_md = render_markdown_report(
        verdict=verdict,
        model_used=model_used,
        git_ctx=git_ctx,
        evidence_files=evidence_files,
        base_branch=args.base,
        pytest_log_path=args.pytest_log,
        role=args.role,
        role_purpose=role_purpose,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report_md, encoding="utf-8")

    print(f"[INFO] Verification report written to {args.output}")
    print(
        f"[INFO] Role: {args.role} | Model used: {model_used} | Verdict: {verdict.verdict}"
    )
    if verdict.blocking_issues:
        print("[INFO] Blocking issues:")
        for issue in verdict.blocking_issues:
            print(f"  - {issue}")

    return 0 if verdict.verdict == "APPROVE" else 1


if __name__ == "__main__":
    sys.exit(main())
