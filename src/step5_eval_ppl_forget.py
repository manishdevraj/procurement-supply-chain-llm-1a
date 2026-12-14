"""Step 5 — CPT Evaluation: Token-Weighted Domain Perplexity & Catastrophic Forgetting (Part A, 2 Marks).

Computes exact token-weighted cross-entropy NLL and Perplexity on ``data/packed_eval.parquet``
under ``torch.no_grad()`` for both the original pretrained Base model and the Step 4 CPT
checkpoint (``checkpoints/cpt_final/``), calculates ``ppl_reduction_pct``, evaluates Base vs.
CPT via greedy decoding on all 3 ``general_forgetting_prompts`` with ``Retained``/``Degraded``
verdicts, writes ``evidence/ppl_forgetting.json`` (plus ``evidence/step5_forgetting_comparison.csv``,
``evidence/step5_ppl_comparison.png``, and ``evidence/step5_cpt_benchmark_outputs.json``).
"""

from __future__ import annotations

import argparse
import csv
import json
import gc
import math
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_CONFIG_PATH = Path("configs/run_config.yaml")
VALID_PROFILES = ("t4_kaggle", "a100_bits")
FORGETTING_MAX_NEW_TOKENS = 64
BENCHMARK_MAX_NEW_TOKENS = 160

# Factual anchor keywords for automated Retained/Degraded check on the 3 general prompts
FACTUAL_ANCHORS: dict[str, tuple[str, ...]] = {
    "general_france_capital": ("paris",),
    "general_water_boiling": ("100", "212"),
    "general_speed_of_light": ("299,792", "299792", "300,000", "300000", "3 x 10", "3x10", "186,000", "186282"),
}


def load_config(config_path: Path) -> dict[str, Any]:
    """Load run_config.yaml."""
    with config_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def select_eval_dtype(
    torch_mod: Any | None = None,
    force_cpu: bool = False,
) -> tuple[Any, str, str]:
    """Select evaluation dtype dynamically per Gate 3 (bf16 if supported else fp16; fp32 on CPU)."""
    if torch_mod is None:
        import torch as torch_mod

    if not force_cpu and torch_mod.cuda.is_available():
        cap_fn = getattr(torch_mod.cuda, "get_device_capability", None)
        has_ampere_plus = (cap_fn()[0] >= 8) if callable(cap_fn) else True
        try:
            native_bf16 = has_ampere_plus and bool(
                torch_mod.cuda.is_bf16_supported(including_emulation=False)
            )
        except TypeError:
            native_bf16 = has_ampere_plus and bool(torch_mod.cuda.is_bf16_supported())
        if native_bf16:
            return torch_mod.bfloat16, "bfloat16", "cuda"
        return torch_mod.float16, "float16", "cuda"

    return torch_mod.float32, "float32", "cpu"


def compute_token_weighted_nll_and_ppl(
    batch_mean_losses: Sequence[float],
    batch_token_counts: Sequence[int],
) -> tuple[float, float, int]:
    """Compute exact token-weighted mean NLL and Perplexity from per-batch mean losses & token counts.

    Formula: ``mean_nll = sum(loss_i * n_i) / sum(n_i)``, ``ppl = exp(mean_nll)``.
    """
    if len(batch_mean_losses) != len(batch_token_counts):
        raise ValueError("batch_mean_losses and batch_token_counts must have identical lengths.")
    total_tokens = sum(int(n) for n in batch_token_counts)
    if total_tokens <= 0:
        raise ValueError("Total valid evaluation tokens must be > 0.")

    weighted_nll_sum = sum(
        float(loss) * int(n) for loss, n in zip(batch_mean_losses, batch_token_counts)
    )
    mean_nll = weighted_nll_sum / total_tokens
    ppl = math.exp(mean_nll)
    return mean_nll, ppl, total_tokens


def compute_ppl_reduction_pct(base_ppl: float, cpt_ppl: float) -> float:
    """Compute percentage perplexity reduction: ((base - cpt) / base) * 100."""
    if base_ppl <= 0:
        raise ValueError(f"base_ppl must be > 0; got {base_ppl}")
    return ((base_ppl - cpt_ppl) / base_ppl) * 100.0


def evaluate_model_token_weighted_ppl(
    model: Any,
    eval_dataset: Any,
    device_str: str,
    batch_size: int = 2,
) -> tuple[float, float, int]:
    """Evaluate exact token-weighted NLL and PPL on a PackedParquetDataset under torch.no_grad()."""
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

    model.eval()
    loader = DataLoader(eval_dataset, batch_size=batch_size, shuffle=False)

    batch_mean_losses: list[float] = []
    batch_token_counts: list[int] = []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device_str)
            attention_mask = batch["attention_mask"].to(device_str)
            labels = batch["labels"].to(device_str)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits

            # Shift logits and labels for next-token causal LM cross-entropy
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()

            valid_mask = shift_labels != -100
            valid_tokens = int(valid_mask.sum().item())
            if valid_tokens == 0:
                continue

            loss_sum = F.cross_entropy(
                shift_logits.float().view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
                reduction="sum",
            )
            batch_mean_losses.append(float(loss_sum.item()) / valid_tokens)
            batch_token_counts.append(valid_tokens)

    return compute_token_weighted_nll_and_ppl(batch_mean_losses, batch_token_counts)


def classify_forgetting_verdict(
    prompt_id: str,
    expected_fact: str,
    cpt_response: str,
) -> str:
    """Assign 'Retained' if CPT preserves expected general fact, else 'Degraded'."""
    lower_resp = cpt_response.lower()
    anchors = FACTUAL_ANCHORS.get(prompt_id)
    if anchors:
        return "Retained" if any(a in lower_resp for a in anchors) else "Degraded"
    # Generic fallback: check first significant token from expected_fact
    first_token = expected_fact.strip().split()[0].lower() if expected_fact.strip() else ""
    return "Retained" if (first_token and first_token in lower_resp) else "Degraded"


def generate_greedy_responses(
    model: Any,
    tokenizer: Any,
    prompts: list[dict[str, Any]],
    device_str: str,
    max_new_tokens: int,
    seed: int = 42,
) -> dict[str, str]:
    """Run deterministic greedy decoding (do_sample=False) and return {prompt_id: response}."""
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model.eval()
    pad_id = (
        tokenizer.pad_token_id
        if getattr(tokenizer, "pad_token_id", None) is not None
        else tokenizer.eos_token_id
    )

    outputs_by_id: dict[str, str] = {}
    with torch.no_grad():
        for item in prompts:
            encoded = tokenizer(str(item["prompt"]), return_tensors="pt")
            encoded = {k: v.to(device_str) for k, v in encoded.items()}
            input_len = int(encoded["input_ids"].shape[-1])

            gen_ids = model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=pad_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            new_tokens = gen_ids[0][input_len:]
            outputs_by_id[str(item["id"])] = tokenizer.decode(
                new_tokens, skip_special_tokens=True
            ).strip()
    return outputs_by_id


def plot_ppl_comparison(base_ppl: float, cpt_ppl: float, reduction_pct: float, out_path: Path) -> None:
    """Plot Base vs. CPT Domain Perplexity bar chart."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.8, 4.8), dpi=150)
    labels = ["Base Pretrained", "After CPT"]
    values = [base_ppl, cpt_ppl]
    bars = ax.bar(labels, values, width=0.45, color=["#4C72B0", "#55A868"], edgecolor="#222222")

    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(values) * 0.02,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )

    ax.set_ylabel("Domain Perplexity (Lower is Better)", fontsize=10.5, fontweight="bold")
    ax.set_ylim(0, max(values) * 1.2)
    ax.set_title(
        f"Held-Out Domain Perplexity — Reduction: {reduction_pct:+.2f}%",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path)
    plt.close(fig)


def run_step5_eval(
    config: dict[str, Any],
    profile: str,
    repo_root: Path = Path("."),
    cpt_checkpoint: Path | None = None,
    smoke_test: bool = False,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute Step 5A (token-weighted PPL) and Step 5B (catastrophic forgetting)."""
    import torch

    from src.step4_cpt_train import PackedParquetDataset

    seed = int(config.get("seed", 42))
    prof_cfg = config["profiles"][profile]
    model_name = str(prof_cfg["model_name"])
    block_size = int(prof_cfg["block_size"])
    forgetting_prompts = list(config["general_forgetting_prompts"])
    benchmark_prompts = list(config["benchmark_prompts"])

    eval_dtype, dtype_name, device_str = select_eval_dtype(torch_mod=torch, force_cpu=smoke_test)

    if smoke_test:
        from src.step3_audit_baseline import _build_smoke_model_and_tokenizer

        tmp_root = Path(tempfile.mkdtemp(prefix="step5_smoke_"))
        evidence_dir = output_dir or tmp_root
        base_model, tokenizer, effective_model_name = _build_smoke_model_and_tokenizer(seed=seed)
        cpt_model, _, _ = _build_smoke_model_and_tokenizer(seed=seed + 1)
        eval_dataset = PackedParquetDataset(
            [[((i + j) % 240) + 3 for j in range(16)] for i in range(4)],
            expected_block_size=16,
        )
        effective_ckpt_label = "smoke/tiny-cpt"
        forget_max_tokens = 12
        bench_max_tokens = 12
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        evidence_dir = output_dir or (repo_root / config["paths"]["evidence_dir"])
        ckpt_path = cpt_checkpoint or (
            repo_root / config["paths"]["checkpoints_dir"] / "cpt_final"
        )
        if not ckpt_path.is_dir():
            raise FileNotFoundError(
                f"CPT checkpoint directory not found: {ckpt_path}. Run Step 4 first."
            )

        eval_parquet = repo_root / config["paths"]["packed_eval_parquet"]
        eval_dataset = PackedParquetDataset(eval_parquet, expected_block_size=block_size)

        tokenizer = AutoTokenizer.from_pretrained(ckpt_path, use_fast=True)
        base_model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=eval_dtype)
        cpt_model = None

        effective_model_name = model_name
        effective_ckpt_label = str(ckpt_path)
        forget_max_tokens = FORGETTING_MAX_NEW_TOKENS
        bench_max_tokens = BENCHMARK_MAX_NEW_TOKENS

    # Evaluate Base model
    base_model.to(device_str)
    base_nll, base_ppl, total_eval_tokens = evaluate_model_token_weighted_ppl(
        base_model, eval_dataset, device_str=device_str
    )
    base_forget_outputs = generate_greedy_responses(
        base_model, tokenizer, forgetting_prompts, device_str, forget_max_tokens, seed=seed
    )
    # Free base model GPU memory before loading CPT onto GPU
    base_model.to("cpu")
    del base_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Load CPT model sequentially (saves CPU RAM) and evaluate
    if cpt_model is None:
        cpt_model = AutoModelForCausalLM.from_pretrained(ckpt_path, torch_dtype=eval_dtype)
    cpt_model.to(device_str)
    cpt_nll, cpt_ppl, cpt_eval_tokens = evaluate_model_token_weighted_ppl(
        cpt_model, eval_dataset, device_str=device_str
    )
    assert cpt_eval_tokens == total_eval_tokens, "Base vs CPT eval token count mismatch!"
    cpt_forget_outputs = generate_greedy_responses(
        cpt_model, tokenizer, forgetting_prompts, device_str, forget_max_tokens, seed=seed
    )
    cpt_benchmark_outputs = generate_greedy_responses(
        cpt_model, tokenizer, benchmark_prompts, device_str, bench_max_tokens, seed=seed
    )

    cpt_model.to("cpu")
    del cpt_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    ppl_reduction_pct = compute_ppl_reduction_pct(base_ppl, cpt_ppl)

    forgetting_rows: list[dict[str, str]] = []
    for item in forgetting_prompts:
        pid = str(item["id"])
        expected_fact = str(item["expected_fact"])
        base_resp = base_forget_outputs[pid]
        cpt_resp = cpt_forget_outputs[pid]
        verdict = classify_forgetting_verdict(pid, expected_fact, cpt_resp)
        forgetting_rows.append(
            {
                "id": pid,
                "prompt": str(item["prompt"]),
                "expected_fact": expected_fact,
                "base_response": base_resp,
                "cpt_response": cpt_resp,
                "verdict": verdict,
            }
        )

    retained_count = sum(1 for r in forgetting_rows if r["verdict"] == "Retained")
    degraded_count = len(forgetting_rows) - retained_count

    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    payload: dict[str, Any] = {
        "profile": profile,
        "timestamp_utc": timestamp,
        "model_name": effective_model_name,
        "cpt_checkpoint": effective_ckpt_label,
        "compute_dtype": dtype_name,
        "smoke_test": smoke_test,
        "eval_sequences": len(eval_dataset),
        "total_eval_tokens": total_eval_tokens,
        "weighting_method": "token_weighted",
        "base_nll": round(base_nll, 6),
        "cpt_nll": round(cpt_nll, 6),
        "base_ppl": round(base_ppl, 4),
        "cpt_ppl": round(cpt_ppl, 4),
        "ppl_reduction_pct": round(ppl_reduction_pct, 2),
        "forgetting_checks": forgetting_rows,
        "retained_count": retained_count,
        "degraded_count": degraded_count,
    }

    evidence_dir.mkdir(parents=True, exist_ok=True)
    ppl_json_path = evidence_dir / "ppl_forgetting.json"
    ppl_json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    forget_csv_path = evidence_dir / "step5_forgetting_comparison.csv"
    with forget_csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["id", "prompt", "expected_fact", "base_response", "cpt_response", "verdict"],
        )
        writer.writeheader()
        writer.writerows(forgetting_rows)

    bench_payload = {
        "profile": profile,
        "timestamp_utc": timestamp,
        "model_name": effective_model_name,
        "cpt_checkpoint": effective_ckpt_label,
        "stage": "cpt",
        "smoke_test": smoke_test,
        "generation_config": {
            "do_sample": False,
            "max_new_tokens": bench_max_tokens,
            "seed": seed,
        },
        "results": [
            {
                "id": str(item["id"]),
                "category": str(item.get("category", "domain")),
                "prompt": str(item["prompt"]),
                "response": cpt_benchmark_outputs[str(item["id"])],
            }
            for item in benchmark_prompts
        ],
    }
    bench_json_path = evidence_dir / "step5_cpt_benchmark_outputs.json"
    bench_json_path.write_text(json.dumps(bench_payload, indent=2) + "\n", encoding="utf-8")

    ppl_png_path = evidence_dir / "step5_ppl_comparison.png"
    plot_ppl_comparison(base_ppl, cpt_ppl, ppl_reduction_pct, ppl_png_path)

    print(
        f"[STEP 5] Base PPL={base_ppl:.2f} -> CPT PPL={cpt_ppl:.2f} "
        f"(Reduction: {ppl_reduction_pct:+.2f}%, tokens={total_eval_tokens:,})"
    )
    print(
        f"[STEP 5] Catastrophic forgetting: {retained_count}/{len(forgetting_rows)} Retained | "
        f"Saved: {ppl_json_path}"
    )
    return payload


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for Step 5."""
    parser = argparse.ArgumentParser(
        description="Step 5: Evaluate domain perplexity reduction and catastrophic forgetting."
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
        "--cpt-checkpoint",
        type=Path,
        default=None,
        help="Path to Step 4 CPT checkpoint directory (default: checkpoints/cpt_final).",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a fast CPU smoke test using tiny in-memory models (writes to temp dir).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional override directory for Step 5 evidence artifacts.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for Step 5."""
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    run_step5_eval(
        config=config,
        profile=args.profile,
        cpt_checkpoint=args.cpt_checkpoint,
        smoke_test=args.smoke_test,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
