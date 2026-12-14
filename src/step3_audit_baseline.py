"""Step 3 — Model Loading, Architecture Audit & Baseline Inference (Part A, 2 Marks).

Loads the active profile's pretrained causal LM using dynamic precision selection
(``torch.bfloat16`` if ``torch.cuda.is_bf16_supported()`` else ``torch.float16`` on CUDA,
and ``torch.float32`` on CPU for local smoke tests), enables gradient checkpointing for
training readiness, audits architecture dimensions and asserts
``model.lm_head.out_features == model.config.vocab_size`` into ``evidence/arch_audit.json``,
and runs deterministic greedy decoding (``do_sample=False``, ``max_new_tokens=160``,
``seed=42``) on the 3 locked ``benchmark_prompts`` into ``evidence/baseline_outputs.json``.
"""

from __future__ import annotations

import argparse
import gc
import json
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import yaml

DEFAULT_CONFIG_PATH = Path("configs/run_config.yaml")
VALID_PROFILES = ("t4_kaggle", "a100_bits")
BASELINE_MAX_NEW_TOKENS = 160


def load_config(config_path: Path) -> dict[str, Any]:
    """Load run_config.yaml."""
    with config_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def select_compute_dtype(
    torch_mod: Any | None = None,
    force_cpu: bool = False,
) -> tuple[Any, str, bool, str]:
    """Select compute dtype dynamically per Gate 3 (never force bfloat16 unconditionally).

    Returns ``(torch_dtype, dtype_name, bf16_supported, device_str)``:
    - CUDA with native bf16 support -> ``(torch.bfloat16, "bfloat16", True, "cuda")``
    - CUDA without bf16 support (e.g. T4) -> ``(torch.float16, "float16", False, "cuda")``
    - CPU fallback (e.g. ``--smoke-test``) -> ``(torch.float32, "float32", False, "cpu")``
    """
    if torch_mod is None:
        import torch as torch_mod

    if not force_cpu and torch_mod.cuda.is_available():
        cap_fn = getattr(torch_mod.cuda, "get_device_capability", None)
        has_ampere_plus = (cap_fn()[0] >= 8) if callable(cap_fn) else True
        try:
            bf16_supported = has_ampere_plus and bool(
                torch_mod.cuda.is_bf16_supported(including_emulation=False)
            )
        except TypeError:
            bf16_supported = has_ampere_plus and bool(torch_mod.cuda.is_bf16_supported())
        dtype = torch_mod.bfloat16 if bf16_supported else torch_mod.float16
        dtype_name = "bfloat16" if bf16_supported else "float16"
        return dtype, dtype_name, bf16_supported, "cuda"

    return torch_mod.float32, "float32", False, "cpu"


def audit_model_architecture(
    model: Any,
    profile: str,
    model_name: str,
    device_str: str,
    bf16_supported: bool,
    dtype_name: str,
    gradient_checkpointing_enabled: bool,
) -> dict[str, Any]:
    """Extract architecture metrics and assert ``lm_head.out_features == config.vocab_size``."""
    cfg = model.config
    total_params = sum(int(p.numel()) for p in model.parameters())
    trainable_params = sum(int(p.numel()) for p in model.parameters() if p.requires_grad)

    num_hidden_layers = int(getattr(cfg, "num_hidden_layers"))
    num_attention_heads = int(getattr(cfg, "num_attention_heads"))
    num_key_value_heads = int(getattr(cfg, "num_key_value_heads", num_attention_heads))
    hidden_size = int(getattr(cfg, "hidden_size"))
    head_dim = int(getattr(cfg, "head_dim", None) or (hidden_size // num_attention_heads))
    vocab_size = int(getattr(cfg, "vocab_size"))

    lm_head = getattr(model, "lm_head", None)
    if lm_head is None or not hasattr(lm_head, "out_features"):
        raise AttributeError("Model does not expose lm_head.out_features for vocab audit.")
    lm_head_out_features = int(lm_head.out_features)
    lm_head_matches_vocab = lm_head_out_features == vocab_size

    assert lm_head_matches_vocab, (
        f"Gate 1 FAILED: lm_head.out_features ({lm_head_out_features}) != "
        f"model.config.vocab_size ({vocab_size})"
    )

    return {
        "profile": profile,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_name": model_name,
        "device": device_str,
        "bf16_supported": bf16_supported,
        "compute_dtype": dtype_name,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "num_hidden_layers": num_hidden_layers,
        "num_attention_heads": num_attention_heads,
        "num_key_value_heads": num_key_value_heads,
        "hidden_size": hidden_size,
        "head_dim": head_dim,
        "vocab_size": vocab_size,
        "lm_head_out_features": lm_head_out_features,
        "lm_head_matches_vocab": lm_head_matches_vocab,
        "gradient_checkpointing_enabled": gradient_checkpointing_enabled,
    }


def run_greedy_inference(
    model: Any,
    tokenizer: Any,
    prompts: list[dict[str, Any]],
    device_str: str,
    max_new_tokens: int = BASELINE_MAX_NEW_TOKENS,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Run deterministic greedy decoding (do_sample=False) on a list of prompt dicts."""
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

    results: list[dict[str, Any]] = []
    with torch.no_grad():
        for item in prompts:
            prompt_text = str(item["prompt"])
            encoded = tokenizer(prompt_text, return_tensors="pt")
            encoded = {k: v.to(device_str) for k, v in encoded.items()}
            input_len = int(encoded["input_ids"].shape[-1])

            t0 = time.perf_counter()
            gen_ids = model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=pad_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            elapsed = round(time.perf_counter() - t0, 3)

            new_tokens = gen_ids[0][input_len:]
            decoded = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            results.append(
                {
                    "id": str(item["id"]),
                    "category": str(item.get("category", "general")),
                    "prompt": prompt_text,
                    "response": decoded,
                    "output_tokens": int(new_tokens.shape[-1]),
                    "latency_sec": elapsed,
                }
            )
    return results


def _build_smoke_model_and_tokenizer(seed: int = 42) -> tuple[Any, Any, str]:
    """Create a tiny in-memory Qwen2 causal LM + minimal tokenizer for CPU smoke tests."""
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(seed)
    vocab_size = 256
    tiny_cfg = Qwen2Config(
        vocab_size=vocab_size,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=2,
    )
    model = Qwen2ForCausalLM(tiny_cfg)

    class _SmokeByteTokenizer:
        eos_token_id = 2
        pad_token_id = 2
        bos_token_id = 1

        def __call__(self, text: str, return_tensors: str = "pt") -> dict[str, Any]:
            ids = [1] + [max(3, b % (vocab_size - 3) + 3) for b in text.encode("utf-8")[:32]]
            tensor = torch.tensor([ids], dtype=torch.long)
            return {"input_ids": tensor, "attention_mask": torch.ones_like(tensor)}

        def decode(self, token_ids: Any, skip_special_tokens: bool = True) -> str:
            vals = token_ids.tolist() if hasattr(token_ids, "tolist") else list(token_ids)
            return f"[smoke_tokens:{len(vals)}]"

    return model, _SmokeByteTokenizer(), "smoke/tiny-qwen2"


def run_step3_audit_and_baseline(
    config: dict[str, Any],
    profile: str,
    repo_root: Path = Path("."),
    smoke_test: bool = False,
    output_dir: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Execute Step 3 architecture audit and greedy baseline inference."""
    seed = int(config.get("seed", 42))
    prof_cfg = config["profiles"][profile]
    model_name = str(prof_cfg["model_name"])
    benchmark_prompts = list(config["benchmark_prompts"])

    compute_dtype, dtype_name, bf16_supported, device_str = select_compute_dtype(
        force_cpu=smoke_test
    )

    if smoke_test:
        model, tokenizer, effective_model_name = _build_smoke_model_and_tokenizer(seed=seed)
        max_new_tokens = 12
        # Never overwrite committed evidence/ during smoke tests unless explicitly specified
        evidence_dir = output_dir or Path(tempfile.mkdtemp(prefix="step3_smoke_"))
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        effective_model_name = model_name
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=compute_dtype,
        )
        max_new_tokens = BASELINE_MAX_NEW_TOKENS
        evidence_dir = output_dir or (repo_root / config["paths"]["evidence_dir"])

    model.to(device_str)

    # Enable gradient checkpointing for training readiness (Gate 3 / Step 3 requirement)
    grad_ckpt_enabled = False
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
        grad_ckpt_enabled = True

    arch_audit = audit_model_architecture(
        model=model,
        profile=profile,
        model_name=effective_model_name,
        device_str=device_str,
        bf16_supported=bf16_supported,
        dtype_name=dtype_name,
        gradient_checkpointing_enabled=grad_ckpt_enabled,
    )

    # Restore KV cache cleanly for deterministic greedy inference
    model.config.use_cache = True
    baseline_results = run_greedy_inference(
        model=model,
        tokenizer=tokenizer,
        prompts=benchmark_prompts,
        device_str=device_str,
        max_new_tokens=max_new_tokens,
        seed=seed,
    )

    baseline_payload: dict[str, Any] = {
        "profile": profile,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_name": effective_model_name,
        "stage": "base",
        "smoke_test": smoke_test,
        "generation_config": {
            "do_sample": False,
            "max_new_tokens": max_new_tokens,
            "seed": seed,
        },
        "results": baseline_results,
    }

    evidence_dir.mkdir(parents=True, exist_ok=True)
    arch_path = evidence_dir / "arch_audit.json"
    baseline_path = evidence_dir / "baseline_outputs.json"
    arch_path.write_text(json.dumps(arch_audit, indent=2) + "\n", encoding="utf-8")
    baseline_path.write_text(json.dumps(baseline_payload, indent=2) + "\n", encoding="utf-8")

    print(
        f"[STEP 3] Model={effective_model_name} | Device={device_str} | Dtype={dtype_name} | "
        f"Params={arch_audit['total_params']:,} | Layers={arch_audit['num_hidden_layers']} | "
        f"Q/KV heads={arch_audit['num_attention_heads']}/{arch_audit['num_key_value_heads']} | "
        f"lm_head==vocab({arch_audit['vocab_size']}): {arch_audit['lm_head_matches_vocab']}"
    )
    print(f"[STEP 3] Architecture audit: {arch_path}")
    print(f"[STEP 3] Baseline outputs:   {baseline_path}")

    import torch

    model.to("cpu")
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return arch_audit, baseline_payload
    


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for Step 3."""
    parser = argparse.ArgumentParser(
        description="Step 3: Audit pretrained base model architecture and record baseline inferences."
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
        "--smoke-test",
        action="store_true",
        help="Run a fast CPU smoke test using a tiny in-memory Qwen2 model (writes to temp dir).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional override directory for arch_audit.json and baseline_outputs.json.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for Step 3."""
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    run_step3_audit_and_baseline(
        config=config,
        profile=args.profile,
        smoke_test=args.smoke_test,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
