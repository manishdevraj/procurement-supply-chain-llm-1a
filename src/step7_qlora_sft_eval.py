"""Step 7 — QLoRA Instruction Fine-Tuning & 3-Stage Comparative Evaluation (Part B2 & B3, 3 Marks).

Loads the Step 4 CPT checkpoint (``checkpoints/cpt_final/`` — NEVER the raw pretrained base
model) in 4-bit NF4 quantization with double quantization and dynamic compute precision
(``torch.bfloat16`` if ``torch.cuda.is_bf16_supported()`` else ``torch.float16``), reuses
the exact unmodified tokenizer from ``checkpoints/cpt_final/`` (attaching a ChatML
``chat_template`` only if unset), applies profile-configured LoRA (Adapter B on
``t4_kaggle``; Adapter C on ``a100_bits``), logs trainable parameters to
``evidence/qlora_params.json``, trains with modern TRL ``SFTTrainer`` + ``SFTConfig`` on
conversational ``{"messages": [...]}`` records from ``data/instruction_train.jsonl`` and
``data/instruction_eval.jsonl``, plots train vs. eval loss to ``evidence/qlora_loss_curve.png``,
saves the trained adapter + tokenizer to ``checkpoints/qlora_final/``, and compiles the
3-stage comparison table (Base | CPT | CPT + QLoRA) on the 3 locked ``benchmark_prompts``
into ``evidence/three_stage_eval.json`` (plus CSV/Markdown mirrors).
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import gc
import inspect
import io
import json
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_CONFIG_PATH = Path("configs/run_config.yaml")
DEFAULT_CPT_CHECKPOINT = Path("checkpoints/cpt_final")
DEFAULT_QLORA_OUT = Path("checkpoints/qlora_final")
VALID_PROFILES = ("t4_kaggle", "a100_bits")
EVAL_MAX_NEW_TOKENS = 160

CHATML_TEMPLATE = (
    "{% for message in messages %}"
    "<|im_start|>{{ message['role'] }}\n{{ message['content'] }}"
    "{% if message['role'] == 'assistant' %}{{ eos_token }}{% endif %}<|im_end|>\n"
    "{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


def load_config(config_path: Path) -> dict[str, Any]:
    """Load run_config.yaml."""
    with config_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def select_qlora_precision(
    torch_mod: Any | None = None,
    force_cpu: bool = False,
) -> tuple[Any, str, bool, bool, str]:
    """Select dynamic compute precision per Gate 3 (never force bfloat16 unconditionally).

    Returns ``(compute_dtype, dtype_name, use_bf16, use_fp16, device_str)``.
    """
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
            return torch_mod.bfloat16, "bfloat16", True, False, "cuda"
        return torch_mod.float16, "float16", False, True, "cuda"

    return torch_mod.float32, "float32", False, False, "cpu"


def validate_cpt_checkpoint_path(cpt_checkpoint: Path | str) -> Path:
    """Enforce Gate 7 / Part B2 rule: QLoRA MUST load checkpoints/cpt_final/, never raw base model."""
    raw_str = str(cpt_checkpoint).strip()
    if raw_str.startswith("Qwen/") or raw_str.startswith("meta-llama/") or raw_str.startswith("mistralai/"):
        raise ValueError(
            f"Refusing to train QLoRA on raw Hugging Face base model '{raw_str}'. "
            "Part B2 MUST load the Step 4 CPT checkpoint (checkpoints/cpt_final/)."
        )
    ckpt_path = Path(raw_str)
    if not ckpt_path.is_dir():
        raise FileNotFoundError(
            f"CPT checkpoint directory not found: '{ckpt_path}'. "
            "Run Step 4 (src/step4_cpt_train.py) to produce checkpoints/cpt_final/ first."
        )
    if not (ckpt_path / "config.json").is_file():
        raise ValueError(
            f"Directory '{ckpt_path}' does not look like a valid saved Transformers checkpoint "
            "(missing config.json)."
        )
    return ckpt_path


def ensure_chatml_template(tokenizer: Any) -> tuple[Any, bool]:
    """Attach ChatML chat_template if unset while guaranteeing zero tokenizer vocabulary change."""
    vocab_before = len(tokenizer)
    attached = False
    if getattr(tokenizer, "chat_template", None) != CHATML_TEMPLATE:
        tokenizer.chat_template = CHATML_TEMPLATE
        attached = True
    # Avoid pad_token == eos_token masking out EOS stop loss when Qwen's existing <|fim_pad|> is available
    cur_pad = getattr(tokenizer, "pad_token", None)
    cur_eos = getattr(tokenizer, "eos_token", None)
    if cur_pad is None or cur_pad == cur_eos:
        convert_fn = getattr(tokenizer, "convert_tokens_to_ids", None)
        unk_id = getattr(tokenizer, "unk_token_id", None)
        fim_pad_id = convert_fn("<|fim_pad|>") if callable(convert_fn) else None
        if isinstance(fim_pad_id, int) and fim_pad_id >= 0 and fim_pad_id != unk_id:
            tokenizer.pad_token = "<|fim_pad|>"
        elif cur_pad is None and cur_eos is not None:
            tokenizer.pad_token = cur_eos
    vocab_after = len(tokenizer)
    assert vocab_after == vocab_before, (
        f"Gate 1 FAILED: tokenizer vocab changed from {vocab_before} to {vocab_after}!"
    )
    return tokenizer, attached


def build_bnb_4bit_config(compute_dtype: Any) -> Any:
    """Build 4-bit NF4 double-quantization BitsAndBytesConfig."""
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )


def build_lora_config(profile_cfg: dict[str, Any]) -> Any:
    """Build PEFT LoraConfig from active hardware profile (Adapter B on T4; Adapter C on A100)."""
    from peft import LoraConfig

    return LoraConfig(
        r=int(profile_cfg["lora_r"]),
        lora_alpha=int(profile_cfg["lora_alpha"]),
        target_modules=list(profile_cfg["lora_targets"]),
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )


def load_conversational_sft_records(jsonl_path: Path) -> list[dict[str, Any]]:
    """Load instruction/response JSONL and convert each row to ChatML conversational messages."""
    if not jsonl_path.is_file():
        raise FileNotFoundError(f"SFT split JSONL not found: {jsonl_path}")
    records: list[dict[str, Any]] = []
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            records.append(
                {
                    "messages": [
                        {"role": "user", "content": str(item["instruction"]).strip()},
                        {"role": "assistant", "content": str(item["response"]).strip()},
                    ]
                }
            )
    if not records:
        raise ValueError(f"SFT JSONL file is empty: {jsonl_path}")
    return records


def build_sft_config_kwargs(
    sft_config_cls: type[Any],
    *,
    output_dir: str,
    sft_epochs: int,
    sft_lr: float,
    max_seq_len: int,
    batch_size: int,
    grad_accum: int,
    use_bf16: bool,
    use_fp16: bool,
    optim: str,
    seed: int,
    smoke_test: bool = False,
) -> dict[str, Any]:
    """Build TRL-version-compatible kwargs for SFTConfig via signature introspection.

    Handles modern TRL (``max_length``, ``eval_strategy``) as well as legacy TRL
    (``max_seq_length``, ``evaluation_strategy``).
    """
    sig_params = set(inspect.signature(sft_config_cls.__init__).parameters.keys())

    raw: dict[str, Any] = {
        "output_dir": output_dir,
        "overwrite_output_dir": True,
        "num_train_epochs": 1 if smoke_test else sft_epochs,
        "max_steps": 2 if smoke_test else -1,
        "per_device_train_batch_size": 1 if smoke_test else batch_size,
        "per_device_eval_batch_size": 1 if smoke_test else batch_size,
        "gradient_accumulation_steps": 1 if smoke_test else grad_accum,
        "learning_rate": sft_lr,        
        "lr_scheduler_type": "cosine",
        "optim": "adamw_torch" if smoke_test else optim,
        "bf16": use_bf16,
        "fp16": use_fp16,
        "logging_steps": 1 if smoke_test else 5,
        "save_strategy": "no",
        "packing": False,
        "report_to": "none",
        "seed": seed,
        "data_seed": seed,
        "dataloader_pin_memory": not smoke_test,
    }

    # Modern TRL (>=0.14 / 1.x) uses max_length & eval_strategy; older TRL used max_seq_length & evaluation_strategy
    if "max_length" in sig_params:
        raw["max_length"] = max_seq_len
    elif "max_seq_length" in sig_params:
        raw["max_seq_length"] = max_seq_len

    eval_strat_val = "steps" if smoke_test else "epoch"
    if "eval_strategy" in sig_params:
        raw["eval_strategy"] = eval_strat_val
    elif "evaluation_strategy" in sig_params:
        raw["evaluation_strategy"] = eval_strat_val
    if smoke_test and "eval_steps" in sig_params:
        raw["eval_steps"] = 1

    if "warmup_ratio" in sig_params:
        raw["warmup_ratio"] = 0.1
    elif "warmup_steps" in sig_params:
        raw["warmup_steps"] = 0.1
    
    if smoke_test:
        if "use_cpu" in sig_params:
            raw["use_cpu"] = True
        elif "no_cuda" in sig_params:
            raw["no_cuda"] = True

    return {k: v for k, v in raw.items() if k in sig_params}


def build_sft_trainer(
    sft_trainer_cls: type[Any],
    *,
    model: Any,
    tokenizer: Any,
    sft_config: Any,
    train_dataset: Any,
    eval_dataset: Any,
    peft_config: Any | None = None,
) -> Any:
    """Instantiate TRL SFTTrainer cleanly across modern (processing_class) and legacy (tokenizer) APIs."""
    sig_params = set(inspect.signature(sft_trainer_cls.__init__).parameters.keys())
    kwargs: dict[str, Any] = {
        "model": model,
        "args": sft_config,
        "train_dataset": train_dataset,
        "eval_dataset": eval_dataset,
    }
    if peft_config is not None and "peft_config" in sig_params:
        kwargs["peft_config"] = peft_config
    if "processing_class" in sig_params:
        kwargs["processing_class"] = tokenizer
    elif "tokenizer" in sig_params:
        kwargs["tokenizer"] = tokenizer
    return sft_trainer_cls(**kwargs)


def capture_trainable_params_summary(peft_model: Any) -> dict[str, Any]:
    """Capture print_trainable_parameters() output plus exact logical integer counts.

    Under 4-bit bitsandbytes NF4 quantization, raw ``p.numel()`` counts packed ``uint8``
    bytes (~half the logical weight count). Prefer PEFT's ``get_nb_trainable_parameters()``
    when available so ``total_params`` and ``trainable_pct`` stay 100% consistent with
    ``printed_summary``.
    """
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        peft_model.print_trainable_parameters()
    printed_line = buf.getvalue().strip()

    nb_fn = getattr(peft_model, "get_nb_trainable_parameters", None)
    if callable(nb_fn):
        trainable_params, total_params = (int(x) for x in nb_fn())
    else:
        trainable_params = sum(int(p.numel()) for p in peft_model.parameters() if p.requires_grad)
        total_params = sum(int(p.numel()) for p in peft_model.parameters())
    trainable_pct = (100.0 * trainable_params / total_params) if total_params > 0 else 0.0
    return {
        "printed_summary": printed_line,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": round(trainable_pct, 4),
    }


def plot_qlora_loss_curve(log_history: list[dict[str, Any]], out_path: Path) -> tuple[list[dict[str, Any]], float | None, float | None]:
    """Extract train vs. eval SFT loss from trainer log_history and plot to PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    train_pts: list[tuple[int, float]] = []
    eval_pts: list[tuple[int, float]] = []
    csv_rows: list[dict[str, Any]] = []

    for entry in log_history:
        step = int(entry.get("step", 0))
        epoch = round(float(entry.get("epoch", 0.0)), 4)
        lr = entry.get("learning_rate", "")
        if "loss" in entry:
            loss_val = float(entry["loss"])
            train_pts.append((step, loss_val))
            csv_rows.append(
                {"step": step, "epoch": epoch, "loss": round(loss_val, 6), "eval_loss": "", "learning_rate": lr}
            )
        if "eval_loss" in entry:
            ev_val = float(entry["eval_loss"])
            eval_pts.append((step, ev_val))
            csv_rows.append(
                {"step": step, "epoch": epoch, "loss": "", "eval_loss": round(ev_val, 6), "learning_rate": lr}
            )

    fig, ax = plt.subplots(figsize=(9.5, 5.0), dpi=150)
    if train_pts:
        ax.plot(
            [s for s, _ in train_pts],
            [v for _, v in train_pts],
            marker="o",
            markersize=4,
            linewidth=2.0,
            color="#4C72B0",
            label="SFT Train Loss",
        )
    if eval_pts:
        ax.plot(
            [s for s, _ in eval_pts],
            [v for _, v in eval_pts],
            marker="s",
            markersize=6,
            linewidth=2.2,
            linestyle="--",
            color="#D62728",
            label="SFT Eval Loss",
        )

    ax.set_title("QLoRA Instruction Fine-Tuning: Train vs. Eval Loss", fontsize=12, fontweight="bold")
    ax.set_xlabel("Training Step", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Cross-Entropy Loss", fontsize=10.5, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.5)
    if train_pts or eval_pts:
        ax.legend(loc="upper right", frameon=True)
    plt.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path)
    plt.close(fig)

    final_train = train_pts[-1][1] if train_pts else None
    final_eval = eval_pts[-1][1] if eval_pts else None
    return csv_rows, final_train, final_eval


def build_chatml_eos_token_ids(tokenizer: Any) -> int | list[int]:
    """Return EOS token ID(s) including both tokenizer.eos_token_id and ChatML <|im_end|>.

    Base Qwen2.5 checkpoints set ``eos_token_id`` to ``<|endoftext|>`` (151643)
    while ChatML assistant turns terminate with ``<|im_end|>`` (151645). Passing
    both IDs to ``model.generate(eos_token_id=...)`` ensures generation stops
    cleanly at the end of the assistant turn instead of hallucinating follow-up turns.
    """
    eos_ids: list[int] = []
    base_eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(base_eos, list):
        for tid in base_eos:
            if isinstance(tid, int) and tid >= 0 and tid not in eos_ids:
                eos_ids.append(tid)
    elif isinstance(base_eos, int) and base_eos >= 0:
        eos_ids.append(base_eos)

    unk_id = getattr(tokenizer, "unk_token_id", None)
    convert_fn = getattr(tokenizer, "convert_tokens_to_ids", None)
    if callable(convert_fn):
        for stop_tok in ("<|im_end|>", "<|eot_id|>"):
            tid = convert_fn(stop_tok)
            if isinstance(tid, int) and tid >= 0 and tid != unk_id and tid not in eos_ids:
                eos_ids.append(tid)

    if not eos_ids:
        raise ValueError("Tokenizer does not define any valid EOS or ChatML stop token ID.")
    return eos_ids[0] if len(eos_ids) == 1 else eos_ids


def _restore_model_for_inference(model: Any) -> None:
    """Set eval mode, disable gradient checkpointing, and restore use_cache=True before generation."""
    model.eval()
    candidates = [model]
    if hasattr(model, "get_base_model"):
        try:
            candidates.append(model.get_base_model())
        except Exception:
            pass
    if hasattr(model, "base_model"):
        candidates.append(model.base_model)
        if hasattr(model.base_model, "model"):
            candidates.append(model.base_model.model)

    for obj in candidates:
        if hasattr(obj, "gradient_checkpointing_disable"):
            try:
                obj.gradient_checkpointing_disable()
            except Exception:
                pass
        cfg = getattr(obj, "config", None)
        if cfg is not None and hasattr(cfg, "use_cache"):
            cfg.use_cache = True


def run_chatml_greedy_eval(
    model: Any,
    tokenizer: Any,
    benchmark_prompts: list[dict[str, Any]],
    device_str: str,
    max_new_tokens: int = EVAL_MAX_NEW_TOKENS,
    seed: int = 42,
) -> dict[str, str]:
    """Run deterministic greedy decoding (do_sample=False) using ChatML chat template."""
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    tokenizer, _ = ensure_chatml_template(tokenizer)
    _restore_model_for_inference(model)

    pad_id = (
        tokenizer.pad_token_id
        if getattr(tokenizer, "pad_token_id", None) is not None
        else tokenizer.eos_token_id
    )
    eos_token_id = build_chatml_eos_token_ids(tokenizer)

    try:
        target_device = next(model.parameters()).device
    except StopIteration:
        target_device = device_str

    outputs: dict[str, str] = {}
    with torch.no_grad():
        for item in benchmark_prompts:
            messages = [{"role": "user", "content": str(item["prompt"])}]
            formatted = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            encoded = tokenizer(formatted, return_tensors="pt")
            encoded = {k: v.to(target_device) for k, v in encoded.items()}
            input_len = int(encoded["input_ids"].shape[-1])

            gen_ids = model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=1.15,
                pad_token_id=pad_id,
                eos_token_id=eos_token_id,
                use_cache=True,
            )
            new_tokens = gen_ids[0][input_len:]
            outputs[str(item["id"])] = tokenizer.decode(
                new_tokens, skip_special_tokens=True
            ).strip()
    return outputs


def _load_stage_responses_by_id(json_path: Path) -> dict[str, str]:
    """Load saved {prompt_id: response} from Step 3 baseline or Step 5 CPT benchmark JSON."""
    if not json_path.is_file():
        return {}
    data = json.loads(json_path.read_text(encoding="utf-8"))
    return {
        str(row["id"]): str(row.get("response", ""))
        for row in data.get("results", [])
        if "id" in row
    }


def compile_three_stage_comparison(
    benchmark_prompts: list[dict[str, Any]],
    base_by_id: dict[str, str],
    cpt_by_id: dict[str, str],
    qlora_by_id: dict[str, str],
    profile: str,
    model_name: str,
    adapter_label: str,
    evidence_dir: Path,
    smoke_test: bool = False,
) -> dict[str, Any]:
    """Write evidence/three_stage_eval.json plus CSV and Markdown comparison tables."""
    rows: list[dict[str, str]] = []
    for item in benchmark_prompts:
        pid = str(item["id"])
        rows.append(
            {
                "id": pid,
                "category": str(item.get("category", "domain")),
                "prompt": str(item["prompt"]),
                "base_response": base_by_id.get(pid, "[Pending Step 3 GPU execution]"),
                "cpt_response": cpt_by_id.get(pid, "[Pending Step 5 GPU execution]"),
                "cpt_qlora_response": qlora_by_id.get(pid, ""),
            }
        )

    payload = {
        "profile": profile,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_name": model_name,
        "adapter_label": adapter_label,
        "smoke_test": smoke_test,
        "comparisons": rows,
    }

    evidence_dir.mkdir(parents=True, exist_ok=True)
    json_path = evidence_dir / "three_stage_eval.json"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    csv_path = evidence_dir / "step7_3stage_benchmark_comparison.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["id", "category", "prompt", "base_response", "cpt_response", "qlora_sft_response"],
        )
        writer.writeheader()
        for r in rows:
            writer.writerow(
                {
                    "id": r["id"],
                    "category": r["category"],
                    "prompt": r["prompt"],
                    "base_response": r["base_response"],
                    "cpt_response": r["cpt_response"],
                    "qlora_sft_response": r["cpt_qlora_response"],
                }
            )

    md_lines = [
        "# 3-Stage Benchmark Comparison — Base vs. CPT vs. CPT + QLoRA SFT",
        "",
        f"- **Profile:** `{profile}` (`{model_name}`, `{adapter_label}`)",
        "",
        "| ID | Category | Prompt | Base | CPT | CPT + QLoRA |",
        "| :--- | :---: | :--- | :--- | :--- | :--- |",
    ]
    for r in rows:
        def _esc(s: str) -> str:
            return s.replace("|", "\\|").replace("\n", " ")

        md_lines.append(
            f"| `{r['id']}` | `{r['category']}` | {_esc(r['prompt'])} | "
            f"{_esc(r['base_response'])} | {_esc(r['cpt_response'])} | {_esc(r['cpt_qlora_response'])} |"
        )
    md_lines.extend(
        [
            "",
            "## [TEAM / SME INFERENCE REQUIRED]",
            "",
            "- **Supply Chain SME Critique (Factual — GFR 2017 / MSMED 45-Day Rule):** _To be completed by Supply Chain SMEs after final GPU execution._",
            "- **Supply Chain SME Critique (Procedural — ISO 9001 Clause 8.4.3 / GRN):** _To be completed by Supply Chain SMEs after final GPU execution._",
            "- **Supply Chain SME Critique (Comparative — GFR 2017 LTE vs. ATE):** _To be completed by Supply Chain SMEs after final GPU execution._",
            "",
        ]
    )
    (evidence_dir / "step7_3stage_benchmark_comparison.md").write_text(
        "\n".join(md_lines), encoding="utf-8"
    )
    return payload


def _build_smoke_cpt_checkpoint_and_datasets(tmp_root: Path, seed: int = 42) -> tuple[Path, Path, Path]:
    """Create a tiny real Qwen2 CPT checkpoint + tiny conversational train/eval JSONLs for CPU smoke tests."""
    import torch
    from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(seed)
    ckpt_dir = tmp_root / "checkpoints" / "cpt_final"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Build a tiny ByteLevel BPE tokenizer compatible with Qwen2Tokenizer
    from tokenizers import Tokenizer
    from tokenizers.decoders import ByteLevel as ByteLevelDecoder
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import ByteLevel
    from transformers import PreTrainedTokenizerFast

    vocab: dict[str, int] = {
        "<|endoftext|>": 0,
        "<|im_start|>": 1,
        "<|im_end|>": 2,
    }
    byte_level = ByteLevel(add_prefix_space=False)
    printable_chars = [chr(c) for c in range(32, 127)] + ["\n", "\t"]
    for ch in printable_chars:
        tok_str = byte_level.pre_tokenize_str(ch)[0][0]
        if tok_str not in vocab:
            vocab[tok_str] = len(vocab)

    tok_backend = Tokenizer(BPE(vocab=vocab, merges=[], unk_token="<|endoftext|>"))
    tok_backend.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tok_backend.decoder = ByteLevelDecoder()
    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_backend,
        eos_token="<|endoftext|>",
        pad_token="<|endoftext|>",
        additional_special_tokens=["<|im_start|>", "<|im_end|>"],
    )
    fast_tok.save_pretrained(ckpt_dir)

    tiny_cfg = Qwen2Config(
        vocab_size=len(vocab),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=256,
        bos_token_id=0,
        eos_token_id=0,
        pad_token_id=0,
    )
    model = Qwen2ForCausalLM(tiny_cfg)
    model.save_pretrained(ckpt_dir)

    train_jsonl = tmp_root / "instruction_train.jsonl"
    eval_jsonl = tmp_root / "instruction_eval.jsonl"
    sample_pair = {
        "instruction": "procurement supplier payment days",
        "response": "gfr procurement supplier payment days iso quality inspection audit tender",
    }
    train_jsonl.write_text("\n".join(json.dumps(sample_pair) for _ in range(4)) + "\n", encoding="utf-8")
    eval_jsonl.write_text("\n".join(json.dumps(sample_pair) for _ in range(2)) + "\n", encoding="utf-8")
    return ckpt_dir, train_jsonl, eval_jsonl


def run_step7_qlora_sft_eval(
    config: dict[str, Any],
    profile: str,
    repo_root: Path = Path("."),
    cpt_checkpoint: Path | None = None,
    qlora_out_dir: Path | None = None,
    smoke_test: bool = False,
    output_dir: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Execute Part B2 QLoRA fine-tuning from checkpoints/cpt_final/ and Part B3 3-stage evaluation."""
    import torch
    from datasets import Dataset
    from peft import get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    seed = int(config.get("seed", 42))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    prof_cfg = config["profiles"][profile]
    model_name = str(prof_cfg["model_name"])
    block_size = int(prof_cfg["block_size"])
    sft_lr = float(prof_cfg["sft_lr"])
    sft_epochs = int(prof_cfg["sft_epochs"])
    adapter_label = str(prof_cfg["adapter_label"])
    benchmark_prompts = list(config["benchmark_prompts"])

    compute_dtype, dtype_name, use_bf16, use_fp16, device_str = select_qlora_precision(
        torch_mod=torch, force_cpu=smoke_test
    )

    if smoke_test:
        tmp_root = Path(tempfile.mkdtemp(prefix="step7_smoke_"))
        ckpt_dir, train_jsonl, eval_jsonl = _build_smoke_cpt_checkpoint_and_datasets(tmp_root, seed=seed)
        evidence_dir = output_dir or (tmp_root / "evidence")
        final_adapter_dir = qlora_out_dir or (tmp_root / "checkpoints" / "qlora_final")
        trainer_work_dir = tmp_root / "trainer_work"
        effective_model_name = "smoke/tiny-cpt-qwen2"
        eval_max_tokens = 8
    else:
        ckpt_dir = validate_cpt_checkpoint_path(cpt_checkpoint or (repo_root / DEFAULT_CPT_CHECKPOINT))
        train_jsonl = repo_root / "data" / "instruction_train.jsonl"
        eval_jsonl = repo_root / "data" / "instruction_eval.jsonl"
        evidence_dir = output_dir or (repo_root / config["paths"]["evidence_dir"])
        final_adapter_dir = qlora_out_dir or (repo_root / DEFAULT_QLORA_OUT)
        trainer_work_dir = repo_root / config["paths"]["checkpoints_dir"] / "qlora_trainer_runs"
        effective_model_name = model_name
        eval_max_tokens = EVAL_MAX_NEW_TOKENS

    # Validate CPT checkpoint path in all modes
    ckpt_dir = validate_cpt_checkpoint_path(ckpt_dir)

    # Reuse exact tokenizer from checkpoints/cpt_final/ without altering vocab size
    tokenizer = AutoTokenizer.from_pretrained(ckpt_dir, use_fast=True)
    tokenizer, chatml_attached = ensure_chatml_template(tokenizer)
    vocab_size = int(len(tokenizer))

    # Load CPT checkpoint (4-bit NF4 on GPU; CPU float32 in --smoke-test)
    if smoke_test:
        model = AutoModelForCausalLM.from_pretrained(ckpt_dir, torch_dtype=compute_dtype)
        quant_used = False
    else:
        bnb_config = build_bnb_4bit_config(compute_dtype)
        model = AutoModelForCausalLM.from_pretrained(
            ckpt_dir,
            quantization_config=bnb_config,
            torch_dtype=compute_dtype,
            device_map="auto",
        )
        model = prepare_model_for_kbit_training(model)
        quant_used = True

    lora_config = build_lora_config(prof_cfg)
    peft_model = get_peft_model(model, lora_config)
    param_stats = capture_trainable_params_summary(peft_model)

    train_records = load_conversational_sft_records(train_jsonl)
    eval_records = load_conversational_sft_records(eval_jsonl)
    train_ds = Dataset.from_list(train_records)
    eval_ds = Dataset.from_list(eval_records)

    sft_kwargs = build_sft_config_kwargs(
        SFTConfig,
        output_dir=str(trainer_work_dir),
        sft_epochs=sft_epochs,
        sft_lr=sft_lr,
        max_seq_len=128 if smoke_test else block_size,
        batch_size=1 if profile == "t4_kaggle" else 4,
        grad_accum=4 if profile == "t4_kaggle" else 4,
        use_bf16=use_bf16,
        use_fp16=use_fp16,
        optim="paged_adamw_8bit" if profile == "t4_kaggle" else "adamw_torch",
        seed=seed,
        smoke_test=smoke_test,
    )
    sft_config = SFTConfig(**sft_kwargs)

    trainer = build_sft_trainer(
        SFTTrainer,
        model=peft_model,
        tokenizer=tokenizer,
        sft_config=sft_config,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
    )

    t0 = time.perf_counter()
    trainer.train()
    runtime_sec = round(time.perf_counter() - t0, 2)

    final_adapter_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(final_adapter_dir)
    tokenizer.save_pretrained(final_adapter_dir)

    evidence_dir.mkdir(parents=True, exist_ok=True)
    loss_curve_path = evidence_dir / "qlora_loss_curve.png"
    loss_rows, final_train_loss, final_eval_loss = plot_qlora_loss_curve(
        trainer.state.log_history, loss_curve_path
    )

    loss_csv_path = evidence_dir / "step7_qlora_loss_history.csv"
    with loss_csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["step", "epoch", "loss", "eval_loss", "learning_rate"]
        )
        writer.writeheader()
        writer.writerows(loss_rows)

    qlora_params_payload: dict[str, Any] = {
        "profile": profile,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_name": effective_model_name,
        "base_cpt_checkpoint": str(ckpt_dir),
        "loaded_from_cpt_checkpoint": True,
        "smoke_test": smoke_test,
        "quant_enabled_4bit": quant_used,
        "quant_type": "nf4",
        "bnb_4bit_use_double_quant": True,
        "bnb_4bit_compute_dtype": dtype_name,
        "adapter_label": adapter_label,
        "lora_r": int(prof_cfg["lora_r"]),
        "lora_alpha": int(prof_cfg["lora_alpha"]),
        "lora_targets": list(prof_cfg["lora_targets"]),
        "tokenizer_vocab_size": vocab_size,
        "chat_template_format": "ChatML",
        "chatml_template_attached": chatml_attached,
        "generation_eos_token_ids": build_chatml_eos_token_ids(tokenizer),
        "sft_train_pairs": len(train_records),
        "sft_eval_pairs": len(eval_records),
        "sft_lr": sft_lr,
        "sft_epochs": 1 if smoke_test else sft_epochs,
        "final_train_loss": round(final_train_loss, 6) if final_train_loss is not None else None,
        "final_eval_loss": round(final_eval_loss, 6) if final_eval_loss is not None else None,
        "runtime_sec": runtime_sec,
        "saved_adapter_dir": str(final_adapter_dir),
        **param_stats,
    }
    params_path = evidence_dir / "qlora_params.json"
    params_path.write_text(json.dumps(qlora_params_payload, indent=2) + "\n", encoding="utf-8")

    # Part B3: Deterministic greedy inference on the 3 locked benchmark_prompts
    qlora_outputs = run_chatml_greedy_eval(
        model=trainer.model,
        tokenizer=tokenizer,
        benchmark_prompts=benchmark_prompts,
        device_str=device_str,
        max_new_tokens=eval_max_tokens,
        seed=seed,
    )

    real_ev_dir = repo_root / config["paths"]["evidence_dir"]
    base_by_id = _load_stage_responses_by_id(real_ev_dir / "baseline_outputs.json")
    cpt_by_id = _load_stage_responses_by_id(real_ev_dir / "step5_cpt_benchmark_outputs.json")

    three_stage_payload = compile_three_stage_comparison(
        benchmark_prompts=benchmark_prompts,
        base_by_id=base_by_id,
        cpt_by_id=cpt_by_id,
        qlora_by_id=qlora_outputs,
        profile=profile,
        model_name=effective_model_name,
        adapter_label=adapter_label,
        evidence_dir=evidence_dir,
        smoke_test=smoke_test,
    )

    print(
        f"[STEP 7] QLoRA finished ({adapter_label}, r={prof_cfg['lora_r']}, alpha={prof_cfg['lora_alpha']}) | "
        f"{param_stats['printed_summary']}"
    )
    print(f"[STEP 7] Saved adapter: {final_adapter_dir}")
    print(f"[STEP 7] Params JSON:   {params_path}")
    print(f"[STEP 7] Loss curve:    {loss_curve_path}")
    print(f"[STEP 7] 3-Stage eval:  {evidence_dir / 'three_stage_eval.json'}")

    del trainer, peft_model, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return qlora_params_payload, three_stage_payload


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for Step 7."""
    parser = argparse.ArgumentParser(
        description="Step 7: Fine-tune CPT checkpoint with 4-bit QLoRA and run 3-stage evaluation."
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
        help="Path to Step 4 CPT checkpoint (default: checkpoints/cpt_final).",
    )
    parser.add_argument(
        "--qlora-out",
        type=Path,
        default=None,
        help="Output directory for trained QLoRA adapter (default: checkpoints/qlora_final).",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a fast 2-step CPU PEFT + TRL SFTTrainer smoke test in a temporary directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional override directory for Step 7 evidence artifacts.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for Step 7."""
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    run_step7_qlora_sft_eval(
        config=config,
        profile=args.profile,
        cpt_checkpoint=args.cpt_checkpoint,
        qlora_out_dir=args.qlora_out,
        smoke_test=args.smoke_test,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
