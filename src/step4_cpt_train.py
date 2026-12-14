"""Step 4 — Continual Pre-Training (CPT) Loop & Loss Analysis (Part A, 2 Marks).

Wraps ``data/packed_train.parquet`` in ``PackedParquetDataset`` (returning ``input_ids``,
``attention_mask``, and ``labels=input_ids.clone()``), logs training loss every 10 steps
via ``LossLoggingCallback(TrainerCallback)`` into ``evidence/cpt_loss_log.csv``, asserts
the initial step loss lies within ``[1.5, 5.0]`` (catching random init ~10.8), trains with
profile hyperparameters (``paged_adamw_8bit`` on ``t4_kaggle``; ``adamw_torch`` on
``a100_bits``) and dynamic ``bf16``/``fp16`` dtype, saves the CPT checkpoint + unmodified
tokenizer to ``checkpoints/cpt_final/``, and plots raw + moving-average loss with plateau
annotation to ``evidence/cpt_loss_curve.png``.
"""

from __future__ import annotations

import argparse
import csv
import inspect
import json
import gc
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import yaml

DEFAULT_CONFIG_PATH = Path("configs/run_config.yaml")
VALID_PROFILES = ("t4_kaggle", "a100_bits")

INITIAL_LOSS_MIN = 1.5
INITIAL_LOSS_MAX = 5.0
LOG_EVERY_N_STEPS = 10


def load_config(config_path: Path) -> dict[str, Any]:
    """Load run_config.yaml."""
    with config_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def select_training_precision(
    torch_mod: Any | None = None,
    force_cpu: bool = False,
) -> tuple[Any, str, bool, bool]:
    """Select dynamic training precision per Gate 3 (never force bfloat16 unconditionally).

    Returns ``(torch_dtype, dtype_name, use_bf16, use_fp16)``.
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
        if bf16_supported:
            return torch_mod.bfloat16, "bfloat16", True, False
        return torch_mod.float16, "float16", False, True

    return torch_mod.float32, "float32", False, False


def select_model_load_dtype(
    compute_dtype: Any,
    use_fp16: bool,
    torch_mod: Any | None = None,
) -> tuple[Any, str]:
    """Select weight loading dtype compatible with PyTorch AMP GradScaler.

    When mixed-precision FP16 training is enabled (e.g., Kaggle T4), PyTorch's
    GradScaler requires master model parameters to be loaded in ``float32``
    (loading weights directly in ``float16`` raises
    ``ValueError: Attempting to unscale FP16 gradients``). On BF16-capable GPUs
    (e.g., A100), GradScaler is unused and ``bfloat16`` weights load directly.
    """
    if torch_mod is None:
        import torch as torch_mod  # type: ignore[no-redef]

    if use_fp16:
        return torch_mod.float32, "float32"
    if compute_dtype == torch_mod.bfloat16:
        return torch_mod.bfloat16, "bfloat16"
    return torch_mod.float32, "float32"


def validate_initial_loss(
    initial_loss: float,
    min_loss: float = INITIAL_LOSS_MIN,
    max_loss: float = INITIAL_LOSS_MAX,
) -> None:
    """Assert initial CPT step loss is in [1.5, 5.0] (catches ~10.8 random initialization)."""
    assert min_loss <= float(initial_loss) <= max_loss, (
        f"Gate 5 FAILED: Initial CPT loss {initial_loss:.4f} outside expected pretrained range "
        f"[{min_loss}, {max_loss}]. A value near ~10.8 indicates random weight initialization."
    )


def apply_embedding_freeze(
    model: Any,
    freeze_embeddings: bool,
    freeze_bottom_layers: int = 0,
    cast_frozen_dtype: Any | None = None,
) -> dict[str, int]:
    """Optionally freeze embeddings (and bottom layers on 15GB T4) to prevent FP16 CPT OOM.

    Freezing tied embeddings (~233M params) and casting frozen tensors to ``fp16`` saves
    ~2+ GB of FP32 weight/gradient/optimizer VRAM while keeping GradScaler happy (only
    trainable params remain in FP32) and leaving the pretrained vocabulary untouched.
    """
    frozen_param_ids: set[int] = set()
    frozen_embedding_params = 0

    if freeze_embeddings:
        for getter_name in ("get_input_embeddings", "get_output_embeddings"):
            getter = getattr(model, getter_name, None)
            module = getter() if callable(getter) else None
            if module is None:
                continue
            for param in module.parameters():
                if id(param) in frozen_param_ids:
                    continue
                param.requires_grad = False
                if cast_frozen_dtype is not None and hasattr(param, "data"):
                    param.data = param.data.to(cast_frozen_dtype)
                frozen_param_ids.add(id(param))
                frozen_embedding_params += int(param.numel())

    if freeze_bottom_layers > 0:
        inner = getattr(model, "model", None)
        layers = getattr(inner, "layers", None)
        if layers is not None:
            for layer in layers[:freeze_bottom_layers]:
                for param in layer.parameters():
                    param.requires_grad = False
                    if cast_frozen_dtype is not None and hasattr(param, "data"):
                        param.data = param.data.to(cast_frozen_dtype)
                    frozen_param_ids.add(id(param))

    seen_ids: set[int] = set()
    total_params = 0
    trainable_params = 0
    for param in model.parameters():
        if id(param) in seen_ids:
            continue
        seen_ids.add(id(param))
        numel = int(param.numel())
        total_params += numel
        if param.requires_grad:
            trainable_params += numel

    return {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "frozen_embedding_params": frozen_embedding_params,
    }


class PackedParquetDataset:
    """PyTorch-compatible Dataset wrapping packed fixed-length sequences from Parquet or memory.

    Returns ``{"input_ids": LongTensor, "attention_mask": LongTensor, "labels": input_ids.clone()}``.
    """

    def __init__(
        self,
        source: Path | str | Sequence[Sequence[int]],
        expected_block_size: int | None = None,
    ) -> None:
        if isinstance(source, (str, Path)):
            import pandas as pd

            parquet_path = Path(source)
            if not parquet_path.is_file():
                raise FileNotFoundError(f"Packed dataset parquet not found: {parquet_path}")
            df = pd.read_parquet(parquet_path)
            self._input_ids: list[list[int]] = [
                [int(t) for t in row] for row in df["input_ids"].tolist()
            ]
            if "attention_mask" in df.columns:
                self._attention_masks: list[list[int]] = [
                    [int(m) for m in row] for row in df["attention_mask"].tolist()
                ]
            else:
                self._attention_masks = [[1] * len(seq) for seq in self._input_ids]
        else:
            self._input_ids = [[int(t) for t in seq] for seq in source]
            self._attention_masks = [[1] * len(seq) for seq in self._input_ids]

        if not self._input_ids:
            raise ValueError("PackedParquetDataset received 0 sequences.")

        seq_len = len(self._input_ids[0])
        for idx, (ids, mask) in enumerate(zip(self._input_ids, self._attention_masks)):
            if len(ids) != seq_len or len(mask) != seq_len:
                raise ValueError(
                    f"Inconsistent sequence length at index {idx}: "
                    f"len(input_ids)={len(ids)}, len(attention_mask)={len(mask)}, expected={seq_len}"
                )
        if expected_block_size is not None and seq_len != expected_block_size:
            raise ValueError(
                f"Packed sequence length {seq_len} != expected block_size {expected_block_size}"
            )
        self.block_size = seq_len

    def __len__(self) -> int:
        return len(self._input_ids)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        import torch

        input_ids = torch.tensor(self._input_ids[idx], dtype=torch.long)
        attention_mask = torch.tensor(self._attention_masks[idx], dtype=torch.long)
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": input_ids.clone(),
        }


def _resolve_trainer_callback_base() -> type:
    """Return transformers.TrainerCallback if available, else plain object for lightweight CI."""
    try:
        from transformers import TrainerCallback

        return TrainerCallback
    except ImportError:
        return object


_TrainerCallbackBase = _resolve_trainer_callback_base()


class LossLoggingCallback(_TrainerCallbackBase):  # type: ignore[misc,valid-type]
    """TrainerCallback writing step,loss,learning_rate,grad_norm,epoch every N steps to CSV."""

    FIELDNAMES = ["step", "loss", "learning_rate", "grad_norm", "epoch"]

    def __init__(
        self,
        csv_path: Path | str,
        log_every_n_steps: int = LOG_EVERY_N_STEPS,
        check_initial_loss: bool = True,
        min_initial_loss: float = INITIAL_LOSS_MIN,
        max_initial_loss: float = INITIAL_LOSS_MAX,
    ) -> None:
        self.csv_path = Path(csv_path)
        self.log_every_n_steps = max(1, int(log_every_n_steps))
        self.check_initial_loss = check_initial_loss
        self.min_initial_loss = min_initial_loss
        self.max_initial_loss = max_initial_loss

        self.history: list[dict[str, Any]] = []
        self.initial_loss: float | None = None
        self._header_written = False

    def _ensure_header(self) -> None:
        if not self._header_written:
            self.csv_path.parent.mkdir(parents=True, exist_ok=True)
            with self.csv_path.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=self.FIELDNAMES)
                writer.writeheader()
            self._header_written = True

    def on_log(
        self,
        args: Any,
        state: Any,
        control: Any,
        logs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Record loss metrics from Trainer log events and assert initial loss range."""
        if not logs or "loss" not in logs:
            return

        step = int(getattr(state, "global_step", len(self.history) + 1))
        loss_val = float(logs["loss"])
        lr_val = float(logs.get("learning_rate", 0.0))
        grad_norm_val = (
            float(logs["grad_norm"]) if logs.get("grad_norm") is not None else 0.0
        )
        epoch_val = float(logs.get("epoch", getattr(state, "epoch", 0.0) or 0.0))

        is_first_loss = self.initial_loss is None
        if is_first_loss:
            self.initial_loss = loss_val
            if self.check_initial_loss:
                validate_initial_loss(
                    loss_val,
                    min_loss=self.min_initial_loss,
                    max_loss=self.max_initial_loss,
                )

        row = {
            "step": step,
            "loss": round(loss_val, 6),
            "learning_rate": lr_val,
            "grad_norm": round(grad_norm_val, 6),
            "epoch": round(epoch_val, 4),
        }
        self.history.append(row)

        should_write = (
            is_first_loss
            or (step % self.log_every_n_steps == 0)
            or (
                getattr(state, "max_steps", 0) > 0
                and step >= int(getattr(state, "max_steps", 0))
            )
        )
        if should_write:
            self._ensure_header()
            with self.csv_path.open("a", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=self.FIELDNAMES)
                writer.writerow(row)


def detect_plateau_step(history: list[dict[str, Any]], window: int = 5) -> int:
    """Identify the step where the moving-average loss begins to plateau."""
    if not history:
        return 0
    losses = [float(r["loss"]) for r in history]
    steps = [int(r["step"]) for r in history]
    if len(losses) < 3:
        return steps[-1]

    # Moving average
    ma: list[float] = []
    for i in range(len(losses)):
        start = max(0, i - window + 1)
        ma.append(sum(losses[start : i + 1]) / (i - start + 1))

    # First step after which total remaining drop is < 2% of total drop
    total_drop = max(1e-6, ma[0] - min(ma))
    final_ma = min(ma)
    for step, val in zip(steps, ma):
        if (val - final_ma) <= 0.05 * total_drop:
            return step
    return steps[-1]


def plot_cpt_loss_curve(
    history: list[dict[str, Any]],
    out_path: Path,
    window: int = 5,
) -> int:
    """Plot raw CPT loss + moving average with starting loss and plateau annotation."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = [int(r["step"]) for r in history]
    losses = [float(r["loss"]) for r in history]
    ma: list[float] = []
    for i in range(len(losses)):
        start = max(0, i - window + 1)
        ma.append(sum(losses[start : i + 1]) / (i - start + 1))

    plateau_step = detect_plateau_step(history, window=window)
    plateau_idx = steps.index(plateau_step) if plateau_step in steps else len(steps) - 1

    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=150)
    ax.plot(steps, losses, color="#4C72B0", alpha=0.45, linewidth=1.3, label="Raw Step Loss")
    ax.plot(
        steps,
        ma,
        color="#D62728",
        linewidth=2.2,
        label=f"{window}-Step Moving Average",
    )

    ax.scatter([steps[0]], [losses[0]], color="#2CA02C", zorder=5, s=55)
    ax.annotate(
        f"Start: {losses[0]:.3f}",
        xy=(steps[0], losses[0]),
        xytext=(10, 10),
        textcoords="offset points",
        fontsize=9,
        fontweight="bold",
        color="#2CA02C",
    )

    ax.axvline(plateau_step, color="#7F7F7F", linestyle="--", linewidth=1.3)
    ax.scatter([plateau_step], [ma[plateau_idx]], color="#FF7F0E", zorder=5, s=60)
    ax.annotate(
        f"Plateau ~ step {plateau_step}\n(MA={ma[plateau_idx]:.3f})",
        xy=(plateau_step, ma[plateau_idx]),
        xytext=(-90, 18),
        textcoords="offset points",
        fontsize=9,
        fontweight="bold",
        color="#FF7F0E",
        arrowprops={"arrowstyle": "->", "color": "#FF7F0E"},
    )

    ax.set_title("Continual Pre-Training (CPT) Loss Curve", fontsize=12, fontweight="bold")
    ax.set_xlabel("Training Step", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Cross-Entropy Loss", fontsize=10.5, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="upper right", frameon=True)
    plt.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path)
    plt.close(fig)
    return plateau_step


def run_cpt_training(
    config: dict[str, Any],
    profile: str,
    repo_root: Path = Path("."),
    smoke_test: bool = False,
    output_dir: Path | None = None,
    checkpoint_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute Step 4 CPT training loop and save checkpoint + loss artifacts."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

    seed = int(config.get("seed", 42))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    prof_cfg = config["profiles"][profile]
    model_name = str(prof_cfg["model_name"])
    block_size = int(prof_cfg["block_size"])
    cpt_lr = float(prof_cfg["cpt_lr"])
    cpt_epochs = int(prof_cfg["cpt_epochs"])
    cpt_batch_size = int(prof_cfg["cpt_batch_size"])
    cpt_grad_accum = int(prof_cfg["cpt_grad_accum"])
    cpt_optim = str(prof_cfg["cpt_optim"])
    grad_ckpt = bool(prof_cfg.get("gradient_checkpointing", False))
    freeze_embeddings = bool(prof_cfg.get("cpt_freeze_embeddings", False))

    compute_dtype, dtype_name, use_bf16, use_fp16 = select_training_precision(
        torch_mod=torch, force_cpu=smoke_test
    )
    load_dtype, load_dtype_name = select_model_load_dtype(
        compute_dtype=compute_dtype, use_fp16=use_fp16, torch_mod=torch
    )

    if smoke_test:
        from transformers import Qwen2Config, Qwen2ForCausalLM

        tmp_root = Path(tempfile.mkdtemp(prefix="step4_smoke_"))
        evidence_dir = output_dir or (tmp_root / "evidence")
        final_ckpt_dir = checkpoint_dir or (tmp_root / "checkpoints" / "cpt_final")
        trainer_out_dir = tmp_root / "trainer_out"

        tiny_cfg = Qwen2Config(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=64,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=2,
        )
        model = Qwen2ForCausalLM(tiny_cfg)
        tokenizer = None
        train_dataset = PackedParquetDataset(
            [[((i + j) % 60) + 3 for j in range(16)] for i in range(8)],
            expected_block_size=16,
        )
        effective_optim = "adamw_torch"
        effective_bs = 2
        effective_accum = 1
        effective_epochs = 1
        max_steps = 2
        logging_steps = 1
        check_initial_loss = False  # Tiny random-init smoke model starts near ln(64) ~ 4.16
        grad_ckpt = False
        effective_model_name = "smoke/tiny-qwen2"
    else:
        evidence_dir = output_dir or (repo_root / config["paths"]["evidence_dir"])
        final_ckpt_dir = checkpoint_dir or (
            repo_root / config["paths"]["checkpoints_dir"] / "cpt_final"
        )
        trainer_out_dir = repo_root / config["paths"]["checkpoints_dir"] / "cpt_trainer_runs"

        train_parquet = repo_root / config["paths"]["packed_train_parquet"]
        train_dataset = PackedParquetDataset(train_parquet, expected_block_size=block_size)

        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=load_dtype)
        if grad_ckpt and hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
            model.config.use_cache = False

        effective_optim = cpt_optim
        effective_bs = cpt_batch_size
        effective_accum = cpt_grad_accum
        effective_epochs = cpt_epochs
        max_steps = -1
        logging_steps = 1
        check_initial_loss = True
        effective_model_name = model_name

    freeze_bottom_layers = int(
        prof_cfg.get("cpt_freeze_bottom_layers", 4 if (use_fp16 and freeze_embeddings and not smoke_test) else 0)
    )
    cast_frozen_dtype = compute_dtype if (use_fp16 and not smoke_test) else None
    param_stats = apply_embedding_freeze(
        model,
        freeze_embeddings=freeze_embeddings,
        freeze_bottom_layers=freeze_bottom_layers,
        cast_frozen_dtype=cast_frozen_dtype,
    )
    if freeze_embeddings and grad_ckpt and hasattr(model, "enable_input_require_grads"):
        # Ensure checkpointed decoder layers still receive gradients when embed_tokens is frozen
        model.enable_input_require_grads()

    evidence_dir.mkdir(parents=True, exist_ok=True)
    loss_csv_path = evidence_dir / "cpt_loss_log.csv"
    loss_callback = LossLoggingCallback(
        csv_path=loss_csv_path,
        log_every_n_steps=1 if smoke_test else LOG_EVERY_N_STEPS,
        check_initial_loss=check_initial_loss,
    )

    ta_kwargs: dict[str, Any] = {
        "output_dir": str(trainer_out_dir),
        "overwrite_output_dir": True,
        "num_train_epochs": effective_epochs,
        "max_steps": max_steps,
        "per_device_train_batch_size": effective_bs,
        "gradient_accumulation_steps": effective_accum,
        "learning_rate": cpt_lr,
        "warmup_ratio": 0.05,
        "lr_scheduler_type": "cosine",
        "optim": effective_optim,
        "bf16": use_bf16,
        "fp16": use_fp16,
        "gradient_checkpointing": grad_ckpt,
        "logging_steps": logging_steps,
        "save_strategy": "no",
        "report_to": "none",
        "seed": seed,
        "data_seed": seed,
        "dataloader_pin_memory": not smoke_test,
    }
    # Filter kwargs cleanly across transformers 4.x and 5.x signatures
    sig_params = set(inspect.signature(TrainingArguments.__init__).parameters.keys())
    filtered_ta_kwargs = {k: v for k, v in ta_kwargs.items() if k in sig_params}
    if "warmup_ratio" in sig_params:
        filtered_ta_kwargs["warmup_ratio"] = 0.1
    elif "warmup_steps" in sig_params:
        filtered_ta_kwargs["warmup_steps"] = 0.1
    if smoke_test and "use_cpu" in sig_params:
        filtered_ta_kwargs["use_cpu"] = True
    elif smoke_test and "no_cuda" in sig_params:
        filtered_ta_kwargs["no_cuda"] = True

    training_args = TrainingArguments(**filtered_ta_kwargs)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        callbacks=[loss_callback],
    )

    t0 = time.perf_counter()
    trainer.train()
    runtime_sec = round(time.perf_counter() - t0, 2)

    final_ckpt_dir.mkdir(parents=True, exist_ok=True)
    if not smoke_test and compute_dtype is not None:
        model.to(compute_dtype)
    model.save_pretrained(final_ckpt_dir)
    if tokenizer is not None:
        tokenizer.save_pretrained(final_ckpt_dir)

    history = loss_callback.history
    if not history:
        raise RuntimeError("No training loss entries were captured by LossLoggingCallback.")

    starting_loss = float(history[0]["loss"])
    final_loss = float(history[-1]["loss"])
    min_loss = min(float(r["loss"]) for r in history)

    loss_curve_path = evidence_dir / "cpt_loss_curve.png"
    plateau_step = plot_cpt_loss_curve(history, loss_curve_path)

    audit: dict[str, Any] = {
        "profile": profile,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_name": effective_model_name,
        "smoke_test": smoke_test,
        "compute_dtype": dtype_name,
        "model_load_dtype": load_dtype_name,
        "bf16_supported": use_bf16,
        "optim": effective_optim,
        "cpt_freeze_embeddings": freeze_embeddings,
        "total_params": param_stats["total_params"],
        "trainable_params": param_stats["trainable_params"],
        "frozen_embedding_params": param_stats["frozen_embedding_params"],
        "block_size": train_dataset.block_size,
        "cpt_lr": cpt_lr,
        "cpt_epochs": effective_epochs,
        "effective_batch_size": effective_bs * effective_accum,
        "starting_loss": round(starting_loss, 6),
        "final_loss": round(final_loss, 6),
        "min_loss": round(min_loss, 6),
        "plateau_step": plateau_step,
        "starting_loss_in_range": INITIAL_LOSS_MIN <= starting_loss <= INITIAL_LOSS_MAX,
        "total_steps": int(history[-1]["step"]),
        "runtime_sec": runtime_sec,
        "checkpoint_dir": str(final_ckpt_dir),
        "loss_log_csv": str(loss_csv_path),
        "loss_curve_png": str(loss_curve_path),
    }

    audit_path = evidence_dir / "step4_cpt_training_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    print(
        f"[STEP 4] CPT finished ({effective_model_name}, dtype={dtype_name}, optim={effective_optim}) | "
        f"Start loss={starting_loss:.4f} -> Final loss={final_loss:.4f} (plateau ~ step {plateau_step})"
    )
    print(f"[STEP 4] Saved checkpoint: {final_ckpt_dir}")
    print(f"[STEP 4] Loss CSV / Curve: {loss_csv_path} | {loss_curve_path}")

    del trainer, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return audit


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for Step 4."""
    parser = argparse.ArgumentParser(
        description="Step 4: Run Continual Pre-Training (CPT) and record loss curves."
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
        help="Run a 2-step CPU smoke test on a tiny synthetic model (writes to temp dir).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional override directory for CPT evidence artifacts.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Optional override directory for saved CPT checkpoint.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for Step 4."""
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    run_cpt_training(
        config=config,
        profile=args.profile,
        smoke_test=args.smoke_test,
        output_dir=args.output_dir,
        checkpoint_dir=args.checkpoint_dir,
    )


if __name__ == "__main__":
    main()
