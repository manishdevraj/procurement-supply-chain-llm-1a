"""Automated sanity and rubric gate checks for BITS Pilani Assignment 1A (Variant 6).

Baseline bootstrap tests execute immediately to verify configuration integrity, repository
layout, CLI stub syntax, and the Stage 3 reviewer module. Downstream rubric gate tests are
explicitly skipped at bootstrap and enabled progressively by isolated Worker branches.
"""

from __future__ import annotations

import ast
import csv
import importlib.util
import json
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = REPO_ROOT / "configs" / "run_config.yaml"
REVIEWER_PATH = REPO_ROOT / "scripts" / "agent_team_reviewer.py"


def load_run_config() -> dict:
    """Load and parse configs/run_config.yaml."""
    with CONFIG_PATH.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


# =============================================================================
# BOOTSTRAP SANITY TESTS (MUST PASS IMMEDIATELY)
# =============================================================================


def test_run_config_yaml_loads_and_matches_variant6_spec() -> None:
    """Verify configs/run_config.yaml is valid YAML with all Variant 6 gates and profiles."""
    assert CONFIG_PATH.is_file(), f"Missing config file: {CONFIG_PATH}"
    cfg = load_run_config()

    assert cfg["seed"] == 42

    # Variant 6 thresholds
    thresholds = cfg["thresholds"]
    assert thresholds["min_cleaned_pages"] == 300
    assert thresholds["min_sft_pairs"] == 40
    assert thresholds["target_sft_pairs"] == 200
    assert thresholds["min_response_words"] == 30
    assert thresholds["max_response_sentences"] == 3
    assert thresholds["max_template_share"] == pytest.approx(0.20)
    assert thresholds["max_verbatim_ngram"] == 8
    assert thresholds["max_rougel_precision"] == pytest.approx(0.55)
    assert thresholds["spot_check_sample_size"] == 15

    # Locked benchmark prompts & general forgetting prompts
    benchmarks = cfg["benchmark_prompts"]
    assert len(benchmarks) == 3
    categories = {item["category"] for item in benchmarks}
    assert categories == {"factual", "procedural", "comparative"}

    forgetting = cfg["general_forgetting_prompts"]
    assert len(forgetting) == 3

    # Hardware profiles
    t4 = cfg["profiles"]["t4_kaggle"]
    assert t4["model_name"] == "Qwen/Qwen2.5-1.5B"
    assert t4["block_size"] == 512
    assert t4["cpt_lr"] == pytest.approx(2.0e-5)
    assert t4["cpt_epochs"] == 2
    assert t4["cpt_batch_size"] == 1
    assert t4["cpt_grad_accum"] == 16
    assert t4["cpt_optim"] == "paged_adamw_8bit"
    assert t4["lora_r"] == 16
    assert t4["lora_alpha"] == 32
    assert t4["lora_targets"] == ["q_proj", "v_proj"]
    assert t4["sft_lr"] == pytest.approx(2.0e-4)
    assert t4["sft_epochs"] == 3

    a100 = cfg["profiles"]["a100_bits"]
    assert a100["model_name"] == "Qwen/Qwen2.5-3B"
    assert a100["block_size"] == 1024
    assert a100["cpt_lr"] == pytest.approx(2.0e-5)
    assert a100["cpt_epochs"] == 2
    assert a100["cpt_batch_size"] == 4
    assert a100["cpt_grad_accum"] == 8
    assert a100["cpt_optim"] == "adamw_torch"
    assert a100["lora_r"] == 32
    assert a100["lora_alpha"] == 32
    assert a100["lora_targets"] == ["q_proj", "v_proj", "o_proj"]
    assert a100["sft_lr"] == pytest.approx(2.0e-4)
    assert a100["sft_epochs"] == 3


def test_required_directories_and_scaffold_files_exist() -> None:
    """Verify the full bootstrapped repository tree and PDF manifest header exist."""
    required_dirs = [
        "configs",
        "domain_corpus",
        "data/raw_pdfs",
        "src",
        "scripts",
        "tests",
        "evidence",
        "notebooks",
        ".agent/rules",
        ".agent/workflows",
    ]
    for rel_dir in required_dirs:
        assert (REPO_ROOT / rel_dir).is_dir(), f"Missing required directory: {rel_dir}"

    required_files = [
        ".gitignore",
        ".env.example",
        "requirements.txt",
        "README.md",
        "configs/run_config.yaml",
        "data/pdf_manifest.csv",
        "src/__init__.py",
        "src/step1_extract_clean.py",
        "src/step2_tokenize_pack.py",
        "src/step3_audit_baseline.py",
        "src/step4_cpt_train.py",
        "src/step5_eval_ppl_forget.py",
        "src/step6_gen_sft_gemini.py",
        "src/step6b_audit_sft_dataset.py",
        "src/step7_qlora_sft_eval.py",
        "scripts/agent_team_reviewer.py",
        ".agent/rules/assignment_gates.md",
        ".agent/workflows/runworkflow.md",
    ]
    for rel_file in required_files:
        assert (REPO_ROOT / rel_file).is_file(), f"Missing required file: {rel_file}"

    manifest_path = REPO_ROOT / "data" / "pdf_manifest.csv"
    with manifest_path.open("r", encoding="utf-8", newline="") as fh:
        header = next(csv.reader(fh))
    assert header == ["doc_id", "source_portal", "title", "url", "raw_pages", "notes"]


def test_agent_team_reviewer_syntax_and_import() -> None:
    """Verify scripts/agent_team_reviewer.py parses cleanly and imports without error."""
    source = REVIEWER_PATH.read_text(encoding="utf-8")
    ast.parse(source, filename=str(REVIEWER_PATH))

    spec = importlib.util.spec_from_file_location("agent_team_reviewer", REVIEWER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert module.PRIMARY_MODEL == "gemini-3.8-flash"
    assert module.FALLBACK_MODEL == "gemini-3.5-flash-lite"
    assert hasattr(module, "PLANNER_MODEL")
    assert hasattr(module, "WORKER_MODEL")
    assert hasattr(module, "VERIFIER_MODEL")
    assert hasattr(module, "PlannerAudit")
    assert hasattr(module, "WorkerDiffCheck")
    assert hasattr(module, "ReviewVerdict")
    assert hasattr(module, "render_markdown_report")
    assert hasattr(module, "main")


def test_agent_team_reviewer_modes_and_deterministic_gates() -> None:
    """Verify full/ci-verify CLI modes, redacted secret scanning, and hard deterministic REJECT."""
    spec = importlib.util.spec_from_file_location("agent_team_reviewer", REVIEWER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    parser = module.build_parser()
    args_full = parser.parse_args(["--mode", "full", "--base", "main"])
    args_ci = parser.parse_args(["--mode", "ci-verify", "--base", "main"])
    assert args_full.mode == "full"
    assert args_ci.mode == "ci-verify"

    # Synthetic secret detection must trigger AND never echo the raw key
    fake_key = "AIza" + "SyFakeUnitTestKey1234567890abcdef"
    fake_diff = f"+++ b/src/demo.py\n@@ -0,0 +1,1 @@\n+API_KEY = '{fake_key}'\n"
    secret_hits = module.scan_diff_for_secrets(fake_diff)
    assert len(secret_hits) == 1
    assert fake_key not in secret_hits[0]
    assert "[REDACTED]" in secret_hits[0]

    # Deterministic failure MUST unconditionally override an LLM APPROVE verdict
    llm_approve = module.ReviewVerdict(
        verdict="APPROVE",
        gate_results=[],
        blocking_issues=[],
        summary="LLM saw no issues.",
    )
    failing_det = [
        module.DeterministicCheck(
            check="security_secret_leak_scan",
            status="FAIL",
            details=secret_hits[0],
        )
    ]
    enforced = module.enforce_deterministic_gates(llm_approve, failing_det)
    assert enforced.verdict == "REJECT"
    assert any("security_secret_leak_scan" in item for item in enforced.blocking_issues)
    assert fake_key not in enforced.summary



def test_step_stubs_syntax_and_profile_cli() -> None:
    """Verify every src/step*.py stub parses cleanly and exposes --profile in build_parser()."""
    step_files = sorted((REPO_ROOT / "src").glob("step*.py"))
    assert len(step_files) == 8

    for step_path in step_files:
        source = step_path.read_text(encoding="utf-8")
        ast.parse(source, filename=str(step_path))

        spec = importlib.util.spec_from_file_location(step_path.stem, step_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        parser = module.build_parser()
        parsed_t4 = parser.parse_args(["--profile", "t4_kaggle"])
        parsed_a100 = parser.parse_args(["--profile", "a100_bits"])
        assert parsed_t4.profile == "t4_kaggle"
        assert parsed_a100.profile == "a100_bits"


# =============================================================================
# RUBRIC GATE STUBS (ENABLED PROGRESSIVELY BY WORKER BRANCHES)
# =============================================================================


def test_gate_min_300_cleaned_pages() -> None:
    """Gate 4: Verify cleaned corpus in domain_corpus/ meets >= 300 PDF pages and logs all 4 filters."""
    cfg = load_run_config()
    min_pages = int(cfg["thresholds"]["min_cleaned_pages"])

    audit_path = REPO_ROOT / "evidence" / "cleaning_audit.json"
    funnel_path = REPO_ROOT / "evidence" / "cleaning_retention_curve.png"
    summary_csv_path = REPO_ROOT / "evidence" / "step1_cleaning_summary.csv"
    corpus_dir = REPO_ROOT / "domain_corpus"

    assert audit_path.is_file(), f"Missing Step 1 cleaning audit: {audit_path}"
    assert funnel_path.is_file() and funnel_path.stat().st_size > 0, (
        f"Missing or empty retention funnel chart: {funnel_path}"
    )
    assert summary_csv_path.is_file(), f"Missing Step 1 summary CSV: {summary_csv_path}"

    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    assert audit["total_retained_pages"] >= min_pages, (
        f"Retained pages ({audit['total_retained_pages']}) < required {min_pages}"
    )
    assert audit["gate_pass"] is True

    # Verify all 4 filters logged both doc counts and page counts before/after
    for stage_name in ("normalization", "length_filter", "deduplication", "language_filter"):
        assert stage_name in audit["stages"], f"Missing stage '{stage_name}' in cleaning_audit.json"
        stage = audit["stages"][stage_name]
        for key in (
            "docs_before",
            "docs_after",
            "docs_dropped",
            "pages_before",
            "pages_after",
            "pages_dropped",
        ):
            assert key in stage, f"Missing '{key}' in stage '{stage_name}'"
            assert stage[key] >= 0

    assert audit["highest_impact_stage"] in audit["stages"]

    # Verify non-empty domain_corpus/*.txt files match retained doc count
    txt_files = sorted(corpus_dir.glob("*.txt"))
    assert len(txt_files) == audit["total_retained_docs"]
    assert len(txt_files) > 0
    for txt_file in txt_files:
        content = txt_file.read_text(encoding="utf-8").strip()
        assert len(content) > 0, f"Empty cleaned corpus file: {txt_file}"

    # Verify Step 1 bottom-k MinHash deduplication is shift-invariant (catches near-dup with early-sorted insertion)
    step1_spec = importlib.util.spec_from_file_location(
        "step1_extract_clean", REPO_ROOT / "src" / "step1_extract_clean.py"
    )
    assert step1_spec is not None and step1_spec.loader is not None
    step1_mod = importlib.util.module_from_spec(step1_spec)
    step1_spec.loader.exec_module(step1_mod)

    base_words = [f"token{i:03d}" for i in range(80)]
    page_a = " ".join(base_words)
    # Prepend 1 early-alphabetical 5-gram to shift sorted n-gram indices while keeping > 90% Jaccard
    page_b = "aaaaa bbbbb ccccc ddddd eeeee " + page_a
    deduped, dedup_stats = step1_mod.filter_deduplicate({"doc_a": [page_a], "doc_b": [page_b]})
    assert dedup_stats["near_jaccard_dropped"] == 1
    assert sum(len(v) for v in deduped.values()) == 1


def test_gate_zero_train_eval_doc_overlap() -> None:
    """Gate 2: Verify whole-document stratified split before packing has zero train/eval doc overlap."""
    split_path = REPO_ROOT / "evidence" / "split_manifest.json"
    stats_path = REPO_ROOT / "evidence" / "token_stats.json"

    assert split_path.is_file(), f"Missing Step 2 split manifest: {split_path}"
    assert stats_path.is_file(), f"Missing Step 2 token stats: {stats_path}"

    split_manifest = json.loads(split_path.read_text(encoding="utf-8"))
    token_stats = json.loads(stats_path.read_text(encoding="utf-8"))

    train_docs = set(split_manifest["train_docs"])
    eval_docs = set(split_manifest["eval_docs"])
    assert len(train_docs) > 0, "train_docs must be non-empty"
    assert len(eval_docs) >= 1, "eval_docs must contain at least 1 held-out document"
    assert train_docs.isdisjoint(eval_docs), (
        f"Data leakage: overlapping docs between train and eval: {train_docs & eval_docs}"
    )
    assert split_manifest["overlap_doc_ids"] == []
    assert split_manifest["stratification_key"] == "source_portal"

    # Verify every portal with >= 2 units (including india_doe_gem) is represented in BOTH train and eval
    portal_summary = split_manifest["portal_split_summary"]
    assert "india_doe_gem" in portal_summary
    for portal, p_stats in portal_summary.items():
        if (p_stats["train_docs"] + p_stats["eval_docs"]) >= 2:
            assert p_stats["train_docs"] >= 1, f"Portal {portal} missing from train_docs"
            assert p_stats["eval_docs"] >= 1, f"Portal {portal} missing from eval_docs"
            assert p_stats["eval_tokens"] > 0, f"Portal {portal} has 0 eval tokens"

    # Verify token stats completeness and BOS/EOS documentation
    assert token_stats["total_tokens"] > 0
    assert token_stats["packed_train_sequences"] > 0
    assert token_stats["packed_eval_sequences"] > 0
    assert token_stats["tokenizer_vocab_size"] > 0
    assert token_stats["eos_token_id"] is not None
    assert token_stats["bos_token_id"] is not None
    assert isinstance(token_stats["bos_fallback_note"], str) and token_stats["bos_fallback_note"]
    for stat_key in ("avg_doc_tokens", "median_doc_tokens", "p95_doc_tokens"):
        assert token_stats[stat_key] > 0
    assert "total" in token_stats["dropped_tail_tokens"]

    # When running locally where git-ignored Parquet files exist, verify exact sequence shapes
    packed_train = REPO_ROOT / "data" / "packed_train.parquet"
    packed_eval = REPO_ROOT / "data" / "packed_eval.parquet"
    if packed_train.is_file() and packed_eval.is_file():
        import pandas as pd

        block_size = int(token_stats["block_size"])
        df_train = pd.read_parquet(packed_train)
        df_eval = pd.read_parquet(packed_eval)
        assert len(df_train) == token_stats["packed_train_sequences"]
        assert len(df_eval) == token_stats["packed_eval_sequences"]
        assert all(len(row) == block_size for row in df_train["input_ids"])
        assert all(len(row) == block_size for row in df_eval["input_ids"])


def test_gate_lm_head_equals_vocab_size() -> None:
    """Gate 1 & 3: Verify dynamic dtype helper and lm_head.out_features == vocab_size audit."""
    from types import SimpleNamespace

    step3_path = REPO_ROOT / "src" / "step3_audit_baseline.py"
    spec = importlib.util.spec_from_file_location("step3_audit_baseline", step3_path)
    assert spec is not None and spec.loader is not None
    step3 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(step3)

    # 1. Dynamic precision selection: bf16 on A100, fp16 on T4, fp32 on CPU
    def _mock_torch(cuda_avail: bool, bf16_ok: bool) -> Any:
        return SimpleNamespace(
            bfloat16="bfloat16_dt",
            float16="float16_dt",
            float32="float32_dt",
            cuda=SimpleNamespace(
                is_available=lambda: cuda_avail,
                is_bf16_supported=lambda: bf16_ok,
            ),
        )

    dt_a100, name_a100, bf16_a100, dev_a100 = step3.select_compute_dtype(
        torch_mod=_mock_torch(True, True)
    )
    assert (dt_a100, name_a100, bf16_a100, dev_a100) == ("bfloat16_dt", "bfloat16", True, "cuda")

    dt_t4, name_t4, bf16_t4, dev_t4 = step3.select_compute_dtype(
        torch_mod=_mock_torch(True, False)
    )
    assert (dt_t4, name_t4, bf16_t4, dev_t4) == ("float16_dt", "float16", False, "cuda")

    dt_cpu, name_cpu, bf16_cpu, dev_cpu = step3.select_compute_dtype(
        torch_mod=_mock_torch(False, False)
    )
    assert (dt_cpu, name_cpu, bf16_cpu, dev_cpu) == ("float32_dt", "float32", False, "cpu")

    # 2. Architecture audit passes when lm_head.out_features == vocab_size, fails on mismatch
    class _FakeParam:
        def __init__(self, n: int, grad: bool = True) -> None:
            self._n = n
            self.requires_grad = grad

        def numel(self) -> int:
            return self._n

    class _FakeModel:
        def __init__(self, vocab_size: int, lm_head_out: int) -> None:
            self.config = SimpleNamespace(
                num_hidden_layers=28,
                num_attention_heads=12,
                num_key_value_heads=2,
                hidden_size=1536,
                vocab_size=vocab_size,
            )
            self.lm_head = SimpleNamespace(out_features=lm_head_out)

        def parameters(self) -> list[_FakeParam]:
            return [_FakeParam(1000, True), _FakeParam(500, True)]

    audit_ok = step3.audit_model_architecture(
        model=_FakeModel(vocab_size=151936, lm_head_out=151936),
        profile="t4_kaggle",
        model_name="Qwen/Qwen2.5-1.5B",
        device_str="cuda",
        bf16_supported=False,
        dtype_name="float16",
        gradient_checkpointing_enabled=True,
    )
    assert audit_ok["lm_head_matches_vocab"] is True
    assert audit_ok["lm_head_out_features"] == audit_ok["vocab_size"] == 151936
    assert audit_ok["head_dim"] == 128
    assert audit_ok["total_params"] == 1500

    with pytest.raises(AssertionError, match="Gate 1 FAILED"):
        step3.audit_model_architecture(
            model=_FakeModel(vocab_size=151936, lm_head_out=32000),
            profile="t4_kaggle",
            model_name="Qwen/Qwen2.5-1.5B",
            device_str="cuda",
            bf16_supported=False,
            dtype_name="float16",
            gradient_checkpointing_enabled=True,
        )

    # 3. Validate committed GPU artifact if present
    arch_audit_path = REPO_ROOT / "evidence" / "arch_audit.json"
    if arch_audit_path.is_file():
        saved = json.loads(arch_audit_path.read_text(encoding="utf-8"))
        assert saved["lm_head_matches_vocab"] is True
        assert saved["lm_head_out_features"] == saved["vocab_size"]


def test_gate_cpt_loss_and_ppl_reduction(tmp_path: Path) -> None:
    """Gate 5: Verify PackedParquetDataset, LossLoggingCallback, initial loss bounds, and token-weighted PPL."""
    import math
    from types import SimpleNamespace

    step4_path = REPO_ROOT / "src" / "step4_cpt_train.py"
    spec4 = importlib.util.spec_from_file_location("step4_cpt_train", step4_path)
    assert spec4 is not None and spec4.loader is not None
    step4 = importlib.util.module_from_spec(spec4)
    spec4.loader.exec_module(step4)

    step5_path = REPO_ROOT / "src" / "step5_eval_ppl_forget.py"
    spec5 = importlib.util.spec_from_file_location("step5_eval_ppl_forget", step5_path)
    assert spec5 is not None and spec5.loader is not None
    step5 = importlib.util.module_from_spec(spec5)
    spec5.loader.exec_module(step5)

    # 1. Verify --smoke-test CLI flag is exposed on Steps 3, 4, and 5
    for step_file in (
        REPO_ROOT / "src" / "step3_audit_baseline.py",
        step4_path,
        step5_path,
    ):
        sp = importlib.util.spec_from_file_location(step_file.stem, step_file)
        assert sp is not None and sp.loader is not None
        mod = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(mod)
        parsed = mod.build_parser().parse_args(["--profile", "t4_kaggle", "--smoke-test"])
        assert parsed.smoke_test is True

    # 2. PackedParquetDataset shape & tensor checks (runs full torch check when torch is installed)
    ds = step4.PackedParquetDataset(
        [[10, 20, 30, 40], [50, 60, 70, 80]],
        expected_block_size=4,
    )
    assert len(ds) == 2
    assert ds.block_size == 4
    try:
        import torch

        sample = ds[0]
        assert set(sample.keys()) == {"input_ids", "attention_mask", "labels"}
        assert tuple(sample["input_ids"].shape) == (4,)
        assert tuple(sample["attention_mask"].shape) == (4,)
        assert tuple(sample["labels"].shape) == (4,)
        assert sample["input_ids"].dtype == torch.long
        assert torch.equal(sample["labels"], sample["input_ids"])
        # Confirm labels is an independent clone, not aliased tensor
        sample["labels"][0] = -100
        assert int(sample["input_ids"][0].item()) == 10
    except ImportError:
        pass

    # 3. Initial loss range validator [1.5, 5.0] catches random init (~10.8)
    step4.validate_initial_loss(2.45)
    with pytest.raises(AssertionError, match="Gate 5 FAILED"):
        step4.validate_initial_loss(10.8)
    with pytest.raises(AssertionError, match="Gate 5 FAILED"):
        step4.validate_initial_loss(0.4)

    # 3b. T4 GradScaler guard: FP16 AMP training MUST load master weights in float32 (not float16)
    mock_torch = SimpleNamespace(bfloat16="bf16_dt", float16="fp16_dt", float32="fp32_dt")
    assert step4.select_model_load_dtype("fp16_dt", use_fp16=True, torch_mod=mock_torch) == (
        "fp32_dt",
        "float32",
    )
    assert step4.select_model_load_dtype("bf16_dt", use_fp16=False, torch_mod=mock_torch) == (
        "bf16_dt",
        "bfloat16",
    )
    assert step4.select_model_load_dtype("fp32_dt", use_fp16=False, torch_mod=mock_torch) == (
        "fp32_dt",
        "float32",
    )

    # 3c. T4 VRAM guard: cpt_freeze_embeddings freezes input/output embeddings while keeping decoder layers trainable
    run_cfg = yaml.safe_load((REPO_ROOT / "configs" / "run_config.yaml").read_text(encoding="utf-8"))
    assert run_cfg["profiles"]["t4_kaggle"]["cpt_freeze_embeddings"] is True
    assert run_cfg["profiles"]["a100_bits"]["cpt_freeze_embeddings"] is False

    class _MockParam:
        def __init__(self, n: int) -> None:
            self._n = n
            self.requires_grad = True

        def numel(self) -> int:
            return self._n

    embed_p = _MockParam(1000)
    decoder_p = _MockParam(5000)
    mock_embed_mod = SimpleNamespace(parameters=lambda: [embed_p])
    mock_model = SimpleNamespace(
        get_input_embeddings=lambda: mock_embed_mod,
        get_output_embeddings=lambda: mock_embed_mod,  # tied embeddings
        parameters=lambda: [embed_p, decoder_p],
    )
    freeze_stats = step4.apply_embedding_freeze(mock_model, freeze_embeddings=True)
    assert embed_p.requires_grad is False
    assert decoder_p.requires_grad is True
    assert freeze_stats == {
        "total_params": 6000,
        "trainable_params": 5000,
        "frozen_embedding_params": 1000,
    }

    # 4. LossLoggingCallback writes CSV every 10 steps (+ initial step) and checks initial loss
    log_csv = tmp_path / "cpt_loss_log.csv"
    cb = step4.LossLoggingCallback(csv_path=log_csv, log_every_n_steps=10, check_initial_loss=True)
    for step_num, loss_val in [(1, 2.80), (5, 2.60), (10, 2.35), (15, 2.20), (20, 2.05)]:
        state = SimpleNamespace(global_step=step_num, epoch=step_num / 20.0, max_steps=20)
        cb.on_log(
            args=None,
            state=state,
            control=None,
            logs={"loss": loss_val, "learning_rate": 2.0e-5, "grad_norm": 0.9, "epoch": step_num / 20.0},
        )
    assert log_csv.is_file()
    with log_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert [int(r["step"]) for r in rows] == [1, 10, 20]
    assert float(rows[0]["loss"]) == pytest.approx(2.80)
    assert float(rows[-1]["loss"]) == pytest.approx(2.05)

    # 5. Exact token-weighted NLL & Perplexity formula (weighted != unweighted)
    mean_nll, ppl, total_toks = step5.compute_token_weighted_nll_and_ppl(
        batch_mean_losses=[2.0, 4.0],
        batch_token_counts=[100, 300],
    )
    assert total_toks == 400
    assert mean_nll == pytest.approx(3.5)
    assert ppl == pytest.approx(math.exp(3.5))
    assert step5.compute_ppl_reduction_pct(10.0, 7.5) == pytest.approx(25.0)

    # 6. Catastrophic forgetting verdict helper
    assert step5.classify_forgetting_verdict("general_france_capital", "Paris", "Paris is the capital.") == "Retained"
    assert step5.classify_forgetting_verdict("general_france_capital", "Paris", "Tender enquiry rule 161.") == "Degraded"

    # 7. Validate committed GPU evaluation artifact if present
    ppl_path = REPO_ROOT / "evidence" / "ppl_forgetting.json"
    if ppl_path.is_file():
        saved_ppl = json.loads(ppl_path.read_text(encoding="utf-8"))
        assert saved_ppl["weighting_method"] == "token_weighted"
        assert saved_ppl["cpt_ppl"] < saved_ppl["base_ppl"]
        assert saved_ppl["ppl_reduction_pct"] > 0
        assert len(saved_ppl["forgetting_checks"]) == 3
        for item in saved_ppl["forgetting_checks"]:
            assert item["verdict"] in {"Retained", "Degraded"}


def test_gate_sft_min_30_words_per_response() -> None:
    """Gate 6: Verify prompt mandate, >=40 pairs, strict JSONL schema, 80/20 split, >=30 words & <=3 sentences."""
    cfg = load_run_config()
    thresholds = cfg["thresholds"]
    mandatory_sentence = cfg["sft_generation"]["mandatory_prompt_sentence"]

    prompt_tpl_path = REPO_ROOT / "evidence" / "sft_prompt_template.txt"
    dataset_path = REPO_ROOT / "data" / "instruction_dataset.jsonl"
    train_path = REPO_ROOT / "data" / "instruction_train.jsonl"
    eval_path = REPO_ROOT / "data" / "instruction_eval.jsonl"
    report_path = REPO_ROOT / "evidence" / "sft_audit_report.json"

    assert prompt_tpl_path.is_file(), f"Missing exported prompt template: {prompt_tpl_path}"
    assert mandatory_sentence in prompt_tpl_path.read_text(encoding="utf-8"), (
        "Mandatory verbatim Gate 6 sentence missing from evidence/sft_prompt_template.txt"
    )
    for p in (dataset_path, train_path, eval_path, report_path):
        assert p.is_file(), f"Missing Part B1 deliverable: {p}"

    step6b_path = REPO_ROOT / "src" / "step6b_audit_sft_dataset.py"
    spec = importlib.util.spec_from_file_location("step6b_audit_sft_dataset", step6b_path)
    assert spec is not None and spec.loader is not None
    step6b = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(step6b)

    pairs = [
        json.loads(line)
        for line in dataset_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    train_pairs = [
        json.loads(line)
        for line in train_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    eval_pairs = [
        json.loads(line)
        for line in eval_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    assert len(pairs) >= int(thresholds["min_sft_pairs"])
    assert len(train_pairs) + len(eval_pairs) == len(pairs)
    assert 0.75 <= (len(train_pairs) / len(pairs)) <= 0.85
    assert 0.15 <= (len(eval_pairs) / len(pairs)) <= 0.25

    min_words = int(thresholds["min_response_words"])
    max_sents = int(thresholds["max_response_sentences"])
    for idx, rec in enumerate(pairs):
        assert set(rec.keys()) == {"instruction", "response"}, (
            f"Line {idx + 1} in instruction_dataset.jsonl has unexpected keys: {set(rec.keys())}"
        )
        wc = step6b.count_words(rec["response"])
        sc = step6b.count_sentences(rec["response"])
        assert wc >= min_words, f"Pair {idx + 1} has {wc} words (< {min_words})"
        assert 1 <= sc <= max_sents, f"Pair {idx + 1} has {sc} sentences (> {max_sents})"


def test_gate_sft_max_20_percent_template_share() -> None:
    """Gate 6: Verify <=20% opening template cap, chart PNG, and source_doc x question_type coverage matrix."""
    cfg = load_run_config()
    max_cap = float(cfg["thresholds"]["max_template_share"])

    dataset_path = REPO_ROOT / "data" / "instruction_dataset.jsonl"
    chart_path = REPO_ROOT / "evidence" / "sft_template_distribution.png"
    cov_path = REPO_ROOT / "evidence" / "sft_coverage_matrix.csv"
    report_path = REPO_ROOT / "evidence" / "sft_audit_report.json"

    assert chart_path.is_file() and chart_path.stat().st_size > 0
    assert cov_path.is_file()
    assert report_path.is_file()

    step6b_path = REPO_ROOT / "src" / "step6b_audit_sft_dataset.py"
    spec = importlib.util.spec_from_file_location("step6b_audit_sft_dataset", step6b_path)
    assert spec is not None and spec.loader is not None
    step6b = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(step6b)

    pairs = [
        json.loads(line)
        for line in dataset_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    _, _, max_share, max_label = step6b.compute_template_shares([p["instruction"] for p in pairs])
    assert max_share <= max_cap, (
        f"Opening template '{max_label}' share {max_share:.2%} exceeds cap {max_cap:.0%}"
    )

    with cov_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) > 0
    assert sum(int(r["factual"]) for r in rows) > 0
    assert sum(int(r["procedural"]) for r in rows) > 0
    assert sum(int(r["comparative"]) for r in rows) > 0


def test_gate_sft_anti_verbatim_and_rougel_bounds() -> None:
    """Gate 6: Verify <8 consecutive shared words, <=0.55 ROUGE-L precision, and 15-pair SME spot-check table."""
    cfg = load_run_config()
    max_ngram = int(cfg["thresholds"]["max_verbatim_ngram"])
    max_rougel = float(cfg["thresholds"]["max_rougel_precision"])
    spot_n = int(cfg["thresholds"]["spot_check_sample_size"])

    metadata_path = REPO_ROOT / "data" / "instruction_metadata.jsonl"
    report_path = REPO_ROOT / "evidence" / "sft_audit_report.json"
    flags_path = REPO_ROOT / "evidence" / "verbatim_flags.csv"
    sme_md_path = REPO_ROOT / "evidence" / "sme_spot_check_audit.md"

    for p in (metadata_path, report_path, flags_path, sme_md_path):
        assert p.is_file(), f"Missing Part B1 anti-verbatim/SME artifact: {p}"

    step6b_path = REPO_ROOT / "src" / "step6b_audit_sft_dataset.py"
    spec = importlib.util.spec_from_file_location("step6b_audit_sft_dataset", step6b_path)
    assert spec is not None and spec.loader is not None
    step6b = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(step6b)

    records = [
        json.loads(line)
        for line in metadata_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(records) > 0
    for rec in records:
        src = str(rec.get("source_chunk", ""))
        if src:
            lcs = step6b.longest_consecutive_shared_words(rec["response"], src)
            assert lcs < max_ngram, (
                f"Pair {rec.get('pair_id')} shares {lcs} consecutive words (>= {max_ngram})"
            )
        assert float(rec.get("rougel_precision", 0.0)) <= max_rougel, (
            f"Pair {rec.get('pair_id')} ROUGE-L precision {rec.get('rougel_precision')} > {max_rougel}"
        )

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["all_gates_pass"] is True
    assert report["max_consecutive_shared_words_observed"] < max_ngram
    assert report["max_rougel_precision_observed"] <= max_rougel
    assert report["spot_check_sample_size"] == spot_n
    assert report["spot_check_seed"] == int(cfg["seed"])

    # Verify 15-pair Markdown table exists in evidence/sme_spot_check_audit.md
    md_lines = sme_md_path.read_text(encoding="utf-8").splitlines()
    data_rows = [ln for ln in md_lines if ln.startswith("| ") and not ln.startswith("| # ") and not ln.startswith("| :-:")]
    assert len(data_rows) == spot_n


def test_gate_qlora_sft_comparative_eval_complete(tmp_path: Path) -> None:
    """Gate 7 & Part B2-B3: Verify CPT checkpoint guard, TRL SFTConfig compatibility, ChatML, and notebook JSON."""
    from types import SimpleNamespace

    step7_path = REPO_ROOT / "src" / "step7_qlora_sft_eval.py"
    spec = importlib.util.spec_from_file_location("step7_qlora_sft_eval", step7_path)
    assert spec is not None and spec.loader is not None
    step7 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(step7)

    # 1. CPT checkpoint guard MUST reject raw Hugging Face Hub base model IDs
    with pytest.raises(ValueError, match="raw Hugging Face base model"):
        step7.validate_cpt_checkpoint_path("Qwen/Qwen2.5-1.5B")
    with pytest.raises(ValueError, match="raw Hugging Face base model"):
        step7.validate_cpt_checkpoint_path("Qwen/Qwen2.5-3B")
    with pytest.raises(FileNotFoundError):
        step7.validate_cpt_checkpoint_path(tmp_path / "does_not_exist")

    valid_ckpt = tmp_path / "cpt_final"
    valid_ckpt.mkdir()
    (valid_ckpt / "config.json").write_text('{"model_type": "qwen2"}', encoding="utf-8")
    assert step7.validate_cpt_checkpoint_path(valid_ckpt) == valid_ckpt

    # 2. Dynamic dtype selection per Gate 3
    def _mock_torch(cuda_ok: bool, bf16_ok: bool) -> Any:
        return SimpleNamespace(
            bfloat16="bf16_dt",
            float16="fp16_dt",
            float32="fp32_dt",
            cuda=SimpleNamespace(
                is_available=lambda: cuda_ok,
                is_bf16_supported=lambda: bf16_ok,
            ),
        )

    assert step7.select_qlora_precision(_mock_torch(True, True)) == ("bf16_dt", "bfloat16", True, False, "cuda")
    assert step7.select_qlora_precision(_mock_torch(True, False)) == ("fp16_dt", "float16", False, True, "cuda")
    assert step7.select_qlora_precision(_mock_torch(False, False)) == ("fp32_dt", "float32", False, False, "cpu")

    # 3. ChatML template attachment without mutating vocab size + <|im_end|> EOS stopping + use_cache restore
    class _FakeTok:
        def __init__(self) -> None:
            self.chat_template = None
            self.pad_token = None
            self.eos_token = "<|endoftext|>"
            self.eos_token_id = 151643
            self.unk_token_id = None

        def convert_tokens_to_ids(self, token: str) -> int | None:
            return {"<|im_end|>": 151645}.get(token)

        def __len__(self) -> int:
            return 151665

    tok, attached = step7.ensure_chatml_template(_FakeTok())
    assert attached is True
    assert "<|im_start|>" in tok.chat_template
    assert len(tok) == 151665
    assert step7.build_chatml_eos_token_ids(tok) == [151643, 151645]

    class _FakePeftModel:
        def __init__(self) -> None:
            self.eval_called = False
            self.gc_disabled = False
            self.config = SimpleNamespace(use_cache=False)
            self.base_model = SimpleNamespace(config=SimpleNamespace(use_cache=False))

        def eval(self) -> None:
            self.eval_called = True

        def gradient_checkpointing_disable(self) -> None:
            self.gc_disabled = True

    fake_peft = _FakePeftModel()
    step7._restore_model_for_inference(fake_peft)
    assert fake_peft.eval_called is True
    assert fake_peft.gc_disabled is True
    assert fake_peft.config.use_cache is True
    assert fake_peft.base_model.config.use_cache is True

    # 4. Conversational SFT formatting
    sample_jsonl = tmp_path / "sample_sft.jsonl"
    sample_jsonl.write_text(
        json.dumps({"instruction": "What is MSE payment deadline?", "response": "45 days under MSMED Act."}) + "\n",
        encoding="utf-8",
    )
    recs = step7.load_conversational_sft_records(sample_jsonl)
    assert recs == [
        {
            "messages": [
                {"role": "user", "content": "What is MSE payment deadline?"},
                {"role": "assistant", "content": "45 days under MSMED Act."},
            ]
        }
    ]

    # 5. TRL SFTConfig compatibility (both modern max_length/eval_strategy and legacy signatures)
    class _ModernSFTConfig:
        def __init__(
            self,
            output_dir=None,
            max_length=None,
            eval_strategy=None,
            bf16=False,
            fp16=False,
            learning_rate=2e-4,
            num_train_epochs=3,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=8,
            optim="paged_adamw_8bit",
            seed=42,
            report_to="none",
        ):
            pass

    class _LegacySFTConfig:
        def __init__(
            self,
            output_dir=None,
            max_seq_length=None,
            evaluation_strategy=None,
            bf16=False,
            fp16=False,
            learning_rate=2e-4,
            num_train_epochs=3,
        ):
            pass

    modern_kw = step7.build_sft_config_kwargs(
        _ModernSFTConfig,
        output_dir=str(tmp_path),
        sft_epochs=3,
        sft_lr=2.0e-4,
        max_seq_len=512,
        batch_size=1,
        grad_accum=8,
        use_bf16=False,
        use_fp16=True,
        optim="paged_adamw_8bit",
        seed=42,
    )
    assert modern_kw["max_length"] == 512
    assert modern_kw["eval_strategy"] == "epoch"
    assert modern_kw["bf16"] is False and modern_kw["fp16"] is True

    legacy_kw = step7.build_sft_config_kwargs(
        _LegacySFTConfig,
        output_dir=str(tmp_path),
        sft_epochs=3,
        sft_lr=2.0e-4,
        max_seq_len=1024,
        batch_size=4,
        grad_accum=4,
        use_bf16=True,
        use_fp16=False,
        optim="adamw_torch",
        seed=42,
    )
    assert legacy_kw["max_seq_length"] == 1024
    assert legacy_kw["evaluation_strategy"] == "epoch"

    # Real installed TRL SFTConfig check when trl is installed locally
    try:
        from trl import SFTConfig

        real_kw = step7.build_sft_config_kwargs(
            SFTConfig,
            output_dir=str(tmp_path / "trl_out"),
            sft_epochs=1,
            sft_lr=2.0e-4,
            max_seq_len=128,
            batch_size=1,
            grad_accum=1,
            use_bf16=False,
            use_fp16=False,
            optim="adamw_torch",
            seed=42,
            smoke_test=True,
        )
        cfg_obj = SFTConfig(**real_kw)
        assert cfg_obj is not None
    except ImportError:
        pass

    # 5b. Step 7 trainable param stats must prefer PEFT logical get_nb_trainable_parameters() over packed 4-bit numel()
    class _Packed4BitMockPeft:
        def print_trainable_parameters(self) -> None:
            print("trainable params: 2,179,072 || all params: 1,545,893,376 || trainable%: 0.1410")

        def get_nb_trainable_parameters(self) -> tuple[int, int]:
            return (2_179_072, 1_545_893_376)

        def parameters(self):  # packed uint8 bytes (~half of logical weights)
            return [
                SimpleNamespace(requires_grad=True, numel=lambda: 2_179_072),
                SimpleNamespace(requires_grad=False, numel=lambda: 888_616_448),
            ]

    p_stats = step7.capture_trainable_params_summary(_Packed4BitMockPeft())
    assert p_stats["trainable_params"] == 2_179_072
    assert p_stats["total_params"] == 1_545_893_376
    assert p_stats["trainable_pct"] == 0.141

    # 6. Master notebook JSON validity & required structure (works for BOTH t4_kaggle and a100_bits!)
    import re as _re

    nb_path = REPO_ROOT / "notebooks" / "Assignment_1A_Final.ipynb"
    assert nb_path.is_file(), f"Missing master submission notebook: {nb_path}"
    nb_data = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb_data["nbformat"] == 4
    assert isinstance(nb_data["cells"], list) and len(nb_data["cells"]) >= 15
    all_nb_src = "\n".join("".join(c.get("source", [])) for c in nb_data["cells"])
    assert "select_compute_dtype" in all_nb_src, "Notebook setup cell must use select_compute_dtype (native CC>=8.0 bf16 check)"

    all_nb_text = "\n".join("".join(c.get("source", [])) for c in nb_data["cells"])
    assert _re.search(r'PROFILE\s*=\s*["\'](t4_kaggle|a100_bits)["\']', all_nb_text), (
        'Notebook must define PROFILE = "t4_kaggle" or PROFILE = "a100_bits".'
    )
    assert any(
        marker in all_nb_text
        for marker in (
            "[TEAM / SME INFERENCE REQUIRED]",
            "SME Critique",
            "SME Analysis",
            "SME Inference",
        )
    ), "Notebook must contain SME inference/critique sections."
    assert "step1_extract_clean" in all_nb_text
    assert "step7_qlora_sft_eval" in all_nb_text
    assert "three_stage_eval.json" in all_nb_text
    assert "sme_spot_check_audit.md" in all_nb_text
    assert "--embed-images" in all_nb_text

    # 6b. Step 6B SME spot-check guard MUST preserve completed SME reviews by default
    step6b_spec = importlib.util.spec_from_file_location(
        "step6b_audit_sft_dataset", REPO_ROOT / "src" / "step6b_audit_sft_dataset.py"
    )
    assert step6b_spec is not None and step6b_spec.loader is not None
    step6b_mod = importlib.util.module_from_spec(step6b_spec)
    step6b_spec.loader.exec_module(step6b_mod)

    sme_file = tmp_path / "sme_spot_check_audit.md"
    dummy_samples = [
        {
            "pair_id": "p1",
            "source_portal": "india_doe_gem",
            "doc_id": "doe_gfr2017_jan2026",
            "question_type": "factual",
            "instruction": "Q?",
            "response": "A.",
        }
    ]
    assert step6b_mod.write_sme_spot_check_markdown(dummy_samples, sme_file, seed=42) is True
    # Simulate an SME completing the review row
    reviewed_content = sme_file.read_text(encoding="utf-8").replace("_Pending SME_", "PASS")
    sme_file.write_text(reviewed_content, encoding="utf-8")
    # Re-running with preserve_completed=True MUST NOT wipe the completed verdict
    assert step6b_mod.write_sme_spot_check_markdown(dummy_samples, sme_file, seed=42, preserve_completed=True) is False
    assert "PASS" in sme_file.read_text(encoding="utf-8")

    # 7. Validate committed GPU Step 7 artifacts if present
    qlora_params_path = REPO_ROOT / "evidence" / "qlora_params.json"
    three_stage_path = REPO_ROOT / "evidence" / "three_stage_eval.json"
    if qlora_params_path.is_file() and three_stage_path.is_file():
        qp = json.loads(qlora_params_path.read_text(encoding="utf-8"))
        assert qp["loaded_from_cpt_checkpoint"] is True
        assert qp["quant_type"] == "nf4"
        assert qp["bnb_4bit_use_double_quant"] is True
        assert qp["chat_template_format"] == "ChatML"
        ts = json.loads(three_stage_path.read_text(encoding="utf-8"))
        expected_ids = {p["id"] for p in load_run_config()["benchmark_prompts"]}
        assert {r["id"] for r in ts["comparisons"]} == expected_ids
