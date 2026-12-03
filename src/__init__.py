"""Procurement & Supply Chain Intelligence Assistant (BITS Pilani Assignment 1A — Variant 6).

End-to-end Continual Pre-Training (CPT) and QLoRA Instruction Fine-Tuning pipeline package.
Individual step modules are stubbed at bootstrap and implemented on isolated Worker branches
according to PLAN.md and .agent/rules/assignment_gates.md.
"""

__all__ = [
    "step1_extract_clean",
    "step2_tokenize_pack",
    "step3_audit_baseline",
    "step4_cpt_train",
    "step5_eval_ppl_forget",
    "step6_gen_sft_gemini",
    "step6b_audit_sft_dataset",
    "step7_qlora_sft_eval",
]
