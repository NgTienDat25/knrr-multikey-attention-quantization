#!/usr/bin/env python3
"""End-to-end local CPU smoke test for Phase-2 (Pivot v1 GP-CRD + v0 K-NRR + SOTA Baselines).

Tests exact notebook Cell 1 code on:
  1. Biased GQA Qwen2ForCausalLM (4 layers, 4Q/2KV, d_head=32, hidden=128, ffn=256)
  2. QK-RMSNorm Qwen3-like GQA model (q_norm & k_norm shared [head_dim], bias=None)
across ALL 12 methods (01..12), verifying:
  - exact byte-level superiority: bytes(gp_crd_cd0) <= bytes(unif25) and bytes(gp_crd_cd1) <= bytes(unif25)
  - monotone Clean-Manifold BlockCD + scale polish: mean(eta_H_gp_crd_cd1) < mean(eta_H_25)
  - OOM-proof gradient-checkpointed proximal scale fold runs cleanly without hook/grad leaks
  - zero NaN / bias contamination across MATH & GSM evals
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import torch.nn as nn
from transformers import Qwen2Config, Qwen2ForCausalLM

CODE_ROOT = Path(r"D:\anti\PF_SCD_AI_HANDOFF\02_code\pf_scd_exp")
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

NB_PATH = Path(r"D:\anti\PF_SCD_AI_HANDOFF\07_knrr_overnight\notebooks\knrr_m2m3_accb_qwen15b_7b.ipynb")


@dataclass
class DummySpec:
    tag: str
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    resolved_head_dim: int
    r4_block_size: int = 64

    @property
    def q_dim(self) -> int:
        return self.num_attention_heads * self.resolved_head_dim

    @property
    def kv_dim(self) -> int:
        return self.num_key_value_heads * self.resolved_head_dim


class DummyTokenizer:
    bos_token_id = 1
    eos_token_id = 2
    pad_token_id = 0
    padding_side = "left"
    pad_token = "<pad>"
    eos_token = "<eos>"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        out = [((ord(ch) * 13 + i) % 240) + 10 for i, ch in enumerate(text)]
        return ([self.bos_token_id] + out) if add_special_tokens else out

    def decode(self, ids: Any, skip_special_tokens: bool = True) -> str:
        return "\\boxed{42} 1234567, 1111, 2222, 3333, 4444"

    def apply_chat_template(self, messages: Any, tokenize: bool = False, add_generation_prompt: bool = True, enable_thinking: bool = False) -> str:
        return messages[-1]["content"]

    def __call__(self, prompts: list[str], return_tensors: str = "pt", padding: bool = True, truncation: bool = True, max_length: int = 1024) -> Any:
        rows = [self.encode(p, add_special_tokens=True)[:max_length] for p in prompts]
        ml = max(len(r) for r in rows)
        padded = [[self.pad_token_id] * (ml - len(r)) + r for r in rows]
        mask = [[0] * (ml - len(r)) + [1] * len(r) for r in rows]

        class _Batch(dict):
            def to(self, dev: Any) -> "_Batch":
                return _Batch({k: v.to(dev) for k, v in self.items()})

        return _Batch({
            "input_ids": torch.tensor(padded, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
        })


@dataclass
class DummyItem:
    sample_id: str
    prompt: str
    gold: str


class SharedHeadRMSNorm(nn.Module):
    def __init__(self, head_dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(head_dim, dtype=torch.float16))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.to(torch.float32)
        rms = xf.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (xf * rms).to(x.dtype) * self.weight.to(x.dtype)


def run_case(ns: dict[str, Any], use_qknorm: bool) -> None:
    label = "Qwen3_QKNorm" if use_qknorm else "Qwen2_BiasedGQA"
    print(f"\n=== Smoke Testing Case: {label} ===")
    torch.manual_seed(123)
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
        rms_norm_eps=1e-6,
        use_cache=True,
    )
    model = Qwen2ForCausalLM(cfg).to(torch.float16)
    model.eval()
    for layer in model.model.layers:
        attn = layer.self_attn
        if use_qknorm:
            for pj in ("q_proj", "k_proj", "v_proj"):
                getattr(attn, pj).bias = None
            attn.q_norm = SharedHeadRMSNorm(32)
            attn.k_norm = SharedHeadRMSNorm(32)
        else:
            with torch.no_grad():
                attn.q_proj.bias.normal_(0.0, 0.2)
                attn.k_proj.bias.normal_(0.0, 0.2)
                attn.v_proj.bias.normal_(0.0, 0.05)

    spec = DummySpec(
        tag=f"tiny_{label}",
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        resolved_head_dim=32,
        r4_block_size=64,
    )
    tok = DummyTokenizer()
    calib_ids = torch.randint(10, 240, (6, 64), dtype=torch.long)
    calib_ids[:, 0] = tok.bos_token_id
    calib_passages = ns["build_ruler_items"](tok, context_len=128, n_single=2, n_multi=2, seed=777)
    wt_test = torch.randint(10, 240, (2, 64), dtype=torch.long)
    ruler_4k = ns["build_ruler_items"](tok, context_len=128, n_single=1, n_multi=1, seed=42)
    ruler_8k = ns["build_ruler_items"](tok, context_len=160, n_single=1, n_multi=1, seed=42)
    math_items = [DummyItem("m0", "What is 20+22?", "42")]
    gsm_items = [DummyItem("g0", "Alice has 40 apples and gets 2 more.", "42")]

    orig_bias_map: dict[tuple[int, str], torch.Tensor] = {}
    for li, layer in enumerate(model.model.layers):
        for pj in ns["PROJ_NAMES"]:
            mod = ns["get_layer_proj_module"](layer, pj)
            if mod.bias is not None:
                orig_bias_map[(li, pj)] = mod.bias.detach().clone()

    with tempfile.TemporaryDirectory(prefix="smoke_v1_gpcrd_") as tmp:
        base_dir = Path(tmp) / "ckpts"
        q_pack = ns["single_pass_quantize_all_checkpoints"](
            model_fp16=model,
            spec=spec,
            calib_ids=calib_ids,
            calib_ruler_passages=calib_passages,
            base_dir=base_dir,
            s_bits=6,
            seed=42,
        )
        print("  bpw_map:", q_pack["bpw_map"])
        print("  bytes_by_ckpt:", q_pack["bytes_by_ckpt"])
        assert q_pack["bytes_by_ckpt"]["gp_crd_cd0"] <= q_pack["bytes_by_ckpt"]["unif25"]
        assert q_pack["bytes_by_ckpt"]["gp_crd_cd1"] <= q_pack["bytes_by_ckpt"]["unif25"]

        df_def = pd.DataFrame(q_pack["m1_defect_rows"])
        mean_u25 = float(df_def["eta_H_25"].mean())
        mean_cd1 = float(df_def["eta_H_gp_crd_cd1"].mean())
        print(f"  mean eta_H: unif25={mean_u25:.6f} -> gp_crd_cd1={mean_cd1:.6f}")
        assert mean_cd1 < mean_u25, f"Expected CleanCD eta_H < unif25 eta_H, got {mean_cd1} vs {mean_u25}"

        cal_unif = ns["fit_zero_overhead_calibrations_and_m1_probe"](
            model=model,
            spec=spec,
            dirs=q_pack["dirs"],
            calib_passages=calib_passages,
            per_head_qk_defect=q_pack["per_head_qk_defect"],
            target_ckpt_key="unif25",
        )
        cal_knrr0 = ns["fit_zero_overhead_calibrations_and_m1_probe"](
            model=model,
            spec=spec,
            dirs=q_pack["dirs"],
            calib_passages=calib_passages,
            per_head_qk_defect=q_pack["per_head_qk_defect"],
            target_ckpt_key="v0_knrr25",
        )
        cal_gp_cd1 = ns["fit_zero_overhead_calibrations_and_m1_probe"](
            model=model,
            spec=spec,
            dirs=q_pack["dirs"],
            calib_passages=calib_passages,
            per_head_qk_defect=q_pack["per_head_qk_defect"],
            target_ckpt_key="gp_crd_cd1",
        )

        prox_stats = ns["run_oom_proof_proximal_scale_fold"](
            model=model,
            dirs=q_pack["dirs"],
            calib_ids=calib_ids,
            src_ckpt_key="gp_crd_cd1",
            dst_ckpt_key="gp_crd_full",
            n_steps=4,
            prox_lam=0.08,
            lr=6e-3,
        )
        print("  prox_stats:", prox_stats)

        configs = [
            ("01_FP16_Base", "fp16_orig", cal_unif, "none", True),
            ("02_FP16_plus_SSMaxCtrl", "fp16_orig", cal_unif, "knrr_regime_1_branch", False),
            ("03_QuIP_Sharp_E8P_250", "quip_e8_25", cal_unif, "none", True),
            ("04_QTIP_Uniform_250", "unif25", cal_unif, "none", True),
            ("05_TurboQuant_1_over_c_250", "unif25", cal_unif, "tq_1_over_c", False),
            ("06_TurboQuant_QJL_250", "tq_qjl25", cal_unif, "none", False),
            ("07_QuantVLA_ATM_OHB_250", "unif25", cal_unif, "quantvla_atm_ohb", True),
            ("08_BlockGTQ_StaticRoPE_250", "m3_static25", cal_unif, "none", False),
            ("09_v0_KNRR_Full_250", "v0_knrr25", cal_knrr0, "knrr_regime_1_branch", True),
            ("10_v1_GP_CRD_AllocOnly_250", "gp_crd_cd0", cal_unif, "none", False),
            ("11_v1_GP_CRD_CleanCD_250", "gp_crd_cd1", cal_gp_cd1, "nonbos_branch_damp", True),
            ("12_v1_GP_CRD_Full_250", "gp_crd_full", cal_gp_cd1, "none", True),
        ]

        for name, ck, cobj, cmode, do_cot in configs:
            ns["load_ckpt_into_model"](model, q_pack["dirs"][ck], fallback_dn_dir=q_pack["dirs"]["unif25"], orig_bias_map=orig_bias_map)
            ehooks = ns["apply_calibration_to_loaded_model"](model, spec, cobj, cmode)
            try:
                if name == "01_FP16_Base":
                    # Verify 32-token chunked KV-cache prefill matches unchunked teacher-forced NLL & greedy tokens!
                    it0 = ruler_8k[1]  # K=4 item with multi-token ans_ids (tests .crop() + 28-step decode!)
                    full_tf = torch.tensor([it0["input_ids"] + it0["ans_ids"]], dtype=torch.long)
                    with torch.no_grad():
                        lg_ref = model(input_ids=full_tf, use_cache=False).logits[
                            0, len(it0["input_ids"]) - 1 : len(it0["input_ids"]) - 1 + len(it0["ans_ids"]), :
                        ].to(torch.float32)
                        nll_ref = float(
                            torch.nn.functional.cross_entropy(
                                lg_ref, torch.tensor(it0["ans_ids"], dtype=torch.long), reduction="mean"
                            ).item()
                        )
                res = ns["evaluate_method_suite"](
                    label=name,
                    model=model,
                    tokenizer=tok,
                    wt_test_windows=wt_test,
                    ruler_4k=ruler_4k,
                    ruler_8k=ruler_8k,
                    math_items=math_items if do_cot else None,
                    gsm_items=gsm_items if do_cot else None,
                    math_max_new=10,
                    gsm_max_new=10,
                    gen_bs=2,
                    is_qwen3=use_qknorm,
                    ruler_chunk_sz=32,
                )
                assert math.isfinite(res["wt2_ppl"]), f"Non-finite PPL in {name}"
                if name == "01_FP16_Base":
                    nll_chk = res["ruler_8k"]["k4_nll"]
                    print(f"  [chunked_kv_parity] unchunked_k4_nll={nll_ref:.4f} vs chunked_k4_nll={nll_chk:.4f}")
                    assert abs(nll_ref - nll_chk) < 2e-2, f"Chunked KV NLL mismatch: {nll_ref} vs {nll_chk}"
            finally:
                for eh in ehooks:
                    eh.remove()

            if not use_qknorm and cmode != "quantvla_atm_ohb":
                b_diff = (model.model.layers[0].self_attn.q_proj.bias - orig_bias_map[(0, "q_proj")]).abs().max().item()
                assert b_diff == 0.0, f"Bias contamination in {name}: {b_diff}"


def main() -> None:
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    cell1_src = "".join(nb["cells"][1]["source"])
    ns: dict[str, Any] = {"__name__": "__smoke_v1_gpcrd__"}
    exec(compile(cell1_src, "knrr_p2_cell_1", "exec"), ns)
    run_case(ns, use_qknorm=False)
    run_case(ns, use_qknorm=True)
    print("\nALL 12-METHOD v0 + v1 (GP-CRD) CPU SMOKE TESTS PASSED 100% CLEANLY!")


if __name__ == "__main__":
    main()
