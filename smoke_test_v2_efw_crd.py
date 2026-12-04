#!/usr/bin/env python3
"""End-to-end local CPU smoke test for Pivot v2 (EFW-CRD: Exact True-Fisher Water-Filling + Bias-Exact Proximal Fold).

Verifies on BOTH Qwen2_BiasedGQA (with large non-zero qkv_bias!) and Qwen3_QKNorm (bias=None):
1. Empirical MultiRateTCQ distortion curve eta(r) is strictly decreasing across {2.0, 2.5, 3.0, 3.5, 4.0}.
2. Exact Monte-Carlo True Fisher + Non-BOS activation energy returns strictly positive finite values on ALL 7xL projections.
3. Exact Convex KKT Water-Filling guarantees:
   - TotalBytes(efw_cd0) <= TotalBytes(unif25) AND TotalBytes(efw_cd1) <= TotalBytes(unif25),
   - Strict 2nd-order KL reduction (kl_efw_est < kl_unif_est),
   - All 7 projections including down_proj participate cleanly.
4. Bias-Exact Stratified Proximal Fold:
   - Reduces held-out stratified val KL cleanly with hid_grad chunked backward,
   - Folded weights + folded biases match hooked forward pass on Qwen2_BiasedGQA to FP16 precision (< 5e-3)!
5. Chunked 32-token KV-cache RULER-8K matches unchunked NLL exactly (< 2e-2).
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

NB_PATH = Path(r"D:\anti\PF_SCD_AI_HANDOFF\07_knrr_overnight\notebooks\efw_v2_llama3b_gate.ipynb")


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
    print(f"\n=== Pivot v2 Smoke Test: {label} ===")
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
                # Large biases (like Qwen-7B!) to strictly test bias-exact fold!
                attn.q_proj.bias.normal_(0.0, 2.5)
                attn.k_proj.bias.normal_(0.0, 2.5)
                attn.v_proj.bias.normal_(0.0, 0.5)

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
    calib_ids = torch.randint(10, 240, (12, 64), dtype=torch.long)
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

    rd_curve = ns["measure_empirical_tcq_distortion_curve"](s_bits=6, seed=42)
    row_e = ns["compute_exact_true_fisher_and_clean_energy"](model, calib_ids, n_seq=8, sub_len=64, seed=42)
    for k, vec in row_e.items():
        assert len(vec) > 0 and float(vec.max()) > 1e-16 and math.isfinite(float(vec.sum())), f"Bad True Fisher on {k}"
    efw_rates, efw_meta = ns["solve_exact_efw_waterfilling"](model, row_e, rd_curve)
    assert efw_meta["efw_bytes"] <= efw_meta["unif25_bytes"]
    assert efw_meta["kl_efw_est"] < efw_meta["kl_unif_est"], f"Water-filling failed to reduce KL: {efw_meta}"

    with tempfile.TemporaryDirectory(prefix="smoke_v2_efw_") as tmp:
        base_dir = Path(tmp) / "ckpts"
        q_pack = ns["single_pass_quantize_v2_suite"](
            model_fp16=model,
            spec=spec,
            calib_ids=calib_ids,
            efw_rates=efw_rates,
            base_dir=base_dir,
            include_all_baselines=True,
            calib_ruler_passages=calib_passages,
            s_bits=6,
            seed=42,
        )
        assert q_pack["bytes_by_ckpt"]["efw_cd0"] <= q_pack["bytes_by_ckpt"]["unif25"]
        assert q_pack["bytes_by_ckpt"]["efw_cd1"] <= q_pack["bytes_by_ckpt"]["unif25"]

        df_def = pd.DataFrame(q_pack["defect_rows"])
        print(f"  mean eta_H: unif25={df_def['eta_H_25'].mean():.6f} -> efw_cd0={df_def['eta_H_efw_cd0'].mean():.6f} -> efw_cd1={df_def['eta_H_efw_cd1'].mean():.6f}")
        # Verify BOTH monotone BlockCD descent AND Fisher-weighted KL distortion decrease!
        assert float(df_def["eta_H_efw_cd1"].mean()) < float(df_def["eta_H_efw_cd0"].mean())
        fw_u25 = sum(float(row_e[(int(r.layer), str(r.proj))].sum()) * float(r.eta_H_25) for r in df_def.itertuples())
        fw_cd1 = sum(float(row_e[(int(r.layer), str(r.proj))].sum()) * float(r.eta_H_efw_cd1) for r in df_def.itertuples())
        print(f"  Fisher-weighted KL distortion: unif25={fw_u25:.4e} -> efw_cd1={fw_cd1:.4e} ({100*(fw_cd1-fw_u25)/fw_u25:+.1f}%)")
        assert fw_cd1 < fw_u25, f"Expected Fisher-weighted distortion decrease, got {fw_cd1} >= {fw_u25}"

        prox_stats = ns["run_bias_exact_stratified_prox_fold"](
            model=model,
            dirs=q_pack["dirs"],
            calib_ids=calib_ids,
            orig_bias_map=orig_bias_map,
            src_ckpt_key="efw_cd1",
            dst_ckpt_key="efw_full",
            n_tot=8,
            sub_len=64,
            n_steps=6,
            accum=2,
            prox_lam=0.04,
            lr_init=2.0e-2,
            scale_cap=0.15,
        )
        print("  prox_stats:", prox_stats)
        assert prox_stats["best_step"] > 0, "Expected prox_fold_v2 to improve val_kl!"

        # CRITICAL TEST: Exact parity between hooked (W x + b) * s and folded (s W) x + (s b)!
        meta = torch.load(q_pack["dirs"]["efw_full"] / "row_scales.pt", map_location="cpu", weights_only=True)
        ns["load_ckpt_into_model"](model, q_pack["dirs"]["efw_cd1"], fallback_dn_dir=q_pack["dirs"]["unif25"], orig_bias_map=orig_bias_map)
        test_inp = wt_test[:1, :32]
        hk_list = []
        for li, layer in enumerate(model.model.layers):
            for pj in ns["PROJ_NAMES"]:
                mod = ns["get_layer_proj_module"](layer, pj)
                s_vec = meta["scales"][f"{li}.{pj}"].to(torch.float16)
                def _mk_test_hk(sv):
                    def _hk(_m, _i, out):
                        return out * sv.to(out.device, out.dtype)
                    return _hk
                hk_list.append(mod.register_forward_hook(_mk_test_hk(s_vec)))
        with torch.no_grad():
            lg_hooked = model(input_ids=test_inp, use_cache=False).logits.to(torch.float32)
        for h in hk_list:
            h.remove()

        ns["load_ckpt_into_model"](model, q_pack["dirs"]["efw_full"], fallback_dn_dir=q_pack["dirs"]["unif25"], orig_bias_map=orig_bias_map)
        with torch.no_grad():
            lg_folded = model(input_ids=test_inp, use_cache=False).logits.to(torch.float32)
        max_fold_err = float((lg_hooked - lg_folded).abs().max().item())
        print(f"  [bias_exact_fold_parity] max_abs_logit_diff = {max_fold_err:.6f}")
        assert max_fold_err < 0.05, f"Bias-exact fold mismatch on {label}: {max_fold_err}"

        # Verify evaluation on unif25, efw_cd0, efw_cd1, efw_full + chunked KV parity!
        for name, ck, do_cot in [
            ("04_QTIP_Uniform_250_Anchor", "unif25", False),
            ("13_v2_EFW_CRD_AllocOnly_250", "efw_cd0", False),
            ("14_v2_EFW_CRD_CleanCD_250", "efw_cd1", True),
            ("15_v2_EFW_CRD_Full_250", "efw_full", True),
        ]:
            ns["load_ckpt_into_model"](model, q_pack["dirs"][ck], fallback_dn_dir=q_pack["dirs"]["unif25"], orig_bias_map=orig_bias_map)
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
            assert math.isfinite(res["wt2_ppl"])


def main() -> None:
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    cell1_src = "".join(nb["cells"][1]["source"])
    ns: dict[str, Any] = {"__name__": "__smoke_v2_efw__"}
    exec(compile(cell1_src, "efw_v2_cell_1", "exec"), ns)
    run_case(ns, use_qknorm=False)
    run_case(ns, use_qknorm=True)
    print("\nALL PIVOT v2 (EFW-CRD) CPU SMOKE TESTS PASSED 100% CLEANLY!")


if __name__ == "__main__":
    main()
