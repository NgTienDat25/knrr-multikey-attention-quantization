#!/usr/bin/env python3
"""Generate and validate Probe M1 .ipynb notebooks for Acc B (Qwen-7B) and Acc A (Llama-3.1-8B + Qwen3-8B)."""

from __future__ import annotations

import ast
import json
from pathlib import Path

OUT_DIR = Path(r"D:\anti\PF_SCD_AI_HANDOFF\07_knrr_overnight\notebooks")

CELL_0_BOOTSTRAP = r'''# Cell 0: Kaggle 2xT4 Bootstrap, Qwen3 Support Check & Read-Only Code Unpack
import os, sys, glob, tarfile, shutil, subprocess, importlib.util, time, gc
from pathlib import Path

print("=== GPU Topology ===")
subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv"], check=False)

# Ensure transformers >= 4.51.3 BEFORE importing transformers so Qwen3 (q_norm/k_norm) is supported
if importlib.util.find_spec("transformers.models.qwen3") is None:
    print("[bootstrap] Upgrading transformers>=4.51.3 for Qwen3 QK-RMSNorm support...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=4.51.3", "accelerate>=1.2.0"])

# Locate & unpack read-only pf_scd_exp bundle into /kaggle/temp/pf_scd_exp
TEMP_ROOT = Path("/kaggle/temp") if Path("/kaggle/temp").exists() else Path("/tmp")
TEMP_ROOT.mkdir(parents=True, exist_ok=True)
CODE_DST = TEMP_ROOT / "pf_scd_exp"
if CODE_DST.exists():
    shutil.rmtree(CODE_DST)
CODE_DST.mkdir(parents=True, exist_ok=True)

tar_hits = list(Path("/kaggle/input").rglob("pf_scd_exp.tar.gz")) if Path("/kaggle/input").exists() else []
init_hits = [p.parent.parent for p in Path("/kaggle/input").rglob("pf_scd/__init__.py")] if Path("/kaggle/input").exists() else []

if tar_hits:
    with tarfile.open(tar_hits[0], "r:gz") as tf:
        tf.extractall(CODE_DST)
    print(f"[bootstrap] Extracted {tar_hits[0]} -> {CODE_DST}")
elif init_hits:
    shutil.copytree(init_hits[0], CODE_DST, dirs_exist_ok=True)
    print(f"[bootstrap] Copied auto-extracted {init_hits[0]} -> {CODE_DST}")
else:
    local_fb = Path(r"D:\anti\PF_SCD_AI_HANDOFF\02_code\pf_scd_exp")
    if local_fb.exists():
        CODE_DST = local_fb
        print(f"[bootstrap] Using local fallback {CODE_DST}")
    else:
        raise FileNotFoundError("Could not locate pf_scd_exp in /kaggle/input!")

if str(CODE_DST) not in sys.path:
    sys.path.insert(0, str(CODE_DST))

from pf_scd.config import configure_kaggle_env
env_info = configure_kaggle_env(TEMP_ROOT / "knrr_cache")
WORK_OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else (TEMP_ROOT / "knrr_working")
WORK_OUT.mkdir(parents=True, exist_ok=True)

import transformers, torch
print(f"[bootstrap] PyTorch={torch.__version__} | Transformers={transformers.__version__} | GPUs={torch.cuda.device_count()}")
'''

CELL_1_ENGINE = r'''# Cell 1: K-NRR Probe M1 Forensic Engine (Theorems 1, 2, 3, 4 + Exact 4-Term BOS + FKL Scale Audit)
import gc, inspect, json, math, os, random, re, shutil, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from pf_scd.baselines_sota import _rotate_weight_local, run_baseline_quantizer
from pf_scd.compress import (
    _compute_position_embeddings,
    _get_layer_causal_mask,
    _make_causal_mask,
    _run_self_attn_capture_xo,
    make_balanced_2xt4_device_map,
)
from pf_scd.config import PROJ_NAMES, get_model_spec, resolve_text_config
from pf_scd.fisher import _get_backbone, _get_lm_head, get_layer_proj_module
from pf_scd.pf_jrda import build_rotated_damped_hessian, get_proj_rotations_v3
from pf_scd.quant import _cholesky_inv_upper_safe, _unrotate_weight
from pf_scd.quant_v4 import MRTCQConfig, MultiRateTCQ, VALID_RATES_V4, _get_pack_layout, quantize_pack_tcq_ldlq_cd
from pf_scd.rotations import BlockHadaCoreR4, RandomizedOrthogonalR1

# Pre-warm global LUT, pack-layout caches, and PyTorch cuSOLVER/cuBLAS on main thread
MultiRateTCQ.train_gaussian_luts(s_bits=6, seed=42)
for _r in (2.0, 2.5, 3.0, 3.5, 4.0):
    _get_pack_layout(_r)
if torch.cuda.is_available():
    for _gi in range(torch.cuda.device_count()):
        _e = torch.eye(8, device=f"cuda:{_gi}", dtype=torch.float32)
        _ = torch.linalg.cholesky_ex(_e)
        _ = torch.linalg.solve_triangular(_e, _e, upper=True)
    torch.cuda.synchronize()


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def _apply_rope_single(vec: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # vec: [B, H, S, D], cos/sin: [B, S, D] or [1, S, D]
    c = cos.unsqueeze(1).to(vec.dtype)
    s = sin.unsqueeze(1).to(vec.dtype)
    return (vec * c) + (_rotate_half(vec) * s)


def _get_mlp_input_norm(layer: nn.Module) -> nn.Module:
    return getattr(layer, "pre_feedforward_layernorm", layer.post_attention_layernorm)


def _apply_attn_residual(layer: nn.Module, h: torch.Tensor, o_out: torch.Tensor) -> torch.Tensor:
    if hasattr(layer, "pre_feedforward_layernorm"):
        o_out = layer.post_attention_layernorm(o_out)
    return h + o_out


def _apply_mlp_act(layer: nn.Module, gate_out: torch.Tensor) -> torch.Tensor:
    act_fn = getattr(layer.mlp, "act_fn", None)
    return act_fn(gate_out) if callable(act_fn) else F.silu(gate_out)


def _apply_mlp_residual(layer: nn.Module, h_mid: torch.Tensor, dn_out: torch.Tensor) -> torch.Tensor:
    post_ff = getattr(layer, "post_feedforward_layernorm", None)
    if post_ff is not None:
        dn_out = post_ff(dn_out)
    return h_mid + dn_out


def build_calib_tokens(tokenizer: Any, model_fp16: nn.Module, is_lrm: bool, n_seq: int = 64, seq_len: int = 1024, seed: int = 42) -> tuple[torch.Tensor, dict[str, Any]]:
    """Build 64 x 1024 calibration tokens: 50% WikiText-2 + 50% EOS-unlocked on-policy rollouts (fixing 0% EOS bug!)."""
    rng = random.Random(seed)
    try:
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
        full_text = "\n\n".join([t for t in ds["text"] if t and len(t.strip()) > 80][:2500])
    except Exception:
        stream = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        texts = []
        for row in stream:
            t = row.get("text", "")
            if t and len(t) > 200:
                texts.append(t[:4000])
            if len(texts) >= 400:
                break
        full_text = "\n\n".join(texts)
    all_ids = tokenizer.encode(full_text, add_special_tokens=False)

    n_wt = (n_seq * 3) // 4
    n_onpol = n_seq - n_wt
    seqs: list[list[int]] = []
    bos = tokenizer.bos_token_id
    eos = tokenizer.eos_token_id
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (eos if eos is not None else 0)

    for i in range(n_wt):
        off = (i * 1373) % max(1, len(all_ids) - seq_len - 4)
        chunk = ([bos] if bos is not None else []) + all_ids[off : off + seq_len]
        seqs.append(chunk[:seq_len])

    # Generate EOS-unlocked on-policy rollouts (NO min_new_tokens!) to verify clean EOS & </think> closure
    prompts = [
        f"Solve carefully step by step: If {3 + i}x - {7 + (i % 5)} = {20 + 2 * i}, find x and verify your answer."
        if (i % 2 == 0)
        else f"Analyze the key physical mechanism behind phenomenon #{i+1}: explain conservation laws and derive a concise relation."
        for i in range(n_onpol)
    ]
    formatted: list[str] = []
    for pr in prompts:
        if getattr(tokenizer, "chat_template", None):
            try:
                kwargs = {"tokenize": False, "add_generation_prompt": True}
                sig = inspect.signature(tokenizer.apply_chat_template)
                if "enable_thinking" in sig.parameters:
                    kwargs["enable_thinking"] = bool(is_lrm)
                formatted.append(tokenizer.apply_chat_template([{"role": "user", "content": pr}], **kwargs))
                continue
            except Exception:
                pass
        formatted.append(pr + "\nAnswer:")

    hooks = shard_model_2gpu(model_fp16)
    dev0 = next(_get_backbone(model_fp16).embed_tokens.parameters()).device

    eos_hits = 0
    think_close_hits = 0
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    bs = 8
    try:
        for b0 in range(0, n_onpol, bs):
            batch_txt = formatted[b0 : b0 + bs]
            enc = tokenizer(batch_txt, return_tensors="pt", padding=True, truncation=True, max_length=256).to(dev0)
            with torch.no_grad():
                gen = model_fp16.generate(
                    **enc,
                    max_new_tokens=seq_len - int(enc["input_ids"].shape[1]),
                    do_sample=True,
                    temperature=0.6 if is_lrm else 0.7,
                    top_p=0.95,
                    pad_token_id=pad,
                    eos_token_id=eos,
                )
            for r_i in range(gen.shape[0]):
                row_ids = [int(t) for t in gen[r_i].detach().cpu().tolist() if int(t) != pad]
                if eos is not None and eos in row_ids[enc["input_ids"].shape[1]:]:
                    eos_hits += 1
                txt_out = tokenizer.decode(row_ids, skip_special_tokens=False)
                if "</think>" in txt_out:
                    think_close_hits += 1
                if len(row_ids) < seq_len:
                    off = ((b0 + r_i + 17) * 997) % max(1, len(all_ids) - seq_len)
                    row_ids = row_ids + all_ids[off : off + (seq_len - len(row_ids))]
                seqs.append(row_ids[:seq_len])
    finally:
        unshard_model_to_cpu(model_fp16, hooks)

    calib_stats = {
        "n_seq": n_seq,
        "seq_len": seq_len,
        "n_onpolicy": n_onpol,
        "onpolicy_eos_count": eos_hits,
        "onpolicy_eos_rate": round(eos_hits / max(1, n_onpol), 4),
        "onpolicy_think_closed_count": think_close_hits,
        "onpolicy_think_closed_rate": round(think_close_hits / max(1, n_onpol), 4),
    }
    print(f"[calib] Built {n_seq}x{seq_len} calib tokens | EOS={eos_hits}/{n_onpol} ({calib_stats['onpolicy_eos_rate']*100:.1f}%) | </think>={think_close_hits}/{n_onpol}")
    return torch.tensor(seqs, dtype=torch.long), calib_stats


def build_ruler_m1_passages(tokenizer: Any, context_len: int = 4096, n_single: int = 12, n_multi: int = 12, seed: int = 42) -> list[dict[str, Any]]:
    """Build exact T=4096 RULER-NIAH K=1 (single needle) and K=4 (4-key aggregation) passages with exact needle token spans."""
    rng = random.Random(seed)
    filler_sents = [
        "The steady progression of astronomical observation refined celestial mechanics across centuries.",
        "Oceanic currents redistribute thermal energy between equatorial waters and polar latitudes.",
        "Modern microprocessor pipelines balance speculative execution against cache coherency traffic.",
        "Alpine glaciers respond sensitively to seasonal precipitation and summer albedo feedback.",
        "Classical thermodynamics connects macroscopic entropy changes to microscopic phase volume.",
        "Botanical taxonomy classifies vascular plants according to seed morphology and venation.",
        "Acoustic resonance within wooden chambers shapes the harmonic overtones of string instruments.",
        "Geological strata preserve geomagnetic reversals inside iron-rich volcanic minerals.",
    ]
    bos_id = tokenizer.bos_token_id
    passages: list[dict[str, Any]] = []

    # 1. K=1 Single-Needle Passages
    for idx in range(n_single):
        code = str(rng.randint(1000000, 9999999))
        key_tag = f"vault-{rng.randint(100, 999)}"
        depth = 0.10 + 0.80 * (idx / max(1, n_single - 1))
        needle_str = f" [CRITICAL RECORD: The secret passkey for {key_tag} is {code}.] "
        question_str = f"\n\nQuestion: What is the secret passkey for {key_tag}? Reply with ONLY the 7-digit number.\nAnswer: The secret passkey for {key_tag} is"

        # Build exact token budget
        q_ids = tokenizer.encode(question_str, add_special_tokens=False)
        n_ids = tokenizer.encode(needle_str, add_special_tokens=False)
        code_ids = tokenizer.encode(" " + code, add_special_tokens=False)
        if not code_ids:
            code_ids = tokenizer.encode(code, add_special_tokens=False)

        prefix_lead = ([bos_id] if bos_id is not None else []) + tokenizer.encode(
            "Read the technical notes below carefully and memorize any critical passkey records.\n\n",
            add_special_tokens=False,
        )
        budget_filler = context_len - len(prefix_lead) - len(n_ids) - len(q_ids)
        pre_budget = max(16, int(round(depth * budget_filler)))
        post_budget = max(16, budget_filler - pre_budget)

        def _make_filler_ids(target_len: int, salt: int) -> list[int]:
            lrng = random.Random(seed * 1000 + idx * 31 + salt)
            buf: list[int] = []
            while len(buf) < target_len + 32:
                s = " " + filler_sents[lrng.randrange(len(filler_sents))]
                buf.extend(tokenizer.encode(s, add_special_tokens=False))
            return buf[:target_len]

        pre_ids = _make_filler_ids(pre_budget, 1)
        post_ids = _make_filler_ids(post_budget, 2)
        full_ids = (prefix_lead + pre_ids + n_ids + post_ids + q_ids)[:context_len]
        needle_start = len(prefix_lead) + len(pre_ids)
        needle_end = needle_start + len(n_ids)

        passages.append({
            "id": f"k1_{idx:02d}",
            "K": 1,
            "input_ids": full_ids,
            "needle_spans": [(needle_start, needle_end)],
            "gold_codes": [code],
            "depth": round(depth, 3),
        })

    # 2. K=4 Multi-Key Aggregation Passages
    depths_k4 = (0.14, 0.38, 0.62, 0.86)
    labels_k4 = ("Alpha", "Bravo", "Charlie", "Delta")
    for idx in range(n_multi):
        codes = [str(rng.randint(1000, 9999)) for _ in range(4)]
        needle_strs = [f" [FACT {lab}: The code for {lab} is {c}.] " for lab, c in zip(labels_k4, codes)]
        n_ids_list = [tokenizer.encode(ns, add_special_tokens=False) for ns in needle_strs]
        question_str = (
            "\n\nQuestion: Give the four 4-digit codes for Alpha, Bravo, Charlie, and Delta separated by commas.\n"
            "Answer: The four codes for Alpha, Bravo, Charlie, and Delta are"
        )
        q_ids = tokenizer.encode(question_str, add_special_tokens=False)
        prefix_lead = ([bos_id] if bos_id is not None else []) + tokenizer.encode(
            "Read the log entries below and remember all four station codes (Alpha, Bravo, Charlie, Delta).\n\n",
            add_special_tokens=False,
        )
        budget_filler = context_len - len(prefix_lead) - sum(len(x) for x in n_ids_list) - len(q_ids)
        seg_fracs = [depths_k4[0], depths_k4[1] - depths_k4[0], depths_k4[2] - depths_k4[1], depths_k4[3] - depths_k4[2], 1.0 - depths_k4[3]]
        seg_lens = [max(12, int(round(f * budget_filler))) for f in seg_fracs]
        # Adjust last segment to hit exact context_len
        diff = budget_filler - sum(seg_lens)
        seg_lens[-1] = max(8, seg_lens[-1] + diff)

        def _make_seg(tlen: int, salt: int) -> list[int]:
            lrng = random.Random(seed * 5000 + idx * 73 + salt)
            buf: list[int] = []
            while len(buf) < tlen + 32:
                buf.extend(tokenizer.encode(" " + filler_sents[lrng.randrange(len(filler_sents))], add_special_tokens=False))
            return buf[:tlen]

        cur = list(prefix_lead)
        spans: list[tuple[int, int]] = []
        for m in range(4):
            cur.extend(_make_seg(seg_lens[m], m + 1))
            s0 = len(cur)
            cur.extend(n_ids_list[m])
            spans.append((s0, len(cur)))
        cur.extend(_make_seg(seg_lens[4], 9))
        cur.extend(q_ids)
        full_ids = cur[:context_len]

        passages.append({
            "id": f"k4_{idx:02d}",
            "K": 4,
            "input_ids": full_ids,
            "needle_spans": spans,
            "gold_codes": codes,
            "depth": 0.50,
        })

    print(f"[ruler] Built {len(passages)} exact T={context_len} passages ({n_single} K=1 + {n_multi} K=4)")
    return passages


@torch.no_grad()
def _build_padded_cinv_once(sig_f32: torch.Tensor, r_in: Any, t_blk: int = 32, inplace_sigma: bool = False) -> torch.Tensor:
    h_rot = build_rotated_damped_hessian(sig_f32, r_in, gptq_damp=0.10, inplace_sigma=inplace_sigma)
    d_in = int(h_rot.shape[0])
    padded_d_in = int(t_blk) * math.ceil(d_in / int(t_blk))
    if padded_d_in == d_in:
        return _cholesky_inv_upper_safe(h_rot, consume_h=True)
    h_pad = torch.eye(padded_d_in, device=h_rot.device, dtype=torch.float32)
    h_pad[:d_in, :d_in] = h_rot
    del h_rot
    return _cholesky_inv_upper_safe(h_pad, consume_h=True)


@torch.no_grad()
def _qtip_from_shared_cinv(
    w_rot: torch.Tensor,
    c_inv_padded: torch.Tensor,
    target_bpw: float,
    r_out: Any,
    r_in: Any,
    cfg: MRTCQConfig,
    luts: dict[int, torch.Tensor],
) -> tuple[torch.Tensor, int, float]:
    d_out, d_in = int(w_rot.shape[0]), int(w_rot.shape[1])
    padded_d_in = 32 * math.ceil(d_in / 32)
    scale_bytes = 2 * d_out
    eff_target = (float(target_bpw) * d_out * d_in - 8.0 * scale_bytes) / float(d_out * padded_d_in)
    best_uniform = min(VALID_RATES_V4, key=lambda r: abs(r - eff_target))
    uniform_bytes = int(d_out * (padded_d_in // 32) * round(4 * best_uniform) + scale_bytes)
    uniform_bpw = 8.0 * float(uniform_bytes) / float(d_out * d_in)

    if abs(uniform_bpw - target_bpw) <= 0.008 or eff_target <= 2.0 or eff_target >= 4.0:
        row_rates: float | torch.Tensor = best_uniform
        slice_width = d_out
        slice_rates = (best_uniform,)
        packed_bytes = uniform_bytes
    else:
        r_lo = max([r for r in VALID_RATES_V4 if r <= eff_target], default=2.0)
        r_hi = min([r for r in VALID_RATES_V4 if r >= eff_target], default=4.0)
        if r_lo == r_hi:
            row_rates = r_lo
            slice_width = d_out
            slice_rates = (r_lo,)
            packed_bytes = int(d_out * (padded_d_in // 32) * round(4 * r_lo) + scale_bytes)
        else:
            sel_bytes = math.ceil(3 * d_out / 8)
            adj_bpw = (float(target_bpw) * d_out * d_in - 8.0 * (scale_bytes + sel_bytes)) / float(d_out * padded_d_in)
            frac_hi = max(0.0, min(1.0, (adj_bpw - r_lo) / (r_hi - r_lo)))
            k_hi = int(round(frac_hi * d_out))
            rr = torch.full((d_out,), r_lo, dtype=torch.float32, device=w_rot.device)
            if k_hi > 0:
                idx_hi = torch.linspace(0, d_out - 1, steps=k_hi, device=w_rot.device).round().long()
                rr[idx_hi] = r_hi
            n_hi = int((rr == r_hi).sum().item())
            n_lo = d_out - n_hi
            stream_bytes = (n_hi * round(4 * r_hi) + n_lo * round(4 * r_lo)) * (padded_d_in // 32)
            packed_bytes = int(stream_bytes + scale_bytes + sel_bytes)
            row_rates = rr
            slice_width = 1
            slice_rates = tuple(float(x) for x in rr.tolist())

    _, w_hat_rot = quantize_pack_tcq_ldlq_cd(
        w_rot=w_rot,
        h_rot=None,
        c_inv=c_inv_padded,
        row_rates=row_rates,
        cfg=cfg,
        luts=luts,
        cd_iters=0,
        slice_width=slice_width,
        slice_rates=slice_rates,
        skip_pack=True,
        consume_c_inv=False,
    )
    w_hat_unrot = _unrotate_weight(w_hat_rot, r_out, r_in)
    del w_hat_rot
    actual_bpw = 8.0 * float(packed_bytes) / float(d_out * d_in)
    return w_hat_unrot, packed_bytes, actual_bpw


@torch.no_grad()
def quantize_dual_rate_qtip_and_measure_defect(
    model_fp16: nn.Module,
    spec: Any,
    calib_ids: torch.Tensor,
    ckpt_dir_25: Path,
    ckpt_dir_20: Path,
    s_bits: int = 6,
    seed: int = 42,
) -> dict[str, Any]:
    """100% single-threaded shared-c_inv QTIP (only 4 Choleskys/layer instead of 14!) for 2.50 & 2.00 bpw."""
    t0 = time.time()
    ckpt_dir_25.mkdir(parents=True, exist_ok=True)
    ckpt_dir_20.mkdir(parents=True, exist_ok=True)

    backbone = _get_backbone(model_fp16)
    num_layers = len(backbone.layers)
    first_p = next(model_fp16.parameters())
    model_dtype = first_p.dtype if first_p.is_floating_point() else torch.float16

    r1 = RandomizedOrthogonalR1(dim=spec.hidden_size, seed=101)
    r4 = RandomizedOrthogonalR1(dim=spec.intermediate_size, seed=202, max_hadamard_block=spec.r4_block_size)
    cfg_tcq = MRTCQConfig(s_bits=int(s_bits), t_blk=32, lut_seed=int(seed), cd_iters=0, gy_cd_iters=0)
    luts_tcq = MultiRateTCQ.train_gaussian_luts(s_bits=int(s_bits), seed=int(seed))

    n_seq, seq_len = int(calib_ids.shape[0]), int(calib_ids.shape[1])
    d_model = int(spec.hidden_size)
    n_q = int(spec.num_attention_heads)
    n_kv = int(spec.num_key_value_heads)
    d_h = int(spec.resolved_head_dim)

    dev0 = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    bs = 4

    backbone.embed_tokens.to(dev0)
    h_clean = torch.cat(
        [backbone.embed_tokens(calib_ids[b0 : b0 + bs].to(dev0)).detach().to("cpu", model_dtype) for b0 in range(0, n_seq, bs)],
        dim=0,
    )
    backbone.embed_tokens.to("cpu")

    pos_ids = torch.arange(seq_len, dtype=torch.long, device=dev0).unsqueeze(0)
    c_mask = _make_causal_mask(seq_len, device=dev0, dtype=model_dtype)
    text_cfg = resolve_text_config(getattr(model_fp16, "config", None))
    sw_val = getattr(text_cfg, "sliding_window", None)
    s_mask = _make_causal_mask(seq_len, device=dev0, dtype=model_dtype, sliding_window=int(sw_val)) if (sw_val is not None and int(sw_val) > 0) else None
    if getattr(backbone, "rotary_emb", None) is not None:
        backbone.rotary_emb.to(dev0)
    if getattr(backbone, "rotary_emb_local", None) is not None:
        backbone.rotary_emb_local.to(dev0)

    defect_rows: list[dict[str, Any]] = []
    per_head_qk_defect: dict[str, dict[int, dict[str, Any]]] = {"2.5": {}, "2.0": {}}
    bytes_tot = {"2.5": 0, "2.0": 0}
    params_tot = 0

    def _compute_h_metrics(w_orig_f32: torch.Tensor, w_hat_f32: torch.Tensor, sig_f32: torch.Tensor) -> tuple[float, float]:
        err = w_orig_f32 - w_hat_f32
        wx_sq = float(((w_orig_f32 @ sig_f32) * w_orig_f32).sum().item())
        ex_sq = float(((err @ sig_f32) * err).sum().item())
        ip = float(((w_hat_f32 @ sig_f32) * err).sum().item())
        denom = max(wx_sq, 1e-12)
        return ex_sq / denom, ip / denom

    def _compute_head_h_metrics(w_orig_f32: torch.Tensor, w_hat_f32: torch.Tensor, sig_f32: torch.Tensor, n_heads: int, head_dim: int) -> tuple[list[float], list[float]]:
        err = w_orig_f32 - w_hat_f32
        row_wx = ((w_orig_f32 @ sig_f32) * w_orig_f32).sum(dim=1).reshape(n_heads, head_dim).sum(dim=1)
        row_ex = ((err @ sig_f32) * err).sum(dim=1).reshape(n_heads, head_dim).sum(dim=1)
        row_ip = ((w_hat_f32 @ sig_f32) * err).sum(dim=1).reshape(n_heads, head_dim).sum(dim=1)
        etas = (row_ex / row_wx.clamp_min(1e-12)).detach().cpu().tolist()
        deltas = (row_ip / row_wx.clamp_min(1e-12)).detach().cpu().tolist()
        return [float(x) for x in etas], [float(x) for x in deltas]

    try:
        for l_idx in range(num_layers):
            tl0 = time.time()
            layer = backbone.layers[l_idx]
            layer.to(dev0)
            layer.eval()
            d_q = int(layer.self_attn.o_proj.in_features)
            d_ffn = int(layer.mlp.down_proj.in_features)
            mlp_in_norm = _get_mlp_input_norm(layer)
            layer_mask = _get_layer_causal_mask(backbone, layer, c_mask, s_mask, layer_idx=l_idx)

            sig_qkv = torch.zeros((d_model, d_model), dtype=torch.float32, device=dev0)
            sig_o = torch.zeros((d_q, d_q), dtype=torch.float32, device=dev0)
            sig_mlp = torch.zeros((d_model, d_model), dtype=torch.float32, device=dev0)
            sig_dn = torch.zeros((d_ffn, d_ffn), dtype=torch.float32, device=dev0)
            n_tok = 0
            next_clean: list[torch.Tensor] = []

            for b0 in range(0, n_seq, bs):
                hc = h_clean[b0 : b0 + bs].to(dev0)
                pos_b = pos_ids.expand(hc.shape[0], -1)
                x_n = layer.input_layernorm(hc)
                pe_b = _compute_position_embeddings(backbone, x_n, pos_b, layer=layer, layer_idx=l_idx)
                x_o = _run_self_attn_capture_xo(layer, x_n, pos_b, pe_b, layer_mask)
                h_mid = _apply_attn_residual(layer, hc, layer.self_attn.o_proj(x_o))
                x_m = mlp_in_norm(h_mid)
                h_act = _apply_mlp_act(layer, layer.mlp.gate_proj(x_m)) * layer.mlp.up_proj(x_m)
                h_out = _apply_mlp_residual(layer, h_mid, layer.mlp.down_proj(h_act))
                next_clean.append(h_out.detach().cpu())

                xn0 = x_n.reshape(-1, d_model).to(torch.float32)
                xo0 = x_o.reshape(-1, d_q).to(torch.float32)
                xm0 = x_m.reshape(-1, d_model).to(torch.float32)
                hd0 = h_act.reshape(-1, d_ffn).to(torch.float32)
                sig_qkv.addmm_(xn0.t(), xn0)
                sig_o.addmm_(xo0.t(), xo0)
                sig_mlp.addmm_(xm0.t(), xm0)
                sig_dn.addmm_(hd0.t(), hd0)
                n_tok += int(xn0.shape[0])
                del hc, pos_b, x_n, pe_b, x_o, h_mid, x_m, h_act, h_out, xn0, xo0, xm0, hd0

            h_clean = torch.cat(next_clean, dim=0)
            del next_clean
            inv_tok = 1.0 / float(max(1, n_tok))
            sig_qkv.mul_(inv_tok)
            sig_o.mul_(inv_tok)
            sig_mlp.mul_(inv_tok)
            sig_dn.mul_(inv_tok)
            sig_dn_cpu = sig_dn.cpu()
            del sig_dn
            torch.cuda.empty_cache()

            q25_layer: dict[str, torch.Tensor] = {}
            q20_layer: dict[str, torch.Tensor] = {}
            per_head_qk_defect["2.5"][l_idx] = {}
            per_head_qk_defect["2.0"][l_idx] = {}

            _, r_in_qkv = get_proj_rotations_v3("q_proj", r1=r1, r4=r4, r2_v=None, r2_o=None)
            _, r_in_o = get_proj_rotations_v3("o_proj", r1=r1, r4=r4, r2_v=None, r2_o=None)
            _, r_in_mlp = get_proj_rotations_v3("gate_proj", r1=r1, r4=r4, r2_v=None, r2_o=None)
            cinv_qkv = _build_padded_cinv_once(sig_qkv, r_in_qkv, inplace_sigma=False)
            cinv_o = _build_padded_cinv_once(sig_o, r_in_o, inplace_sigma=False)
            cinv_mlp = _build_padded_cinv_once(sig_mlp, r_in_mlp, inplace_sigma=False)

            for proj in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj"):
                mod = get_layer_proj_module(layer, proj)
                w_orig = mod.weight.detach().to(torch.float32)
                r_out, r_in = get_proj_rotations_v3(proj, r1=r1, r4=r4, r2_v=None, r2_o=None)
                if proj in ("q_proj", "k_proj", "v_proj"):
                    h_src, cinv_use = sig_qkv, cinv_qkv
                elif proj == "o_proj":
                    h_src, cinv_use = sig_o, cinv_o
                else:
                    h_src, cinv_use = sig_mlp, cinv_mlp
                params_tot += int(w_orig.numel())

                w_rot = _rotate_weight_local(w_orig, r_out, r_in)
                w25_f32, pbytes25, abpw25 = _qtip_from_shared_cinv(w_rot, cinv_use, 2.50, r_out, r_in, cfg_tcq, luts_tcq)
                w20_f32, pbytes20, abpw20 = _qtip_from_shared_cinv(w_rot, cinv_use, 2.00, r_out, r_in, cfg_tcq, luts_tcq)
                del w_rot

                eta25, dp25 = _compute_h_metrics(w_orig, w25_f32, h_src)
                eta20, dp20 = _compute_h_metrics(w_orig, w20_f32, h_src)
                defect_rows.append({"layer": l_idx, "proj": proj, "rate": 2.5, "eta_H": eta25, "delta_perp": dp25, "bpw": abpw25})
                defect_rows.append({"layer": l_idx, "proj": proj, "rate": 2.0, "eta_H": eta20, "delta_perp": dp20, "bpw": abpw20})

                if proj == "q_proj":
                    e25, d25 = _compute_head_h_metrics(w_orig, w25_f32, h_src, n_q, d_h)
                    e20, d20 = _compute_head_h_metrics(w_orig, w20_f32, h_src, n_q, d_h)
                    per_head_qk_defect["2.5"][l_idx]["eta_Q"] = e25
                    per_head_qk_defect["2.5"][l_idx]["dp_Q"] = d25
                    per_head_qk_defect["2.0"][l_idx]["eta_Q"] = e20
                    per_head_qk_defect["2.0"][l_idx]["dp_Q"] = d20
                elif proj == "k_proj":
                    e25, d25 = _compute_head_h_metrics(w_orig, w25_f32, h_src, n_kv, d_h)
                    e20, d20 = _compute_head_h_metrics(w_orig, w20_f32, h_src, n_kv, d_h)
                    per_head_qk_defect["2.5"][l_idx]["eta_K"] = e25
                    per_head_qk_defect["2.5"][l_idx]["dp_K"] = d25
                    per_head_qk_defect["2.0"][l_idx]["eta_K"] = e20
                    per_head_qk_defect["2.0"][l_idx]["dp_K"] = d20

                q25_layer[proj] = w25_f32.to("cpu", model_dtype)
                q20_layer[proj] = w20_f32.to("cpu", model_dtype)
                bytes_tot["2.5"] += int(pbytes25)
                bytes_tot["2.0"] += int(pbytes20)
                del w_orig, w25_f32, w20_f32

            del sig_qkv, sig_o, sig_mlp, cinv_qkv, cinv_o, cinv_mlp
            torch.cuda.empty_cache()

            mod_dn = layer.mlp.down_proj
            w_dn_orig = mod_dn.weight.detach().to("cpu", torch.float32)
            params_tot += int(w_dn_orig.numel())
            r_out_d, r_in_d = get_proj_rotations_v3("down_proj", r1=r1, r4=r4, r2_v=None, r2_o=None)
            w_dn_dev0 = w_dn_orig.to(dev0)
            w_rot_dn0 = _rotate_weight_local(w_dn_dev0, r_out_d, r_in_d)
            del w_dn_dev0
            layer.to("cpu")
            torch.cuda.empty_cache()

            sig_dn_gpu0 = sig_dn_cpu.clone() if dev0.type == "cpu" else sig_dn_cpu.to(dev0)
            cinv_dn = _build_padded_cinv_once(sig_dn_gpu0, r_in_d, inplace_sigma=True)
            del sig_dn_gpu0

            wd25, pbytes25_d, abpw25_d = _qtip_from_shared_cinv(w_rot_dn0, cinv_dn, 2.50, r_out_d, r_in_d, cfg_tcq, luts_tcq)
            wd20, pbytes20_d, abpw20_d = _qtip_from_shared_cinv(w_rot_dn0, cinv_dn, 2.00, r_out_d, r_in_d, cfg_tcq, luts_tcq)
            del w_rot_dn0, cinv_dn
            torch.cuda.empty_cache()

            sig_dn_eval = sig_dn_cpu.to(dev0)
            del sig_dn_cpu
            w_dn0 = w_dn_orig.to(dev0)
            eta25_d, dp25_d = _compute_h_metrics(w_dn0, wd25, sig_dn_eval)
            eta20_d, dp20_d = _compute_h_metrics(w_dn0, wd20, sig_dn_eval)
            defect_rows.append({"layer": l_idx, "proj": "down_proj", "rate": 2.5, "eta_H": eta25_d, "delta_perp": dp25_d, "bpw": abpw25_d})
            defect_rows.append({"layer": l_idx, "proj": "down_proj", "rate": 2.0, "eta_H": eta20_d, "delta_perp": dp20_d, "bpw": abpw20_d})

            q25_layer["down_proj"] = wd25.to("cpu", model_dtype)
            q20_layer["down_proj"] = wd20.to("cpu", model_dtype)
            bytes_tot["2.5"] += int(pbytes25_d)
            bytes_tot["2.0"] += int(pbytes20_d)

            torch.save(q25_layer, ckpt_dir_25 / f"layer_{l_idx:02d}.pt")
            torch.save(q20_layer, ckpt_dir_20 / f"layer_{l_idx:02d}.pt")
            del w_dn_orig, w_dn0, wd25, wd20, sig_dn_eval, q25_layer, q20_layer
            torch.cuda.empty_cache()

            if (l_idx % 4 == 0) or (l_idx == num_layers - 1):
                print(f"[qtip] Layer {l_idx:02d}/{num_layers-1} done in {time.time()-tl0:.1f}s | elapsed={time.time()-t0:.1f}s", flush=True)
    finally:
        del h_clean
        gc.collect()
        torch.cuda.empty_cache()

    return {
        "wall_sec": round(time.time() - t0, 1),
        "actual_bpw_25": round(8.0 * bytes_tot["2.5"] / max(1, params_tot), 4),
        "actual_bpw_20": round(8.0 * bytes_tot["2.0"] / max(1, params_tot), 4),
        "defect_rows": defect_rows,
        "per_head_qk_defect": per_head_qk_defect,
    }


def swap_quantized_weights_inplace(model: nn.Module, ckpt_dir: Path) -> None:
    backbone = _get_backbone(model)
    for l_idx, layer in enumerate(backbone.layers):
        payload = torch.load(ckpt_dir / f"layer_{l_idx:02d}.pt", map_location="cpu", weights_only=True)
        for proj, w_cpu in payload.items():
            mod = get_layer_proj_module(layer, proj)
            mod.weight.data.copy_(w_cpu.to(device=mod.weight.device, dtype=mod.weight.dtype))
        del payload


def shard_model_2gpu(model: nn.Module) -> list[Any]:
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if n_gpus >= 2:
        from accelerate import dispatch_model
        dispatch_model(model, device_map=make_balanced_2xt4_device_map(model))
    elif n_gpus == 1:
        model.to("cuda:0")
    return []


def unshard_model_to_cpu(model: nn.Module, hooks: list[Any] | None = None) -> None:
    if hooks:
        for h in hooks:
            h.remove()
    try:
        from accelerate.hooks import remove_hook_from_module
        remove_hook_from_module(model, recurse=True)
    except Exception:
        pass
    model.to("cpu")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@torch.no_grad()
def capture_fp16_reference_and_run_probes(
    model: nn.Module,
    tokenizer: Any,
    spec: Any,
    passages: list[dict[str, Any]],
    fp16_orig_dir: Path,
    ckpt_25: Path,
    ckpt_20: Path,
    per_head_qk_defect: dict[str, Any],
) -> dict[str, Any]:
    """Save clean FP16 layer weights to disk, capture compact FP16 reference probes across 24 T=4096 passages, then compare 2.5b & 2.0b."""
    backbone = _get_backbone(model)
    L = len(backbone.layers)
    n_q = int(spec.num_attention_heads)
    n_kv = int(spec.num_key_value_heads)
    gqa = n_q // n_kv
    d_h = int(spec.resolved_head_dim)
    has_qknorm = hasattr(backbone.layers[0].self_attn, "q_norm") and (backbone.layers[0].self_attn.q_norm is not None)
    has_bias = backbone.layers[0].self_attn.q_proj.bias is not None

    # Save FP16 weights to /kaggle/temp so we can restore anytime with 0 extra CPU RAM
    fp16_orig_dir.mkdir(parents=True, exist_ok=True)
    for li, layer in enumerate(backbone.layers):
        torch.save({p: get_layer_proj_module(layer, p).weight.detach().cpu().clone() for p in PROJ_NAMES}, fp16_orig_dir / f"layer_{li:02d}.pt")

    probe_cache_dir = fp16_orig_dir.parent / "fp16_probe_passages"
    if probe_cache_dir.exists():
        shutil.rmtree(probe_cache_dir)
    probe_cache_dir.mkdir(parents=True, exist_ok=True)

    # Helper to compute exact pre-softmax logits & 4-term decomposition at query position i_q = T - 1
    def _analyze_layer_query(layer: nn.Module, li: int, h_in: torch.Tensor, x_o_cap: torch.Tensor, pos_ids: torch.Tensor, pe: tuple[torch.Tensor, torch.Tensor]) -> dict[str, torch.Tensor]:
        # h_in: [1, T, d]
        dev = h_in.device
        T = int(h_in.shape[1])
        i_q = T - 1
        attn = layer.self_attn
        x_n = layer.input_layernorm(h_in)

        wq = attn.q_proj.weight
        wk = attn.k_proj.weight
        wv = attn.v_proj.weight
        bq = attn.q_proj.bias
        bk = attn.k_proj.bias
        bv = attn.v_proj.bias

        q_wx = F.linear(x_n[:, i_q : i_q + 1, :], wq, None).view(1, 1, n_q, d_h)
        k_wx = F.linear(x_n, wk, None).view(1, T, n_kv, d_h)
        v_full = F.linear(x_n, wv, bv).view(1, T, n_kv, d_h).transpose(1, 2).to(torch.float32)  # [1, n_kv, T, d_h]

        q_full = (q_wx + bq.view(1, 1, n_q, d_h)) if bq is not None else q_wx
        k_full = (k_wx + bk.view(1, 1, n_kv, d_h)) if bk is not None else k_wx

        if has_qknorm:
            q_full = attn.q_norm(q_full)
            k_full = attn.k_norm(k_full)

        q_full = q_full.transpose(1, 2).to(torch.float32)  # [1, n_q, 1, d_h]
        k_full = k_full.transpose(1, 2).to(torch.float32)  # [1, n_kv, T, d_h]

        cos_all, sin_all = pe[0].to(dev, torch.float32), pe[1].to(dev, torch.float32)
        cos_q, sin_q = cos_all[:, i_q : i_q + 1, :], sin_all[:, i_q : i_q + 1, :]

        q_rot = _apply_rope_single(q_full, cos_q, sin_q)  # [1, n_q, 1, d_h]
        k_rot = _apply_rope_single(k_full, cos_all, sin_all)  # [1, n_kv, T, d_h]
        k_rot_rep = k_rot.repeat_interleave(gqa, dim=1)  # [1, n_q, T, d_h]
        v_rep = v_full.repeat_interleave(gqa, dim=1)

        inv_sqrt = 1.0 / math.sqrt(d_h)
        logits_full = torch.matmul(q_rot, k_rot_rep.transpose(-1, -2)).squeeze(2).squeeze(0) * inv_sqrt  # [n_q, T]
        probs = torch.softmax(logits_full, dim=-1)  # causal at i_q = T - 1 covers all 0..T-1!
        o_head = torch.matmul(probs.unsqueeze(1), v_rep.squeeze(0)).squeeze(1)  # [n_q, d_h]
        recon_err = float((o_head.reshape(-1) - x_o_cap[0, i_q].to(torch.float32)).abs().max().item())

        # Centered isotropic key norm on background region [16..T-16]
        k_bg = k_rot.squeeze(0)[:, 16 : T - 16, :]  # [n_kv, T_bg, d_h]
        k_bg_centered = k_bg - k_bg.mean(dim=1, keepdim=True)
        k_bg_rms = k_bg_centered.norm(dim=-1).pow(2).mean(dim=1).sqrt()  # [n_kv]
        q_norm_vec = q_rot.squeeze(0).squeeze(1).norm(dim=-1)  # [n_q]
        sig_iso = (q_norm_vec * k_bg_rms.repeat_interleave(gqa)) / float(d_h)  # [n_q] exact Haar std!

        # 4-term decomposition (exact when has_qknorm is False)
        if not has_qknorm:
            q_wx_r = _apply_rope_single(q_wx.transpose(1, 2).to(torch.float32), cos_q, sin_q)
            k_wx_r = _apply_rope_single(k_wx.transpose(1, 2).to(torch.float32), cos_all, sin_all).repeat_interleave(gqa, dim=1)
            t1 = torch.matmul(q_wx_r, k_wx_r.transpose(-1, -2)).squeeze(2).squeeze(0) * inv_sqrt  # [n_q, T]
            if bq is not None and bk is not None:
                bq_r = _apply_rope_single(bq.view(1, n_q, 1, d_h).to(torch.float32), cos_q, sin_q)
                bk_r = _apply_rope_single(bk.view(1, n_kv, 1, d_h).expand(1, n_kv, T, d_h).to(torch.float32), cos_all, sin_all).repeat_interleave(gqa, dim=1)
                t2 = torch.matmul(bq_r, k_wx_r.transpose(-1, -2)).squeeze(2).squeeze(0) * inv_sqrt
                t3 = torch.matmul(q_wx_r, bk_r.transpose(-1, -2)).squeeze(2).squeeze(0) * inv_sqrt
                t4 = torch.matmul(bq_r, bk_r.transpose(-1, -2)).squeeze(2).squeeze(0) * inv_sqrt
            else:
                z = torch.zeros_like(t1)
                t2, t3, t4 = z, z, z
        else:
            t1 = logits_full
            z = torch.zeros_like(t1)
            t2, t3, t4 = z, z, z

        # Sampled hidden positions for cosine drift & residual norms: BOS (0), mid tokens, late tokens
        sample_pos = torch.tensor([0, 32, 128, 512, 1024, 2048, 3072, 3584, 3840, 3968, 4032, T - 1], device=dev).clamp(0, T - 1)
        h_samp = h_in[0, sample_pos, :].to(torch.float32).detach().cpu()
        h_bos_norm = float(h_in[0, 0, :].to(torch.float32).norm().item())
        h_tok_rms = float(h_in[0, 16:, :].to(torch.float32).norm(dim=-1).pow(2).mean().sqrt().item())

        # Branch outputs at sampled tokens for Theorem 2 verification (VO and MLP)
        vo_samp = F.linear(x_o_cap[0, sample_pos, :], attn.o_proj.weight, attn.o_proj.bias).to(torch.float32).detach().cpu()
        h_mid = _apply_attn_residual(layer, h_in[:, sample_pos, :], vo_samp.to(dev, h_in.dtype).unsqueeze(0))
        xm_s = _get_mlp_input_norm(layer)(h_mid)
        mlp_act = _apply_mlp_act(layer, layer.mlp.gate_proj(xm_s)) * layer.mlp.up_proj(xm_s)
        mlp_samp = layer.mlp.down_proj(mlp_act)[0].to(torch.float32).detach().cpu()

        return {
            "logits": logits_full.detach().cpu().to(torch.float16),  # [n_q, T]
            "t1": t1.detach().cpu().to(torch.float16),
            "t2_bos_ndl_bg": torch.stack([t2[:, 0], t2[:, 16 : T - 16].mean(dim=1)], dim=-1).detach().cpu(),
            "t3_bos_ndl_bg": torch.stack([t3[:, 0], t3[:, 16 : T - 16].mean(dim=1)], dim=-1).detach().cpu(),
            "t4_bos_ndl_bg": torch.stack([t4[:, 0], t4[:, 16 : T - 16].mean(dim=1)], dim=-1).detach().cpu(),
            "t2_full_bos": t2[:, 0].detach().cpu(),
            "t3_full_bos": t3[:, 0].detach().cpu(),
            "t4_full_bos": t4[:, 0].detach().cpu(),
            "v_rep_i": v_rep.squeeze(0).detach().cpu().to(torch.float16),  # only used transiently in memory, NOT saved to disk!
            "o_head": o_head.detach().cpu(),  # [n_q, d_h]
            "sig_iso": sig_iso.detach().cpu(),  # [n_q]
            "h_samp": h_samp,  # [12, d]
            "h_bos_norm": h_bos_norm,
            "h_tok_rms": h_tok_rms,
            "vo_samp": vo_samp,
            "mlp_samp": mlp_samp,
            "recon_err": recon_err,
        }

    def _run_eval_pass(label: str, is_fp16: bool) -> dict[str, Any]:
        hooks = shard_model_2gpu(model)
        dev0 = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        max_recon_err = 0.0

        # Accumulators across passages
        if not is_fp16:
            rho_bos_sum = np.zeros(L, dtype=np.float64)
            rho_tok_sum = np.zeros(L, dtype=np.float64)
            rho_late_sum = np.zeros(L, dtype=np.float64)
            vo_num = np.zeros(L, dtype=np.float64)
            vo_den = np.zeros(L, dtype=np.float64)
            vo_tsq = np.zeros(L, dtype=np.float64)
            vo_err1 = np.zeros(L, dtype=np.float64)
            mlp_num = np.zeros(L, dtype=np.float64)
            mlp_den = np.zeros(L, dtype=np.float64)
            mlp_tsq = np.zeros(L, dtype=np.float64)
            mlp_err1 = np.zeros(L, dtype=np.float64)

            # Per (l, h) accumulators
            c_full_sum = np.zeros((L, n_q), dtype=np.float64)
            c_t1_sum = np.zeros((L, n_q), dtype=np.float64)
            snr_q_k1 = np.zeros((L, n_q), dtype=np.float64)
            snr_fp_k1 = np.zeros((L, n_q), dtype=np.float64)
            kap_k1 = np.zeros((L, n_q), dtype=np.float64)
            ndl_mass_fp_k1 = np.zeros((L, n_q), dtype=np.float64)
            ndl_mass_q_k1 = np.zeros((L, n_q), dtype=np.float64)
            bos_mass_fp = np.zeros((L, n_q), dtype=np.float64)
            bos_mass_q = np.zeros((L, n_q), dtype=np.float64)
            ndl_var_k1_vals = [[[] for _ in range(n_q)] for _ in range(L)]
            bg_var_k1_sum = np.zeros((L, n_q), dtype=np.float64)

            # 4-term BOS & needle sums
            bos_terms_fp = np.zeros((L, n_q, 4), dtype=np.float64)
            bos_terms_q = np.zeros((L, n_q, 4), dtype=np.float64)

            # Multi-key gamma curve accumulator: grid of 25 gammas in [0.35, 4.0]
            gammas = np.linspace(0.35, 4.0, 30)
            mse_gamma_k1 = np.zeros((L, n_q, len(gammas)), dtype=np.float64)
            mse_gamma_k4 = np.zeros((L, n_q, len(gammas)), dtype=np.float64)
            ndl_mass_fp_k4 = np.zeros((L, n_q), dtype=np.float64)
            keff_fp_k4 = np.zeros((L, n_q), dtype=np.float64)
        else:
            norm_bos_sum = np.zeros(L, dtype=np.float64)
            norm_tok_sum = np.zeros(L, dtype=np.float64)

        k1_hits = 0
        k1_tot = 0
        k4_recall_sum = 0.0
        k4_tot = 0

        try:
            for p_idx, p in enumerate(passages):
                ids_t = torch.tensor([p["input_ids"]], dtype=torch.long, device=dev0)
                T = int(ids_t.shape[1])
                pos_ids = torch.arange(T, dtype=torch.long, device=dev0).unsqueeze(0)

                # Attach transient layer capture hooks for this single passage
                layer_caps: dict[int, dict[str, Any]] = {}
                p_hooks = []

                def _make_l_pre(li_local):
                    def _l_pre(mod, args, kwargs):
                        h_val = args[0] if len(args) > 0 else kwargs.get("hidden_states")
                        layer_caps[li_local] = {"h_in": h_val.detach().cpu()}
                    return _l_pre

                def _make_o_pre(li_local):
                    def _o_pre(mod, args, kwargs):
                        x_val = args[0] if len(args) > 0 else kwargs.get("hidden_states")
                        layer_caps[li_local]["x_o"] = x_val.detach().cpu()
                    return _o_pre

                for li in range(L):
                    p_hooks.append(backbone.layers[li].register_forward_pre_hook(_make_l_pre(li), with_kwargs=True))
                    p_hooks.append(backbone.layers[li].self_attn.o_proj.register_forward_pre_hook(_make_o_pre(li), with_kwargs=True))

                try:
                    out = model(input_ids=ids_t, use_cache=False)
                finally:
                    for ph in p_hooks:
                        ph.remove()

                # Analyze layer-by-layer and immediately free activations
                fp_pack_path = probe_cache_dir / f"p_{p_idx:02d}.pt"
                if is_fp16:
                    to_save: dict[int, dict[str, Any]] = {}
                else:
                    fp_ref = torch.load(fp_pack_path, map_location="cpu", weights_only=True)

                spans = p["needle_spans"]
                ndl_idx_set = set()
                for s0, s1 in spans:
                    for j in range(s0, min(T - 8, s1)):
                        ndl_idx_set.add(j)
                bg_mask = np.ones(T, dtype=bool)
                bg_mask[:16] = False
                bg_mask[T - 16 :] = False
                for j in ndl_idx_set:
                    bg_mask[j] = False
                non_bos_mask = np.ones(T, dtype=bool)
                non_bos_mask[0] = False
                non_bos_mask[T - 8 :] = False

                rot_mod = getattr(backbone, "rotary_emb", None)
                rot_bufs = list(rot_mod.buffers()) if rot_mod is not None else []
                rot_dev = rot_bufs[0].device if rot_bufs else dev0

                for li in range(L):
                    layer = backbone.layers[li]
                    layer_dev = next(layer.parameters()).device
                    h_in = layer_caps[li]["h_in"].to(layer_dev)
                    x_o = layer_caps[li]["x_o"].to(layer_dev)
                    pe = _compute_position_embeddings(backbone, h_in.to(rot_dev), pos_ids.to(rot_dev), layer=layer, layer_idx=li)
                    info = _analyze_layer_query(layer, li, h_in, x_o, pos_ids.to(layer_dev), pe)
                    max_recon_err = max(max_recon_err, info["recon_err"])

                    if is_fp16:
                        norm_bos_sum[li] += info["h_bos_norm"]
                        norm_tok_sum[li] += info["h_tok_rms"]
                        del info["v_rep_i"]
                        to_save[li] = info
                    else:
                        ref_l = fp_ref[li]
                        # 1. Cosine drift (BOS vs mid vs late)
                        h_fp = ref_l["h_samp"].numpy()
                        h_q = info["h_samp"].numpy()
                        cos_vec = np.sum(h_fp * h_q, axis=-1) / np.maximum(1e-12, np.linalg.norm(h_fp, axis=-1) * np.linalg.norm(h_q, axis=-1))
                        rho_bos_sum[li] += float(cos_vec[0])
                        rho_tok_sum[li] += float(np.mean(cos_vec[1:]))
                        rho_late_sum[li] += float(np.mean(cos_vec[-4:]))

                        # 2. Branch multipliers (VO & SwiGLU MLP, excluding BOS index 0)
                        vo_t, vo_h = ref_l["vo_samp"][1:].numpy(), info["vo_samp"][1:].numpy()
                        vo_num[li] += float(np.sum(vo_t * vo_h))
                        vo_den[li] += float(np.sum(vo_h * vo_h))
                        vo_tsq[li] += float(np.sum(vo_t * vo_t))
                        vo_err1[li] += float(np.sum((vo_t - vo_h) ** 2))

                        ml_t, ml_h = ref_l["mlp_samp"][1:].numpy(), info["mlp_samp"][1:].numpy()
                        mlp_num[li] += float(np.sum(ml_t * ml_h))
                        mlp_den[li] += float(np.sum(ml_h * ml_h))
                        mlp_tsq[li] += float(np.sum(ml_t * ml_t))
                        mlp_err1[li] += float(np.sum((ml_t - ml_h) ** 2))

                        # 3. Logit slopes, kappa, REM SNR, 4-term BOS, and Multi-Key Gamma curves
                        a_fp = ref_l["logits"].to(torch.float32).numpy()  # [n_q, T]
                        a_q = info["logits"].to(torch.float32).numpy()
                        t1_fp = ref_l["t1"].to(torch.float32).numpy()
                        t1_q = info["t1"].to(torch.float32).numpy()

                        a_fp_nb = a_fp[:, non_bos_mask]
                        a_q_nb = a_q[:, non_bos_mask]
                        cov_full = np.mean((a_fp_nb - a_fp_nb.mean(axis=1, keepdims=True)) * (a_q_nb - a_q_nb.mean(axis=1, keepdims=True)), axis=1)
                        var_full = np.maximum(1e-12, np.var(a_fp_nb, axis=1))
                        c_full_sum[li] += cov_full / var_full

                        t1_fp_nb = t1_fp[:, non_bos_mask]
                        t1_q_nb = t1_q[:, non_bos_mask]
                        cov_t1 = np.mean((t1_fp_nb - t1_fp_nb.mean(axis=1, keepdims=True)) * (t1_q_nb - t1_q_nb.mean(axis=1, keepdims=True)), axis=1)
                        var_t1 = np.maximum(1e-12, np.var(t1_fp_nb, axis=1))
                        c_t1_sum[li] += cov_t1 / var_t1

                        # Softmax probabilities
                        p_fp = np.exp(a_fp - a_fp.max(axis=1, keepdims=True))
                        p_fp /= p_fp.sum(axis=1, keepdims=True)
                        p_q = np.exp(a_q - a_q.max(axis=1, keepdims=True))
                        p_q /= p_q.sum(axis=1, keepdims=True)

                        bos_mass_fp[li] += p_fp[:, 0]
                        bos_mass_q[li] += p_q[:, 0]

                        bos_terms_fp[li, :, 0] += t1_fp[:, 0]
                        bos_terms_fp[li, :, 1] += ref_l["t2_full_bos"].numpy()
                        bos_terms_fp[li, :, 2] += ref_l["t3_full_bos"].numpy()
                        bos_terms_fp[li, :, 3] += ref_l["t4_full_bos"].numpy()

                        bos_terms_q[li, :, 0] += t1_q[:, 0]
                        bos_terms_q[li, :, 1] += info["t2_full_bos"].numpy()
                        bos_terms_q[li, :, 2] += info["t3_full_bos"].numpy()
                        bos_terms_q[li, :, 3] += info["t4_full_bos"].numpy()

                        # Gamma sweep on head output MSE ||o_hat(gamma) - o_fp16||^2 (keeping BOS unscaled cleanly via centered non-BOS or bias-decoupled T1)
                        v_np = info["v_rep_i"].to(torch.float32)  # [n_q, T, d_h]
                        o_fp_t = ref_l["o_head"].to(torch.float32)  # [n_q, d_h]
                        a_q_t = info["logits"].to(torch.float32)  # [n_q, T]
                        # Evaluate pure head inverse-temperature scaling gamma * a_q_t on head output MSE vs FP16
                        g_t = torch.tensor(gammas, dtype=torch.float32)  # [G]
                        scaled_logits = a_q_t.unsqueeze(1) * g_t.view(1, -1, 1)  # [n_q, G, T]
                        scaled_probs = torch.softmax(scaled_logits, dim=-1)  # [n_q, G, T]
                        o_gam = torch.matmul(scaled_probs, v_np)  # [n_q, G, d_h]
                        mse_g = (o_gam - o_fp_t.unsqueeze(1)).pow(2).sum(dim=-1).numpy()  # [n_q, G]

                        if p["K"] == 1:
                            s0, s1 = spans[0]
                            ndl_fp_mass = p_fp[:, s0:s1].sum(axis=1)
                            ndl_q_mass = p_q[:, s0:s1].sum(axis=1)
                            ndl_mass_fp_k1[li] += ndl_fp_mass
                            ndl_mass_q_k1[li] += ndl_q_mass

                            # Peak needle index per head in FP16
                            best_j = s0 + np.argmax(a_fp[:, s0:s1], axis=1)
                            a_ndl_fp = a_fp[np.arange(n_q), best_j]
                            a_ndl_q = a_q[np.arange(n_q), best_j]

                            bg_fp = a_fp[:, bg_mask]
                            bg_q = a_q[:, bg_mask]
                            mu_bg_fp, sig_bg_fp = bg_fp.mean(axis=1), np.maximum(1e-6, bg_fp.std(axis=1))
                            mu_bg_q, sig_tot_q = bg_q.mean(axis=1), np.maximum(1e-6, bg_q.std(axis=1))
                            sig_iso_fp = np.maximum(1e-6, ref_l["sig_iso"].numpy())

                            kap_k1[li] += sig_bg_fp / sig_iso_fp
                            snr_fp_k1[li] += (a_ndl_fp - mu_bg_fp) / sig_bg_fp
                            snr_q_k1[li] += (a_ndl_q - mu_bg_q) / sig_tot_q
                            bg_var_k1_sum[li] += sig_tot_q ** 2
                            for hh in range(n_q):
                                ndl_var_k1_vals[li][hh].append(float(a_ndl_q[hh] - a_ndl_fp[hh]))
                            mse_gamma_k1[li] += mse_g
                        else:
                            masses_4 = np.stack([p_fp[:, s0:s1].sum(axis=1) for (s0, s1) in spans], axis=-1)  # [n_q, 4]
                            tot_m4 = masses_4.sum(axis=1)
                            ndl_mass_fp_k4[li] += tot_m4
                            keff_fp_k4[li] += (tot_m4 ** 2) / np.maximum(1e-9, (masses_4 ** 2).sum(axis=1))
                            mse_gamma_k4[li] += mse_g

                    del h_in, x_o, info
                layer_caps.clear()
                if is_fp16:
                    torch.save(to_save, fp_pack_path)
                    del to_save
                else:
                    del fp_ref

                # Also run short greedy decode (28 tokens) from out.logits / model.generate to log exact RULER K=1 & K=4 accuracy!
                gen_out = model.generate(
                    input_ids=ids_t,
                    max_new_tokens=28,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
                )
                ans_txt = tokenizer.decode(gen_out[0, T:], skip_special_tokens=True)
                if p["K"] == 1:
                    k1_tot += 1
                    if p["gold_codes"][0] in ans_txt:
                        k1_hits += 1
                else:
                    k4_tot += 1
                    k4_recall_sum += sum(1.0 for c in p["gold_codes"] if c in ans_txt) / 4.0
                del ids_t, out, gen_out
        finally:
            unshard_model_to_cpu(model, hooks)

        n_p = len(passages)
        n_k1 = max(1, k1_tot)
        n_k4 = max(1, k4_tot)
        base_res = {
            "label": label,
            "max_attn_recon_err": round(max_recon_err, 6),
            "ruler_4k_k1_acc": round(k1_hits / n_k1, 4),
            "ruler_4k_k4_recall": round(k4_recall_sum / n_k4, 4),
        }
        if is_fp16:
            base_res["norm_bos_by_layer"] = (norm_bos_sum / n_p).tolist()
            base_res["norm_tok_by_layer"] = (norm_tok_sum / n_p).tolist()
            return base_res

        # Summarize Theorem 1, 2, 3, 4 diagnostics for this quantized checkpoint
        rho_bos = rho_bos_sum / n_p
        rho_tok = rho_tok_sum / n_p
        rho_late = rho_late_sum / n_p

        lam_vo_emp = vo_num / np.maximum(1e-12, vo_den)
        beta_ohb_vo = np.sqrt(vo_tsq / np.maximum(1e-12, vo_den))
        mse_vo_opt = np.maximum(1e-12, vo_tsq - (vo_num ** 2) / np.maximum(1e-12, vo_den))
        mse_vo_ohb = vo_tsq - 2.0 * beta_ohb_vo * vo_num + (beta_ohb_vo ** 2) * vo_den
        ohb_vo_penalty_pct = (mse_vo_ohb / mse_vo_opt - 1.0) * 100.0

        lam_mlp_emp = mlp_num / np.maximum(1e-12, mlp_den)
        beta_ohb_mlp = np.sqrt(mlp_tsq / np.maximum(1e-12, mlp_den))
        mse_mlp_opt = np.maximum(1e-12, mlp_tsq - (mlp_num ** 2) / np.maximum(1e-12, mlp_den))
        mse_mlp_ohb = mlp_tsq - 2.0 * beta_ohb_mlp * mlp_num + (beta_ohb_mlp ** 2) * mlp_den
        ohb_mlp_penalty_pct = (mse_mlp_ohb / mse_mlp_opt - 1.0) * 100.0

        c_full = c_full_sum / n_p
        c_t1 = c_t1_sum / n_p
        kap_mat = kap_k1 / n_k1
        snr_fp_mat = snr_fp_k1 / n_k1
        snr_q_mat = snr_q_k1 / n_k1
        ndl_m_fp = ndl_mass_fp_k1 / n_k1
        ndl_m_q = ndl_mass_q_k1 / n_k1
        bos_fp = bos_mass_fp / n_p
        bos_q = bos_mass_q / n_p

        # Theoretical slope c_pred per (l, h)
        rate_key = "2.5" if "25" in label or "2.5" in label else "2.0"
        c_pred = np.zeros((L, n_q), dtype=np.float64)
        for li in range(L):
            eq = np.array(per_head_qk_defect[rate_key][li]["eta_Q"])
            dq = np.array(per_head_qk_defect[rate_key][li]["dp_Q"])
            ek = np.repeat(np.array(per_head_qk_defect[rate_key][li]["eta_K"]), gqa)
            dk = np.repeat(np.array(per_head_qk_defect[rate_key][li]["dp_K"]), gqa)
            if has_qknorm:
                c_pred[li] = rho_late[li] * rho_tok[li] * np.sqrt(np.maximum(0.0, (1.0 - eq) * (1.0 - ek)))
            else:
                c_pred[li] = rho_late[li] * rho_tok[li] * (1.0 - eq - dq) * (1.0 - ek - dk)

        # Retrieval heads (top-20 by FP16 needle mass on K=1, plus threshold >= 0.15) vs bulk soft heads (< 0.02)
        l_min = min(4, max(1, L // 4))
        flat_m = ndl_m_fp.reshape(-1)
        top_k_ret = min(20, max(1, flat_m.size // 4))
        top20_idx = np.argsort(flat_m)[-top_k_ret:]
        ret_mask = np.zeros_like(flat_m, dtype=bool)
        ret_mask[top20_idx] = True
        ret_mask |= (flat_m >= 0.15)
        ret_mask_2d = ret_mask.reshape(L, n_q)
        soft_mask_2d = (ndl_m_fp < 0.02) & (np.arange(L)[:, None] >= l_min)
        if not soft_mask_2d.any():
            soft_mask_2d = ~ret_mask_2d
        if not soft_mask_2d.any():
            soft_mask_2d = np.ones((L, n_q), dtype=bool)

        # Multi-key K=4 retrieval heads (top-20 by K=4 total needle mass with K_eff >= 1.8)
        ndl_m4_fp = ndl_mass_fp_k4 / n_k4
        keff_m4 = keff_fp_k4 / n_k4
        cand_k4 = (ndl_m4_fp >= 0.12) & (keff_m4 >= 1.6)
        if cand_k4.sum() < min(10, flat_m.size // 2):
            flat_score4 = (ndl_m4_fp * np.minimum(keff_m4, 4.0)).reshape(-1)
            cand_k4 = np.zeros_like(flat_score4, dtype=bool)
            cand_k4[np.argsort(flat_score4)[-min(15, max(1, flat_m.size // 4)):]] = True
            cand_k4 = cand_k4.reshape(L, n_q)

        g_opt_k1 = gammas[np.argmin(mse_gamma_k1, axis=-1)]
        g_opt_k4 = gammas[np.argmin(mse_gamma_k4, axis=-1)]

        # Needle vs background noise std ratio on K=1 retrieval heads
        sig_ndl_ratios = []
        for li in range(L):
            for hh in range(n_q):
                if ret_mask_2d[li, hh] and len(ndl_var_k1_vals[li][hh]) >= 2:
                    s_ndl = float(np.std(ndl_var_k1_vals[li][hh]))
                    s_bg = math.sqrt(max(1e-12, bg_var_k1_sum[li, hh] / n_k1))
                    sig_ndl_ratios.append(s_ndl / s_bg)

        snr_drop_ret = float(np.mean((1.0 - snr_q_mat[ret_mask_2d] / np.maximum(1e-6, np.abs(snr_fp_mat[ret_mask_2d]))) * 100.0))
        snr_drop_soft = float(np.mean((1.0 - snr_q_mat[soft_mask_2d] / np.maximum(1e-6, np.abs(snr_fp_mat[soft_mask_2d]) + 1.0)) * 100.0))

        # 4-term BOS summary across layers >= l_min
        bt_fp = (bos_terms_fp / n_p)[l_min:].mean(axis=(0, 1))
        bt_q = (bos_terms_q / n_p)[l_min:].mean(axis=(0, 1))
        bt_ret_fp = (bos_terms_fp / n_p)[ret_mask_2d].mean(axis=0)
        bt_ret_q = (bos_terms_q / n_p)[ret_mask_2d].mean(axis=0)

        base_res.update({
            "rho_bos_L_mid": round(float(rho_bos[L // 2]), 5),
            "rho_tok_L_mid": round(float(rho_tok[L // 2]), 5),
            "rho_bos_L_last": round(float(rho_bos[-1]), 5),
            "rho_tok_L_last": round(float(rho_tok[-1]), 5),
            "rho_late_L_last": round(float(rho_late[-1]), 5),
            "rho_bos_by_layer": [round(float(x), 5) for x in rho_bos],
            "rho_tok_by_layer": [round(float(x), 5) for x in rho_tok],
            "c_t1_emp_mean_deep": round(float(c_t1[L // 2 :].mean()), 4),
            "c_t1_pred_mean_deep": round(float(c_pred[L // 2 :].mean()), 4),
            "c_t1_mae_vs_pred": round(float(np.mean(np.abs(c_t1[l_min:] - c_pred[l_min:]))), 4),
            "c_full_emp_mean_deep": round(float(c_full[L // 2 :].mean()), 4),
            "n_retrieval_heads_k1": int(ret_mask_2d.sum()),
            "kappa_retrieval_mean": round(float(kap_mat[ret_mask_2d].mean()), 4),
            "kappa_retrieval_median": round(float(np.median(kap_mat[ret_mask_2d])), 4),
            "kappa_soft_mean": round(float(kap_mat[soft_mask_2d].mean()), 4),
            "snr_fp16_retrieval_mean": round(float(snr_fp_mat[ret_mask_2d].mean()), 3),
            "snr_quant_retrieval_mean": round(float(snr_q_mat[ret_mask_2d].mean()), 3),
            "snr_drop_retrieval_pct": round(snr_drop_ret, 2),
            "needle_mass_fp16_ret": round(float(ndl_m_fp[ret_mask_2d].mean()), 4),
            "needle_mass_quant_ret": round(float(ndl_m_q[ret_mask_2d].mean()), 4),
            "bos_mass_fp16_ret": round(float(bos_fp[ret_mask_2d].mean()), 4),
            "bos_mass_quant_ret": round(float(bos_q[ret_mask_2d].mean()), 4),
            "bos_overtake_delta_ret": round(float((bos_q[ret_mask_2d] - bos_fp[ret_mask_2d]).mean()), 4),
            "sig_ndl_over_sig_tot_median": round(float(np.median(sig_ndl_ratios)) if sig_ndl_ratios else 1.0, 4),
            "bos_4terms_all_fp16": [round(float(x), 4) for x in bt_fp],
            "bos_4terms_all_quant": [round(float(x), 4) for x in bt_q],
            "bos_4terms_ret_fp16": [round(float(x), 4) for x in bt_ret_fp],
            "bos_4terms_ret_quant": [round(float(x), 4) for x in bt_ret_q],
            "thm2_lam_vo_deep_emp": round(float(lam_vo_emp[L // 2 :].mean()), 4),
            "thm2_rho_tok_deep": round(float(rho_tok[L // 2 :].mean()), 4),
            "thm2_lam_mlp_deep_emp": round(float(lam_mlp_emp[L // 2 :].mean()), 4),
            "thm2_rho_sq_deep": round(float((rho_tok[L // 2 :] ** 2).mean()), 4),
            "thm2_ohb_vo_deep": round(float(beta_ohb_vo[L // 2 :].mean()), 4),
            "thm2_ohb_mlp_deep": round(float(beta_ohb_mlp[L // 2 :].mean()), 4),
            "thm2_ohb_vo_mse_worse_pct": round(float(ohb_vo_penalty_pct[L // 2 :].mean()), 2),
            "thm2_ohb_mlp_mse_worse_pct": round(float(ohb_mlp_penalty_pct[L // 2 :].mean()), 2),
            "thm3_gamma_opt_k1_ret_mean": round(float(g_opt_k1[ret_mask_2d].mean()), 4),
            "thm3_gamma_opt_k4_multi_mean": round(float(g_opt_k4[cand_k4].mean()), 4),
            "thm3_gamma_opt_soft_mean": round(float(g_opt_k1[soft_mask_2d].mean()), 4),
        })

        # Save detailed per-head CSV for paper figures
        rows_csv = []
        for li in range(L):
            for hh in range(n_q):
                rows_csv.append({
                    "layer": li,
                    "head": hh,
                    "is_ret_k1": bool(ret_mask_2d[li, hh]),
                    "is_multi_k4": bool(cand_k4[li, hh]),
                    "ndl_mass_fp16_k1": round(float(ndl_m_fp[li, hh]), 5),
                    "ndl_mass_quant_k1": round(float(ndl_m_q[li, hh]), 5),
                    "kappa": round(float(kap_mat[li, hh]), 5),
                    "snr_fp16": round(float(snr_fp_mat[li, hh]), 4),
                    "snr_quant": round(float(snr_q_mat[li, hh]), 4),
                    "c_t1_emp": round(float(c_t1[li, hh]), 5),
                    "c_t1_pred": round(float(c_pred[li, hh]), 5),
                    "c_full_emp": round(float(c_full[li, hh]), 5),
                    "bos_fp16": round(float(bos_fp[li, hh]), 5),
                    "bos_quant": round(float(bos_q[li, hh]), 5),
                    "gamma_opt_k1": round(float(g_opt_k1[li, hh]), 3),
                    "gamma_opt_k4": round(float(g_opt_k4[li, hh]), 3),
                })
        pd.DataFrame(rows_csv).to_csv(WORK_OUT / f"m1_heads_{spec.tag}_{rate_key.replace('.', '')}b.csv", index=False)
        return base_res

    print(f"[probe] Running FP16 reference pass on {len(passages)} x 4096 passages...")
    res_fp16 = _run_eval_pass("fp16", is_fp16=True)
    print(f"[probe] FP16 done: RULER K=1={res_fp16['ruler_4k_k1_acc']*100:.1f}%, K=4={res_fp16['ruler_4k_k4_recall']*100:.1f}%, recon_err={res_fp16['max_attn_recon_err']}")

    print("[probe] Swapping 2.50 bpw QTIP weights & running probe pass...")
    swap_quantized_weights_inplace(model, ckpt_25)
    res_25 = _run_eval_pass("qtip_2.5b", is_fp16=False)
    print(f"[probe] 2.5b done: RULER K=1={res_25['ruler_4k_k1_acc']*100:.1f}%, K=4={res_25['ruler_4k_k4_recall']*100:.1f}%, SNR_drop={res_25['snr_drop_retrieval_pct']:.1f}%, kappa_ret={res_25['kappa_retrieval_mean']:.3f}")

    print("[probe] Swapping 2.00 bpw QTIP weights & running probe pass...")
    swap_quantized_weights_inplace(model, ckpt_20)
    res_20 = _run_eval_pass("qtip_2.0b", is_fp16=False)
    print(f"[probe] 2.0b done: RULER K=1={res_20['ruler_4k_k1_acc']*100:.1f}%, K=4={res_20['ruler_4k_k4_recall']*100:.1f}%, SNR_drop={res_20['snr_drop_retrieval_pct']:.1f}%, kappa_ret={res_20['kappa_retrieval_mean']:.3f}")

    # Restore clean FP16 weights before optional FKL audit
    swap_quantized_weights_inplace(model, fp16_orig_dir)
    shutil.rmtree(probe_cache_dir, ignore_errors=True)

    # Compute Pre-RMSNorm Inertia verification correlation across layers 1..L-1
    nb = np.array(res_fp16["norm_bos_by_layer"])[1:]
    nt = np.array(res_fp16["norm_tok_by_layer"])[1:]
    inertia_pred = (nt / np.maximum(1e-6, nb)) ** 2
    drift_ratio_25 = (1.0 - np.array(res_25["rho_bos_by_layer"])[1:]) / np.maximum(1e-8, 1.0 - np.array(res_25["rho_tok_by_layer"])[1:])

    return {
        "has_qknorm": bool(has_qknorm),
        "has_qkv_bias": bool(has_bias),
        "fp16": res_fp16,
        "qtip_25b": res_25,
        "qtip_20b": res_20,
        "thm4_bos_norm_ratio_median": round(float(np.median(nb / np.maximum(1e-6, nt))), 2),
        "thm4_drift_ratio_bos_over_tok_25b_median": round(float(np.median(drift_ratio_25)), 5),
        "thm4_inertia_pred_ratio_median": round(float(np.median(inertia_pred)), 5),
    }


def run_fkl_qk_scale_audit(
    model: nn.Module,
    ckpt_25: Path,
    fp16_orig_dir: Path,
    calib_ids: torch.Tensor,
    tau_dec: float = 1.0,
) -> dict[str, Any]:
    """Direct M1.5 check on real 7B weights: measure internal row-scale movement under prox=0.05 (AC=0) vs prox=0.01."""
    print("[fkl_audit] Running 20-step FKL row-scale audit (prox=0.05 vs prox=0.01) on short 512-tok sequences...")
    short_ids = calib_ids[: min(16, int(calib_ids.shape[0])), : min(512, int(calib_ids.shape[1]))].clone()
    n_sh = int(short_ids.shape[0])
    backbone = _get_backbone(model)
    L = len(backbone.layers)

    # Cache top-64 FP16 teacher probs
    swap_quantized_weights_inplace(model, fp16_orig_dir)
    hooks = shard_model_2gpu(model)
    dev0 = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dev1 = next(_get_lm_head(model).parameters()).device
    top_i_list, top_p_list = [], []
    k_top = min(64, int(_get_lm_head(model).out_features))
    try:
        with torch.no_grad():
            for b0 in range(0, n_sh, 2):
                logits = model(input_ids=short_ids[b0 : b0 + 2].to(dev0), use_cache=False).logits.to(torch.float32) / tau_dec
                probs = torch.softmax(logits, dim=-1)
                tp, ti = torch.topk(probs, k=k_top, dim=-1)
                top_i_list.append(ti.cpu())
                top_p_list.append(tp.to(torch.float16).cpu())
                del logits, probs
    finally:
        unshard_model_to_cpu(model, hooks)

    top_i = torch.cat(top_i_list, dim=0)
    top_p = torch.cat(top_p_list, dim=0)

    out_audit: dict[str, Any] = {}
    for cfg_name, prox_lam in [("prox_0.05_unnorm", 0.05), ("prox_0.01_unnorm", 0.01), ("prox_0.00_free_fkl", 0.0)]:
        swap_quantized_weights_inplace(model, ckpt_25)
        hooks = shard_model_2gpu(model)
        # Attach learnable log-scale s_p per row on all 7 projections
        scale_params: dict[tuple[int, str], nn.Parameter] = {}
        fwd_hooks = []
        for li in range(L):
            layer = backbone.layers[li]
            for proj in PROJ_NAMES:
                mod = get_layer_proj_module(layer, proj)
                p = nn.Parameter(torch.zeros(mod.out_features, device=mod.weight.device, dtype=torch.float32))
                scale_params[(li, proj)] = p
                def _make_post(p_ref):
                    def _post(_m, _inp, out):
                        return out * (1.0 + 0.4 * torch.tanh(p_ref)).to(out.dtype)
                    return _post
                fwd_hooks.append(mod.register_forward_hook(_make_post(p)))

        for p in model.parameters():
            p.requires_grad_(False)
        opt = torch.optim.Adam(list(scale_params.values()), lr=8e-3)
        try:
            for step in range(20):
                b0 = (step * 2) % n_sh
                opt.zero_grad(set_to_none=True)
                logits = model(input_ids=short_ids[b0 : b0 + 2].to(dev0), use_cache=False).logits.to(torch.float32) / tau_dec
                ldev = logits.device
                lse = torch.logsumexp(logits, dim=-1, keepdim=True)
                ti_b = top_i[b0 : b0 + 2].to(ldev)
                tp_b = top_p[b0 : b0 + 2].to(ldev, torch.float32)
                log_q_top = torch.gather(logits, -1, ti_b) - lse
                kl = -(tp_b * log_q_top).sum(dim=-1).mean()
                prox = sum((p.pow(2).sum().to(ldev)) for p in scale_params.values()) if prox_lam > 0 else 0.0
                loss = kl + prox_lam * prox
                loss.backward()
                opt.step()
                del logits, lse, log_q_top, loss

            proj_means: dict[str, float] = {}
            for proj in PROJ_NAMES:
                vals = [float((1.0 + 0.4 * torch.tanh(scale_params[(li, proj)].detach())).mean().item()) for li in range(L)]
                proj_means[proj] = round(float(np.mean(vals)), 5)
            proj_means["eff_QK_product"] = round(proj_means["q_proj"] * proj_means["k_proj"], 5)
            out_audit[cfg_name] = proj_means
            print(f"[fkl_audit] {cfg_name}: {proj_means}")
        finally:
            for fh in fwd_hooks:
                fh.remove()
            unshard_model_to_cpu(model, hooks)

    swap_quantized_weights_inplace(model, fp16_orig_dir)
    return out_audit


def run_full_m1_for_model(model_tag: str, model_id: str, do_fkl_audit: bool = False) -> dict[str, Any]:
    t_start = time.time()
    print(f"\n==================================================================")
    print(f"=== STARTING K-NRR PROBE M1 FOR {model_tag} ({model_id}) ===")
    print(f"==================================================================")
    spec = get_model_spec(model_tag, model_id_override=model_id)
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        device_map="cpu",
        attn_implementation="sdpa",
        trust_remote_code=True,
    )
    model.eval()
    lm_head = _get_lm_head(model)
    bb = _get_backbone(model)
    if lm_head.weight.data_ptr() == bb.embed_tokens.weight.data_ptr():
        lm_head.weight = nn.Parameter(lm_head.weight.detach().clone())

    is_lrm = ("r1" in model_id.lower()) or ("qwen3" in model_id.lower())
    calib_ids, calib_stats = build_calib_tokens(tokenizer, model, is_lrm=is_lrm, n_seq=64, seq_len=1024, seed=42)
    passages = build_ruler_m1_passages(tokenizer, context_len=4096, n_single=12, n_multi=12, seed=42)

    m_tmp = TEMP_ROOT / f"m1_{spec.tag}"
    if m_tmp.exists():
        shutil.rmtree(m_tmp, ignore_errors=True)
    ckpt_25 = m_tmp / "ckpt_25"
    ckpt_20 = m_tmp / "ckpt_20"
    fp16_orig = m_tmp / "fp16_orig"

    q_info = quantize_dual_rate_qtip_and_measure_defect(
        model_fp16=model,
        spec=spec,
        calib_ids=calib_ids,
        ckpt_dir_25=ckpt_25,
        ckpt_dir_20=ckpt_20,
        s_bits=6,
        seed=42,
    )
    pd.DataFrame(q_info["defect_rows"]).to_csv(WORK_OUT / f"m1_defect_{spec.tag}.csv", index=False)

    df_def = pd.DataFrame(q_info["defect_rows"])
    q_def_summary = {}
    for r_val in (2.5, 2.0):
        sub = df_def[df_def["rate"] == r_val]
        q_def_summary[f"{r_val}b"] = {
            proj: {
                "eta_H_mean": round(float(sub[sub["proj"] == proj]["eta_H"].mean()), 5),
                "delta_perp_mean": round(float(sub[sub["proj"] == proj]["delta_perp"].mean()), 5),
            }
            for proj in PROJ_NAMES
        }

    probe_res = capture_fp16_reference_and_run_probes(
        model=model,
        tokenizer=tokenizer,
        spec=spec,
        passages=passages,
        fp16_orig_dir=fp16_orig,
        ckpt_25=ckpt_25,
        ckpt_20=ckpt_20,
        per_head_qk_defect=q_info["per_head_qk_defect"],
    )

    fkl_audit = None
    if do_fkl_audit:
        fkl_audit = run_fkl_qk_scale_audit(model, ckpt_25, fp16_orig, calib_ids, tau_dec=1.0)

    # Cleanup all heavy temporary checkpoints & HF model shards so next model has full disk & RAM
    del model, tokenizer, calib_ids
    gc.collect()
    torch.cuda.empty_cache()
    shutil.rmtree(m_tmp, ignore_errors=True)
    shutil.rmtree(TEMP_ROOT / "knrr_cache" / "hf_home" / "hub", ignore_errors=True)
    (TEMP_ROOT / "knrr_cache" / "hf_home" / "hub").mkdir(parents=True, exist_ok=True)

    # Evaluate formal M1 PASS/KILL criteria from locked blueprint
    r25 = probe_res["qtip_25b"]
    r20 = probe_res["qtip_20b"]
    kill_cond = (r25["kappa_retrieval_mean"] >= 0.95) and (r25["rho_tok_L_last"] > 0.985) and (r25["snr_drop_retrieval_pct"] < 8.0)
    verdict = "KILL" if kill_cond else "PASS"

    summary = {
        "model_tag": spec.tag,
        "model_id": model_id,
        "verdict_m1": verdict,
        "total_wall_sec": round(time.time() - t_start, 1),
        "calib_stats": calib_stats,
        "qtip_bpw_25": q_info["actual_bpw_25"],
        "qtip_bpw_20": q_info["actual_bpw_20"],
        "orthogonality_defect_summary": q_def_summary,
        "probe_results": probe_res,
        "fkl_scale_audit": fkl_audit,
    }
    out_json = WORK_OUT / f"m1_summary_{spec.tag}.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[DONE] Saved {out_json} | Verdict={verdict} | Wall={summary['total_wall_sec']}s")
    return summary
'''

CELL_2_ACCB = r'''# Cell 2 (Acc B - t4mch1nh): Run Probe M1 on DeepSeek-R1-Distill-Qwen-7B (Biased GQA 7:1 + FKL Scale Audit)
res_qwen7b = run_full_m1_for_model(
    model_tag="qwen7b",
    model_id="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
    do_fkl_audit=True,
)

manifest = {
    "account_role": "Acc_B_Qwen7B",
    "overall_m1_verdict": res_qwen7b["verdict_m1"],
    "models": {"qwen7b": res_qwen7b},
}
(WORK_OUT / "m1_accb_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print("=== ACC B PROBE M1 COMPLETE ===", res_qwen7b["verdict_m1"])
'''

CELL_2_ACCA = r'''# Cell 2 (Acc A - tnguyntinnnnnnn): Run Probe M1 on Llama-3.1-8B (Bias-Free Pre-RMSNorm) & Qwen3-8B (QK-RMSNorm)
res_llama8b = run_full_m1_for_model(
    model_tag="llama8b",
    model_id="unsloth/Meta-Llama-3.1-8B-Instruct",
    do_fkl_audit=False,
)

res_qwen3_8b = run_full_m1_for_model(
    model_tag="qwen3_8b",
    model_id="Qwen/Qwen3-8B",
    do_fkl_audit=False,
)

overall = "PASS" if (res_llama8b["verdict_m1"] == "PASS" or res_qwen3_8b["verdict_m1"] == "PASS") else "KILL"
manifest = {
    "account_role": "Acc_A_Llama8B_Qwen3_8B",
    "overall_m1_verdict": overall,
    "models": {
        "llama8b": res_llama8b,
        "qwen3_8b": res_qwen3_8b,
    },
}
(WORK_OUT / "m1_acca_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print("=== ACC A PROBE M1 COMPLETE ===", overall)
'''


def make_ipynb(cells_src: list[str], out_path: Path) -> None:
    for idx, src in enumerate(cells_src):
        ast.parse(src, filename=f"{out_path.name}:cell_{idx}")
        if b"KGAT_" in src.encode("utf-8"):
            raise RuntimeError(f"Secret token leaked in {out_path.name}!")

    nb = {
            "cells": [
            {
                "id": f"knrr_m1_cell_{idx}",
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [line + "\n" for line in src.strip().splitlines()],
            }
            for idx, src in enumerate(cells_src)
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    print(f"Built & AST-verified {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    make_ipynb([CELL_0_BOOTSTRAP, CELL_1_ENGINE, CELL_2_ACCB], OUT_DIR / "knrr_m1_accb_qwen7b.ipynb")
    make_ipynb([CELL_0_BOOTSTRAP, CELL_1_ENGINE, CELL_2_ACCA], OUT_DIR / "knrr_m1_acca_llama8b_qwen3.ipynb")
