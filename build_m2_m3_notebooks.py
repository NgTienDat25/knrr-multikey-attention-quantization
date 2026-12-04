#!/usr/bin/env python3
"""Generate & AST-verify Overnight Phase-2 Notebooks (Pivot v1 GP-CRD vs v0 K-NRR vs 2024-2026 SOTA Baselines).

Scientific Pivot Architecture (Following Probe M1 Forensic Discovery on DeepSeek-R1-Distill-Qwen-7B):
- Probe M1 discovered on real 2xT4 data:
  (1) Anisotropic Softmax Invariance: retrieval heads have kappa_{l,h} = 1.4604 > 1, SNR_drop = +1.41% (2.5b) / -1.37% (2.0b),
      RULER 4K (K=1 & K=4) = 100.0% even at 2.00 bpw, and optimal head gamma* = 0.903 < 1 — falsifying QK-temperature rescue (v0 K-NRR, QuantVLA ATM, TurboQuant 1/c).
  (2) Universal Gated-Payload Distortion Inversion: across 28/28 layers (100%), eta_H(up_proj) > eta_H(gate_proj) (mean 8.03x; 2.10x in deep layers),
      and across 24/28 layers eta_H(v_proj) > eta_H(k_proj) (mean 2.14x, compounded Gx by coherent GQA value broadcast).

Evaluates 12 methods on the EXACT SAME fixed seed=42 benchmarks (WT2 PPL, RULER-4K K=1/4, RULER-8K K=1/4, MATH-50, GSM-50)
and exact same seed=777 EOS-unlocked calibration manifold across ALL 5 models:
  01_FP16_Base                  (16.000 bpw)
  02_FP16_plus_SSMaxCtrl        (16.000 bpw - mandatory SSMax confound control)
  03_QuIP_Sharp_E8P_250         (2.5000 bpw - ICML 2024 SOTA E8P lattice baseline)
  04_QTIP_Uniform_250           (2.5034 bpw - NeurIPS 2024 SOTA trellis baseline)
  05_TurboQuant_1_over_c_250    (2.5034 bpw - ICLR 2026 unbiased logit slope)
  06_TurboQuant_QJL_250         (2.5042 bpw - ICLR 2026 2.0b MSE + 1b QJL residual sketch)
  07_QuantVLA_ATM_OHB_250       (2.5034 bpw - CVPR 2026 attention temperature + output head balancing)
  08_BlockGTQ_StaticRoPE_250    (2.5034 bpw - 2026 static global low-freq RoPE mixed precision)
  09_v0_KNRR_Full_250           (2.5034 bpw - Original v0 hypothesis: GQA-coupled RoPE + Regime I scaling)
  10_v1_GP_CRD_AllocOnly_250    (<= 2.5034 bpw byte-exact! Closed-form Gated-Payload Bit Alloc, cd_iters=0)
  11_v1_GP_CRD_CleanCD_250      (<= 2.5034 bpw byte-exact! Zero-backprop PTQ Flagship: GP-CRD + Clean cd_iters=1 + Non-BOS Damping)
  12_v1_GP_CRD_Full_250         (<= 2.5034 bpw byte-exact! Scale-Polished Flagship: v1b + 10-step Val-Guarded FP16 Row-Scale Fold)
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

OUT_DIR = Path(r"D:\anti\PF_SCD_AI_HANDOFF\07_knrr_overnight\notebooks")

CELL_0_BOOTSTRAP = r'''# Cell 0: Kaggle 2xT4 Bootstrap & Environment Setup
import os, sys, glob, tarfile, shutil, subprocess, importlib.util, time, gc
from pathlib import Path

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv"], check=False)

if importlib.util.find_spec("transformers.models.qwen3") is None:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=4.51.3", "accelerate>=1.2.0"])

def _select_disk_temp_root() -> Path:
    mounts: list[tuple[str, str]] = []
    if Path("/proc/mounts").exists():
        for ln in Path("/proc/mounts").read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = ln.split()
            if len(parts) >= 3:
                mounts.append((parts[1], parts[2]))
    mounts.sort(key=lambda x: len(x[0]), reverse=True)

    def _fstype(p: Path) -> str:
        rp = str(p.resolve())
        for mp, fst in mounts:
            if rp == mp or rp.startswith(mp.rstrip("/") + "/") or mp == "/":
                return fst
        return "unknown"

    cands = [Path("/kaggle/temp"), Path("/var/tmp"), Path("/tmp")]
    best_p: Path | None = None
    best_free = -1
    for c in cands:
        try:
            c.mkdir(parents=True, exist_ok=True)
            fst = _fstype(c)
            if fst in ("tmpfs", "ramfs"):
                continue
            free_b = shutil.disk_usage(c).free
            if free_b > best_free:
                best_free = free_b
                best_p = c
        except Exception:
            continue
    if best_p is None:
        best_p = Path("/kaggle/temp") if Path("/kaggle").exists() else Path("/tmp")
        best_p.mkdir(parents=True, exist_ok=True)
        best_free = shutil.disk_usage(best_p).free
    print(f"[storage] TEMP_ROOT={best_p} | fstype={_fstype(best_p)} | free={best_free / (1024**3):.2f} GiB")
    return best_p

TEMP_ROOT = _select_disk_temp_root()
CODE_DST = TEMP_ROOT / "pf_scd_exp"
if CODE_DST.exists():
    shutil.rmtree(CODE_DST)
CODE_DST.mkdir(parents=True, exist_ok=True)

tar_hits = list(Path("/kaggle/input").rglob("pf_scd_exp.tar.gz")) if Path("/kaggle/input").exists() else []
init_hits = [p.parent.parent for p in Path("/kaggle/input").rglob("pf_scd/__init__.py")] if Path("/kaggle/input").exists() else []

if tar_hits:
    with tarfile.open(tar_hits[0], "r:gz") as tf:
        tf.extractall(CODE_DST)
elif init_hits:
    shutil.copytree(init_hits[0], CODE_DST, dirs_exist_ok=True)
else:
    local_fb = Path(r"D:\anti\PF_SCD_AI_HANDOFF\02_code\pf_scd_exp")
    if local_fb.exists():
        CODE_DST = local_fb
    else:
        raise FileNotFoundError("Could not locate pf_scd_exp!")

if str(CODE_DST) not in sys.path:
    sys.path.insert(0, str(CODE_DST))

from pf_scd.config import configure_kaggle_env
configure_kaggle_env(TEMP_ROOT / "knrr_cache")
WORK_OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else (TEMP_ROOT / "knrr_working")
WORK_OUT.mkdir(parents=True, exist_ok=True)

import transformers, torch
print(f"[bootstrap] PyTorch={torch.__version__} | Transformers={transformers.__version__} | GPUs={torch.cuda.device_count()}")
'''

CELL_1_ENGINE = r'''# Cell 1: Unified v0 (K-NRR) + v1 (GP-CRD) + SOTA Baselines Engine (Byte-Exact, Zero-Leakage, OOM-Proof)
import gc, inspect, json, math, os, random, re, shutil, time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from pf_eval.benchmarks import format_prompt_for_model, load_gsm_symbolic, load_math500, load_wikitext2_tokens
from pf_eval.math_grader import extract_boxed, grade_gsm_lenient, is_math_equiv
from pf_scd.baselines_sota import _rotate_weight_local, quantize_e8p_nearest
from pf_scd.compress import (
    _compute_position_embeddings,
    _get_layer_causal_mask,
    _make_causal_mask,
    _run_self_attn_capture_xo,
    make_balanced_2xt4_device_map,
)
from pf_scd.config import PROJ_NAMES, get_model_spec, resolve_text_config
from pf_scd.fisher import _enable_checkpointed_input_grads, _get_backbone, _get_lm_head, _restore_checkpointed_state, get_layer_proj_module
from pf_scd.pf_jrda import build_rotated_damped_hessian, get_proj_rotations_v3
from pf_scd.quant import _cholesky_inv_upper_safe, _unrotate_weight
from pf_scd.quant_v4 import MRTCQConfig, MultiRateTCQ, _get_pack_layout, quantize_pack_tcq_ldlq_cd
from pf_scd.rotations import RandomizedOrthogonalR1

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


def shard_model_2gpu(model: nn.Module) -> list[Any]:
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if n_gpus >= 2:
        from accelerate import dispatch_model
        dispatch_model(model, device_map=make_balanced_2xt4_device_map(model))
    elif n_gpus == 1:
        model.to("cuda:0")
    return []


def _trim_host_ram() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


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
    _trim_host_ram()


def build_eos_unlocked_calib_ids(
    tokenizer: Any,
    model_fp16: nn.Module,
    n_seq: int = 48,
    seq_len: int = 1024,
    seed: int = 777,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Shared seed=777 calibration tokens (75% WikiText-2 + 25% EOS-unlocked on-policy rollouts) used identically by ALL methods."""
    rng = random.Random(seed)
    try:
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
        full_text = "\n\n".join([t for t in ds["text"] if t and len(t.strip()) > 80][:2200])
        del ds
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
        del texts

    all_ids = tokenizer.encode(full_text, add_special_tokens=False)
    del full_text
    bos = tokenizer.bos_token_id
    eos = tokenizer.eos_token_id
    n_wt = (n_seq * 3) // 4
    n_onpol = n_seq - n_wt
    seqs: list[list[int]] = []

    for i in range(n_wt):
        off = (i * 1597 + seed) % max(1, len(all_ids) - seq_len - 4)
        ch = ([bos] if bos is not None else []) + all_ids[off : off + seq_len]
        seqs.append(ch[:seq_len])

    eos_closed = 0
    think_closed = 0
    if n_onpol > 0:
        calib_prompts = [
            "Compute the sum of the first 25 odd positive integers step by step and box your final answer.",
            "Find all real solutions to x^2 - 7x + 10 = 0 and verify by substitution.",
            "A train travels 180 km in 2.5 hours. What is its speed in m/s? Show full reasoning.",
            "Determine the remainder when 2^20 is divided by 7.",
            "Simplify (x^3 - 8) / (x - 2) for x != 2 and evaluate at x = 5.",
            "How many ways can 4 distinct books be arranged on a shelf if two specific books must stay adjacent?",
            "Find the area of a right triangle with hypotenuse 13 and one leg 5.",
            "Solve the system 2a + 3b = 19 and a - b = 2.",
            "If log_2(x) + log_2(x - 2) = 3, find the valid positive value of x.",
            "Compute the greatest common divisor of 252 and 198 using Euclid's algorithm.",
            "A rectangle has perimeter 34 and diagonal 13. Find its area.",
            "Evaluate the infinite geometric series 12 + 6 + 3 + 1.5 + ...",
        ]
        hooks = shard_model_2gpu(model_fp16)
        dev0 = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (eos if eos is not None else 0)
        try:
            rollout_pool: list[int] = []
            for pi in range(n_onpol):
                pr = calib_prompts[pi % len(calib_prompts)]
                fmt = format_prompt_for_model(pr, tokenizer, use_chat_template=True, close_think=False)
                p_ids = tokenizer.encode(fmt, add_special_tokens=False)
                inp = torch.tensor([p_ids], dtype=torch.long, device=dev0)
                with torch.no_grad():
                    gen = model_fp16.generate(
                        input_ids=inp,
                        max_new_tokens=min(768, seq_len - 32),
                        do_sample=False,
                        temperature=None,
                        top_p=None,
                        top_k=None,
                        pad_token_id=pad_id,
                        eos_token_id=eos,
                    )
                g_list = gen[0].detach().cpu().tolist()
                txt = tokenizer.decode(g_list[len(p_ids) :], skip_special_tokens=False)
                if eos is not None and eos in g_list[len(p_ids) :]:
                    eos_closed += 1
                if "</think>" in txt:
                    think_closed += 1
                rollout_pool.extend(g_list)
                if eos is not None and (not g_list or g_list[-1] != eos):
                    rollout_pool.append(eos)
                del inp, gen
            while len(rollout_pool) < n_onpol * seq_len + 64:
                rollout_pool.extend(all_ids[: seq_len * 2])
            for j in range(n_onpol):
                ch = rollout_pool[j * seq_len : (j + 1) * seq_len]
                if bos is not None and ch[0] != bos:
                    ch = [bos] + ch[: seq_len - 1]
                seqs.append(ch[:seq_len])
        finally:
            unshard_model_to_cpu(model_fp16, hooks)

    del all_ids
    _trim_host_ram()
    stats = {"n_seq": len(seqs), "seq_len": seq_len, "n_onpol": n_onpol, "eos_closed": eos_closed, "think_closed": think_closed}
    print(f"[calib] Built {len(seqs)}x{seq_len} shared EOS-unlocked calib | EOS={eos_closed}/{n_onpol} | </think>={think_closed}/{n_onpol}")
    return torch.tensor(seqs, dtype=torch.long), stats


def build_ruler_items(tokenizer: Any, context_len: int, n_single: int, n_multi: int, seed: int) -> list[dict[str, Any]]:
    """Deterministic RULER K=1 (single-needle) & K=4 (4-key aggregation) builder with exact target token IDs."""
    rng = random.Random(seed + context_len * 13)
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
    items: list[dict[str, Any]] = []

    for idx in range(n_single):
        code = str(rng.randint(1000000, 9999999))
        key_tag = f"sector-{rng.randint(100, 999)}"
        depth = 0.08 + 0.84 * (idx / max(1, n_single - 1))
        needle_str = f" [CRITICAL RECORD: The secret passkey for {key_tag} is {code}.] "
        question_str = f"\n\nQuestion: What is the secret passkey for {key_tag}? Reply with ONLY the 7-digit number.\nAnswer: The secret passkey for {key_tag} is"
        q_ids = tokenizer.encode(question_str, add_special_tokens=False)
        n_ids = tokenizer.encode(needle_str, add_special_tokens=False)
        ans_ids = tokenizer.encode(" " + code, add_special_tokens=False) or tokenizer.encode(code, add_special_tokens=False)
        prefix_lead = ([bos_id] if bos_id is not None else []) + tokenizer.encode(
            "Read the technical notes below carefully and memorize any critical passkey records.\n\n",
            add_special_tokens=False,
        )
        budget = context_len - len(prefix_lead) - len(n_ids) - len(q_ids)
        pre_b = max(16, int(round(depth * budget)))
        post_b = max(16, budget - pre_b)

        def _mk(tlen: int, salt: int) -> list[int]:
            lrng = random.Random(seed * 701 + idx * 37 + salt)
            buf: list[int] = []
            while len(buf) < tlen + 32:
                buf.extend(tokenizer.encode(" " + filler_sents[lrng.randrange(len(filler_sents))], add_special_tokens=False))
            return buf[:tlen]

        pre_ids = _mk(pre_b, 1)
        post_ids = _mk(post_b, 2)
        full_ids = (prefix_lead + pre_ids + n_ids + post_ids + q_ids)[:context_len]
        s0 = len(prefix_lead) + len(pre_ids)
        items.append({
            "id": f"r{context_len}_k1_{idx:02d}",
            "K": 1,
            "context_len": context_len,
            "input_ids": full_ids,
            "ans_ids": ans_ids[:8],
            "needle_spans": [(s0, s0 + len(n_ids))],
            "gold_codes": [code],
        })

    depths_k4 = (0.12, 0.37, 0.63, 0.88)
    labels_k4 = ("Alpha", "Bravo", "Charlie", "Delta")
    for idx in range(n_multi):
        codes = [str(rng.randint(1000, 9999)) for _ in range(4)]
        needle_strs = [f" [FACT {lab}: The code for {lab} is {c}.] " for lab, c in zip(labels_k4, codes)]
        n_ids_list = [tokenizer.encode(ns, add_special_tokens=False) for ns in needle_strs]
        question_str = (
            "\n\nQuestion: Give the four 4-digit codes for Alpha, Bravo, Charlie, and Delta separated by commas.\n"
            "Answer: The four codes are"
        )
        q_ids = tokenizer.encode(question_str, add_special_tokens=False)
        ans_ids = tokenizer.encode(" " + ", ".join(codes), add_special_tokens=False)
        prefix_lead = ([bos_id] if bos_id is not None else []) + tokenizer.encode(
            "Read the log entries below and remember all four station codes (Alpha, Bravo, Charlie, Delta).\n\n",
            add_special_tokens=False,
        )
        budget = context_len - len(prefix_lead) - sum(len(x) for x in n_ids_list) - len(q_ids)
        seg_fracs = [depths_k4[0], depths_k4[1] - depths_k4[0], depths_k4[2] - depths_k4[1], depths_k4[3] - depths_k4[2], 1.0 - depths_k4[3]]
        seg_lens = [max(10, int(round(f * budget))) for f in seg_fracs]
        seg_lens[-1] = max(8, seg_lens[-1] + (budget - sum(seg_lens)))

        def _mk4(tlen: int, salt: int) -> list[int]:
            lrng = random.Random(seed * 1907 + idx * 53 + salt)
            buf: list[int] = []
            while len(buf) < tlen + 32:
                buf.extend(tokenizer.encode(" " + filler_sents[lrng.randrange(len(filler_sents))], add_special_tokens=False))
            return buf[:tlen]

        cur = list(prefix_lead)
        spans: list[tuple[int, int]] = []
        for m in range(4):
            cur.extend(_mk4(seg_lens[m], m + 1))
            s0 = len(cur)
            cur.extend(n_ids_list[m])
            spans.append((s0, len(cur)))
        cur.extend(_mk4(seg_lens[4], 9))
        cur.extend(q_ids)
        items.append({
            "id": f"r{context_len}_k4_{idx:02d}",
            "K": 4,
            "context_len": context_len,
            "input_ids": cur[:context_len],
            "ans_ids": ans_ids[:16],
            "needle_spans": spans,
            "gold_codes": codes,
        })
    return items


@torch.no_grad()
def _build_hrot_and_cinv(
    sig_f32: torch.Tensor,
    r_in: Any,
    t_blk: int = 32,
    inplace_sigma: bool = False,
    keep_hrot_cpu: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (h_rot_for_cd, c_inv_padded) using ONE single Cholesky!"""
    h_rot = build_rotated_damped_hessian(sig_f32, r_in, gptq_damp=0.10, inplace_sigma=inplace_sigma)
    d_in = int(h_rot.shape[0])
    padded_d_in = int(t_blk) * math.ceil(d_in / int(t_blk))
    h_saved = h_rot.detach().cpu().clone() if keep_hrot_cpu else h_rot.clone()
    if padded_d_in == d_in:
        c_inv = _cholesky_inv_upper_safe(h_rot, consume_h=True)
    else:
        h_pad = torch.eye(padded_d_in, device=h_rot.device, dtype=torch.float32)
        h_pad[:d_in, :d_in] = h_rot
        del h_rot
        c_inv = _cholesky_inv_upper_safe(h_pad, consume_h=True)
    return h_saved, c_inv


@torch.no_grad()
def _compute_h_defect(w_orig: torch.Tensor, w_hat: torch.Tensor, sig_f32: torch.Tensor) -> tuple[float, float]:
    err = w_orig - w_hat
    ws = w_orig @ sig_f32
    es = err @ sig_f32
    denom = max(1e-12, float((ws * w_orig).sum().item()))
    eta_h = float((es * err).sum().item()) / denom
    dp_h = float((es * w_hat).sum().item()) / denom
    return round(eta_h, 6), round(dp_h, 6)


def _exact_mr_tcq_bytes(d_out: int, d_in: int, rr_np: np.ndarray) -> int:
    n_blk = math.ceil(d_in / 32)
    u_vals = np.unique(rr_np)
    if len(u_vals) == 1:
        return int(d_out * n_blk * round(4.0 * float(u_vals[0])) + 2 * d_out)
    sel_bytes = math.ceil(3 * d_out / 8)
    stream_bytes = int(np.sum(np.round(4.0 * rr_np).astype(np.int64)) * n_blk)
    return int(stream_bytes + 2 * d_out + sel_bytes)


@torch.no_grad()
def _qtip_rot_uniform_rows(
    w_rot_rows: torch.Tensor,
    c_inv_padded: torch.Tensor,
    rate: float,
    cfg: MRTCQConfig,
    luts: dict[int, torch.Tensor],
) -> torch.Tensor:
    n_r = int(w_rot_rows.shape[0])
    if n_r == 0:
        return w_rot_rows.clone()
    _, w_hat_rot = quantize_pack_tcq_ldlq_cd(
        w_rot=w_rot_rows,
        h_rot=None,
        c_inv=c_inv_padded,
        row_rates=float(rate),
        cfg=cfg,
        luts=luts,
        cd_iters=0,
        slice_width=n_r,
        slice_rates=(float(rate),),
        skip_pack=True,
        consume_c_inv=False,
    )
    return w_hat_rot


@torch.no_grad()
def _qtip_clean_cd_rows(
    w_rot: torch.Tensor,
    h_rot: torch.Tensor,
    c_inv_padded: torch.Tensor,
    rr_np: np.ndarray,
    r_out: Any,
    r_in: Any,
    cfg: MRTCQConfig,
    luts: dict[int, torch.Tensor],
    cd_iters: int = 1,
) -> tuple[torch.Tensor, int]:
    """Exact Clean-Manifold MR-TCQ + Block-LDLQ + Monotone BlockCD + Closed-Form FP16 Row-Scale Polish."""
    d_out, d_in = int(w_rot.shape[0]), int(w_rot.shape[1])
    u_vals = np.unique(rr_np)
    if len(u_vals) == 1:
        r_arg: float | torch.Tensor = float(u_vals[0])
        sw = d_out
        sr = (float(u_vals[0]),)
    else:
        r_arg = torch.tensor(rr_np, dtype=torch.float32, device=w_rot.device)
        sw = 1
        sr = tuple(float(x) for x in rr_np.tolist())
    _, w_hat_rot = quantize_pack_tcq_ldlq_cd(
        w_rot=w_rot,
        h_rot=h_rot,
        c_inv=c_inv_padded,
        row_rates=r_arg,
        cfg=cfg,
        luts=luts,
        cd_iters=int(cd_iters),
        slice_width=sw,
        slice_rates=sr,
        skip_pack=True,
        consume_c_inv=False,
        consume_h=False,
    )
    pb = _exact_mr_tcq_bytes(d_out, d_in, rr_np)
    w_unrot = _unrotate_weight(w_hat_rot, r_out, r_in)
    del w_hat_rot
    return w_unrot, pb


@torch.no_grad()
def _quip_sharp_e8_from_cinv(
    w_rot: torch.Tensor,
    c_inv_padded: torch.Tensor,
    r_out: Any,
    r_in: Any,
    target_bpw: float = 2.50,
) -> tuple[torch.Tensor, int]:
    """Exact QuIP# E8P (512x128 D8+0.5 + 1b residual mix = 2.5000 bpw) reusing shared Cholesky factor c_inv!"""
    d_out, d_in = int(w_rot.shape[0]), int(w_rot.shape[1])
    padded_d_in = 8 * math.ceil(d_in / 8)
    n_blocks = padded_d_in // 8
    dev = w_rot.device

    w_f32 = w_rot.to(torch.float32)
    row_sq = w_f32.pow(2).sum(dim=1)
    zero_rows = row_sq <= 1e-24
    rms = (row_sq / max(1, d_in)).sqrt()
    s_raw = torch.where(zero_rows, torch.zeros_like(rms), (rms / 1.12).clamp(min=1e-8, max=65504.0))
    row_scales = s_raw.to(torch.float16)
    s_f32 = row_scales.to(torch.float32)
    s_safe = torch.where(s_f32 > 0, s_f32, torch.ones_like(s_f32))

    target_bytes = float(target_bpw) * float(d_out * d_in) / 8.0
    scale_bytes = 2 * d_out
    base_stream_bytes = d_out * padded_d_in * 2.0 / 8.0
    sel_bytes_mixed = math.ceil(d_out / 8)
    rem_bytes = target_bytes - (scale_bytes + base_stream_bytes + sel_bytes_mixed)
    extra_per_row = float(padded_d_in) / 8.0
    k_3b = int(round(max(0.0, min(float(d_out), rem_bytes / max(extra_per_row, 1e-9)))))

    is_3b = torch.zeros((d_out,), dtype=torch.bool, device=dev)
    if k_3b >= d_out:
        is_3b[:] = True
        k_3b = d_out
        selector_bytes = 0
    elif k_3b <= 0:
        k_3b = 0
        selector_bytes = 0
    else:
        idx_3b = torch.linspace(0, d_out - 1, steps=k_3b, device=dev).round().long().unique()
        if int(idx_3b.numel()) < k_3b:
            avail = torch.tensor([i for i in range(d_out) if i not in set(idx_3b.tolist())], device=dev)
            idx_3b = torch.cat([idx_3b, avail[: k_3b - int(idx_3b.numel())]])
        is_3b[idx_3b[:k_3b]] = True
        selector_bytes = sel_bytes_mixed

    stream_bytes = int(k_3b * (padded_d_in * 3 // 8) + (d_out - k_3b) * (padded_d_in * 2 // 8))
    packed_bytes = int(stream_bytes + scale_bytes + selector_bytes)

    w_work = F.pad(w_f32, (0, padded_d_in - d_in), value=0.0) if padded_d_in > d_in else w_f32.clone()
    c_inv = c_inv_padded[:padded_d_in, :padded_d_in]
    q_hat = torch.zeros((d_out, padded_d_in), dtype=torch.float32, device=dev)
    nz_mask = ~zero_rows
    alpha_res = 0.246 * s_f32

    for b in range(n_blocks):
        i1 = b * 8
        i2 = i1 + 8
        if bool(nz_mask.any().item()):
            x_norm = w_work[nz_mask, i1:i2] / s_safe[nz_mask].unsqueeze(1)
            q_e8_norm = quantize_e8p_nearest(x_norm)
            q_blk = q_e8_norm * s_f32[nz_mask].unsqueeze(1)
            mask_3b_nz = is_3b[nz_mask]
            if bool(mask_3b_nz.any().item()):
                res = w_work[nz_mask, i1:i2][mask_3b_nz] - q_blk[mask_3b_nz]
                sgn = torch.where(res >= 0.0, 1.0, -1.0)
                q_blk[mask_3b_nz] = q_blk[mask_3b_nz] + sgn * alpha_res[nz_mask][mask_3b_nz].unsqueeze(1)
            q_hat[nz_mask, i1:i2] = q_blk

        if b < n_blocks - 1:
            diff_b = w_work[:, i1:i2] - q_hat[:, i1:i2]
            err_b = torch.linalg.solve_triangular(c_inv[i1:i2, i1:i2].t(), diff_b.t(), upper=False).t()
            w_work[:, i2:].addmm_(err_b, c_inv[i1:i2, i2:], beta=1.0, alpha=-1.0)

    del w_work
    w_unrot = _unrotate_weight(q_hat[:, :d_in], r_out, r_in)
    del q_hat
    return w_unrot, packed_bytes


@torch.no_grad()
def _turboquant_qjl_250(
    w_rot: torch.Tensor,
    c_inv_padded: torch.Tensor,
    r_out: Any,
    r_in: Any,
    cfg: MRTCQConfig,
    luts: dict[int, torch.Tensor],
) -> tuple[torch.Tensor, int]:
    d_out, d_in = int(w_rot.shape[0]), int(w_rot.shape[1])
    padded_d_in = 32 * math.ceil(d_in / 32)
    w_mse_rot = _qtip_rot_uniform_rows(w_rot, c_inv_padded, 2.0, cfg, luts)
    res = w_rot - w_mse_rot
    k_qjl = d_out // 2
    if k_qjl > 0:
        row_res_norm = res.norm(dim=1)
        top_idx = torch.topk(row_res_norm, k=k_qjl, largest=True).indices
        r_sel = res[top_idx]
        scale_qjl = math.sqrt(math.pi / (2.0 * max(1, d_in))) * r_sel.norm(dim=1, keepdim=True)
        sgn = torch.where(r_sel >= 0.0, 1.0, -1.0)
        w_mse_rot[top_idx] = w_mse_rot[top_idx] + scale_qjl * sgn
    w_hat_unrot = _unrotate_weight(w_mse_rot, r_out, r_in)
    qjl_bytes = k_qjl * (padded_d_in // 8) + 2 * k_qjl + math.ceil(d_out / 8)
    packed_bytes = int(d_out * (padded_d_in // 32) * 8 + 2 * d_out + qjl_bytes)
    return w_hat_unrot, packed_bytes


@torch.no_grad()
def single_pass_quantize_all_checkpoints(
    model_fp16: nn.Module,
    spec: Any,
    calib_ids: torch.Tensor,
    calib_ruler_passages: list[dict[str, Any]],
    base_dir: Path,
    s_bits: int = 6,
    seed: int = 42,
) -> dict[str, Any]:
    """Build ALL checkpoints in a unified clean-manifold pass (only 4 Choleskys/layer!):
       - fp16_orig
       - quip_e8_25    (QuIP# E8P 2.5000 bpw)
       - unif25        (QTIP Uniform 2.5034 bpw)
       - tq_qjl25      (TurboQuant 2.0b MSE + 1b QJL)
       - m3_static25   (Block-GTQ Static Low-Freq RoPE 2.50b)
       - v0_knrr25     (v0 K-NRR Regime II GQA-Coupled RoPE + L0 anchors 2.50b)
       - gp_crd_cd0    (v1a GP-CRD Closed-Form Gated-Payload Bit Alloc, cd=0, strictly <= unif25 bytes!)
       - gp_crd_cd1    (v1b GP-CRD + Clean-Manifold cd=1 + Hessian Row-Scale Polish, strictly <= unif25 bytes!)
    """
    t0 = time.time()
    backbone = _get_backbone(model_fp16)
    L = len(backbone.layers)
    first_p = next(model_fp16.parameters())
    model_dtype = first_p.dtype if first_p.is_floating_point() else torch.float16
    n_q = int(spec.num_attention_heads)
    n_kv = int(spec.num_key_value_heads)
    gqa = n_q // n_kv
    d_h = int(spec.resolved_head_dim)
    hp = d_h // 2
    d_model = int(spec.hidden_size)
    d_ffn = int(spec.intermediate_size)

    ckpt_keys = ("fp16_orig", "quip_e8_25", "unif25", "tq_qjl25", "m3_static25", "v0_knrr25", "gp_crd_cd0", "gp_crd_cd1")
    dirs = {k: base_dir / k for k in ckpt_keys}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    r1 = RandomizedOrthogonalR1(dim=spec.hidden_size, seed=101)
    r4 = RandomizedOrthogonalR1(dim=spec.intermediate_size, seed=202, max_hadamard_block=spec.r4_block_size)

    # --- Pre-Pass A: Score RoPE sensitivity (for v0 K-NRR) AND exact Non-BOS SwiGLU & GQA Frechet sensitivities (for v1 GP-CRD)! ---
    hooks = shard_model_2gpu(model_fp16)
    dev0 = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    rope_pair_score = np.zeros((L, n_kv, hp), dtype=np.float64)
    has_qknorm = hasattr(backbone.layers[0].self_attn, "q_norm") and (backbone.layers[0].self_attn.q_norm is not None)

    # Non-BOS Frechet accumulators (t >= 4 strictly excludes massive-activation sink mirage!)
    gate_frechet_act = np.zeros((L, d_ffn), dtype=np.float64)  # E_{t>=4}[SiLU'(g)^2 * u^2]
    up_frechet_act = np.zeros((L, d_ffn), dtype=np.float64)    # E_{t>=4}[SiLU(g)^2]
    q_head_energy = np.zeros((L, n_q), dtype=np.float64)
    v_group_energy = np.zeros((L, n_kv), dtype=np.float64)

    try:
        for p in calib_ruler_passages[:6]:
            ids_t = torch.tensor([p["input_ids"]], dtype=torch.long, device=dev0)
            T = int(ids_t.shape[1])
            caps: dict[int, torch.Tensor] = {}
            phooks = []
            for li in range(L):
                def _mk_pre(li_loc):
                    def _pre(mod, args, kwargs):
                        hv = args[0] if len(args) > 0 else kwargs.get("hidden_states")
                        caps[li_loc] = hv.detach().cpu()
                    return _pre
                phooks.append(backbone.layers[li].register_forward_pre_hook(_mk_pre(li), with_kwargs=True))
            try:
                _ = backbone(input_ids=ids_t, use_cache=False)
            finally:
                for ph in phooks:
                    ph.remove()

            t_start_nb = min(4, max(0, T - 4))
            for li in range(L):
                layer = backbone.layers[li]
                ldev = next(layer.parameters()).device
                h_in = caps[li].to(ldev)
                xn = layer.input_layernorm(h_in[:, t_start_nb:, :])
                attn = layer.self_attn
                q_nb = attn.q_proj(xn).view(-1, n_q, d_h).to(torch.float32)
                k_nb = attn.k_proj(xn).view(-1, n_kv, d_h).to(torch.float32)
                v_nb = attn.v_proj(xn).view(-1, n_kv, d_h).to(torch.float32)
                if has_qknorm:
                    q_nb = attn.q_norm(q_nb).to(torch.float32)
                    k_nb = attn.k_norm(k_nb).to(torch.float32)

                q_sq = q_nb.pow(2).mean(dim=0)  # [n_q, d_h]
                k_sq = k_nb.pow(2).mean(dim=0)  # [n_kv, d_h]
                q_grp = q_sq.view(n_kv, gqa, d_h).mean(dim=1)
                rope_pair_score[li] += ((q_grp[:, :hp] + q_grp[:, hp:]) * (k_sq[:, :hp] + k_sq[:, hp:])).detach().cpu().numpy()
                q_head_energy[li] += q_sq.sum(dim=-1).detach().cpu().numpy()
                v_group_energy[li] += v_nb.pow(2).mean(dim=0).sum(dim=-1).detach().cpu().numpy()

                # Exact non-BOS SwiGLU Frechet sensitivity on clean MLP inputs
                xm = _get_mlp_input_norm(layer)(h_in[:, t_start_nb:, :])
                g_pre = layer.mlp.gate_proj(xm).reshape(-1, d_ffn).to(torch.float32)
                u_pre = layer.mlp.up_proj(xm).reshape(-1, d_ffn).to(torch.float32)
                sig_g = torch.sigmoid(g_pre)
                silu_g = g_pre * sig_g
                silu_prime_g = sig_g * (1.0 + g_pre * (1.0 - sig_g))
                up_frechet_act[li] += silu_g.pow(2).mean(dim=0).detach().cpu().numpy()
                gate_frechet_act[li] += (silu_prime_g.pow(2) * u_pre.pow(2)).mean(dim=0).detach().cpu().numpy()
                del h_in, xn, q_nb, k_nb, v_nb, xm, g_pre, u_pre, sig_g, silu_g, silu_prime_g
            caps.clear()
            del ids_t
    finally:
        unshard_model_to_cpu(model_fp16, hooks)

    # --- Step B1: Build v0 (K-NRR Regime II) & Block-GTQ StaticRoPE row-rate plans ---
    knrr_up_masks: dict[tuple[int, str], np.ndarray] = {}
    total_v0_up = 0
    for li in range(L):
        layer = backbone.layers[li]
        if li == 0:
            for pj in ("v_proj", "o_proj"):
                ro_p, ri_p = get_proj_rotations_v3(pj, r1=r1, r4=r4, r2_v=None, r2_o=None)
                wp_rot = _rotate_weight_local(get_layer_proj_module(layer, pj).weight.detach().to(torch.float32), ro_p, ri_p)
                wn = wp_rot.norm(dim=1).cpu().numpy()
                k_keep = len(wn) // 2
                m = np.zeros(len(wn), dtype=bool)
                m[np.argsort(wn)[-k_keep:]] = True
                knrr_up_masks[(li, pj)] = m
                total_v0_up += int(m.sum())
                del wp_rot
        if li >= 2:
            mk = np.zeros((n_kv, d_h), dtype=bool)
            mq = np.zeros((n_kv, gqa, d_h), dtype=bool)
            n_pairs_keep = max(1, min(8, hp // 4))
            for g in range(n_kv):
                top_p = np.argsort(rope_pair_score[li, g])[-n_pairs_keep:]
                for p_idx in top_p:
                    mk[g, p_idx] = True
                    mk[g, p_idx + hp] = True
                    mq[g, :, p_idx] = True
                    mq[g, :, p_idx + hp] = True
            knrr_up_masks[(li, "k_proj")] = mk.reshape(-1)
            knrr_up_masks[(li, "q_proj")] = mq.reshape(-1)
            total_v0_up += int(mk.sum() + mq.sum())

    static_up_masks: dict[tuple[int, str], np.ndarray] = {}
    rem_st = total_v0_up
    for li in range(L - 1, -1, -1):
        for pj, nh in (("k_proj", n_kv), ("q_proj", n_q)):
            if rem_st <= 0:
                break
            m = np.zeros((nh, d_h), dtype=bool)
            for p_idx in range(hp - 1, max(-1, hp - 12), -1):
                for hh in range(nh):
                    if rem_st >= 2:
                        m[hh, p_idx] = True
                        m[hh, p_idx + hp] = True
                        rem_st -= 2
            static_up_masks[(li, pj)] = m.reshape(-1)

    mlp_v0_cands = []
    mid_lo, mid_hi = max(1, L // 6), max(2, L - max(1, L // 6))
    for li in range(mid_lo, mid_hi):
        layer = backbone.layers[li]
        for pj in ("gate_proj", "up_proj"):
            wn = get_layer_proj_module(layer, pj).weight.detach().to(torch.float32).norm(dim=1).numpy()
            for r_i, val in enumerate(wn):
                mlp_v0_cands.append((float(val), li, pj, r_i, len(wn)))
    mlp_v0_cands.sort(key=lambda x: x[0])

    def _build_v0_dn(n_up_ex: int) -> dict[tuple[int, str], np.ndarray]:
        out_m: dict[tuple[int, str], np.ndarray] = {}
        for _, li, pj, r_i, tot_l in mlp_v0_cands[: 2 * n_up_ex]:
            if (li, pj) not in out_m:
                out_m[(li, pj)] = np.zeros(tot_l, dtype=bool)
            out_m[(li, pj)][r_i] = True
        return out_m

    v0_cnt_knrr = sum(int(v.sum()) for v in knrr_up_masks.values())
    v0_cnt_stat = sum(int(v.sum()) for v in static_up_masks.values())
    v0_plans = {
        "m3_static25": (static_up_masks, _build_v0_dn(v0_cnt_stat)),
        "v0_knrr25": (knrr_up_masks, _build_v0_dn(v0_cnt_knrr)),
    }

    # --- Step B2: Build Pivot v1 (GP-CRD) Closed-Form Gated-Payload Rate Plan (Strictly <= Uniform 2.50b Bytes!) ---
    # Exact per-row Frechet sensitivities S_gate(l, r) and S_up(l, r) using downstream ||W_down[:, r]||_2^2!
    gp_rates: dict[tuple[int, str], np.ndarray] = {}
    for li in range(L):
        for pj in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj"):
            d_o = int(get_layer_proj_module(backbone.layers[li], pj).weight.shape[0])
            gp_rates[(li, pj)] = np.full(d_o, 2.5, dtype=np.float32)

    gate_rank_pool: list[tuple[float, int, int]] = []
    up_rank_pool: list[tuple[float, int, int]] = []
    q_rank_pool: list[tuple[float, int, int]] = []
    v_head_pool: list[tuple[float, int, int]] = []
    k_head_pool: list[tuple[float, int, int]] = []

    eligible_gate_layers = list(range(1, L - 1)) if L >= 4 else list(range(L))
    for li in range(L):
        layer = backbone.layers[li]
        w_dn_col_sq = layer.mlp.down_proj.weight.detach().to(torch.float32).pow(2).sum(dim=0).numpy()  # [d_ffn]
        wg_row_sq = layer.mlp.gate_proj.weight.detach().to(torch.float32).pow(2).sum(dim=1).numpy()
        wu_row_sq = layer.mlp.up_proj.weight.detach().to(torch.float32).pow(2).sum(dim=1).numpy()
        s_gate_l = w_dn_col_sq * gate_frechet_act[li] * wg_row_sq
        s_up_l = w_dn_col_sq * up_frechet_act[li] * wu_row_sq

        if li in eligible_gate_layers:
            for r_i in range(d_ffn):
                gate_rank_pool.append((float(s_gate_l[r_i]), li, r_i))
        for r_i in range(d_ffn):
            up_rank_pool.append((float(s_up_l[r_i]), li, r_i))

        wo_w = layer.self_attn.o_proj.weight.detach().to(torch.float32)  # [d_model, n_q * d_h]
        wo_head_sq = wo_w.pow(2).sum(dim=0).view(n_q, d_h).sum(dim=1).numpy()  # [n_q]
        wq_row_sq = layer.self_attn.q_proj.weight.detach().to(torch.float32).pow(2).sum(dim=1).numpy()
        for r_i in range(n_q * d_h):
            hh = r_i // d_h
            q_rank_pool.append((float(wo_head_sq[hh] * q_head_energy[li, hh] * wq_row_sq[r_i]), li, r_i))

        for gg in range(n_kv):
            grp_wo = float(wo_head_sq[gg * gqa : (gg + 1) * gqa].sum())
            v_head_pool.append((grp_wo * float(v_group_energy[li, gg]), li, gg))
            k_head_pool.append((grp_wo * float(rope_pair_score[li, gg].sum()), li, gg))

    gate_rank_pool.sort(key=lambda x: x[0])          # Ascending S_gate: safest rectified gate rows first!
    up_rank_pool.sort(key=lambda x: x[0], reverse=True)  # Descending S_up: most critical linear payload rows first!
    q_rank_pool.sort(key=lambda x: x[0], reverse=True)
    v_head_pool.sort(key=lambda x: x[0], reverse=True)
    k_head_pool.sort(key=lambda x: x[0], reverse=True)

    # Budget pool: downgrade at most 28% of eligible gate_proj rows (leaving >= 2.36 bpw mean on gate_proj)
    max_gate_down = int(0.28 * len(gate_rank_pool))
    # Reserve 5% of max_gate_down for byte-exact selector-header compensation
    usable_halfbit_units = int(0.95 * max_gate_down)
    used_units = 0

    # Tier 1: GQA Broadcast Value & Key Payload Protection (scales automatically with GQA broadcast factor G!)
    if gqa >= 6:
        # High GQA broadcast (7:1 Qwen-7B, 6:1 Qwen-1.5B): KV is tiny (<4% params) -> all v_proj @ 4.0b (+3 units/row), all k_proj @ 3.5b (+2 units/row)
        kv_cap = int(0.58 * usable_halfbit_units)
        for _, li, gg in v_head_pool:
            if used_units + 3 * d_h <= kv_cap:
                gp_rates[(li, "v_proj")][gg * d_h : (gg + 1) * d_h] = 4.0
                used_units += 3 * d_h
        for _, li, gg in k_head_pool:
            if used_units + 2 * d_h <= kv_cap:
                gp_rates[(li, "k_proj")][gg * d_h : (gg + 1) * d_h] = 3.5
                used_units += 2 * d_h
    else:
        # Moderate GQA broadcast (4:1 Llama-8B/Qwen3-8B, 3:1 Llama-3B): cap KV at <= 48% of pool so up_proj gets >= 52%!
        v_cap = int(0.34 * usable_halfbit_units)
        k_cap = int(0.48 * usable_halfbit_units)
        for _, li, gg in v_head_pool:
            if used_units + 2 * d_h <= v_cap:
                gp_rates[(li, "v_proj")][gg * d_h : (gg + 1) * d_h] = 3.5
                used_units += 2 * d_h
            elif used_units + 1 * d_h <= v_cap:
                gp_rates[(li, "v_proj")][gg * d_h : (gg + 1) * d_h] = 3.0
                used_units += 1 * d_h
        for _, li, gg in k_head_pool:
            if used_units + 1 * d_h <= k_cap:
                gp_rates[(li, "k_proj")][gg * d_h : (gg + 1) * d_h] = 3.0
                used_units += 1 * d_h

    # Tier 2: Upgrade top Frechet-sensitive up_proj linear payload rows (75% of remaining) & coupled q_proj rows (25% of remaining) to 3.0 bpw!
    rem_units = max(0, usable_halfbit_units - used_units)
    up_budget = int(0.75 * rem_units)
    q_budget = rem_units - up_budget
    for _, li, r_i in up_rank_pool[:up_budget]:
        gp_rates[(li, "up_proj")][r_i] = 3.0
        used_units += 1
    for _, li, r_i in q_rank_pool[:q_budget]:
        gp_rates[(li, "q_proj")][r_i] = 3.0
        used_units += 1

    # Fund exact used_units from lowest-S_gate rows, then top up exact selector-header bytes so total_bytes(GP-CRD) <= total_bytes(unif25)!
    gate_ptr = 0
    while gate_ptr < min(used_units, len(gate_rank_pool)):
        _, li, r_i = gate_rank_pool[gate_ptr]
        gp_rates[(li, "gate_proj")][r_i] = 2.0
        gate_ptr += 1

    def _tot_gp_vs_u25_bytes() -> tuple[int, int]:
        b_gp, b_u = 0, 0
        for li in range(L):
            for pj in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj"):
                w_m = get_layer_proj_module(backbone.layers[li], pj).weight
                do_m, di_m = int(w_m.shape[0]), int(w_m.shape[1])
                b_u += _exact_mr_tcq_bytes(do_m, di_m, np.full(do_m, 2.5, dtype=np.float32))
                b_gp += _exact_mr_tcq_bytes(do_m, di_m, gp_rates[(li, pj)])
        return b_gp, b_u

    b_gp_cur, b_u_cur = _tot_gp_vs_u25_bytes()
    while b_gp_cur > b_u_cur and gate_ptr < len(gate_rank_pool):
        # Downgrade small batch of 16 lowest-S_gate rows until strictly <= b_u_cur bytes!
        step_end = min(len(gate_rank_pool), gate_ptr + 16)
        while gate_ptr < step_end:
            _, li, r_i = gate_rank_pool[gate_ptr]
            gp_rates[(li, "gate_proj")][r_i] = 2.0
            gate_ptr += 1
        b_gp_cur, b_u_cur = _tot_gp_vs_u25_bytes()

    gp_proj_mean_rates = {
        pj: round(float(np.mean([gp_rates[(li, pj)].mean() for li in range(L)])), 4)
        for pj in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj")
    }
    gp_proj_mean_rates["down_proj"] = 2.5000
    print(f"[gp_crd_plan] Mean rates={gp_proj_mean_rates} | GP_bytes={b_gp_cur} <= Unif25_bytes={b_u_cur} (delta={b_gp_cur - b_u_cur} B)")
    del mlp_v0_cands, gate_rank_pool, up_rank_pool, q_rank_pool, v_head_pool, k_head_pool
    del gate_frechet_act, up_frechet_act, q_head_energy, v_group_energy, rope_pair_score
    _trim_host_ram()

    # --- Step C: Unified Clean-Manifold Layerwise Quantization Pass ---
    cfg_tcq = MRTCQConfig(s_bits=int(s_bits), t_blk=32, lut_seed=int(seed), cd_iters=0, gy_cd_iters=0)
    luts_tcq = MultiRateTCQ.train_gaussian_luts(s_bits=int(s_bits), seed=int(seed))

    n_seq, seq_len = int(calib_ids.shape[0]), int(calib_ids.shape[1])
    bs = 4
    backbone.embed_tokens.to(dev0)
    h_clean = torch.empty((n_seq, seq_len, d_model), dtype=model_dtype, device="cpu")
    for b0 in range(0, n_seq, bs):
        h_clean[b0 : min(n_seq, b0 + bs)].copy_(
            backbone.embed_tokens(calib_ids[b0 : b0 + bs].to(dev0)).detach().to("cpu", model_dtype)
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

    per_head_qk_defect: dict[int, dict[str, list[float]]] = {}
    m1_defect_rows: list[dict[str, Any]] = []
    non_fp_ckpts = ("quip_e8_25", "unif25", "tq_qjl25", "m3_static25", "v0_knrr25", "gp_crd_cd0", "gp_crd_cd1")
    bytes_by_ckpt = {k: 0 for k in non_fp_ckpts}
    total_params = 0

    for l_idx in range(L):
        tl0 = time.time()
        layer = backbone.layers[l_idx]
        fp16_lay = {p: get_layer_proj_module(layer, p).weight.detach().cpu().clone() for p in PROJ_NAMES}
        torch.save(fp16_lay, dirs["fp16_orig"] / f"layer_{l_idx:02d}.pt")
        del fp16_lay

        layer.to(dev0)
        layer.eval()
        d_q = int(layer.self_attn.o_proj.in_features)
        d_ffn_l = int(layer.mlp.down_proj.in_features)
        mlp_in_norm = _get_mlp_input_norm(layer)
        layer_mask = _get_layer_causal_mask(backbone, layer, c_mask, s_mask, layer_idx=l_idx)

        sig_qkv = torch.zeros((d_model, d_model), dtype=torch.float32, device=dev0)
        sig_o = torch.zeros((d_q, d_q), dtype=torch.float32, device=dev0)
        sig_mlp = torch.zeros((d_model, d_model), dtype=torch.float32, device=dev0)
        sig_dn = torch.zeros((d_ffn_l, d_ffn_l), dtype=torch.float32, device=dev0)
        n_tok = 0

        for b0 in range(0, n_seq, bs):
            b1 = min(n_seq, b0 + bs)
            hc = h_clean[b0:b1].to(dev0)
            pos_b = pos_ids.expand(hc.shape[0], -1)
            x_n = layer.input_layernorm(hc)
            pe_b = _compute_position_embeddings(backbone, x_n, pos_b, layer=layer, layer_idx=l_idx)
            x_o = _run_self_attn_capture_xo(layer, x_n, pos_b, pe_b, layer_mask)
            h_mid = _apply_attn_residual(layer, hc, layer.self_attn.o_proj(x_o))
            x_m = mlp_in_norm(h_mid)
            h_act = _apply_mlp_act(layer, layer.mlp.gate_proj(x_m)) * layer.mlp.up_proj(x_m)
            h_out = _apply_mlp_residual(layer, h_mid, layer.mlp.down_proj(h_act))
            h_clean[b0:b1].copy_(h_out.detach().to("cpu", model_dtype))

            xn0 = x_n.reshape(-1, d_model).to(torch.float32)
            xo0 = x_o.reshape(-1, d_q).to(torch.float32)
            xm0 = x_m.reshape(-1, d_model).to(torch.float32)
            hd0 = h_act.reshape(-1, d_ffn_l).to(torch.float32)
            sig_qkv.addmm_(xn0.t(), xn0)
            sig_o.addmm_(xo0.t(), xo0)
            sig_mlp.addmm_(xm0.t(), xm0)
            sig_dn.addmm_(hd0.t(), hd0)
            n_tok += int(xn0.shape[0])
            del hc, pos_b, x_n, pe_b, x_o, h_mid, x_m, h_act, h_out, xn0, xo0, xm0, hd0

        inv_tok = 1.0 / float(max(1, n_tok))
        sig_qkv.mul_(inv_tok)
        sig_o.mul_(inv_tok)
        sig_mlp.mul_(inv_tok)
        sig_dn.mul_(inv_tok)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        _, r_in_qkv = get_proj_rotations_v3("q_proj", r1=r1, r4=r4, r2_v=None, r2_o=None)
        _, r_in_o = get_proj_rotations_v3("o_proj", r1=r1, r4=r4, r2_v=None, r2_o=None)
        _, r_in_mlp = get_proj_rotations_v3("gate_proj", r1=r1, r4=r4, r2_v=None, r2_o=None)
        hrot_qkv, cinv_qkv = _build_hrot_and_cinv(sig_qkv, r_in_qkv, inplace_sigma=False)
        hrot_o, cinv_o = _build_hrot_and_cinv(sig_o, r_in_o, inplace_sigma=False)
        hrot_mlp, cinv_mlp = _build_hrot_and_cinv(sig_mlp, r_in_mlp, inplace_sigma=False)

        lay_dicts: dict[str, dict[str, torch.Tensor]] = {k: {} for k in non_fp_ckpts}
        per_head_qk_defect[l_idx] = {}

        for proj in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj"):
            mod = get_layer_proj_module(layer, proj)
            w_orig = mod.weight.detach().to(torch.float32)
            d_out_p, d_in_p = int(w_orig.shape[0]), int(w_orig.shape[1])
            total_params += int(w_orig.numel())
            r_out, r_in = get_proj_rotations_v3(proj, r1=r1, r4=r4, r2_v=None, r2_o=None)
            if proj in ("q_proj", "k_proj", "v_proj"):
                h_src, hrot_use, cinv_use = sig_qkv, hrot_qkv, cinv_qkv
            elif proj == "o_proj":
                h_src, hrot_use, cinv_use = sig_o, hrot_o, cinv_o
            else:
                h_src, hrot_use, cinv_use = sig_mlp, hrot_mlp, cinv_mlp

            w_rot = _rotate_weight_local(w_orig, r_out, r_in)

            # 1. QuIP# E8P 2.5000 bpw (reusing exact shared cinv_use!)
            w_qe8, pb_qe8 = _quip_sharp_e8_from_cinv(w_rot, cinv_use, r_out, r_in, target_bpw=2.50)
            lay_dicts["quip_e8_25"][proj] = w_qe8.to("cpu", model_dtype)
            bytes_by_ckpt["quip_e8_25"] += pb_qe8
            del w_qe8

            # 2. QTIP Uniform 2.50b (rotated w_rot_25 reused for fast exact row splicing!)
            w_rot_25 = _qtip_rot_uniform_rows(w_rot, cinv_use, 2.5, cfg_tcq, luts_tcq)
            w_u25 = _unrotate_weight(w_rot_25, r_out, r_in)
            pb_u25 = _exact_mr_tcq_bytes(d_out_p, d_in_p, np.full(d_out_p, 2.5, dtype=np.float32))
            lay_dicts["unif25"][proj] = w_u25.to("cpu", model_dtype)
            bytes_by_ckpt["unif25"] += pb_u25

            # Record exact 7-projection M1 defect law across ALL 5 models!
            eta_u25, dp_u25 = _compute_h_defect(w_orig, w_u25, h_src)
            m1_defect_rows.append({"layer": l_idx, "proj": proj, "eta_H_25": eta_u25, "delta_perp_25": dp_u25})

            if proj in ("q_proj", "k_proj"):
                nh_p = n_q if proj == "q_proj" else n_kv
                err = w_orig - w_u25
                rwx = ((w_orig @ h_src) * w_orig).sum(dim=1).reshape(nh_p, d_h).sum(dim=1)
                rex = ((err @ h_src) * err).sum(dim=1).reshape(nh_p, d_h).sum(dim=1)
                rip = ((w_u25 @ h_src) * err).sum(dim=1).reshape(nh_p, d_h).sum(dim=1)
                sfx = "Q" if proj == "q_proj" else "K"
                per_head_qk_defect[l_idx][f"eta_{sfx}"] = (rex / rwx.clamp_min(1e-12)).detach().cpu().tolist()
                per_head_qk_defect[l_idx][f"dp_{sfx}"] = (rip / rwx.clamp_min(1e-12)).detach().cpu().tolist()

            # 3. TurboQuant QJL on Q & K (other projections inherit unif25 via diff-only fallback!)
            if proj in ("q_proj", "k_proj"):
                w_tq, pb_tq = _turboquant_qjl_250(w_rot, cinv_use, r_out, r_in, cfg_tcq, luts_tcq)
                lay_dicts["tq_qjl25"][proj] = w_tq.to("cpu", model_dtype)
                bytes_by_ckpt["tq_qjl25"] += pb_tq
                del w_tq
            else:
                bytes_by_ckpt["tq_qjl25"] += pb_u25

            # 4. Exact row-independent subset Viterbi for {m3_static25, v0_knrr25, gp_crd_cd0} across rates {2.0, 3.0, 3.5, 4.0}!
            rr_gp = gp_rates[(l_idx, proj)]
            rr_by_plan: dict[str, np.ndarray] = {"gp_crd_cd0": rr_gp}
            for v0_name, (up_m, dn_m) in v0_plans.items():
                rr_v = np.full(d_out_p, 2.5, dtype=np.float32)
                if (l_idx, proj) in up_m:
                    rr_v[up_m[(l_idx, proj)]] = 3.5
                if (l_idx, proj) in dn_m:
                    rr_v[dn_m[(l_idx, proj)]] = 2.0
                rr_by_plan[v0_name] = rr_v

            sub_cache: dict[float, tuple[np.ndarray, torch.Tensor]] = {}
            for target_r in (2.0, 3.0, 3.5, 4.0):
                union_m = np.zeros(d_out_p, dtype=bool)
                for rr_vec in rr_by_plan.values():
                    union_m |= (rr_vec == target_r)
                u_idx = np.flatnonzero(union_m)
                if len(u_idx) > 0:
                    lut_pos = np.full(d_out_p, -1, dtype=np.int64)
                    lut_pos[u_idx] = np.arange(len(u_idx))
                    w_sub = _qtip_rot_uniform_rows(
                        w_rot[torch.tensor(u_idx, dtype=torch.long, device=w_rot.device)],
                        cinv_use,
                        target_r,
                        cfg_tcq,
                        luts_tcq,
                    )
                    sub_cache[target_r] = (lut_pos, w_sub)

            for p_name, rr_vec in rr_by_plan.items():
                if np.all(rr_vec == 2.5):
                    bytes_by_ckpt[p_name] += pb_u25
                else:
                    w_mix_rot = w_rot_25.clone()
                    for target_r, (lut_pos, w_sub) in sub_cache.items():
                        r_rows = np.flatnonzero(rr_vec == target_r)
                        if len(r_rows) > 0:
                            w_mix_rot[torch.tensor(r_rows, dtype=torch.long, device=w_rot.device)] = w_sub[
                                torch.tensor(lut_pos[r_rows], dtype=torch.long, device=w_rot.device)
                            ]
                    pb_mix = _exact_mr_tcq_bytes(d_out_p, d_in_p, rr_vec)
                    w_mix = _unrotate_weight(w_mix_rot, r_out, r_in)
                    lay_dicts[p_name][proj] = w_mix.to("cpu", model_dtype)
                    bytes_by_ckpt[p_name] += pb_mix
                    del w_mix_rot, w_mix
            del sub_cache

            # 5. Pivot v1b Flagship: GP-CRD + Clean-Manifold cd_iters=1 + Closed-Form FP16 Row-Scale Polish!
            w_gp_cd1, pb_gp_cd1 = _qtip_clean_cd_rows(w_rot, hrot_use, cinv_use, rr_gp, r_out, r_in, cfg_tcq, luts_tcq, cd_iters=1)
            eta_cd1, _ = _compute_h_defect(w_orig, w_gp_cd1, h_src)
            m1_defect_rows[-1]["eta_H_gp_crd_cd1"] = eta_cd1
            lay_dicts["gp_crd_cd1"][proj] = w_gp_cd1.to("cpu", model_dtype)
            bytes_by_ckpt["gp_crd_cd1"] += pb_gp_cd1
            del w_orig, w_rot, w_rot_25, w_u25, w_gp_cd1

        del sig_qkv, sig_o, sig_mlp, hrot_qkv, hrot_o, hrot_mlp, cinv_qkv, cinv_o, cinv_mlp
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Down_proj: keep 100% on dev0 (0 GiB Host CPU RAM temporaries; peak VRAM <= 5.7 GiB out of 14.5 GiB free!)
        w_dn_gpu = layer.mlp.down_proj.weight.detach().to(dev0, torch.float32)
        d_out_d, d_in_d = int(w_dn_gpu.shape[0]), int(w_dn_gpu.shape[1])
        total_params += int(w_dn_gpu.numel())
        layer.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        r_out_d, r_in_d = get_proj_rotations_v3("down_proj", r1=r1, r4=r4, r2_v=None, r2_o=None)
        w_rot_dn = _rotate_weight_local(w_dn_gpu, r_out_d, r_in_d)
        hrot_dn, cinv_dn = _build_hrot_and_cinv(sig_dn, r_in_d, inplace_sigma=False, keep_hrot_cpu=False)

        # QuIP# E8P down_proj
        w_dn_qe8, pb_dn_qe8 = _quip_sharp_e8_from_cinv(w_rot_dn, cinv_dn, r_out_d, r_in_d, target_bpw=2.50)
        lay_dicts["quip_e8_25"]["down_proj"] = w_dn_qe8.to("cpu", model_dtype)
        bytes_by_ckpt["quip_e8_25"] += pb_dn_qe8
        del w_dn_qe8

        # QTIP 2.5b down_proj (cd=0)
        w_dn_rot25 = _qtip_rot_uniform_rows(w_rot_dn, cinv_dn, 2.5, cfg_tcq, luts_tcq)
        wd25 = _unrotate_weight(w_dn_rot25, r_out_d, r_in_d)
        del w_dn_rot25
        rr_dn25 = np.full(d_out_d, 2.5, dtype=np.float32)
        pb_dn_u25 = _exact_mr_tcq_bytes(d_out_d, d_in_d, rr_dn25)
        eta_dn25, dp_dn25 = _compute_h_defect(w_dn_gpu, wd25, sig_dn)
        lay_dicts["unif25"]["down_proj"] = wd25.to("cpu", model_dtype)
        del wd25

        # GP-CRD CleanCD down_proj (cd=1)
        wd_cd1, pb_dn_cd1 = _qtip_clean_cd_rows(w_rot_dn, hrot_dn, cinv_dn, rr_dn25, r_out_d, r_in_d, cfg_tcq, luts_tcq, cd_iters=1)
        del w_rot_dn, cinv_dn, hrot_dn
        eta_dncd1, _ = _compute_h_defect(w_dn_gpu, wd_cd1, sig_dn)
        m1_defect_rows.append({"layer": l_idx, "proj": "down_proj", "eta_H_25": eta_dn25, "delta_perp_25": dp_dn25, "eta_H_gp_crd_cd1": eta_dncd1})
        lay_dicts["gp_crd_cd1"]["down_proj"] = wd_cd1.to("cpu", model_dtype)
        del w_dn_gpu, sig_dn, wd_cd1

        for k in non_fp_ckpts:
            if k not in ("quip_e8_25", "gp_crd_cd1"):
                bytes_by_ckpt[k] += pb_dn_u25
            elif k == "gp_crd_cd1":
                bytes_by_ckpt[k] += pb_dn_cd1
            torch.save(lay_dicts[k], dirs[k] / f"layer_{l_idx:02d}.pt")
        del lay_dicts
        if (l_idx % 4 == 0) or (l_idx == L - 1):
            _trim_host_ram()
            print(f"[quant] Layer {l_idx:02d}/{L-1} done in {time.time()-tl0:.1f}s | elapsed={time.time()-t0:.1f}s", flush=True)
        elif torch.cuda.is_available():
            torch.cuda.empty_cache()

    del h_clean
    _trim_host_ram()

    assert bytes_by_ckpt["gp_crd_cd0"] <= bytes_by_ckpt["unif25"], f"Byte parity violated: {bytes_by_ckpt['gp_crd_cd0']} > {bytes_by_ckpt['unif25']}"
    assert bytes_by_ckpt["gp_crd_cd1"] <= bytes_by_ckpt["unif25"], f"Byte parity violated: {bytes_by_ckpt['gp_crd_cd1']} > {bytes_by_ckpt['unif25']}"

    bpw_map = {k: round(8.0 * b / max(1, total_params), 4) for k, b in bytes_by_ckpt.items()}
    print(f"[quant] All 7 quantized checkpoints built in {time.time()-t0:.1f}s | BPWs={bpw_map}")
    return {
        "dirs": dirs,
        "bpw_map": bpw_map,
        "bytes_by_ckpt": bytes_by_ckpt,
        "gp_proj_mean_rates": gp_proj_mean_rates,
        "per_head_qk_defect": per_head_qk_defect,
        "m1_defect_rows": m1_defect_rows,
    }


def load_ckpt_into_model(
    model: nn.Module,
    ckpt_dir: Path,
    fallback_dn_dir: Path | None = None,
    orig_bias_map: dict[tuple[int, str], torch.Tensor] | None = None,
) -> None:
    backbone = _get_backbone(model)
    scale_meta_path = ckpt_dir / "row_scales.pt"
    scale_meta = torch.load(scale_meta_path, map_location="cpu", weights_only=True) if scale_meta_path.exists() else None
    actual_dir = Path(scale_meta["src_dir"]) if scale_meta is not None else ckpt_dir

    for li, layer in enumerate(backbone.layers):
        payload = torch.load(actual_dir / f"layer_{li:02d}.pt", map_location="cpu", weights_only=True)
        p_fb: dict[str, torch.Tensor] | None = None
        if fallback_dn_dir is not None and any(proj not in payload for proj in PROJ_NAMES):
            p_fb = torch.load(fallback_dn_dir / f"layer_{li:02d}.pt", map_location="cpu", weights_only=True)
        for proj in PROJ_NAMES:
            mod = get_layer_proj_module(layer, proj)
            w_src = payload[proj] if proj in payload else p_fb[proj]
            if scale_meta is not None and scale_meta.get("best_step", 0) > 0:
                s_mult = scale_meta["scales"][f"{li}.{proj}"].to(torch.float32)
                w_src = (w_src.to(torch.float32) * s_mult.unsqueeze(1)).to(w_src.dtype)
            mod.weight.data.copy_(w_src.to(device=mod.weight.device, dtype=mod.weight.dtype))
            if orig_bias_map is not None and (li, proj) in orig_bias_map and mod.bias is not None:
                mod.bias.data.copy_(orig_bias_map[(li, proj)].to(device=mod.bias.device, dtype=mod.bias.dtype))
        del payload, p_fb


@torch.no_grad()
def fit_zero_overhead_calibrations_and_m1_probe(
    model: nn.Module,
    spec: Any,
    dirs: dict[str, Path],
    calib_passages: list[dict[str, Any]],
    per_head_qk_defect: dict[int, dict[str, list[float]]],
    target_ckpt_key: str = "unif25",
) -> dict[str, Any]:
    """Fit TurboQuant 1/c, QuantVLA ATM+OHB, v0 K-NRR Regime I, and Non-BOS Theorem-2 Branch Damping + full M1 cross-probe!"""
    backbone = _get_backbone(model)
    L = len(backbone.layers)
    n_q = int(spec.num_attention_heads)
    n_kv = int(spec.num_key_value_heads)
    gqa = n_q // n_kv
    d_h = int(spec.resolved_head_dim)
    has_qknorm = hasattr(backbone.layers[0].self_attn, "q_norm") and (backbone.layers[0].self_attn.q_norm is not None)

    fp_cache = dirs["fp16_orig"].parent / "m2_fit_fp16"
    if fp_cache.exists():
        shutil.rmtree(fp_cache)
    fp_cache.mkdir(parents=True, exist_ok=True)

    load_ckpt_into_model(model, dirs["fp16_orig"])
    hooks = shard_model_2gpu(model)
    dev0 = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    try:
        for pi, p in enumerate(calib_passages):
            ids_t = torch.tensor([p["input_ids"]], dtype=torch.long, device=dev0)
            T = int(ids_t.shape[1])
            pos_ids = torch.arange(T, dtype=torch.long, device=dev0).unsqueeze(0)
            caps: dict[int, dict[str, torch.Tensor]] = {}
            phooks = []
            for li in range(L):
                def _mk_l(li_loc):
                    def _f(mod, args, kwargs):
                        hv = args[0] if len(args) > 0 else kwargs.get("hidden_states")
                        caps[li_loc] = {"h_in": hv.detach().cpu()}
                    return _f
                def _mk_o(li_loc):
                    def _f(mod, args, kwargs):
                        xv = args[0] if len(args) > 0 else kwargs.get("hidden_states")
                        caps[li_loc]["x_o"] = xv.detach().cpu()
                    return _f
                phooks.append(backbone.layers[li].register_forward_pre_hook(_mk_l(li), with_kwargs=True))
                phooks.append(backbone.layers[li].self_attn.o_proj.register_forward_pre_hook(_mk_o(li), with_kwargs=True))
            try:
                _ = backbone(input_ids=ids_t, use_cache=False)
            finally:
                for ph in phooks:
                    ph.remove()

            rot_mod = getattr(backbone, "rotary_emb", None)
            rot_bufs = list(rot_mod.buffers()) if rot_mod is not None else []
            rot_dev = rot_bufs[0].device if rot_bufs else dev0
            q_positions = [T // 2, (3 * T) // 4, T - 8, T - 1]
            saved_p: dict[int, dict[str, Any]] = {}
            for li in range(L):
                layer = backbone.layers[li]
                ldev = next(layer.parameters()).device
                h_in = caps[li]["h_in"].to(ldev)
                x_o = caps[li]["x_o"].to(ldev)
                xn = layer.input_layernorm(h_in)
                attn = layer.self_attn
                pe = _compute_position_embeddings(backbone, h_in[:, :2].to(rot_dev), pos_ids.to(rot_dev), layer=layer, layer_idx=li)
                cos_a, sin_a = pe[0].to(ldev, torch.float32), pe[1].to(ldev, torch.float32)

                q_f = attn.q_proj(xn[:, q_positions, :]).view(1, len(q_positions), n_q, d_h)
                k_f = attn.k_proj(xn).view(1, T, n_kv, d_h)
                v_f = attn.v_proj(xn).view(1, T, n_kv, d_h).transpose(1, 2).to(torch.float32).repeat_interleave(gqa, dim=1)
                if has_qknorm:
                    q_f = attn.q_norm(q_f)
                    k_f = attn.k_norm(k_f)
                qr = _apply_rope_single(q_f.transpose(1, 2).to(torch.float32), cos_a[:, q_positions, :], sin_a[:, q_positions, :])
                kr = _apply_rope_single(k_f.transpose(1, 2).to(torch.float32), cos_a, sin_a).repeat_interleave(gqa, dim=1)
                logits_qp = torch.matmul(qr, kr.transpose(-1, -2)).squeeze(0) / math.sqrt(d_h)
                for qi_idx, qp_val in enumerate(q_positions):
                    if qp_val + 1 < T:
                        logits_qp[:, qi_idx, qp_val + 1 :] = -1e9
                probs_qp = torch.softmax(logits_qp, dim=-1)
                o_qp = torch.matmul(probs_qp, v_f.squeeze(0))

                # Strictly non-BOS positions (t >= 16) for branch stats!
                s_pos = torch.tensor([16, T // 4, T // 2, (3 * T) // 4, T - 1], device=ldev).clamp(1, T - 1)
                vo_s = attn.o_proj(x_o[:, s_pos, :])[0].to(torch.float32).detach().cpu()
                h_mid = _apply_attn_residual(layer, h_in[:, s_pos, :], vo_s.to(ldev, h_in.dtype).unsqueeze(0))
                xm_s = _get_mlp_input_norm(layer)(h_mid)
                mlp_s = layer.mlp.down_proj(_apply_mlp_act(layer, layer.mlp.gate_proj(xm_s)) * layer.mlp.up_proj(xm_s))[0].to(torch.float32).detach().cpu()

                k_bg = kr.squeeze(0)[:, 8 : max(10, T - 8), :]
                k_bg_c = k_bg - k_bg.mean(dim=1, keepdim=True)
                k_rms = k_bg_c.norm(dim=-1).pow(2).mean(dim=1).sqrt()
                q_nrm = qr.squeeze(0)[:, -1, :].norm(dim=-1)
                sig_iso = ((q_nrm * k_rms) / float(d_h)).clamp_min(1e-6).detach().cpu()

                saved_p[li] = {
                    "logits_last": logits_qp[:, -1, :].detach().cpu().to(torch.float16),
                    "o_qp": o_qp.detach().cpu().to(torch.float16),
                    "vo_s": vo_s,
                    "mlp_s": mlp_s,
                    "h_bos": h_in[0, 0].detach().cpu().to(torch.float16),
                    "h_s": h_in[0, s_pos].detach().cpu().to(torch.float16),
                    "sig_iso": sig_iso.to(torch.float32),
                }
                del h_in, x_o, xn, q_f, k_f, v_f, qr, kr, logits_qp, probs_qp, o_qp
            caps.clear()
            torch.save(saved_p, fp_cache / f"p_{pi:02d}.pt")
            del ids_t, saved_p
    finally:
        unshard_model_to_cpu(model, hooks)

    load_ckpt_into_model(model, dirs[target_ckpt_key], fallback_dn_dir=dirs["unif25"])
    hooks = shard_model_2gpu(model)

    gammas_grid = np.linspace(0.60, 2.50, 39)
    mse_grid = np.zeros((L, n_q, len(gammas_grid)), dtype=np.float64)
    mse_grid_k1 = np.zeros((L, n_q, len(gammas_grid)), dtype=np.float64)
    mse_grid_k4 = np.zeros((L, n_q, len(gammas_grid)), dtype=np.float64)
    ofp_sq_sum = np.zeros((L, n_q), dtype=np.float64)
    c_slope_sum = np.zeros((L, n_q), dtype=np.float64)
    atm_ratio_sum = np.zeros((L, n_q), dtype=np.float64)
    kappa_sum = np.zeros((L, n_q), dtype=np.float64)
    snr_fp_sum = np.zeros((L, n_q), dtype=np.float64)
    snr_q_sum = np.zeros((L, n_q), dtype=np.float64)
    ndl_mass_k1_sum = np.zeros((L, n_q), dtype=np.float64)
    rho_bos_sum = np.zeros(L, dtype=np.float64)
    rho_tok_sum = np.zeros(L, dtype=np.float64)
    bos_norm_ratio_sum = np.zeros(L, dtype=np.float64)
    n_k1_cnt = 0

    vo_num = np.zeros(L, dtype=np.float64)
    vo_den = np.zeros(L, dtype=np.float64)
    vo_tsq = np.zeros(L, dtype=np.float64)
    mlp_num = np.zeros(L, dtype=np.float64)
    mlp_den = np.zeros(L, dtype=np.float64)
    mlp_tsq = np.zeros(L, dtype=np.float64)

    gamma_K_per_layer: list[np.ndarray] = []
    for li in range(L):
        ek = np.array(per_head_qk_defect[li]["eta_K"])
        dk = np.array(per_head_qk_defect[li]["dp_K"])
        gk = np.clip(1.0 / np.maximum(0.5, 1.0 - ek - dk), 1.0, 1.30) if not has_qknorm else np.ones(n_kv, dtype=np.float64)
        gamma_K_per_layer.append(gk)

    try:
        for pi, p in enumerate(calib_passages):
            ids_t = torch.tensor([p["input_ids"]], dtype=torch.long, device=dev0)
            T = int(ids_t.shape[1])
            pos_ids = torch.arange(T, dtype=torch.long, device=dev0).unsqueeze(0)
            q_positions = [T // 2, (3 * T) // 4, T - 8, T - 1]
            caps: dict[int, dict[str, torch.Tensor]] = {}
            phooks = []
            for li in range(L):
                def _mk_l(li_loc):
                    def _f(mod, args, kwargs):
                        hv = args[0] if len(args) > 0 else kwargs.get("hidden_states")
                        caps[li_loc] = {"h_in": hv.detach().cpu()}
                    return _f
                def _mk_o(li_loc):
                    def _f(mod, args, kwargs):
                        xv = args[0] if len(args) > 0 else kwargs.get("hidden_states")
                        caps[li_loc]["x_o"] = xv.detach().cpu()
                    return _f
                phooks.append(backbone.layers[li].register_forward_pre_hook(_mk_l(li), with_kwargs=True))
                phooks.append(backbone.layers[li].self_attn.o_proj.register_forward_pre_hook(_mk_o(li), with_kwargs=True))
            try:
                _ = backbone(input_ids=ids_t, use_cache=False)
            finally:
                for ph in phooks:
                    ph.remove()

            fp_ref = torch.load(fp_cache / f"p_{pi:02d}.pt", map_location="cpu", weights_only=True)
            rot_mod = getattr(backbone, "rotary_emb", None)
            rot_bufs = list(rot_mod.buffers()) if rot_mod is not None else []
            rot_dev = rot_bufs[0].device if rot_bufs else dev0
            if p["K"] == 1:
                n_k1_cnt += 1

            for li in range(L):
                layer = backbone.layers[li]
                ldev = next(layer.parameters()).device
                h_in = caps[li]["h_in"].to(ldev)
                x_o = caps[li]["x_o"].to(ldev)
                xn = layer.input_layernorm(h_in)
                attn = layer.self_attn
                pe = _compute_position_embeddings(backbone, h_in[:, :2].to(rot_dev), pos_ids.to(rot_dev), layer=layer, layer_idx=li)
                cos_a, sin_a = pe[0].to(ldev, torch.float32), pe[1].to(ldev, torch.float32)

                wq, wk, wv = attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight
                bq, bk, bv = attn.q_proj.bias, attn.k_proj.bias, attn.v_proj.bias
                q_wx = F.linear(xn[:, q_positions, :], wq, None).view(1, len(q_positions), n_q, d_h)
                k_wx = F.linear(xn, wk, None).view(1, T, n_kv, d_h)
                v_f = F.linear(xn, wv, bv).view(1, T, n_kv, d_h).transpose(1, 2).to(torch.float32).repeat_interleave(gqa, dim=1)

                q_raw = (q_wx[:, -1:, :, :] + bq.view(1, 1, n_q, d_h)) if bq is not None else q_wx[:, -1:, :, :]
                k_raw = (k_wx + bk.view(1, 1, n_kv, d_h)) if bk is not None else k_wx
                if has_qknorm:
                    q_raw = attn.q_norm(q_raw)
                    k_raw = attn.k_norm(k_raw)
                qr_raw = _apply_rope_single(q_raw.transpose(1, 2).to(torch.float32), cos_a[:, T - 1 : T], sin_a[:, T - 1 : T])
                kr_raw = _apply_rope_single(k_raw.transpose(1, 2).to(torch.float32), cos_a, sin_a).repeat_interleave(gqa, dim=1)
                a_q_last = (torch.matmul(qr_raw, kr_raw.transpose(-1, -2)).squeeze(2).squeeze(0) / math.sqrt(d_h)).detach().cpu().numpy()
                a_fp_last = fp_ref[li]["logits_last"].to(torch.float32).numpy()

                nb_fp = a_fp_last[:, 8 : max(10, T - 8)]
                nb_q = a_q_last[:, 8 : max(10, T - 8)]
                std_fp_bg = np.maximum(1e-6, np.std(nb_fp, axis=1))
                std_q_bg = np.maximum(1e-6, np.std(nb_q, axis=1))
                cov = np.mean((nb_fp - nb_fp.mean(axis=1, keepdims=True)) * (nb_q - nb_q.mean(axis=1, keepdims=True)), axis=1)
                c_slope_sum[li] += cov / np.maximum(1e-8, np.var(nb_fp, axis=1))
                atm_ratio_sum[li] += std_fp_bg / std_q_bg
                kappa_sum[li] += std_fp_bg / np.maximum(1e-6, fp_ref[li]["sig_iso"].numpy())

                s_pos_cpu = torch.tensor([16, T // 4, T // 2, (3 * T) // 4, T - 1]).clamp(1, T - 1)
                hb_fp = fp_ref[li]["h_bos"].to(torch.float32)
                hb_q = caps[li]["h_in"][0, 0].to(torch.float32)
                ht_fp = fp_ref[li]["h_s"].to(torch.float32)
                ht_q = caps[li]["h_in"][0, s_pos_cpu].to(torch.float32)
                rho_bos_sum[li] += float(F.cosine_similarity(hb_fp.unsqueeze(0), hb_q.unsqueeze(0), dim=-1).item())
                rho_tok_sum[li] += float(F.cosine_similarity(ht_fp, ht_q, dim=-1).mean().item())
                bos_norm_ratio_sum[li] += float(hb_fp.norm().item() / max(1e-6, ht_fp.norm(dim=-1).mean().item()))

                if p["K"] == 1:
                    s0, s1 = p["needle_spans"][0]
                    pfp = np.exp(a_fp_last - a_fp_last.max(axis=1, keepdims=True))
                    pfp /= pfp.sum(axis=1, keepdims=True)
                    ndl_mass_k1_sum[li] += pfp[:, s0:s1].sum(axis=1)
                    bj = s0 + np.argmax(a_fp_last[:, s0:s1], axis=1)
                    snr_fp_sum[li] += np.maximum(0.0, a_fp_last[np.arange(n_q), bj] - nb_fp.mean(axis=1)) / std_fp_bg
                    snr_q_sum[li] += np.maximum(0.0, a_q_last[np.arange(n_q), bj] - nb_q.mean(axis=1)) / std_q_bg

                gk_t = torch.tensor(gamma_K_per_layer[li], device=ldev, dtype=k_wx.dtype).view(1, 1, n_kv, 1)
                k_knrr = (k_wx * gk_t + bk.view(1, 1, n_kv, d_h)) if bk is not None else (k_wx * gk_t)
                if has_qknorm:
                    k_knrr = attn.k_norm(k_knrr)
                kr_knrr = _apply_rope_single(k_knrr.transpose(1, 2).to(torch.float32), cos_a, sin_a).repeat_interleave(gqa, dim=1)

                if has_qknorm:
                    q_normed = attn.q_norm(q_wx)
                    qr_w = _apply_rope_single(q_normed.transpose(1, 2).to(torch.float32), cos_a[:, q_positions, :], sin_a[:, q_positions, :])
                    logits_w = torch.matmul(qr_w, kr_knrr.transpose(-1, -2)).squeeze(0) / math.sqrt(d_h)
                    logits_b = torch.zeros_like(logits_w)
                else:
                    qr_w = _apply_rope_single(q_wx.transpose(1, 2).to(torch.float32), cos_a[:, q_positions, :], sin_a[:, q_positions, :])
                    logits_w = torch.matmul(qr_w, kr_knrr.transpose(-1, -2)).squeeze(0) / math.sqrt(d_h)
                    if bq is not None:
                        bq_exp = bq.view(1, 1, n_q, d_h).expand(1, len(q_positions), n_q, d_h)
                        qr_b = _apply_rope_single(bq_exp.transpose(1, 2).to(torch.float32), cos_a[:, q_positions, :], sin_a[:, q_positions, :])
                        logits_b = torch.matmul(qr_b, kr_knrr.transpose(-1, -2)).squeeze(0) / math.sqrt(d_h)
                    else:
                        logits_b = torch.zeros_like(logits_w)

                o_fp_qp = fp_ref[li]["o_qp"].to(ldev, torch.float32)
                ofp_sq_sum[li] += o_fp_qp.pow(2).sum(dim=(1, 2)).detach().cpu().numpy()
                v_sq0 = v_f.squeeze(0)

                for gi_idx, g_val in enumerate(gammas_grid):
                    lg = logits_w * float(g_val) + logits_b
                    for qi_idx, qp_val in enumerate(q_positions):
                        if qp_val + 1 < T:
                            lg[:, qi_idx, qp_val + 1 :] = -1e9
                    pr = torch.softmax(lg, dim=-1)
                    oh = torch.matmul(pr, v_sq0)
                    err_g = (oh - o_fp_qp).pow(2).sum(dim=(1, 2)).detach().cpu().numpy()
                    mse_grid[li, :, gi_idx] += err_g
                    if p["K"] == 1:
                        mse_grid_k1[li, :, gi_idx] += err_g
                    else:
                        mse_grid_k4[li, :, gi_idx] += err_g

                s_pos = torch.tensor([16, T // 4, T // 2, (3 * T) // 4, T - 1], device=ldev).clamp(1, T - 1)
                vo_h = attn.o_proj(x_o[:, s_pos, :])[0].to(torch.float32).detach().cpu().numpy()
                vo_t = fp_ref[li]["vo_s"].numpy()
                vo_num[li] += float(np.sum(vo_t * vo_h))
                vo_den[li] += float(np.sum(vo_h * vo_h))
                vo_tsq[li] += float(np.sum(vo_t * vo_t))

                h_mid = _apply_attn_residual(layer, h_in[:, s_pos, :], torch.tensor(vo_h, device=ldev, dtype=h_in.dtype).unsqueeze(0))
                xm_s = _get_mlp_input_norm(layer)(h_mid)
                mlp_h = layer.mlp.down_proj(_apply_mlp_act(layer, layer.mlp.gate_proj(xm_s)) * layer.mlp.up_proj(xm_s))[0].to(torch.float32).detach().cpu().numpy()
                mlp_t = fp_ref[li]["mlp_s"].numpy()
                mlp_num[li] += float(np.sum(mlp_t * mlp_h))
                mlp_den[li] += float(np.sum(mlp_h * mlp_h))
                mlp_tsq[li] += float(np.sum(mlp_t * mlp_t))

                del h_in, x_o, xn, q_wx, k_wx, v_f
            caps.clear()
            del ids_t, fp_ref
    finally:
        unshard_model_to_cpu(model, hooks)
        shutil.rmtree(fp_cache, ignore_errors=True)

    n_p = len(calib_passages)
    reg_pen = 0.015 * ((gammas_grid[None, None, :] - 1.0) ** 2) * ofp_sq_sum[:, :, None]
    gamma_Q_knrr = gammas_grid[np.argmin(mse_grid + reg_pen, axis=-1)]
    c_mean = c_slope_sum / n_p
    gamma_tq_1_over_c = np.clip(1.0 / np.maximum(0.40, c_mean), 0.70, 2.40)
    alpha_atm = np.clip(atm_ratio_sum / n_p, 0.60, 2.60)

    beta_ohb_vo = np.clip(np.sqrt(vo_tsq / np.maximum(1e-12, vo_den)), 0.90, 1.35)
    beta_ohb_mlp = np.clip(np.sqrt(mlp_tsq / np.maximum(1e-12, mlp_den)), 0.90, 1.35)
    lam_opt_vo = np.clip(vo_num / np.maximum(1e-12, vo_den), 0.88, 1.01)
    lam_opt_mlp = np.clip(mlp_num / np.maximum(1e-12, mlp_den), 0.85, 1.01)

    ndl_m_k1 = ndl_mass_k1_sum / max(1, n_k1_cnt)
    ret_mask = ndl_m_k1 >= 0.08
    kap_mean = kappa_sum / n_p
    snr_fp_m = snr_fp_sum / max(1, n_k1_cnt)
    snr_q_m = snr_q_sum / max(1, n_k1_cnt)
    snr_drop_arr = (snr_fp_m - snr_q_m) / np.maximum(1e-5, snr_fp_m)
    gamma_Q_k1 = gammas_grid[np.argmin(mse_grid_k1 + 0.5 * reg_pen, axis=-1)]
    gamma_Q_k4 = gammas_grid[np.argmin(mse_grid_k4 + 0.5 * reg_pen, axis=-1)]

    m1_cross_probe = {
        "n_retrieval_heads": int(ret_mask.sum()),
        "kappa_retrieval_mean": round(float(kap_mean[ret_mask].mean()) if ret_mask.any() else float(kap_mean.mean()), 4),
        "kappa_soft_mean": round(float(kap_mean[~ret_mask].mean()) if (~ret_mask).any() else float(kap_mean.mean()), 4),
        "snr_drop_250_retrieval_pct": round(100.0 * (float(snr_drop_arr[ret_mask].mean()) if ret_mask.any() else float(snr_drop_arr.mean())), 2),
        "rho_bos_final_layer": round(float(rho_bos_sum[-1] / n_p), 5),
        "rho_tok_final_layer": round(float(rho_tok_sum[-1] / n_p), 5),
        "bos_norm_ratio_median": round(float(np.median(bos_norm_ratio_sum / n_p)), 2),
        "gamma_star_k1_retrieval_mean": round(float(gamma_Q_k1[ret_mask].mean()) if ret_mask.any() else float(gamma_Q_k1.mean()), 4),
        "gamma_star_k4_retrieval_mean": round(float(gamma_Q_k4[ret_mask].mean()) if ret_mask.any() else float(gamma_Q_k4.mean()), 4),
        "lam_opt_vo_mean": round(float(lam_opt_vo.mean()), 4),
        "lam_opt_mlp_mean": round(float(lam_opt_mlp.mean()), 4),
        "beta_ohb_vo_mean": round(float(beta_ohb_vo.mean()), 4),
        "beta_ohb_mlp_mean": round(float(beta_ohb_mlp.mean()), 4),
    }

    return {
        "has_qknorm": has_qknorm,
        "gamma_K_knrr": gamma_K_per_layer,
        "gamma_Q_knrr": gamma_Q_knrr,
        "gamma_tq_1_over_c": gamma_tq_1_over_c,
        "alpha_atm": alpha_atm,
        "beta_ohb_vo": beta_ohb_vo,
        "beta_ohb_mlp": beta_ohb_mlp,
        "lam_opt_vo": lam_opt_vo,
        "lam_opt_mlp": lam_opt_mlp,
        "m1_cross_probe": m1_cross_probe,
    }


def run_oom_proof_proximal_scale_fold(
    model: nn.Module,
    dirs: dict[str, Path],
    calib_ids: torch.Tensor,
    src_ckpt_key: str = "gp_crd_cd1",
    dst_ckpt_key: str = "gp_crd_full",
    n_steps: int = 10,
    prox_lam: float = 0.08,
    lr: float = 6e-3,
) -> dict[str, Any]:
    """OOM-proof gradient-checkpointed + chunked-LM-head 10-step proximal FP16 row-scale polish (0 extra bits, val-KL guarded!)."""
    t0 = time.time()
    backbone = _get_backbone(model)
    lm_head = _get_lm_head(model)
    L = len(backbone.layers)
    dst_dir = dirs["fp16_orig"].parent / dst_ckpt_key
    dst_dir.mkdir(parents=True, exist_ok=True)
    dirs[dst_ckpt_key] = dst_dir

    # Use 16 x 512 calibration slices (12 train + 4 held-out val)
    sub_len = min(512, int(calib_ids.shape[1]))
    n_tot = min(16, int(calib_ids.shape[0]))
    sub_ids = calib_ids[:n_tot, :sub_len].clone()
    n_val = max(2, n_tot // 4)
    n_tr = n_tot - n_val
    k_top = min(64, int(lm_head.weight.shape[0]))

    # 1. Cache compact FP16 top-k teacher distributions using chunked LM head (peak logits VRAM < 80 MiB!)
    load_ckpt_into_model(model, dirs["fp16_orig"])
    hooks = shard_model_2gpu(model)
    dev0 = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    top_idx_cpu = torch.empty((n_tot, sub_len, k_top), dtype=torch.int32)
    top_prob_cpu = torch.empty((n_tot, sub_len, k_top), dtype=torch.float16)
    try:
        with torch.no_grad():
            for i in range(n_tot):
                out_b = backbone(input_ids=sub_ids[i : i + 1].to(dev0), use_cache=False)
                hid = out_b.last_hidden_state if hasattr(out_b, "last_hidden_state") else out_b[0]
                lm_dev = lm_head.weight.device
                for c0 in range(0, sub_len, 128):
                    c1 = min(sub_len, c0 + 128)
                    lg = lm_head(hid[:, c0:c1, :].to(lm_dev, lm_head.weight.dtype)).to(torch.float32)
                    lse = torch.logsumexp(lg, dim=-1, keepdim=True)
                    vz, vi = torch.topk(lg, k=k_top, dim=-1)
                    vp = torch.exp(vz - lse)
                    top_idx_cpu[i, c0:c1] = vi[0].to(torch.int32).cpu()
                    top_prob_cpu[i, c0:c1] = vp[0].to(torch.float16).cpu()
                    del lg, lse, vz, vi, vp
                del out_b, hid
    finally:
        unshard_model_to_cpu(model, hooks)

    # 2. Load gp_crd_cd1, attach bounded FP16-snappable row multipliers, enable gradient checkpointing!
    load_ckpt_into_model(model, dirs[src_ckpt_key], fallback_dn_dir=dirs["unif25"])
    gc_state = _enable_checkpointed_input_grads(model)

    hooks = shard_model_2gpu(model)
    raw_deltas: dict[tuple[int, str], nn.Parameter] = {}
    fwd_hooks = []
    for li, layer in enumerate(backbone.layers):
        for pj in PROJ_NAMES:
            mod = get_layer_proj_module(layer, pj)
            p_del = nn.Parameter(torch.zeros(mod.weight.shape[0], device=mod.weight.device, dtype=torch.float32))
            raw_deltas[(li, pj)] = p_del

            def _mk_hk(param):
                def _hk(_m, _inp, out):
                    s = (1.0 + 0.12 * torch.tanh(param)).to(out.dtype)
                    return out * s
                return _hk

            fwd_hooks.append(mod.register_forward_hook(_mk_hk(p_del)))

    def _chunked_kl_loss(idx_seq: int, need_grad: bool) -> torch.Tensor:
        out_b = backbone(input_ids=sub_ids[idx_seq : idx_seq + 1].to(dev0), use_cache=False)
        hid = out_b.last_hidden_state if hasattr(out_b, "last_hidden_state") else out_b[0]
        lm_dev = lm_head.weight.device
        tot_kl = torch.zeros((), device=lm_dev, dtype=torch.float32)
        for c0 in range(0, sub_len, 128):
            c1 = min(sub_len, c0 + 128)
            hc = hid[:, c0:c1, :].to(lm_dev, lm_head.weight.dtype)
            lg = lm_head(hc).to(torch.float32)
            lse = torch.logsumexp(lg, dim=-1, keepdim=True)
            ti = top_idx_cpu[idx_seq : idx_seq + 1, c0:c1].to(lm_dev, torch.long)
            tp = top_prob_cpu[idx_seq : idx_seq + 1, c0:c1].to(lm_dev, torch.float32)
            log_q = torch.gather(lg, -1, ti) - lse
            kl_c = -(tp * log_q).sum(dim=-1).sum() / float(sub_len)
            tot_kl = tot_kl + kl_c
        return tot_kl

    @torch.no_grad()
    def _eval_val_kl() -> float:
        vals = [float(_chunked_kl_loss(vi, need_grad=False).item()) for vi in range(n_tr, n_tot)]
        return float(np.mean(vals))

    val_kl_init = _eval_val_kl()
    best_val_kl = val_kl_init
    best_step = 0
    best_snap = {k: v.detach().cpu().clone() for k, v in raw_deltas.items()}

    opt = torch.optim.Adam(list(raw_deltas.values()), lr=float(lr))
    try:
        for step in range(1, n_steps + 1):
            opt.zero_grad(set_to_none=True)
            accum = min(2, n_tr)
            for m_i in range(accum):
                tr_idx = ((step - 1) * accum + m_i) % n_tr
                kl_l = _chunked_kl_loss(tr_idx, need_grad=True) / float(accum)
                prox_l = (float(prox_lam) / float(accum)) * sum(p.pow(2).mean().to(kl_l.device) for p in raw_deltas.values())
                (kl_l + prox_l).backward()
            torch.nn.utils.clip_grad_norm_(list(raw_deltas.values()), max_norm=1.0)
            opt.step()

            if (step % 5 == 0) or (step == n_steps):
                v_kl = _eval_val_kl()
                if math.isfinite(v_kl) and (v_kl < best_val_kl - 1e-4):
                    best_val_kl = v_kl
                    best_step = step
                    best_snap = {k: v.detach().cpu().clone() for k, v in raw_deltas.items()}
    finally:
        for fh in fwd_hooks:
            fh.remove()
        _restore_checkpointed_state(model, gc_state)
        unshard_model_to_cpu(model, hooks)

    # Save compact FP16-snapped row-scale multipliers (~1.5 MiB instead of duplicating 14.5 GiB of weights!)
    scales_dict: dict[str, torch.Tensor] = {}
    if best_step > 0:
        for (li, pj), p_val in best_snap.items():
            scales_dict[f"{li}.{pj}"] = (1.0 + 0.12 * torch.tanh(p_val)).to(torch.float16).cpu()
    torch.save(
        {"src_dir": str(dirs[src_ckpt_key]), "best_step": int(best_step), "scales": scales_dict},
        dst_dir / "row_scales.pt",
    )
    del top_idx_cpu, top_prob_cpu, best_snap, raw_deltas
    _trim_host_ram()

    stats = {
        "val_kl_init": round(val_kl_init, 5),
        "val_kl_best": round(best_val_kl, 5),
        "best_step": best_step,
        "wall_sec": round(time.time() - t0, 1),
    }
    print(f"[prox_fold] Done in {stats['wall_sec']}s | val_kl: {val_kl_init:.5f} -> {best_val_kl:.5f} (best_step={best_step})")
    return stats


def apply_calibration_to_loaded_model(
    model: nn.Module,
    spec: Any,
    cal: dict[str, Any],
    mode: str,
) -> list[Any]:
    backbone = _get_backbone(model)
    L = len(backbone.layers)
    n_q = int(spec.num_attention_heads)
    d_h = int(spec.resolved_head_dim)
    has_qknorm = bool(cal["has_qknorm"])
    extra_hooks: list[Any] = []

    if mode == "none":
        return extra_hooks

    for li in range(L):
        layer = backbone.layers[li]
        attn = layer.self_attn

        if mode == "quantvla_atm_ohb":
            a_vec = torch.tensor(cal["alpha_atm"][li], dtype=torch.float32).repeat_interleave(d_h)
            attn.q_proj.weight.data.mul_(a_vec.to(attn.q_proj.weight.device, attn.q_proj.weight.dtype).unsqueeze(1))
            if attn.q_proj.bias is not None:
                attn.q_proj.bias.data.mul_(a_vec.to(attn.q_proj.bias.device, attn.q_proj.bias.dtype))
            attn.o_proj.weight.data.mul_(float(cal["beta_ohb_vo"][li]))
            layer.mlp.down_proj.weight.data.mul_(float(cal["beta_ohb_mlp"][li]))

        elif mode == "tq_1_over_c":
            g_vec = torch.tensor(cal["gamma_tq_1_over_c"][li], dtype=torch.float32)
            if has_qknorm:
                def _mk_qkn(gv):
                    def _hk(_m, _inp, out):
                        return out * gv.to(out.device, out.dtype).view(1, 1, n_q, 1)
                    return _hk
                extra_hooks.append(attn.q_norm.register_forward_hook(_mk_qkn(g_vec)))
            else:
                attn.q_proj.weight.data.mul_(g_vec.repeat_interleave(d_h).to(attn.q_proj.weight.device, attn.q_proj.weight.dtype).unsqueeze(1))

        elif mode == "knrr_regime_1_branch":
            gk_vec = torch.tensor(cal["gamma_K_knrr"][li], dtype=torch.float32)
            gq_vec = torch.tensor(cal["gamma_Q_knrr"][li], dtype=torch.float32)
            if has_qknorm:
                def _mk_knrr_qkn(gv):
                    def _hk(_m, _inp, out):
                        return out * gv.to(out.device, out.dtype).view(1, 1, n_q, 1)
                    return _hk
                extra_hooks.append(attn.q_norm.register_forward_hook(_mk_knrr_qkn(gq_vec)))
            else:
                attn.k_proj.weight.data.mul_(gk_vec.repeat_interleave(d_h).to(attn.k_proj.weight.device, attn.k_proj.weight.dtype).unsqueeze(1))
                attn.q_proj.weight.data.mul_(gq_vec.repeat_interleave(d_h).to(attn.q_proj.weight.device, attn.q_proj.weight.dtype).unsqueeze(1))
            attn.o_proj.weight.data.mul_(float(cal["lam_opt_vo"][li]))
            layer.mlp.down_proj.weight.data.mul_(float(cal["lam_opt_mlp"][li]))

        elif mode == "nonbos_branch_damp":
            attn.o_proj.weight.data.mul_(float(cal["lam_opt_vo"][li]))
            layer.mlp.down_proj.weight.data.mul_(float(cal["lam_opt_mlp"][li]))

        else:
            raise ValueError(f"Unknown calibration mode: {mode}")

    return extra_hooks


def _format_gen_prompt(prompt: str, tokenizer: Any, is_qwen3: bool = False) -> str:
    if is_qwen3 and callable(getattr(tokenizer, "apply_chat_template", None)):
        try:
            return tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except Exception:
            pass
    return format_prompt_for_model(prompt, tokenizer, use_chat_template=True, close_think=False)


@torch.no_grad()
def evaluate_method_suite(
    label: str,
    model: nn.Module,
    tokenizer: Any,
    wt_test_windows: torch.Tensor,
    ruler_4k: list[dict[str, Any]],
    ruler_8k: list[dict[str, Any]],
    math_items: list[Any] | None,
    gsm_items: list[Any] | None,
    math_max_new: int = 1536,
    gsm_max_new: int = 1024,
    gen_bs: int = 12,
    is_qwen3: bool = False,
    ruler_chunk_sz: int = 512,
) -> dict[str, Any]:
    t0 = time.time()
    hooks = shard_model_2gpu(model)
    dev0 = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    backbone = _get_backbone(model)
    lm_head = _get_lm_head(model)
    lm_dev = lm_head.weight.device

    eos_set: set[int] = set()
    if tokenizer.eos_token_id is not None:
        eos_set.add(int(tokenizer.eos_token_id))
    gc_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if isinstance(gc_eos, int):
        eos_set.add(gc_eos)
    elif isinstance(gc_eos, (list, tuple, set)):
        for x in gc_eos:
            if x is not None:
                eos_set.add(int(x))

    try:
        from transformers.cache_utils import DynamicCache as _HFDynamicCache
    except Exception:
        _HFDynamicCache = None

    def _prefill_kv_chunks(tok_list: list[int], c_sz: int) -> Any:
        pkv = _HFDynamicCache() if _HFDynamicCache is not None else None
        n_t = len(tok_list)
        for c0 in range(0, n_t, c_sz):
            c_ids = torch.tensor([tok_list[c0 : min(n_t, c0 + c_sz)]], dtype=torch.long, device=dev0)
            out_c = backbone(input_ids=c_ids, past_key_values=pkv, use_cache=True)
            pkv = out_c.past_key_values
            del out_c, c_ids
        return pkv

    try:
        # 1. Exact FP32 WikiText-2 Perplexity (256-token chunked LM head -> < 160 MiB logits VRAM!)
        nll_sum = 0.0
        tok_cnt = 0
        for i in range(int(wt_test_windows.shape[0])):
            ids = wt_test_windows[i : i + 1].to(dev0)
            out_w = backbone(input_ids=ids, use_cache=False)
            hid_w = out_w.last_hidden_state if hasattr(out_w, "last_hidden_state") else out_w[0]
            seq_m1 = int(hid_w.shape[1]) - 1
            for c0 in range(0, seq_m1, 256):
                c1 = min(seq_m1, c0 + 256)
                lg_c = lm_head(hid_w[:, c0:c1, :].to(lm_dev, lm_head.weight.dtype)).to(torch.float32)
                tg_c = ids[:, c0 + 1 : c1 + 1].to(lm_dev)
                nll_c = F.cross_entropy(lg_c.reshape(-1, lg_c.shape[-1]), tg_c.reshape(-1), reduction="sum")
                nll_sum += float(nll_c.item())
                tok_cnt += int(tg_c.numel())
                del lg_c, tg_c, nll_c
            del ids, out_w, hid_w
        wt2_ppl = math.exp(min(20.0, nll_sum / max(1, tok_cnt)))

        # 2. RULER-4K & RULER-8K via 512-Token Chunked KV-Cache Prefill (cuts Turing SDPA VRAM 8.0 GiB -> 0.5 GiB & 2x faster!)
        def _eval_ruler_set(items_r: list[dict[str, Any]]) -> dict[str, Any]:
            k1_scores, k4_scores = [], []
            k1_nlls, k4_nlls = [], []
            c_sz = max(32, int(ruler_chunk_sz))
            for it in items_r:
                p_ids = it["input_ids"]
                a_ids = it["ans_ids"]
                past_kv = _prefill_kv_chunks(p_ids[:-1], c_sz)

                tf_tail = torch.tensor([[p_ids[-1]] + a_ids[:-1]], dtype=torch.long, device=dev0)
                out_tf = backbone(input_ids=tf_tail, past_key_values=past_kv, use_cache=True)
                past_kv = out_tf.past_key_values
                hid_tf = out_tf.last_hidden_state if hasattr(out_tf, "last_hidden_state") else out_tf[0]
                logits_tf = lm_head(hid_tf.to(lm_dev, lm_head.weight.dtype))[0].to(torch.float32)
                tgt_a = torch.tensor(a_ids, dtype=torch.long, device=lm_dev)
                ans_nll = float(F.cross_entropy(logits_tf, tgt_a, reduction="mean").item())
                first_tok = int(logits_tf[0].argmax().item())
                del tf_tail, out_tf, hid_tf, logits_tf, tgt_a

                gen_ids = [first_tok]
                if first_tok not in eos_set:
                    if len(a_ids) > 1:
                        cropped_ok = False
                        if hasattr(past_kv, "crop") and hasattr(past_kv, "get_seq_length"):
                            try:
                                past_kv.crop(len(p_ids))
                                cropped_ok = (int(past_kv.get_seq_length()) == len(p_ids))
                            except Exception:
                                cropped_ok = False
                        if not cropped_ok:
                            del past_kv
                            past_kv = _prefill_kv_chunks(p_ids, c_sz)

                    cur_tok = first_tok
                    for _step in range(27):
                        if cur_tok in eos_set:
                            break
                        inp_1 = torch.tensor([[cur_tok]], dtype=torch.long, device=dev0)
                        out_1 = backbone(input_ids=inp_1, past_key_values=past_kv, use_cache=True)
                        past_kv = out_1.past_key_values
                        hid_1 = out_1.last_hidden_state if hasattr(out_1, "last_hidden_state") else out_1[0]
                        lg_1 = lm_head(hid_1[:, -1:, :].to(lm_dev, lm_head.weight.dtype))
                        cur_tok = int(lg_1[0, 0].argmax().item())
                        gen_ids.append(cur_tok)
                        del inp_1, out_1, hid_1, lg_1

                del past_kv
                txt = tokenizer.decode(gen_ids, skip_special_tokens=True)
                if it["K"] == 1:
                    k1_scores.append(1.0 if it["gold_codes"][0] in txt else 0.0)
                    k1_nlls.append(ans_nll)
                else:
                    k4_scores.append(sum(1.0 for c in it["gold_codes"] if c in txt) / 4.0)
                    k4_nlls.append(ans_nll)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return {
                "k1_acc": round(float(np.mean(k1_scores)) if k1_scores else 0.0, 4),
                "k4_recall": round(float(np.mean(k4_scores)) if k4_scores else 0.0, 4),
                "overall": round(float(np.mean(k1_scores + k4_scores)) if (k1_scores or k4_scores) else 0.0, 4),
                "k1_nll": round(float(np.mean(k1_nlls)) if k1_nlls else 0.0, 4),
                "k4_nll": round(float(np.mean(k4_nlls)) if k4_nlls else 0.0, 4),
            }

        r4k = _eval_ruler_set(ruler_4k)
        r8k = _eval_ruler_set(ruler_8k) if ruler_8k else None

        def _eval_gen_set(items_g: list[Any] | None, max_new: int, is_gsm: bool) -> dict[str, Any] | None:
            if not items_g:
                return None
            tokenizer.padding_side = "left"
            if tokenizer.pad_token_id is None:
                tokenizer.pad_token = tokenizer.eos_token
            strict_ok, lenient_ok, trunc_cnt, boxed_cnt, loop_cnt = [], [], 0, 0, 0
            per_item_ok = []
            prompts_fmt = [_format_gen_prompt(it.prompt, tokenizer, is_qwen3=is_qwen3) for it in items_g]
            for b0 in range(0, len(items_g), gen_bs):
                b_its = items_g[b0 : b0 + gen_bs]
                b_pr = prompts_fmt[b0 : b0 + gen_bs]
                enc = tokenizer(b_pr, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(dev0)
                in_len = int(enc["input_ids"].shape[1])
                gen = model.generate(
                    **enc,
                    max_new_tokens=max_new,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    pad_token_id=pad_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
                for ri, it in enumerate(b_its):
                    g_ids = [int(t) for t in gen[ri, in_len:].detach().cpu().tolist() if int(t) != pad_id]
                    resp = tokenizer.decode(g_ids, skip_special_tokens=True)
                    bx = extract_boxed(resp)
                    if bx is not None:
                        boxed_cnt += 1
                    ok_s = bool(is_math_equiv(bx, it.gold, timeout_sec=1.0))
                    strict_ok.append(1.0 if ok_s else 0.0)
                    if is_gsm:
                        ok_l = bool(grade_gsm_lenient(resp, it.gold, strict_correct=ok_s, timeout_sec=1.0))
                        lenient_ok.append(1.0 if ok_l else 0.0)
                    if len(g_ids) >= max_new - 2:
                        trunc_cnt += 1
                    wds = resp.split()[-240:]
                    if len(wds) >= 36:
                        grams = [tuple(wds[j : j + 6]) for j in range(len(wds) - 5)]
                        if len(set(grams)) < 0.55 * len(grams):
                            loop_cnt += 1
                    per_item_ok.append({"id": it.sample_id, "ok": int(ok_s)})
                del enc, gen
            n_g = max(1, len(items_g))
            out_d = {
                "acc": round(float(np.mean(strict_ok)), 4),
                "boxed_rate": round(boxed_cnt / n_g, 4),
                "trunc_rate": round(trunc_cnt / n_g, 4),
                "loop_rate": round(loop_cnt / n_g, 4),
                "items": per_item_ok,
            }
            if is_gsm:
                out_d["lenient_acc"] = round(float(np.mean(lenient_ok)), 4)
            return out_d

        math_res = _eval_gen_set(math_items, math_max_new, is_gsm=False)
        gsm_res = _eval_gen_set(gsm_items, gsm_max_new, is_gsm=True)
    finally:
        unshard_model_to_cpu(model, hooks)

    res = {
        "label": label,
        "wt2_ppl": round(wt2_ppl, 4),
        "ruler_4k": r4k,
        "ruler_8k": r8k,
        "math50": math_res,
        "gsm50": gsm_res,
        "eval_sec": round(time.time() - t0, 1),
    }
    m_str = f" | MATH={math_res['acc']*100:4.1f}% (tr={math_res['trunc_rate']*100:2.0f}%)" if math_res else ""
    g_str = f" | GSM={gsm_res['acc']*100:4.1f}%/{gsm_res['lenient_acc']*100:4.1f}%" if gsm_res else ""
    r8_str = f" | R8K={r8k['overall']*100:5.1f}%" if r8k else ""
    print(f"  [{label:28s}] WT2={wt2_ppl:7.3f} | R4K={r4k['overall']*100:5.1f}%{r8_str}{m_str}{g_str} [{res['eval_sec']}s]", flush=True)
    return res


def run_full_suite_for_model(
    model_tag: str,
    model_id: str,
    math_n: int = 50,
    gsm_n: int = 50,
    math_max_new: int = 1536,
    gsm_max_new: int = 1024,
    gen_bs: int = 12,
) -> dict[str, Any]:
    t_all = time.time()
    print(f"\n=========================================================================")
    print(f"=== STARTING OVERNIGHT v0 vs v1 (GP-CRD) SUITE FOR {model_tag} ({model_id}) ===")
    print(f"=========================================================================")
    is_qwen3 = "qwen3" in model_id.lower()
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
    # Immediately purge downloaded HF safetensors shards (~15-16 GiB) now that model is in CPU RAM!
    shutil.rmtree(TEMP_ROOT / "knrr_cache" / "hf_home" / "hub", ignore_errors=True)
    (TEMP_ROOT / "knrr_cache" / "hf_home" / "hub").mkdir(parents=True, exist_ok=True)
    _trim_host_ram()

    lm_head = _get_lm_head(model)
    bb = _get_backbone(model)
    if lm_head.weight.data_ptr() == bb.embed_tokens.weight.data_ptr():
        lm_head.weight = nn.Parameter(lm_head.weight.detach().clone())

    orig_bias_map: dict[tuple[int, str], torch.Tensor] = {}
    for li, layer in enumerate(bb.layers):
        for pj in PROJ_NAMES:
            mod = get_layer_proj_module(layer, pj)
            if mod.bias is not None:
                orig_bias_map[(li, pj)] = mod.bias.detach().cpu().clone()

    # Shared seed=777 EOS-unlocked calibration vs strictly disjoint seed=42 evaluation benchmarks!
    calib_ids, calib_stats = build_eos_unlocked_calib_ids(tokenizer, model, n_seq=48, seq_len=1024, seed=777)
    calib_passages = build_ruler_items(tokenizer, context_len=2048, n_single=6, n_multi=6, seed=777)
    wt_test = load_wikitext2_tokens(tokenizer, seq_len=2048, stride=2048)[:32]
    ruler_4k = build_ruler_items(tokenizer, context_len=4096, n_single=12, n_multi=12, seed=42)
    ruler_8k = build_ruler_items(tokenizer, context_len=8192, n_single=8, n_multi=8, seed=42)
    math_items = load_math500(n=math_n, stratified=True, seed=42) if math_n > 0 else []
    gsm_items = load_gsm_symbolic(n=gsm_n, seed=42) if gsm_n > 0 else []

    work_tmp = TEMP_ROOT / f"p2_{spec.tag}"
    if work_tmp.exists():
        shutil.rmtree(work_tmp, ignore_errors=True)

    q_pack = single_pass_quantize_all_checkpoints(
        model_fp16=model,
        spec=spec,
        calib_ids=calib_ids,
        calib_ruler_passages=calib_passages,
        base_dir=work_tmp,
        s_bits=6,
        seed=42,
    )
    dirs = q_pack["dirs"]
    pd.DataFrame(q_pack["m1_defect_rows"]).to_csv(WORK_OUT / f"m1_defect_{spec.tag}.csv", index=False)

    cal_unif = fit_zero_overhead_calibrations_and_m1_probe(
        model=model,
        spec=spec,
        dirs=dirs,
        calib_passages=calib_passages,
        per_head_qk_defect=q_pack["per_head_qk_defect"],
        target_ckpt_key="unif25",
    )
    cal_knrr0 = fit_zero_overhead_calibrations_and_m1_probe(
        model=model,
        spec=spec,
        dirs=dirs,
        calib_passages=calib_passages,
        per_head_qk_defect=q_pack["per_head_qk_defect"],
        target_ckpt_key="v0_knrr25",
    )
    cal_gp_cd1 = fit_zero_overhead_calibrations_and_m1_probe(
        model=model,
        spec=spec,
        dirs=dirs,
        calib_passages=calib_passages,
        per_head_qk_defect=q_pack["per_head_qk_defect"],
        target_ckpt_key="gp_crd_cd1",
    )

    prox_stats = run_oom_proof_proximal_scale_fold(
        model=model,
        dirs=dirs,
        calib_ids=calib_ids,
        src_ckpt_key="gp_crd_cd1",
        dst_ckpt_key="gp_crd_full",
        n_steps=10,
        prox_lam=0.08,
        lr=6e-3,
    )
    q_pack["bpw_map"]["gp_crd_full"] = q_pack["bpw_map"]["gp_crd_cd1"]

    results: dict[str, Any] = {}
    full_cot_set = {
        "01_FP16_Base",
        "03_QuIP_Sharp_E8P_250",
        "04_QTIP_Uniform_250",
        "07_QuantVLA_ATM_OHB_250",
        "09_v0_KNRR_Full_250",
        "11_v1_GP_CRD_CleanCD_250",
        "12_v1_GP_CRD_Full_250",
    }

    def _run_cfg(name: str, ckpt_key: str, cal_obj: dict[str, Any], cal_mode: str) -> None:
        load_ckpt_into_model(model, dirs[ckpt_key], fallback_dn_dir=dirs["unif25"], orig_bias_map=orig_bias_map)
        ehooks = apply_calibration_to_loaded_model(model, spec, cal_obj, cal_mode)
        try:
            do_cot = name in full_cot_set
            results[name] = evaluate_method_suite(
                label=name,
                model=model,
                tokenizer=tokenizer,
                wt_test_windows=wt_test,
                ruler_4k=ruler_4k,
                ruler_8k=ruler_8k,
                math_items=math_items if do_cot else None,
                gsm_items=gsm_items if do_cot else None,
                math_max_new=math_max_new,
                gsm_max_new=gsm_max_new,
                gen_bs=gen_bs,
                is_qwen3=is_qwen3,
            )
            results[name]["bpw"] = 16.0 if ckpt_key == "fp16_orig" else q_pack["bpw_map"][ckpt_key]
        finally:
            for eh in ehooks:
                eh.remove()

    _run_cfg("01_FP16_Base", "fp16_orig", cal_unif, "none")
    _run_cfg("02_FP16_plus_SSMaxCtrl", "fp16_orig", cal_unif, "knrr_regime_1_branch")
    shutil.rmtree(dirs["fp16_orig"], ignore_errors=True)
    _run_cfg("03_QuIP_Sharp_E8P_250", "quip_e8_25", cal_unif, "none")
    shutil.rmtree(dirs["quip_e8_25"], ignore_errors=True)
    _run_cfg("04_QTIP_Uniform_250", "unif25", cal_unif, "none")
    _run_cfg("05_TurboQuant_1_over_c_250", "unif25", cal_unif, "tq_1_over_c")
    _run_cfg("06_TurboQuant_QJL_250", "tq_qjl25", cal_unif, "none")
    _run_cfg("07_QuantVLA_ATM_OHB_250", "unif25", cal_unif, "quantvla_atm_ohb")
    _run_cfg("08_BlockGTQ_StaticRoPE_250", "m3_static25", cal_unif, "none")
    _run_cfg("09_v0_KNRR_Full_250", "v0_knrr25", cal_knrr0, "knrr_regime_1_branch")
    _run_cfg("10_v1_GP_CRD_AllocOnly_250", "gp_crd_cd0", cal_unif, "none")
    _run_cfg("11_v1_GP_CRD_CleanCD_250", "gp_crd_cd1", cal_gp_cd1, "nonbos_branch_damp")
    _run_cfg("12_v1_GP_CRD_Full_250", "gp_crd_full", cal_gp_cd1, "none")

    del model, tokenizer, calib_ids, wt_test, orig_bias_map
    shutil.rmtree(work_tmp, ignore_errors=True)
    shutil.rmtree(TEMP_ROOT / "knrr_cache" / "hf_home" / "hub", ignore_errors=True)
    (TEMP_ROOT / "knrr_cache" / "hf_home" / "hub").mkdir(parents=True, exist_ok=True)
    _trim_host_ram()

    flat_rows = []
    for m_key, m_val in results.items():
        flat_rows.append({
            "model": spec.tag,
            "method": m_key,
            "bpw": m_val["bpw"],
            "wt2_ppl": m_val["wt2_ppl"],
            "r4k_overall": m_val["ruler_4k"]["overall"],
            "r4k_k1": m_val["ruler_4k"]["k1_acc"],
            "r4k_k4": m_val["ruler_4k"]["k4_recall"],
            "r8k_overall": m_val["ruler_8k"]["overall"] if m_val["ruler_8k"] else None,
            "r8k_k1": m_val["ruler_8k"]["k1_acc"] if m_val["ruler_8k"] else None,
            "r8k_k4": m_val["ruler_8k"]["k4_recall"] if m_val["ruler_8k"] else None,
            "math50_acc": m_val["math50"]["acc"] if m_val["math50"] else None,
            "math50_boxed": m_val["math50"]["boxed_rate"] if m_val["math50"] else None,
            "math50_trunc": m_val["math50"]["trunc_rate"] if m_val["math50"] else None,
            "math50_loop": m_val["math50"]["loop_rate"] if m_val["math50"] else None,
            "gsm50_acc": m_val["gsm50"]["acc"] if m_val["gsm50"] else None,
            "gsm50_lenient": m_val["gsm50"]["lenient_acc"] if m_val["gsm50"] else None,
            "eval_sec": m_val["eval_sec"],
        })
    pd.DataFrame(flat_rows).to_csv(WORK_OUT / f"p2_table_{spec.tag}.csv", index=False)

    df_def = pd.DataFrame(q_pack["m1_defect_rows"])
    proj_def_summary = {
        pj: round(float(df_def[df_def["proj"] == pj]["eta_H_25"].mean()), 6)
        for pj in PROJ_NAMES
    }
    m1_full = {
        **cal_unif["m1_cross_probe"],
        "proj_eta_H_25": proj_def_summary,
        "layers_up_gt_gate": int(sum(
            df_def[(df_def["layer"] == li) & (df_def["proj"] == "up_proj")]["eta_H_25"].values[0]
            > df_def[(df_def["layer"] == li) & (df_def["proj"] == "gate_proj")]["eta_H_25"].values[0]
            for li in range(len(df_def["layer"].unique()))
        )),
        "num_layers": int(len(df_def["layer"].unique())),
    }
    (WORK_OUT / f"m1_cross_summary_{spec.tag}.json").write_text(json.dumps(m1_full, indent=2), encoding="utf-8")

    payload = {
        "model_tag": spec.tag,
        "model_id": model_id,
        "wall_sec": round(time.time() - t_all, 1),
        "calib_stats": calib_stats,
        "bpw_map": q_pack["bpw_map"],
        "bytes_by_ckpt": q_pack["bytes_by_ckpt"],
        "gp_proj_mean_rates": q_pack["gp_proj_mean_rates"],
        "prox_fold_stats": prox_stats,
        "m1_cross_probe": m1_full,
        "results": results,
    }
    (WORK_OUT / f"p2_summary_{spec.tag}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[MODEL COMPLETE] {spec.tag} saved in {payload['wall_sec']}s!")
    return payload
'''

CELL_2_ACCB = r'''# Cell 2 (Acc B - t4mch1nh): DeepSeek-R1-Distill-Qwen-7B (qwen1.5b already 100% completed & pulled!)
res_7b = run_full_suite_for_model(
    model_tag="qwen7b",
    model_id="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
    math_n=50,
    gsm_n=50,
    math_max_new=1536,
    gsm_max_new=1024,
    gen_bs=8,
)
del res_7b
_trim_host_ram()

(WORK_OUT / "p2_accb_manifest.json").write_text(
    json.dumps({"account": "Acc_B", "models": ["qwen7b"], "status": "COMPLETE"}, indent=2),
    encoding="utf-8",
)
print("=== ACC B PHASE 2 (v0 vs v1 GP-CRD on Qwen-7B) COMPLETE ===")
'''

CELL_2_ACCA = r'''# Cell 2 (Acc A - tnguyntinnnnnnn): Llama-3.2-3B, Llama-3.1-8B, & Qwen3-8B (QK-RMSNorm)
res_3b = run_full_suite_for_model(
    model_tag="llama3b",
    model_id="unsloth/Llama-3.2-3B-Instruct",
    math_n=50,
    gsm_n=50,
    math_max_new=1280,
    gsm_max_new=1024,
    gen_bs=16,
)
del res_3b
_trim_host_ram()

res_8b = run_full_suite_for_model(
    model_tag="llama8b",
    model_id="unsloth/Meta-Llama-3.1-8B-Instruct",
    math_n=50,
    gsm_n=50,
    math_max_new=1280,
    gsm_max_new=1024,
    gen_bs=8,
)
del res_8b
_trim_host_ram()

res_qwen3 = run_full_suite_for_model(
    model_tag="qwen3_8b",
    model_id="Qwen/Qwen3-8B",
    math_n=50,
    gsm_n=50,
    math_max_new=1024,
    gsm_max_new=768,
    gen_bs=8,
)
del res_qwen3
_trim_host_ram()

(WORK_OUT / "p2_acca_manifest.json").write_text(
    json.dumps({"account": "Acc_A", "models": ["llama3b", "llama8b", "qwen3_8b"], "status": "COMPLETE"}, indent=2),
    encoding="utf-8",
)
print("=== ACC A PHASE 2 (v0 vs v1 GP-CRD) COMPLETE ===")
'''


def make_ipynb(cells_src: list[str], out_path: Path) -> None:
    for idx, src in enumerate(cells_src):
        ast.parse(src, filename=f"{out_path.name}:cell_{idx}")
        if b"KGAT_" in src.encode("utf-8"):
            raise RuntimeError(f"Secret token leaked in {out_path.name}!")

    nb = {
        "cells": [
            {
                "id": f"knrr_p2_cell_{idx}",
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
    make_ipynb([CELL_0_BOOTSTRAP, CELL_1_ENGINE, CELL_2_ACCB], OUT_DIR / "knrr_m2m3_accb_qwen15b_7b.ipynb")
    make_ipynb([CELL_0_BOOTSTRAP, CELL_1_ENGINE, CELL_2_ACCA], OUT_DIR / "knrr_m2m3_acca_llama3b_8b_qwen3.ipynb")
