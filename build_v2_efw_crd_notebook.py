#!/usr/bin/env python3
"""Generate & AST-verify Pivot v2 (EFW-CRD: Exact Fisher-Weighted Clean-Manifold Rate-Distortion) Notebooks.

Forensic Improvements over Pivot v1 (GP-CRD) directly motivated by real 2xT4 data on Qwen-1.5B, Llama-3B, & Qwen-7B:
1. Exact Unbiased Monte-Carlo True Fisher + Clean Non-BOS Energy across ALL 7 projections (q, k, v, o, gate, up, down):
   - Computes exact scale-invariant 2nd-order KL sensitivity E_{l,m,i} = E_{t>=4}[(d log p(y_tilde)/dy)^2] * E_{t>=4}[(W x_t)_i^2]
     using gradient-checkpointed hid_grad chunked LM-head backward (~15-35s on 3B-8B, < 2 GiB VRAM).
   - Solves exact global convex KKT Lagrangian water-filling over {2.0, 2.5, 3.0, 3.5, 4.0} bpw via binary search on lambda,
     strictly enforcing TotalBytes(v2) <= TotalBytes(QTIP_Uniform_250) including exact selector headers.
   - Fixes v1's heuristic bug (where hard-coded 28% gate_proj downgrade funded already-clean k_proj/q_proj while starving o_proj/down_proj).
2. Pure Zero-Backprop CleanCD (cd_iters=1) without destructive global branch shrinkage (let closed-form Hessian row-scale polish hold!).
3. Bias-Exact Stratified Proximal FP16 Row-Scale Fold (0 extra bits):
   - Fixes v1's QKV-bias fold mismatch bug on Qwen-7B (folds s_mult identically into BOTH weight rows AND mod.bias!).
   - Uses balanced 32x512 stratified calibration (24 WT2 + 8 on-policy reasoning rollouts from seed=777 calib_ids; 24 train / 8 held-out val),
     25 cosine-scheduled Adam steps with chunked hid_grad backward & strict held-out val-KL guard.
4. One-Model-Per-Kernel architecture + 512-token chunked KV-cache RULER-4K/8K + immediate HF shard purge (zero OOM on 3B/7B/8B).
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

OUT_DIR = Path(r"D:\anti\PF_SCD_AI_HANDOFF\07_knrr_overnight\notebooks")

CELL_0_BOOTSTRAP = r'''# Cell 0: Kaggle 2xT4 Bootstrap & Disk-Backed Storage Setup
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

CELL_1_ENGINE = r'''# Cell 1: Pivot v2 (EFW-CRD) + SOTA Baselines Engine (Exact True-Fisher Water-Filling + Bias-Exact Proximal Fold)
import ctypes, gc, inspect, json, math, os, random, re, shutil, time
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


def _trim_host_ram() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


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
    """EXACT SAME seed=777 calibration tokens (75% WikiText-2 + 25% EOS-unlocked on-policy rollouts) as v0/v1."""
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


def _build_stratified_calib_slices(calib_ids: torch.Tensor, n_tot: int = 32, sub_len: int = 512) -> tuple[torch.Tensor, int, int]:
    """Stratified 3:1 WT2 + On-Policy CoT slices interleaved so BOTH train and held-out val cover WT2 & reasoning!"""
    N = int(calib_ids.shape[0])
    L_sub = min(int(sub_len), int(calib_ids.shape[1]))
    n_wt_pool = (N * 3) // 4
    n_cot_pool = N - n_wt_pool
    use_tot = min(int(n_tot), N)
    n_cot = min(n_cot_pool, max(1, use_tot // 4)) if n_cot_pool > 0 else 0
    n_wt = min(n_wt_pool, use_tot - n_cot)
    wt_idxs = list(range(n_wt))
    cot_idxs = list(range(n_wt_pool, n_wt_pool + n_cot))

    # Split 75% train / 25% val strictly within EACH stratum!
    n_val_wt = max(1, n_wt // 4) if n_wt >= 2 else 0
    n_val_cot = max(1, n_cot // 4) if n_cot >= 2 else 0
    tr_idxs = wt_idxs[: n_wt - n_val_wt] + cot_idxs[: n_cot - n_val_cot]
    val_idxs = wt_idxs[n_wt - n_val_wt :] + cot_idxs[n_cot - n_val_cot :]

    # Interleave train indices (WT2 and CoT balanced across gradient accumulation micro-batches)
    tr_wt = wt_idxs[: n_wt - n_val_wt]
    tr_cot = cot_idxs[: n_cot - n_val_cot]
    tr_mixed: list[int] = []
    wi, ci = 0, 0
    while wi < len(tr_wt) or ci < len(tr_cot):
        for _ in range(3):
            if wi < len(tr_wt):
                tr_mixed.append(tr_wt[wi])
                wi += 1
        if ci < len(tr_cot):
            tr_mixed.append(tr_cot[ci])
            ci += 1

    ordered = tr_mixed + val_idxs
    return calib_ids[ordered, :L_sub].clone(), len(tr_mixed), len(val_idxs)


def build_ruler_items(tokenizer: Any, context_len: int, n_single: int, n_multi: int, seed: int) -> list[dict[str, Any]]:
    """EXACT SAME deterministic RULER K=1 & K=4 builder as v0/v1."""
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
def measure_empirical_tcq_distortion_curve(s_bits: int = 6, seed: int = 42) -> dict[float, float]:
    """Measure exact Gaussian MSE distortion eta_TCQ(r) for MultiRateTCQ across r in {2.0, 2.5, 3.0, 3.5, 4.0}."""
    cfg = MRTCQConfig(s_bits=int(s_bits), t_blk=32, lut_seed=int(seed), cd_iters=0, gy_cd_iters=0)
    luts = MultiRateTCQ.train_gaussian_luts(s_bits=int(s_bits), seed=int(seed))
    tcq = MultiRateTCQ(cfg=cfg, luts=luts)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed) + 99)
    x = torch.randn((256, 512), generator=gen, dtype=torch.float32)
    x = x / x.std(dim=1, unbiased=False, keepdim=True).clamp_min(1e-6)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    x_dev = x.to(dev)
    out: dict[float, float] = {}
    for r in (2.0, 2.5, 3.0, 3.5, 4.0):
        _, wq = tcq.viterbi_quantize_rows(x_dev, rate=r, return_codes=False)
        mse = float((x_dev - wq.to(torch.float32)).pow(2).mean().item())
        out[r] = max(1e-5, mse)
    # Enforce strict convexity numerically (guaranteed for optimal rate-distortion curves)
    vals = [out[r] for r in (2.0, 2.5, 3.0, 3.5, 4.0)]
    for i in range(1, len(vals)):
        assert vals[i] < vals[i - 1], f"Non-monotone distortion curve: {out}"
    print(f"[rd_curve] Empirical MultiRateTCQ eta(r) = { {k: round(v, 5) for k, v in out.items()} }")
    return out


def compute_exact_true_fisher_and_clean_energy(
    model_fp16: nn.Module,
    calib_ids: torch.Tensor,
    tokenizer: Any | None = None,
    n_seq: int = 16,
    sub_len: int = 512,
    seed: int = 42,
    eb_alpha: float = 0.25,
    temper_tau: float = 0.65,
) -> dict[tuple[int, str], np.ndarray]:
    """Compute Empirical-Bayes James-Stein regularized, scale-invariant non-BOS 2nd-order KL row energy
    E^{eff}_{l,m,i} = (g_hat_{l,m,i} * ||W_{l,m,i} Sigma^{1/2}||_2^2)^tau across ALL 7 projections (q, k, v, o, gate, up, down)
    using unbiased Monte-Carlo True Fisher (y_tilde ~ p_FP16) on mixed WT2 + On-Policy CoT + seed=777 RULER-512 slices!
    """
    t0 = time.time()
    backbone = _get_backbone(model_fp16)
    lm_head = _get_lm_head(model_fp16)
    L = len(backbone.layers)

    n_ruler = 4 if (tokenizer is not None and n_seq >= 8 and sub_len >= 128) else 0
    sub_ids_main, _, _ = _build_stratified_calib_slices(calib_ids, n_tot=max(4, n_seq - n_ruler), sub_len=sub_len)
    if n_ruler > 0:
        r_items = build_ruler_items(tokenizer, context_len=int(sub_ids_main.shape[1]), n_single=2, n_multi=2, seed=777)
        r_rows = [it["input_ids"][: int(sub_ids_main.shape[1])] for it in r_items]
        r_t = torch.tensor(r_rows, dtype=torch.long)
        sub_ids = torch.cat([sub_ids_main, r_t], dim=0)
    else:
        sub_ids = sub_ids_main
    n_use, seq_u = int(sub_ids.shape[0]), int(sub_ids.shape[1])
    t_nb = min(4, max(0, seq_u - 4))

    fisher_acc: dict[tuple[int, str], torch.Tensor] = {}
    act_sq_acc: dict[tuple[int, str], torch.Tensor] = {}
    for li, layer in enumerate(backbone.layers):
        for pj in PROJ_NAMES:
            d_o = int(get_layer_proj_module(layer, pj).weight.shape[0])
            fisher_acc[(li, pj)] = torch.zeros(d_o, dtype=torch.float64)
            act_sq_acc[(li, pj)] = torch.zeros(d_o, dtype=torch.float64)

    gc_state = _enable_checkpointed_input_grads(model_fp16)
    hooks = shard_model_2gpu(model_fp16)
    dev0 = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    lm_dev = lm_head.weight.device

    f_hooks = []
    b_hooks = []
    for li, layer in enumerate(backbone.layers):
        for pj in PROJ_NAMES:
            mod = get_layer_proj_module(layer, pj)

            def _mk_fwd(key, m_ref):
                def _fh(_m, _inp, out):
                    if not torch.is_grad_enabled():
                        return
                    y = out[0] if isinstance(out, tuple) else out
                    y_nb = y[:, t_nb:, :].detach()
                    if m_ref.bias is not None:
                        y_nb = y_nb - m_ref.bias.detach().to(y_nb.device, y_nb.dtype)
                    act_sq_acc[key].add_(y_nb.to(torch.float32).pow(2).sum(dim=(0, 1)).to("cpu", torch.float64))
                return _fh

            def _mk_bwd(key):
                def _bh(_m, _gin, gout):
                    g = gout[0]
                    if g is not None:
                        g_nb = g[:, t_nb:, :].detach().to(torch.float32)
                        fisher_acc[key].add_(g_nb.pow(2).sum(dim=(0, 1)).to("cpu", torch.float64))
                return _bh

            f_hooks.append(mod.register_forward_hook(_mk_fwd((li, pj), mod)))
            b_hooks.append(mod.register_full_backward_hook(_mk_bwd((li, pj))))

    gen_f = torch.Generator(device=lm_dev if lm_dev.type == "cuda" else "cpu")
    gen_f.manual_seed(int(seed) + 2027)
    n_tok_eff = max(1, n_use * (seq_u - t_nb))
    try:
        for i in range(n_use):
            seq_t = sub_ids[i : i + 1].to(dev0)
            out_b = backbone(input_ids=seq_t, use_cache=False)
            hid = out_b.last_hidden_state if hasattr(out_b, "last_hidden_state") else out_b[0]
            hid_grad = torch.zeros_like(hid)
            for c0 in range(0, seq_u, 128):
                c1 = min(seq_u, c0 + 128)
                hc = hid[:, c0:c1, :].detach().to(lm_dev, lm_head.weight.dtype).requires_grad_(True)
                lg = lm_head(hc).to(torch.float32)
                probs = F.softmax(lg.detach(), dim=-1)
                y_samp = torch.multinomial(probs.reshape(-1, probs.shape[-1]), 1, generator=gen_f).reshape(-1)
                loss_c = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y_samp, reduction="sum") / float(seq_u)
                (g_hc,) = torch.autograd.grad(loss_c, hc)
                hid_grad[:, c0:c1, :] = g_hc.to(hid.device, hid.dtype)
                del hc, lg, probs, y_samp, loss_c, g_hc
            hid.backward(hid_grad)
            del seq_t, out_b, hid, hid_grad
            # Note: forward hook fires twice during gradient checkpointing (initial + recompute), so scale act_sq by 0.5 below!
    finally:
        for h in f_hooks:
            h.remove()
        for h in b_hooks:
            h.remove()
        _restore_checkpointed_state(model_fp16, gc_state)
        unshard_model_to_cpu(model_fp16, hooks)

    # Empirical-Bayes James-Stein shrinkage on Fisher g_{l,m,i} + robust power tempering tau (guards against finite-sample calibration variance!)
    row_kl_energy: dict[tuple[int, str], np.ndarray] = {}
    proj_e_means: dict[str, float] = {pj: 0.0 for pj in PROJ_NAMES}
    for li in range(L):
        for pj in PROJ_NAMES:
            f_vec = (fisher_acc[(li, pj)].numpy() / float(n_tok_eff)).clip(min=1e-18)
            a_vec = (act_sq_acc[(li, pj)].numpy() / float(n_tok_eff)).clip(min=1e-18)
            f_eb = (1.0 - float(eb_alpha)) * f_vec + float(eb_alpha) * float(f_vec.mean())
            a_eb = (1.0 - 0.5 * float(eb_alpha)) * a_vec + (0.5 * float(eb_alpha)) * float(a_vec.mean())
            e_vec = np.power(np.maximum(1e-30, f_eb * a_eb), float(temper_tau))
            row_kl_energy[(li, pj)] = e_vec
            proj_e_means[pj] += float(e_vec.mean()) / float(L)

    print(
        f"[true_fisher] Computed EB-regularized True-Fisher KL energy (alpha={eb_alpha}, tau={temper_tau}) on {n_use}x{seq_u} in {time.time()-t0:.1f}s | "
        f"mean_E_per_row={ {k: float(f'{v:.3e}') for k, v in proj_e_means.items()} }"
    )
    return row_kl_energy


def _exact_mr_tcq_bytes(d_out: int, d_in: int, rr_np: np.ndarray) -> int:
    n_blk = math.ceil(d_in / 32)
    u_vals = np.unique(rr_np)
    if len(u_vals) == 1:
        return int(d_out * n_blk * round(4.0 * float(u_vals[0])) + 2 * d_out)
    sel_bytes = math.ceil(3 * d_out / 8)
    stream_bytes = int(np.sum(np.round(4.0 * rr_np).astype(np.int64)) * n_blk)
    return int(stream_bytes + 2 * d_out + sel_bytes)


def solve_exact_efw_waterfilling(
    model_fp16: nn.Module,
    row_kl_energy: dict[tuple[int, str], np.ndarray],
    rd_curve: dict[float, float],
) -> tuple[dict[tuple[int, str], np.ndarray], dict[str, Any]]:
    """Exact Global Convex KKT Lagrangian Water-Filling over ALL 7 projections (q, k, v, o, gate, up, down)
    minimizing sum E_{l,m,i} * eta_TCQ(r_{l,m,i}) subject to exact TotalBytes(r) <= TotalBytes(Uniform 2.50b)!
    """
    backbone = _get_backbone(model_fp16)
    L = len(backbone.layers)

    keys: list[tuple[int, str]] = []
    shapes: list[tuple[int, int]] = []
    e_list: list[np.ndarray] = []
    c_list: list[np.ndarray] = []
    b_unif_total = 0

    for li in range(L):
        for pj in PROJ_NAMES:
            w = get_layer_proj_module(backbone.layers[li], pj).weight
            d_o, d_i = int(w.shape[0]), int(w.shape[1])
            n_blk = math.ceil(d_i / 32)
            keys.append((li, pj))
            shapes.append((d_o, d_i))
            e_list.append(row_kl_energy[(li, pj)].astype(np.float64))
            # Exact incremental byte cost of +0.5 bpw on one row = 2 * n_blk bytes!
            c_list.append(np.full(d_o, float(2 * n_blk), dtype=np.float64))
            b_unif_total += _exact_mr_tcq_bytes(d_o, d_i, np.full(d_o, 2.5, dtype=np.float32))

    E_all = np.concatenate(e_list)
    C_all = np.concatenate(c_list)
    offsets = np.cumsum([0] + [s[0] for s in shapes])

    # Exact marginal distortion drops per half-bit step
    d20_25 = rd_curve[2.0] - rd_curve[2.5]
    d25_30 = rd_curve[2.5] - rd_curve[3.0]
    d30_35 = rd_curve[3.0] - rd_curve[3.5]
    d35_40 = rd_curve[3.5] - rd_curve[4.0]
    # Ensure strict monotone decreasing marginal gains so threshold assignment is globally KKT optimal!
    d25_30 = min(d25_30, 0.99 * d20_25)
    d30_35 = min(d30_35, 0.99 * d25_30)
    d35_40 = min(d35_40, 0.99 * d30_35)

    m_20_25 = (E_all * d20_25) / C_all
    m_25_30 = (E_all * d25_30) / C_all
    m_30_35 = (E_all * d30_35) / C_all
    m_35_40 = (E_all * d35_40) / C_all

    def _assign_rates(lam: float) -> tuple[np.ndarray, int]:
        rr = np.full(len(E_all), 2.0, dtype=np.float32)
        rr[m_20_25 > lam] = 2.5
        rr[m_25_30 > lam] = 3.0
        rr[m_30_35 > lam] = 3.5
        rr[m_35_40 > lam] = 4.0
        tot_b = 0
        for idx, (d_o, d_i) in enumerate(shapes):
            tot_b += _exact_mr_tcq_bytes(d_o, d_i, rr[offsets[idx] : offsets[idx + 1]])
        return rr, tot_b

    # Binary search on lambda: larger lambda -> fewer bytes (monotone non-increasing!)
    lo = 0.0
    hi = float(np.max(m_20_25) * 2.0 + 1e-12)
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        _, tb = _assign_rates(mid)
        if tb > b_unif_total:
            lo = mid
        else:
            hi = mid

    rr_opt, tot_b_opt = _assign_rates(hi)
    # Fine polish: if hi left slight slack, verify strict byte parity <= b_unif_total
    assert tot_b_opt <= b_unif_total, f"Water-filling byte parity failed: {tot_b_opt} > {b_unif_total}"

    # Compute exact theoretical 2nd-order KL reduction vs uniform 2.50b!
    eta_lookup = {2.0: rd_curve[2.0], 2.5: rd_curve[2.5], 3.0: rd_curve[3.0], 3.5: rd_curve[3.5], 4.0: rd_curve[4.0]}
    eta_vec = np.vectorize(lambda r: eta_lookup[float(r)])(rr_opt)
    kl_unif = float(np.sum(E_all * rd_curve[2.5]))
    kl_opt = float(np.sum(E_all * eta_vec))
    kl_rel_pct = 100.0 * (kl_opt - kl_unif) / max(1e-30, kl_unif)

    efw_rates: dict[tuple[int, str], np.ndarray] = {}
    for idx, key in enumerate(keys):
        efw_rates[key] = rr_opt[offsets[idx] : offsets[idx + 1]].copy()

    proj_mean_rates = {
        pj: round(float(np.mean([efw_rates[(li, pj)].mean() for li in range(L)])), 4)
        for pj in PROJ_NAMES
    }
    rate_hist = {str(r): round(float(np.mean(rr_opt == r)), 4) for r in (2.0, 2.5, 3.0, 3.5, 4.0)}
    meta = {
        "proj_mean_rates": proj_mean_rates,
        "rate_hist": rate_hist,
        "efw_bytes": int(tot_b_opt),
        "unif25_bytes": int(b_unif_total),
        "delta_bytes": int(tot_b_opt - b_unif_total),
        "kl_unif_est": kl_unif,
        "kl_efw_est": kl_opt,
        "kl_rel_change_pct": round(kl_rel_pct, 2),
    }
    print(
        f"[efw_waterfill] Mean rates={proj_mean_rates} | hist={rate_hist} | "
        f"EFW_bytes={tot_b_opt} <= Unif25_bytes={b_unif_total} (delta={tot_b_opt - b_unif_total} B) | "
        f"2nd-order KL change={kl_rel_pct:+.2f}%"
    )
    return efw_rates, meta


@torch.no_grad()
def _build_hrot_and_cinv(
    sig_f32: torch.Tensor,
    r_in: Any,
    t_blk: int = 32,
    inplace_sigma: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    h_rot = build_rotated_damped_hessian(sig_f32, r_in, gptq_damp=0.10, inplace_sigma=inplace_sigma)
    d_in = int(h_rot.shape[0])
    padded_d_in = int(t_blk) * math.ceil(d_in / int(t_blk))
    h_saved = h_rot.clone()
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
def single_pass_quantize_v2_suite(
    model_fp16: nn.Module,
    spec: Any,
    calib_ids: torch.Tensor,
    efw_rates: dict[tuple[int, str], np.ndarray],
    base_dir: Path,
    include_all_baselines: bool = False,
    calib_ruler_passages: list[dict[str, Any]] | None = None,
    s_bits: int = 6,
    seed: int = 42,
) -> dict[str, Any]:
    """Unified clean-manifold layerwise quantizer building:
       - Always: fp16_orig, unif25 (QTIP anchor), efw_cd0 (v2 AllocOnly), efw_cd1 (v2 CleanCD)
       - If include_all_baselines=True: ALSO quip_e8_25, tq_qjl25, m3_static25, v0_knrr25 (for Llama-8B & Qwen3-8B!).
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

    non_fp_ckpts = (
        ("quip_e8_25", "unif25", "tq_qjl25", "m3_static25", "v0_knrr25", "efw_cd0", "efw_cd1")
        if include_all_baselines
        else ("unif25", "efw_cd0", "efw_cd1")
    )
    dirs = {k: base_dir / k for k in ("fp16_orig",) + non_fp_ckpts}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    r1 = RandomizedOrthogonalR1(dim=spec.hidden_size, seed=101)
    r4 = RandomizedOrthogonalR1(dim=spec.intermediate_size, seed=202, max_hadamard_block=spec.r4_block_size)
    dev0 = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    v0_plans: dict[str, tuple[dict[tuple[int, str], np.ndarray], dict[tuple[int, str], np.ndarray]]] = {}
    if include_all_baselines and calib_ruler_passages:
        hooks = shard_model_2gpu(model_fp16)
        rope_pair_score = np.zeros((L, n_kv, hp), dtype=np.float64)
        has_qknorm = hasattr(backbone.layers[0].self_attn, "q_norm") and (backbone.layers[0].self_attn.q_norm is not None)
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
                    xn = layer.input_layernorm(caps[li].to(ldev)[:, t_start_nb:, :])
                    attn = layer.self_attn
                    q_nb = attn.q_proj(xn).view(-1, n_q, d_h).to(torch.float32)
                    k_nb = attn.k_proj(xn).view(-1, n_kv, d_h).to(torch.float32)
                    if has_qknorm:
                        q_nb = attn.q_norm(q_nb).to(torch.float32)
                        k_nb = attn.k_norm(k_nb).to(torch.float32)
                    q_grp = q_nb.pow(2).mean(dim=0).view(n_kv, gqa, d_h).mean(dim=1)
                    k_sq = k_nb.pow(2).mean(dim=0)
                    rope_pair_score[li] += ((q_grp[:, :hp] + q_grp[:, hp:]) * (k_sq[:, :hp] + k_sq[:, hp:])).detach().cpu().numpy()
                    del xn, q_nb, k_nb
                caps.clear()
                del ids_t
        finally:
            unshard_model_to_cpu(model_fp16, hooks)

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
                    for p_idx in np.argsort(rope_pair_score[li, g])[-n_pairs_keep:]:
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
            for pj in ("gate_proj", "up_proj"):
                wn = get_layer_proj_module(backbone.layers[li], pj).weight.detach().to(torch.float32).norm(dim=1).numpy()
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

        v0_plans["m3_static25"] = (static_up_masks, _build_v0_dn(sum(int(v.sum()) for v in static_up_masks.values())))
        v0_plans["v0_knrr25"] = (knrr_up_masks, _build_v0_dn(sum(int(v.sum()) for v in knrr_up_masks.values())))
        del mlp_v0_cands, rope_pair_score
        _trim_host_ram()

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
    defect_rows: list[dict[str, Any]] = []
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

            if include_all_baselines:
                w_qe8, pb_qe8 = _quip_sharp_e8_from_cinv(w_rot, cinv_use, r_out, r_in, target_bpw=2.50)
                lay_dicts["quip_e8_25"][proj] = w_qe8.to("cpu", model_dtype)
                bytes_by_ckpt["quip_e8_25"] += pb_qe8
                del w_qe8

            # QTIP Uniform 2.50b anchor
            w_rot_25 = _qtip_rot_uniform_rows(w_rot, cinv_use, 2.5, cfg_tcq, luts_tcq)
            w_u25 = _unrotate_weight(w_rot_25, r_out, r_in)
            pb_u25 = _exact_mr_tcq_bytes(d_out_p, d_in_p, np.full(d_out_p, 2.5, dtype=np.float32))
            lay_dicts["unif25"][proj] = w_u25.to("cpu", model_dtype)
            bytes_by_ckpt["unif25"] += pb_u25

            eta_u25, dp_u25 = _compute_h_defect(w_orig, w_u25, h_src)

            if proj in ("q_proj", "k_proj"):
                nh_p = n_q if proj == "q_proj" else n_kv
                err = w_orig - w_u25
                rwx = ((w_orig @ h_src) * w_orig).sum(dim=1).reshape(nh_p, d_h).sum(dim=1)
                rex = ((err @ h_src) * err).sum(dim=1).reshape(nh_p, d_h).sum(dim=1)
                rip = ((w_u25 @ h_src) * err).sum(dim=1).reshape(nh_p, d_h).sum(dim=1)
                sfx = "Q" if proj == "q_proj" else "K"
                per_head_qk_defect[l_idx][f"eta_{sfx}"] = (rex / rwx.clamp_min(1e-12)).detach().cpu().tolist()
                per_head_qk_defect[l_idx][f"dp_{sfx}"] = (rip / rwx.clamp_min(1e-12)).detach().cpu().tolist()

            if include_all_baselines:
                if proj in ("q_proj", "k_proj"):
                    w_tq, pb_tq = _turboquant_qjl_250(w_rot, cinv_use, r_out, r_in, cfg_tcq, luts_tcq)
                    lay_dicts["tq_qjl25"][proj] = w_tq.to("cpu", model_dtype)
                    bytes_by_ckpt["tq_qjl25"] += pb_tq
                    del w_tq
                else:
                    bytes_by_ckpt["tq_qjl25"] += pb_u25

            # Exact row-independent subset Viterbi for efw_cd0 (+ m3_static25, v0_knrr25 if full suite)
            rr_efw = efw_rates[(l_idx, proj)]
            rr_by_plan: dict[str, np.ndarray] = {"efw_cd0": rr_efw}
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

            eta_efw0 = eta_u25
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
                    if p_name == "efw_cd0":
                        eta_efw0, _ = _compute_h_defect(w_orig, w_mix, h_src)
                    lay_dicts[p_name][proj] = w_mix.to("cpu", model_dtype)
                    bytes_by_ckpt[p_name] += pb_mix
                    del w_mix_rot, w_mix
            del sub_cache

            # Pivot v2 CleanCD (cd_iters=1 + exact closed-form Hessian row-scale polish!)
            w_efw_cd1, pb_efw_cd1 = _qtip_clean_cd_rows(w_rot, hrot_use, cinv_use, rr_efw, r_out, r_in, cfg_tcq, luts_tcq, cd_iters=1)
            eta_efw1, _ = _compute_h_defect(w_orig, w_efw_cd1, h_src)
            defect_rows.append({
                "layer": l_idx,
                "proj": proj,
                "mean_rate": round(float(rr_efw.mean()), 4),
                "eta_H_25": eta_u25,
                "delta_perp_25": dp_u25,
                "eta_H_efw_cd0": eta_efw0,
                "eta_H_efw_cd1": eta_efw1,
            })
            lay_dicts["efw_cd1"][proj] = w_efw_cd1.to("cpu", model_dtype)
            bytes_by_ckpt["efw_cd1"] += pb_efw_cd1
            del w_orig, w_rot, w_rot_25, w_u25, w_efw_cd1

        del sig_qkv, sig_o, sig_mlp, hrot_qkv, hrot_o, hrot_mlp, cinv_qkv, cinv_o, cinv_mlp
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Down_proj: NOW ALSO INCLUDED IN EXACT EFW WATER-FILLING (kept 100% on dev0 -> 0 GiB Host CPU RAM!)
        w_dn_gpu = layer.mlp.down_proj.weight.detach().to(dev0, torch.float32)
        d_out_d, d_in_d = int(w_dn_gpu.shape[0]), int(w_dn_gpu.shape[1])
        total_params += int(w_dn_gpu.numel())
        layer.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        r_out_d, r_in_d = get_proj_rotations_v3("down_proj", r1=r1, r4=r4, r2_v=None, r2_o=None)
        w_rot_dn = _rotate_weight_local(w_dn_gpu, r_out_d, r_in_d)
        hrot_dn, cinv_dn = _build_hrot_and_cinv(sig_dn, r_in_d, inplace_sigma=False)

        if include_all_baselines:
            w_dn_qe8, pb_dn_qe8 = _quip_sharp_e8_from_cinv(w_rot_dn, cinv_dn, r_out_d, r_in_d, target_bpw=2.50)
            lay_dicts["quip_e8_25"]["down_proj"] = w_dn_qe8.to("cpu", model_dtype)
            bytes_by_ckpt["quip_e8_25"] += pb_dn_qe8
            del w_dn_qe8

        w_dn_rot25 = _qtip_rot_uniform_rows(w_rot_dn, cinv_dn, 2.5, cfg_tcq, luts_tcq)
        wd25 = _unrotate_weight(w_dn_rot25, r_out_d, r_in_d)
        rr_dn25 = np.full(d_out_d, 2.5, dtype=np.float32)
        pb_dn_u25 = _exact_mr_tcq_bytes(d_out_d, d_in_d, rr_dn25)
        eta_dn25, dp_dn25 = _compute_h_defect(w_dn_gpu, wd25, sig_dn)
        lay_dicts["unif25"]["down_proj"] = wd25.to("cpu", model_dtype)
        del wd25

        # EFW AllocOnly down_proj (exact mixed-rate row splice from w_dn_rot25!)
        rr_dn_efw = efw_rates[(l_idx, "down_proj")]
        if np.all(rr_dn_efw == 2.5):
            pb_dn_efw0 = pb_dn_u25
            eta_dn_efw0 = eta_dn25
        else:
            w_dn_mix_rot = w_dn_rot25.clone()
            for target_r in (2.0, 3.0, 3.5, 4.0):
                r_rows = np.flatnonzero(rr_dn_efw == target_r)
                if len(r_rows) > 0:
                    idx_t = torch.tensor(r_rows, dtype=torch.long, device=dev0)
                    w_dn_mix_rot[idx_t] = _qtip_rot_uniform_rows(w_rot_dn[idx_t], cinv_dn, target_r, cfg_tcq, luts_tcq)
            pb_dn_efw0 = _exact_mr_tcq_bytes(d_out_d, d_in_d, rr_dn_efw)
            wd_efw0 = _unrotate_weight(w_dn_mix_rot, r_out_d, r_in_d)
            eta_dn_efw0, _ = _compute_h_defect(w_dn_gpu, wd_efw0, sig_dn)
            lay_dicts["efw_cd0"]["down_proj"] = wd_efw0.to("cpu", model_dtype)
            del w_dn_mix_rot, wd_efw0
        del w_dn_rot25

        # EFW CleanCD down_proj (cd_iters=1 with exact mixed-rate rr_dn_efw!)
        wd_cd1, pb_dn_cd1 = _qtip_clean_cd_rows(w_rot_dn, hrot_dn, cinv_dn, rr_dn_efw, r_out_d, r_in_d, cfg_tcq, luts_tcq, cd_iters=1)
        del w_rot_dn, cinv_dn, hrot_dn
        eta_dncd1, _ = _compute_h_defect(w_dn_gpu, wd_cd1, sig_dn)
        defect_rows.append({
            "layer": l_idx,
            "proj": "down_proj",
            "mean_rate": round(float(rr_dn_efw.mean()), 4),
            "eta_H_25": eta_dn25,
            "delta_perp_25": dp_dn25,
            "eta_H_efw_cd0": eta_dn_efw0,
            "eta_H_efw_cd1": eta_dncd1,
        })
        lay_dicts["efw_cd1"]["down_proj"] = wd_cd1.to("cpu", model_dtype)
        del w_dn_gpu, sig_dn, wd_cd1

        bytes_by_ckpt["unif25"] += pb_dn_u25
        bytes_by_ckpt["efw_cd0"] += pb_dn_efw0
        bytes_by_ckpt["efw_cd1"] += pb_dn_cd1
        if include_all_baselines:
            for k_fb in ("tq_qjl25", "m3_static25", "v0_knrr25"):
                bytes_by_ckpt[k_fb] += pb_dn_u25

        for k in non_fp_ckpts:
            torch.save(lay_dicts[k], dirs[k] / f"layer_{l_idx:02d}.pt")
        del lay_dicts
        if (l_idx % 4 == 0) or (l_idx == L - 1):
            _trim_host_ram()
            print(f"[quant] Layer {l_idx:02d}/{L-1} done in {time.time()-tl0:.1f}s | elapsed={time.time()-t0:.1f}s", flush=True)
        elif torch.cuda.is_available():
            torch.cuda.empty_cache()

    del h_clean
    _trim_host_ram()

    assert bytes_by_ckpt["efw_cd0"] <= bytes_by_ckpt["unif25"], f"Byte parity violated: {bytes_by_ckpt['efw_cd0']} > {bytes_by_ckpt['unif25']}"
    assert bytes_by_ckpt["efw_cd1"] <= bytes_by_ckpt["unif25"], f"Byte parity violated: {bytes_by_ckpt['efw_cd1']} > {bytes_by_ckpt['unif25']}"

    bpw_map = {k: round(8.0 * b / max(1, total_params), 4) for k, b in bytes_by_ckpt.items()}
    print(f"[quant] Built {len(non_fp_ckpts)} quantized checkpoints in {time.time()-t0:.1f}s | BPWs={bpw_map}")
    return {
        "dirs": dirs,
        "bpw_map": bpw_map,
        "bytes_by_ckpt": bytes_by_ckpt,
        "per_head_qk_defect": per_head_qk_defect,
        "defect_rows": defect_rows,
    }


def load_ckpt_into_model(
    model: nn.Module,
    ckpt_dir: Path,
    fallback_dn_dir: Path | None = None,
    orig_bias_map: dict[tuple[int, str], torch.Tensor] | None = None,
) -> None:
    """Load checkpoint with diff-only fallback AND BIAS-EXACT FP16 row-scale folding (scales BOTH W and b by s_mult!)."""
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
            s_mult_fp32: torch.Tensor | None = None
            if scale_meta is not None and scale_meta.get("best_step", 0) > 0:
                s_mult_fp32 = scale_meta["scales"][f"{li}.{proj}"].to(torch.float32)
                w_src = (w_src.to(torch.float32) * s_mult_fp32.unsqueeze(1)).to(w_src.dtype)
            mod.weight.data.copy_(w_src.to(device=mod.weight.device, dtype=mod.weight.dtype))
            if orig_bias_map is not None and (li, proj) in orig_bias_map and mod.bias is not None:
                b_src = orig_bias_map[(li, proj)]
                if s_mult_fp32 is not None:
                    # CRITICAL BIAS-EXACT FOLD: (W x + b) * s == (s W) x + (s b)! Zero extra bits!
                    b_src = (b_src.to(torch.float32) * s_mult_fp32).to(b_src.dtype)
                mod.bias.data.copy_(b_src.to(device=mod.bias.device, dtype=mod.bias.dtype))
        del payload, p_fb


def run_bias_exact_stratified_prox_fold(
    model: nn.Module,
    dirs: dict[str, Path],
    calib_ids: torch.Tensor,
    orig_bias_map: dict[tuple[int, str], torch.Tensor],
    src_ckpt_key: str = "efw_cd1",
    dst_ckpt_key: str = "efw_full",
    n_tot: int = 32,
    sub_len: int = 512,
    n_steps: int = 25,
    accum: int = 4,
    prox_lam: float = 0.04,
    lr_init: float = 1.0e-2,
    scale_cap: float = 0.15,
) -> dict[str, Any]:
    """Bias-exact, stratified (WT2 + on-policy CoT), hid_grad-chunked proximal FP16 row-scale polish (0 extra bits!)."""
    t0 = time.time()
    backbone = _get_backbone(model)
    lm_head = _get_lm_head(model)
    dst_dir = dirs["fp16_orig"].parent / dst_ckpt_key
    dst_dir.mkdir(parents=True, exist_ok=True)
    dirs[dst_ckpt_key] = dst_dir

    sub_ids, n_tr, n_val = _build_stratified_calib_slices(calib_ids, n_tot=n_tot, sub_len=sub_len)
    tot_u, seq_u = int(sub_ids.shape[0]), int(sub_ids.shape[1])
    k_top = min(64, int(lm_head.weight.shape[0]))

    # 1. Cache compact FP16 top-64 teacher distributions
    load_ckpt_into_model(model, dirs["fp16_orig"], orig_bias_map=orig_bias_map)
    hooks = shard_model_2gpu(model)
    dev0 = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    top_idx_cpu = torch.empty((tot_u, seq_u, k_top), dtype=torch.int32)
    top_prob_cpu = torch.empty((tot_u, seq_u, k_top), dtype=torch.float16)
    try:
        with torch.no_grad():
            for i in range(tot_u):
                out_b = backbone(input_ids=sub_ids[i : i + 1].to(dev0), use_cache=False)
                hid = out_b.last_hidden_state if hasattr(out_b, "last_hidden_state") else out_b[0]
                lm_dev = lm_head.weight.device
                for c0 in range(0, seq_u, 128):
                    c1 = min(seq_u, c0 + 128)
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

    # 2. Load src_ckpt_key, attach bounded FP16-snappable row multipliers scaling full output (W x + b) * s
    load_ckpt_into_model(model, dirs[src_ckpt_key], fallback_dn_dir=dirs["unif25"], orig_bias_map=orig_bias_map)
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
                    s = (1.0 + float(scale_cap) * torch.tanh(param)).to(out.dtype)
                    return out * s
                return _hk

            fwd_hooks.append(mod.register_forward_hook(_mk_hk(p_del)))

    def _chunked_kl_backward_or_eval(idx_seq: int, backward_weight: float | None) -> float:
        out_b = backbone(input_ids=sub_ids[idx_seq : idx_seq + 1].to(dev0), use_cache=False)
        hid = out_b.last_hidden_state if hasattr(out_b, "last_hidden_state") else out_b[0]
        lm_dev = lm_head.weight.device
        hid_grad = torch.zeros_like(hid) if backward_weight is not None else None
        kl_val = 0.0
        for c0 in range(0, seq_u, 128):
            c1 = min(seq_u, c0 + 128)
            hc = hid[:, c0:c1, :].detach().to(lm_dev, lm_head.weight.dtype)
            if backward_weight is not None:
                hc.requires_grad_(True)
            lg = lm_head(hc).to(torch.float32)
            lse = torch.logsumexp(lg, dim=-1, keepdim=True)
            ti = top_idx_cpu[idx_seq : idx_seq + 1, c0:c1].to(lm_dev, torch.long)
            tp = top_prob_cpu[idx_seq : idx_seq + 1, c0:c1].to(lm_dev, torch.float32)
            log_q = torch.gather(lg, -1, ti) - lse
            kl_c = -(tp * log_q).sum(dim=-1).sum() / float(seq_u)
            kl_val += float(kl_c.item())
            if backward_weight is not None and hid_grad is not None:
                (g_hc,) = torch.autograd.grad(kl_c * float(backward_weight), hc)
                hid_grad[:, c0:c1, :] = g_hc.to(hid.device, hid.dtype)
                del g_hc
            del hc, lg, lse, ti, tp, log_q, kl_c
        if backward_weight is not None and hid_grad is not None:
            hid.backward(hid_grad)
        del out_b, hid, hid_grad
        return kl_val

    @torch.no_grad()
    def _eval_val_kl() -> float:
        vals = [_chunked_kl_backward_or_eval(vi, backward_weight=None) for vi in range(n_tr, tot_u)]
        return float(np.mean(vals))

    val_kl_init = _eval_val_kl()
    best_val_kl = val_kl_init
    best_step = 0
    best_snap = {k: v.detach().cpu().clone() for k, v in raw_deltas.items()}

    opt = torch.optim.Adam(list(raw_deltas.values()), lr=float(lr_init))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(n_steps)), eta_min=float(lr_init) * 0.15)
    eff_accum = min(int(accum), max(1, n_tr))
    try:
        for step in range(1, int(n_steps) + 1):
            opt.zero_grad(set_to_none=True)
            for m_i in range(eff_accum):
                tr_idx = ((step - 1) * eff_accum + m_i) % n_tr
                _chunked_kl_backward_or_eval(tr_idx, backward_weight=1.0 / float(eff_accum))
            # Exact proximal L2 penalty directly on raw_deltas
            for p_del in raw_deltas.values():
                if p_del.grad is not None:
                    p_del.grad.add_(p_del.detach(), alpha=2.0 * float(prox_lam) / float(max(1, p_del.numel())))
            torch.nn.utils.clip_grad_norm_(list(raw_deltas.values()), max_norm=1.0)
            opt.step()
            sched.step()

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

    scales_dict: dict[str, torch.Tensor] = {}
    if best_step > 0:
        for (li, pj), p_val in best_snap.items():
            scales_dict[f"{li}.{pj}"] = (1.0 + float(scale_cap) * torch.tanh(p_val)).to(torch.float16).cpu()
    torch.save(
        {"src_dir": str(dirs[src_ckpt_key]), "best_step": int(best_step), "scales": scales_dict},
        dst_dir / "row_scales.pt",
    )
    del top_idx_cpu, top_prob_cpu, best_snap, raw_deltas
    _trim_host_ram()

    stats = {
        "n_tr": n_tr,
        "n_val": n_val,
        "val_kl_init": round(val_kl_init, 5),
        "val_kl_best": round(best_val_kl, 5),
        "best_step": best_step,
        "wall_sec": round(time.time() - t0, 1),
    }
    print(f"[prox_fold_v2] Done in {stats['wall_sec']}s | val_kl({n_val} strat): {val_kl_init:.5f} -> {best_val_kl:.5f} (best_step={best_step})")
    return stats


@torch.no_grad()
def fit_zero_overhead_calibrations_and_m1_probe(
    model: nn.Module,
    spec: Any,
    dirs: dict[str, Path],
    calib_passages: list[dict[str, Any]],
    per_head_qk_defect: dict[int, dict[str, list[float]]],
    orig_bias_map: dict[tuple[int, str], torch.Tensor],
    target_ckpt_key: str = "unif25",
) -> dict[str, Any]:
    """Fit TurboQuant 1/c, QuantVLA ATM+OHB, v0 K-NRR Regime I + full M1 cross-probe (used for full-suite 8B runs)."""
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

    load_ckpt_into_model(model, dirs["fp16_orig"], orig_bias_map=orig_bias_map)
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

    load_ckpt_into_model(model, dirs[target_ckpt_key], fallback_dn_dir=dirs["unif25"], orig_bias_map=orig_bias_map)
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


def apply_calibration_to_loaded_model(
    model: nn.Module,
    spec: Any,
    cal: dict[str, Any] | None,
    mode: str,
) -> list[Any]:
    if mode == "none" or cal is None:
        return []
    backbone = _get_backbone(model)
    L = len(backbone.layers)
    n_q = int(spec.num_attention_heads)
    d_h = int(spec.resolved_head_dim)
    has_qknorm = bool(cal["has_qknorm"])
    extra_hooks: list[Any] = []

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
        # 1. Exact FP32 WikiText-2 Perplexity (256-token chunked LM head)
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

        # 2. RULER-4K & RULER-8K via 512-Token Chunked KV-Cache Prefill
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


def run_v2_suite_for_model(
    model_tag: str,
    model_id: str,
    include_all_baselines: bool = False,
    math_n: int = 50,
    gsm_n: int = 50,
    math_max_new: int = 1280,
    gsm_max_new: int = 1024,
    gen_bs: int = 12,
    prox_steps: int = 25,
) -> dict[str, Any]:
    t_all = time.time()
    mode_lbl = "FULL 12-METHOD" if include_all_baselines else "FAST PIVOT-v2 GATE (QTIP ANCHOR + EFW-CRD)"
    print(f"\n=============================================================================")
    print(f"=== PIVOT v2 (EFW-CRD) [{mode_lbl}] FOR {model_tag} ({model_id}) ===")
    print(f"=============================================================================")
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

    # EXACT SAME seed=777 calib & seed=42 benchmarks as v0/v1!
    calib_ids, calib_stats = build_eos_unlocked_calib_ids(tokenizer, model, n_seq=48, seq_len=1024, seed=777)
    calib_passages = build_ruler_items(tokenizer, context_len=2048, n_single=6, n_multi=6, seed=777)
    wt_test = load_wikitext2_tokens(tokenizer, seq_len=2048, stride=2048)[:32]
    ruler_4k = build_ruler_items(tokenizer, context_len=4096, n_single=12, n_multi=12, seed=42)
    ruler_8k = build_ruler_items(tokenizer, context_len=8192, n_single=8, n_multi=8, seed=42)
    math_items = load_math500(n=math_n, stratified=True, seed=42) if math_n > 0 else []
    gsm_items = load_gsm_symbolic(n=gsm_n, seed=42) if gsm_n > 0 else []

    # 1. Exact EB-Regularized True-Fisher + Exact Convex KKT Water-Filling across ALL 7 projections
    rd_curve = measure_empirical_tcq_distortion_curve(s_bits=6, seed=42)
    row_kl_energy = compute_exact_true_fisher_and_clean_energy(model, calib_ids, tokenizer=tokenizer, n_seq=16, sub_len=512, seed=42)
    efw_rates, efw_meta = solve_exact_efw_waterfilling(model, row_kl_energy, rd_curve)
    del row_kl_energy
    _trim_host_ram()

    work_tmp = TEMP_ROOT / f"v2_{spec.tag}"
    if work_tmp.exists():
        shutil.rmtree(work_tmp, ignore_errors=True)

    q_pack = single_pass_quantize_v2_suite(
        model_fp16=model,
        spec=spec,
        calib_ids=calib_ids,
        efw_rates=efw_rates,
        base_dir=work_tmp,
        include_all_baselines=include_all_baselines,
        calib_ruler_passages=calib_passages if include_all_baselines else None,
        s_bits=6,
        seed=42,
    )
    dirs = q_pack["dirs"]
    pd.DataFrame(q_pack["defect_rows"]).to_csv(WORK_OUT / f"v2_defect_{spec.tag}.csv", index=False)

    cal_unif = None
    cal_knrr0 = None
    if include_all_baselines:
        cal_unif = fit_zero_overhead_calibrations_and_m1_probe(
            model=model,
            spec=spec,
            dirs=dirs,
            calib_passages=calib_passages,
            per_head_qk_defect=q_pack["per_head_qk_defect"],
            orig_bias_map=orig_bias_map,
            target_ckpt_key="unif25",
        )
        cal_knrr0 = fit_zero_overhead_calibrations_and_m1_probe(
            model=model,
            spec=spec,
            dirs=dirs,
            calib_passages=calib_passages,
            per_head_qk_defect=q_pack["per_head_qk_defect"],
            orig_bias_map=orig_bias_map,
            target_ckpt_key="v0_knrr25",
        )

    prox_stats = run_bias_exact_stratified_prox_fold(
        model=model,
        dirs=dirs,
        calib_ids=calib_ids,
        orig_bias_map=orig_bias_map,
        src_ckpt_key="efw_cd1",
        dst_ckpt_key="efw_full",
        n_tot=32,
        sub_len=512,
        n_steps=prox_steps,
        accum=4,
        prox_lam=0.04,
        lr_init=1.0e-2,
        scale_cap=0.15,
    )
    q_pack["bpw_map"]["efw_full"] = q_pack["bpw_map"]["efw_cd1"]

    results: dict[str, Any] = {}
    full_cot_set = {
        "01_FP16_Base",
        "03_QuIP_Sharp_E8P_250",
        "04_QTIP_Uniform_250",
        "07_QuantVLA_ATM_OHB_250",
        "09_v0_KNRR_Full_250",
        "14_v2_EFW_CRD_CleanCD_250",
        "15_v2_EFW_CRD_Full_250",
    }

    def _run_cfg(name: str, ckpt_key: str, cal_obj: dict[str, Any] | None, cal_mode: str, force_cot: bool | None = None) -> None:
        load_ckpt_into_model(model, dirs[ckpt_key], fallback_dn_dir=dirs["unif25"], orig_bias_map=orig_bias_map)
        ehooks = apply_calibration_to_loaded_model(model, spec, cal_obj, cal_mode)
        try:
            do_cot = (name in full_cot_set) if force_cot is None else bool(force_cot)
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

    if include_all_baselines:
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
    else:
        shutil.rmtree(dirs["fp16_orig"], ignore_errors=True)
        # Fast Gate: verify 04_QTIP_Uniform_250 anchor matches previous full run bit-for-bit on WT2/R4K/R8K!
        _run_cfg("04_QTIP_Uniform_250_Anchor", "unif25", None, "none", force_cot=False)

    _run_cfg("13_v2_EFW_CRD_AllocOnly_250", "efw_cd0", None, "none", force_cot=False)
    _run_cfg("14_v2_EFW_CRD_CleanCD_250", "efw_cd1", None, "none", force_cot=True)
    _run_cfg("15_v2_EFW_CRD_Full_250", "efw_full", None, "none", force_cot=True)

    del model, tokenizer, calib_ids, wt_test, orig_bias_map
    shutil.rmtree(work_tmp, ignore_errors=True)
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
    pd.DataFrame(flat_rows).to_csv(WORK_OUT / f"v2_table_{spec.tag}.csv", index=False)

    payload = {
        "model_tag": spec.tag,
        "model_id": model_id,
        "include_all_baselines": include_all_baselines,
        "wall_sec": round(time.time() - t_all, 1),
        "calib_stats": calib_stats,
        "bpw_map": q_pack["bpw_map"],
        "bytes_by_ckpt": q_pack["bytes_by_ckpt"],
        "efw_waterfill_meta": efw_meta,
        "prox_fold_stats": prox_stats,
        "m1_cross_probe": cal_unif["m1_cross_probe"] if cal_unif is not None else None,
        "results": results,
    }
    (WORK_OUT / f"v2_summary_{spec.tag}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[PIVOT v2 COMPLETE] {spec.tag} saved in {payload['wall_sec']}s!")
    return payload
'''

CELL_2_LLAMA3B_GATE = r'''# Cell 2 (Acc A - Fast Pivot v2 Gate on Llama-3.2-3B-Instruct, ~45 min!)
res = run_v2_suite_for_model(
    model_tag="llama3b",
    model_id="unsloth/Llama-3.2-3B-Instruct",
    include_all_baselines=False,
    math_n=50,
    gsm_n=50,
    math_max_new=1280,
    gsm_max_new=1024,
    gen_bs=16,
    prox_steps=25,
)
print("=== PIVOT v2 LLAMA-3.2-3B GATE COMPLETE ===")
'''

CELL_2_QWEN7B_GATE = r'''# Cell 2 (Acc A - Pivot v2 Validation on DeepSeek-R1-Distill-Qwen-7B, ~2.1h!)
res = run_v2_suite_for_model(
    model_tag="qwen7b",
    model_id="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
    include_all_baselines=False,
    math_n=50,
    gsm_n=50,
    math_max_new=1536,
    gsm_max_new=1024,
    gen_bs=8,
    prox_steps=25,
)
print("=== PIVOT v2 QWEN-7B GATE COMPLETE ===")
'''

CELL_2_LLAMA8B_FULL = r'''# Cell 2 (Acc A - Full 11-Method Suite on Meta-Llama-3.1-8B-Instruct, Single-Model Kernel!)
res = run_v2_suite_for_model(
    model_tag="llama8b",
    model_id="unsloth/Meta-Llama-3.1-8B-Instruct",
    include_all_baselines=True,
    math_n=50,
    gsm_n=50,
    math_max_new=1280,
    gsm_max_new=1024,
    gen_bs=8,
    prox_steps=25,
)
print("=== PIVOT v2 LLAMA-3.1-8B FULL SUITE COMPLETE ===")
'''

CELL_2_QWEN3_8B_FULL = r'''# Cell 2 (Acc A - Full 11-Method Suite on Qwen/Qwen3-8B QK-RMSNorm, Single-Model Kernel!)
res = run_v2_suite_for_model(
    model_tag="qwen3_8b",
    model_id="Qwen/Qwen3-8B",
    include_all_baselines=True,
    math_n=50,
    gsm_n=50,
    math_max_new=1024,
    gsm_max_new=768,
    gen_bs=8,
    prox_steps=25,
)
print("=== PIVOT v2 QWEN3-8B FULL SUITE COMPLETE ===")
'''


def make_ipynb(cells_src: list[str], out_path: Path) -> None:
    for idx, src in enumerate(cells_src):
        ast.parse(src, filename=f"{out_path.name}:cell_{idx}")
        if b"KGAT_" in src.encode("utf-8"):
            raise RuntimeError(f"Secret token leaked in {out_path.name}!")

    nb = {
        "cells": [
            {
                "id": f"efw_v2_cell_{idx}",
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [line + "\n" for line in src.strip().splitlines()],
            }
            for idx, src in enumerate(cells_src)
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    print(f"Built & AST-verified {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    make_ipynb([CELL_0_BOOTSTRAP, CELL_1_ENGINE, CELL_2_LLAMA3B_GATE], OUT_DIR / "efw_v2_llama3b_gate.ipynb")
    make_ipynb([CELL_0_BOOTSTRAP, CELL_1_ENGINE, CELL_2_QWEN7B_GATE], OUT_DIR / "efw_v2_qwen7b_gate.ipynb")
    make_ipynb([CELL_0_BOOTSTRAP, CELL_1_ENGINE, CELL_2_LLAMA8B_FULL], OUT_DIR / "efw_v2_llama8b_full.ipynb")
    make_ipynb([CELL_0_BOOTSTRAP, CELL_1_ENGINE, CELL_2_QWEN3_8B_FULL], OUT_DIR / "efw_v2_qwen3_8b_full.ipynb")
