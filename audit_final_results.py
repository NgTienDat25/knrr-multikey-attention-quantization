#!/usr/bin/env python3
"""Exact statistical & byte-parity audit across all real Kaggle 2xT4 results on disk."""

from __future__ import annotations

import json
from math import comb
from pathlib import Path

import pandas as pd

ROOT = Path(r"D:\anti\PF_SCD_AI_HANDOFF\07_knrr_overnight\results")


def mcnemar_p(w: int, l: int) -> float:
    n = w + l
    if n == 0:
        return 1.0
    k = min(w, l)
    return min(1.0, 2.0 * sum(comb(n, i) for i in range(k + 1)) / (2**n))


def main() -> None:
    df_m1_def = pd.read_csv(ROOT / "m1_accb_v3" / "m1_defect_qwen7b.csv")
    df_m1_h25 = pd.read_csv(ROOT / "m1_accb_v3" / "m1_heads_qwen7b_25b.csv")
    df_m1_h20 = pd.read_csv(ROOT / "m1_accb_v3" / "m1_heads_qwen7b_20b.csv")
    print("=== M1 PROBE QWEN-7B (m1_accb_v3, 24 x T=4096 passages) ===")
    print("  heads_25b cols:", list(df_m1_h25.columns))
    print(df_m1_def.groupby("proj").mean(numeric_only=True).round(6))
    for lbl, dfh in [("2.50b", df_m1_h25), ("2.00b", df_m1_h20)]:
        ret_col = [c for c in dfh.columns if "needle" in c or "ret" in c]
        print(f"  {lbl} head summary (rows={len(dfh)}):", dfh.mean(numeric_only=True).round(4).to_dict())

    runs = [
        ("qwen1.5b_v1", ROOT / "p2_accb_v1" / "p2_summary_qwen1.5b.json"),
        ("qwen7b_v1", ROOT / "p2_accb_final" / "p2_summary_qwen7b.json"),
        ("llama3b_v1", ROOT / "p2_acca_final" / "p2_summary_llama3b.json"),
        ("llama3b_v2", ROOT / "v2_llama3b_gate" / "v2_summary_llama3b.json"),
    ]
    print("\n=== EXACT BYTES & PROX FOLD STATS ===")
    for name, p in runs:
        d = json.loads(p.read_text(encoding="utf-8"))
        print(f"[{name}] wall={d['wall_sec']}s")
        print("  bytes_by_ckpt:", d["bytes_by_ckpt"])
        print("  bpw_map:", d["bpw_map"])
        print("  prox_fold_stats:", d["prox_fold_stats"])

    d3_v1 = json.loads((ROOT / "p2_acca_final" / "p2_summary_llama3b.json").read_text(encoding="utf-8"))
    d3_v2 = json.loads((ROOT / "v2_llama3b_gate" / "v2_summary_llama3b.json").read_text(encoding="utf-8"))
    print("\n=== LLAMA-3.2-3B PAIRED McNEMAR (v2 vs Baselines, seed=42 exact items) ===")
    for bench in ("math50", "gsm50"):
        qtip_map = {x["id"]: x["ok"] for x in d3_v1["results"]["04_QTIP_Uniform_250"][bench]["items"]}
        qvla_map = {x["id"]: x["ok"] for x in d3_v1["results"]["07_QuantVLA_ATM_OHB_250"][bench]["items"]}
        v0_map = {x["id"]: x["ok"] for x in d3_v1["results"]["09_v0_KNRR_Full_250"][bench]["items"]}
        v1c_map = {x["id"]: x["ok"] for x in d3_v1["results"]["11_v1_GP_CRD_CleanCD_250"][bench]["items"]}
        for m_k in ("14_v2_EFW_CRD_CleanCD_250", "15_v2_EFW_CRD_Full_250"):
            cur_map = {x["id"]: x["ok"] for x in d3_v2["results"][m_k][bench]["items"]}
            for bname, bmap in [("QTIP", qtip_map), ("QuantVLA", qvla_map), ("v0_KNRR", v0_map), ("v1_CleanCD", v1c_map)]:
                w = sum(1 for k in bmap if cur_map[k] == 1 and bmap[k] == 0)
                l = sum(1 for k in bmap if cur_map[k] == 0 and bmap[k] == 1)
                print(f"  {bench:6s} | {m_k:26s} vs {bname:10s}: +{w}/-{l} (McNemar p={mcnemar_p(w, l):.4f})")

    print("\n=== UNIVERSAL LAYERWISE INVERSION ACROSS ALL 4 MODELS (116 LAYERS TOTAL) ===")
    tot_up_gt, tot_v_gt, tot_L = 0, 0, 0
    for tag, p in [
        ("qwen1.5b", ROOT / "p2_accb_v1" / "m1_defect_qwen1.5b.csv"),
        ("qwen7b", ROOT / "p2_accb_final" / "m1_defect_qwen7b.csv"),
        ("llama3b", ROOT / "p2_acca_final" / "m1_defect_llama3b.csv"),
        ("llama8b", ROOT / "p2_acca_final" / "m1_defect_llama8b.csv"),
    ]:
        df = pd.read_csv(p)
        L = int(df["layer"].nunique())
        up_gt = sum(
            df[(df.layer == l) & (df.proj == "up_proj")].eta_H_25.values[0]
            > df[(df.layer == l) & (df.proj == "gate_proj")].eta_H_25.values[0]
            for l in range(L)
        )
        v_gt = sum(
            df[(df.layer == l) & (df.proj == "v_proj")].eta_H_25.values[0]
            > df[(df.layer == l) & (df.proj == "k_proj")].eta_H_25.values[0]
            for l in range(L)
        )
        tot_up_gt += up_gt
        tot_v_gt += v_gt
        tot_L += L
        m = df.groupby("proj")["eta_H_25"].mean().to_dict()
        print(
            f"  {tag:8s} (L={L:2d}): up>gate={up_gt:2d}/{L} ({m['up_proj']/m['gate_proj']:.2f}x) | "
            f"v>k={v_gt:2d}/{L} ({m['v_proj']/m['k_proj']:.2f}x) | "
            f"q={m['q_proj']:.5f} k={m['k_proj']:.5f} v={m['v_proj']:.5f} o={m['o_proj']:.5f} "
            f"g={m['gate_proj']:.5f} u={m['up_proj']:.5f} dn={m['down_proj']:.5f}"
        )
    print(f"  POOLED TOTAL: up>gate = {tot_up_gt}/{tot_L} ({100*tot_up_gt/tot_L:.1f}%) | v>k = {tot_v_gt}/{tot_L} ({100*tot_v_gt/tot_L:.1f}%)")


if __name__ == "__main__":
    main()
