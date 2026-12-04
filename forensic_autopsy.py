#!/usr/bin/env python3
"""Comprehensive Forensic Autopsy of Probe M1 (Qwen-7B) + All Historical Kaggle Runs."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

M1_DIR = Path(r"D:\anti\PF_SCD_AI_HANDOFF\07_knrr_overnight\results\m1_accb_v3")
HIST_DIR = Path(r"D:\anti\PF_SCD_AI_HANDOFF\04_kaggle_results")


def main() -> None:
    print("=== 1. ALL V4 KAGGLE RUNS COMPARISON ===")
    rows = []
    for p in sorted(HIST_DIR.rglob("v4_bench_report.json")):
        obj = json.loads(p.read_text(encoding="utf-8"))
        args = obj.get("args", {})
        for m, r in obj.get("results", {}).items():
            mr = r.get("slice_rate_summary", {}).get("mean_rate_by_proj", {})
            rows.append({
                "run": p.parent.name,
                "model": obj.get("model_tag"),
                "method": m,
                "bpw": r.get("bpw_lin"),
                "wt2": r.get("wt2_full_w4_lm"),
                "math": r.get("math_acc"),
                "trunc": r.get("math_trunc"),
                "gsm": r.get("gsm_acc"),
                "gsm_l": r.get("gsm_lenient_acc"),
                "cd": args.get("cd_iters"),
                "ac": args.get("alpha_ac"),
                "kv": args.get("kv_min_bits"),
                "q": mr.get("q_proj"),
                "k": mr.get("k_proj"),
                "v": mr.get("v_proj"),
                "g": mr.get("gate_proj"),
                "u": mr.get("up_proj"),
            })
    df = pd.DataFrame(rows)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 100)
    print(df.sort_values(["model", "math", "gsm_l"], ascending=[True, False, False]).to_string(index=False))

    print("\n=== 2. DEEP M1 PROBE FORENSICS ON QWEN-7B ===")
    d = pd.read_csv(M1_DIR / "m1_defect_qwen7b.csv")
    h25 = pd.read_csv(M1_DIR / "m1_heads_qwen7b_25b.csv")
    h20 = pd.read_csv(M1_DIR / "m1_heads_qwen7b_20b.csv")

    for lbl, hdf in [("2.5b", h25), ("2.0b", h20)]:
        ret = hdf[hdf["is_ret_k1"] == True]
        k4 = hdf[hdf["is_multi_k4"] == True]
        soft = hdf[(hdf["is_ret_k1"] == False) & (hdf["layer"] >= 4)]
        print(f"\n--- {lbl} Summary (n_ret={len(ret)}, n_k4={len(k4)}, n_soft={len(soft)}) ---")
        print(f"  kappa:          ret_mean={ret['kappa'].mean():.4f} (med={ret['kappa'].median():.4f}, min={ret['kappa'].min():.4f}), soft_mean={soft['kappa'].mean():.4f}")
        print(f"  SNR:            fp16={ret['snr_fp16'].mean():.4f} -> quant={ret['snr_quant'].mean():.4f} (drop={(1 - (ret['snr_quant']/ret['snr_fp16']).mean())*100:.2f}%)")
        print(f"  Needle mass K1: fp16={ret['ndl_mass_fp16_k1'].mean():.4f} -> quant={ret['ndl_mass_quant_k1'].mean():.4f}")
        print(f"  BOS mass (ret): fp16={ret['bos_fp16'].mean():.4f} -> quant={ret['bos_quant'].mean():.4f} (delta={(ret['bos_quant']-ret['bos_fp16']).mean():+.4f})")
        print(f"  Slopes (ret):   c_t1_emp={ret['c_t1_emp'].mean():.4f}, c_t1_pred={ret['c_t1_pred'].mean():.4f}, c_full_emp={ret['c_full_emp'].mean():.4f}")
        print(f"  Gamma* MSE opt: ret_k1={ret['gamma_opt_k1'].mean():.4f} (med={ret['gamma_opt_k1'].median():.4f}), multi_k4={k4['gamma_opt_k4'].mean():.4f} (med={k4['gamma_opt_k4'].median():.4f}), soft={soft['gamma_opt_k1'].mean():.4f}")
        # Check heads where needle mass actually dropped > 0.05!
        lost = ret[(ret["ndl_mass_fp16_k1"] - ret["ndl_mass_quant_k1"]) > 0.05]
        gained = ret[(ret["ndl_mass_quant_k1"] - ret["ndl_mass_fp16_k1"]) > 0.05]
        print(f"  Heads losing >5% needle mass: {len(lost)}/{len(ret)} | gaining >5% needle mass: {len(gained)}/{len(ret)}")
        if len(lost) > 0:
            print("  Sample losing heads:\n", lost[["layer", "head", "ndl_mass_fp16_k1", "ndl_mass_quant_k1", "bos_fp16", "bos_quant", "kappa", "c_full_emp", "gamma_opt_k1"]].head(8).to_string(index=False))


if __name__ == "__main__":
    main()
