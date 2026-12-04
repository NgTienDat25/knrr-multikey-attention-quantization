#!/usr/bin/env python3
"""Zero-LLM-token background Kaggle watcher (`wait_kaggle.py`).

Polls 1 or 2 Kaggle kernels internally every `interval_sec` (default 90s) using `time.sleep(90)`,
auto-pulls outputs as soon as a kernel hits COMPLETE or ERROR, and exits to wake the LLM
EXACTLY ONCE when:
  - ALL watched kernels reach COMPLETE, OR
  - ANY watched kernel hits ERROR / CANCELLED, OR
  - ANY watched kernel remains QUEUED > max_queued_sec (default 1200s = 20 min).

Authenticates strictly via KAGGLE_TOKEN_A / KAGGLE_TOKEN_B env vars (never touches ~/.kaggle/kaggle.json
and never logs secrets).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from knrr_kaggle_ctl import get_authenticated_api, query_quota


def _pull_outputs(api: Any, ref: str, out_dir: Path) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    page_token: str | None = None
    while True:
        _, next_tok = api.kernels_output(
            ref,
            path=str(out_dir),
            force=True,
            quiet=True,
            page_token=page_token,
            page_size=100,
        )
        if not next_tok:
            break
        page_token = next_tok
    return sorted([p.name for p in out_dir.rglob("*") if p.is_file()])


def _classify_status(raw_status: str) -> str:
    s = raw_status.upper()
    if "COMPLETE" in s:
        return "COMPLETE"
    if "ERROR" in s or "FAIL" in s:
        return "ERROR"
    if "CANCEL" in s:
        return "CANCELLED"
    if "QUEUE" in s:
        return "QUEUED"
    if "RUN" in s:
        return "RUNNING"
    return s


def main() -> None:
    p = argparse.ArgumentParser(description="Background Python Kaggle Watcher (90s internal sleep, 1 single wakeup)")
    p.add_argument("--user-a", default="tnguyntinnnnnnn")
    p.add_argument("--slug-a", default="")
    p.add_argument("--out-a", default="")
    p.add_argument("--user-b", default="t4mch1nh")
    p.add_argument("--slug-b", default="")
    p.add_argument("--out-b", default="")
    p.add_argument("--interval-sec", type=int, default=90)
    p.add_argument("--max-queued-sec", type=int, default=1200)
    p.add_argument(
        "--heartbeat-file",
        default=str(THIS_DIR / "results" / "wait_kaggle_heartbeat.json"),
    )
    args = p.parse_args()

    targets: list[dict[str, Any]] = []
    if args.slug_a.strip():
        tok_a = os.environ.get("KAGGLE_TOKEN_A", "").strip()
        if not tok_a:
            raise RuntimeError("KAGGLE_TOKEN_A env var required when --slug-a is set.")
        targets.append(
            {
                "key": "acc_a",
                "user": args.user_a.strip(),
                "slug": args.slug_a.strip(),
                "ref": f"{args.user_a.strip()}/{args.slug_a.strip()}",
                "tok": tok_a,
                "out_dir": Path(args.out_a).resolve() if args.out_a.strip() else (THIS_DIR / "results" / "p2_acca_final"),
                "done": False,
                "final_state": None,
                "failure_message": None,
                "queued_since": None,
                "pulled_files": [],
                "quota_after": None,
            }
        )
    if args.slug_b.strip():
        tok_b = os.environ.get("KAGGLE_TOKEN_B", "").strip()
        if not tok_b:
            raise RuntimeError("KAGGLE_TOKEN_B env var required when --slug-b is set.")
        targets.append(
            {
                "key": "acc_b",
                "user": args.user_b.strip(),
                "slug": args.slug_b.strip(),
                "ref": f"{args.user_b.strip()}/{args.slug_b.strip()}",
                "tok": tok_b,
                "out_dir": Path(args.out_b).resolve() if args.out_b.strip() else (THIS_DIR / "results" / "p2_accb_final"),
                "done": False,
                "final_state": None,
                "failure_message": None,
                "queued_since": None,
                "pulled_files": [],
                "quota_after": None,
            }
        )

    if not targets:
        raise ValueError("At least one of --slug-a or --slug-b must be provided.")

    hb_path = Path(args.heartbeat_file).resolve()
    hb_path.parent.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    tick = 0
    exit_reason = "ALL_COMPLETE"

    print(
        f"[wait_kaggle] Started watching {[t['ref'] for t in targets]} | interval={args.interval_sec}s | max_queued={args.max_queued_sec}s",
        flush=True,
    )

    while True:
        tick += 1
        now = time.time()
        live_snap: dict[str, Any] = {
            "tick": tick,
            "elapsed_min": round((now - t_start) / 60.0, 1),
            "checked_at_local": time.strftime("%Y-%m-%d %H:%M:%S"),
            "kernels": {},
        }
        urgent_exit: str | None = None

        for tgt in targets:
            if tgt["done"]:
                live_snap["kernels"][tgt["key"]] = {
                    "ref": tgt["ref"],
                    "state": tgt["final_state"],
                    "pulled_files": tgt["pulled_files"],
                    "quota_after": tgt["quota_after"],
                }
                continue

            try:
                os.environ["KAGGLE_API_TOKEN"] = tgt["tok"]
                api, _ = get_authenticated_api(tgt["user"])
                st = api.kernels_status(tgt["ref"])
                raw_st = str(getattr(st, "status", st))
                fmsg = getattr(st, "failure_message", None) or getattr(st, "failureMessage", None)
                state = _classify_status(raw_st)
            except Exception as exc:
                live_snap["kernels"][tgt["key"]] = {
                    "ref": tgt["ref"],
                    "state": "POLL_RETRY",
                    "transient_err": type(exc).__name__,
                }
                continue

            if state == "QUEUED":
                if tgt["queued_since"] is None:
                    tgt["queued_since"] = now
                q_dur = now - float(tgt["queued_since"])
                live_snap["kernels"][tgt["key"]] = {
                    "ref": tgt["ref"],
                    "state": state,
                    "queued_sec": round(q_dur, 1),
                }
                if q_dur > float(args.max_queued_sec):
                    tgt["final_state"] = "QUEUED_TIMEOUT"
                    urgent_exit = f"QUEUED_TIMEOUT:{tgt['ref']}({round(q_dur)}s)"
                    break
            elif state == "RUNNING":
                tgt["queued_since"] = None
                live_snap["kernels"][tgt["key"]] = {
                    "ref": tgt["ref"],
                    "state": state,
                }
            elif tick == 1 and (now - t_start) < 60.0 and state in ("COMPLETE", "ERROR"):
                live_snap["kernels"][tgt["key"]] = {"ref": tgt["ref"], "state": "STARTING_WAIT"}
                continue
            elif state == "COMPLETE":
                tgt["queued_since"] = None
                tgt["done"] = True
                tgt["final_state"] = "COMPLETE"
                tgt["failure_message"] = str(fmsg) if fmsg else None
                try:
                    tgt["pulled_files"] = _pull_outputs(api, tgt["ref"], tgt["out_dir"])
                except Exception as exc:
                    tgt["pulled_files"] = [f"PULL_ERR:{type(exc).__name__}"]
                try:
                    tgt["quota_after"] = query_quota(api, tgt["user"])
                except Exception:
                    tgt["quota_after"] = None
                live_snap["kernels"][tgt["key"]] = {
                    "ref": tgt["ref"],
                    "state": "COMPLETE",
                    "pulled_files": tgt["pulled_files"],
                    "quota_after": tgt["quota_after"],
                }
                print(
                    f"[wait_kaggle] {tgt['ref']} -> COMPLETE at {live_snap['elapsed_min']}m! Pulled {len(tgt['pulled_files'])} files to {tgt['out_dir']}",
                    flush=True,
                )
            else:
                # ERROR or CANCELLED -> pull logs/outputs immediately & wake LLM right away!
                tgt["done"] = True
                tgt["final_state"] = state
                tgt["failure_message"] = str(fmsg) if fmsg else None
                try:
                    tgt["pulled_files"] = _pull_outputs(api, tgt["ref"], tgt["out_dir"])
                except Exception as exc:
                    tgt["pulled_files"] = [f"PULL_ERR:{type(exc).__name__}"]
                try:
                    tgt["quota_after"] = query_quota(api, tgt["user"])
                except Exception:
                    tgt["quota_after"] = None
                live_snap["kernels"][tgt["key"]] = {
                    "ref": tgt["ref"],
                    "state": state,
                    "failure_message": tgt["failure_message"],
                    "pulled_files": tgt["pulled_files"],
                    "quota_after": tgt["quota_after"],
                }
                urgent_exit = f"{state}:{tgt['ref']}"
                break

        hb_path.write_text(json.dumps(live_snap, indent=2), encoding="utf-8")

        if urgent_exit is not None:
            exit_reason = urgent_exit
            break
        if all(t["done"] for t in targets):
            exit_reason = "ALL_COMPLETE"
            break

        if tick == 1 or (tick % 10 == 0):
            st_summary = ", ".join(f"{k}={v.get('state')}" for k, v in live_snap["kernels"].items())
            print(f"[wait_kaggle] tick={tick} ({live_snap['elapsed_min']}m): {st_summary}", flush=True)

        time.sleep(max(15, int(args.interval_sec)))

    final_report = {
        "exit_reason": exit_reason,
        "elapsed_min": round((time.time() - t_start) / 60.0, 1),
        "finished_at_local": time.strftime("%Y-%m-%d %H:%M:%S"),
        "results": {
            t["key"]: {
                "ref": t["ref"],
                "final_state": t["final_state"] or "STILL_ACTIVE",
                "failure_message": t["failure_message"],
                "out_dir": str(t["out_dir"]),
                "pulled_files": t["pulled_files"],
                "quota_after": t["quota_after"],
            }
            for t in targets
        },
    }
    hb_path.write_text(json.dumps(final_report, indent=2), encoding="utf-8")
    print("=== WAIT_KAGGLE EXIT SUMMARY ===", flush=True)
    print(json.dumps(final_report, indent=2), flush=True)


if __name__ == "__main__":
    main()
