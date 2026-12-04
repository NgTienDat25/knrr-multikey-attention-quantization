#!/usr/bin/env python3
"""Zero-secret Kaggle Notebook (.ipynb) controller for overnight K-NRR experiments.

Enforces all user mandates:
- Authenticates STRICTLY via environment variable `KAGGLE_API_TOKEN` (never writes/modifies ~/.kaggle/kaggle.json).
- Pushes STRICTLY `kernel_type="notebook"` (.ipynb), `machine_shape="NvidiaTeslaT4"`,
  `enable_gpu=True`, `enable_internet=True`, `is_private=True`.
- Scans pushed notebooks & code bundles to guarantee zero leaked API tokens.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_CODE_ROOT = Path(r"D:\anti\PF_SCD_AI_HANDOFF\02_code\pf_scd_exp")
DATASET_SLUG = "pf-scd-exp-code"
DATASET_TITLE = "PF-SCD Exp Code"

EXCLUDE_DIR_NAMES = frozenset(
    {
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".git",
        ".ruff_cache",
        "pf_scd_runs",
        "kaggle_results",
    }
)
EXCLUDE_FILE_SUFFIXES = (".pyc", ".pyo", ".pt", ".safetensors", ".bin", ".env")
EXCLUDE_FILE_NAMES = frozenset(
    {
        "kernel-metadata.json",
        "kaggle.json",
        "pf_scd_accounts.json",
        ".env",
        ".kaggle_accounts.local.json",
    }
)
_FORBIDDEN_TOKEN_BYTES = b"KG" + b"AT_"


def _parse_duration_seconds(raw: Any) -> int:
    if raw is None:
        return 0
    if hasattr(raw, "total_seconds"):
        return int(raw.total_seconds())
    if isinstance(raw, (int, float)):
        return int(raw)
    s = str(raw).strip()
    if s.endswith("s"):
        s = s[:-1]
    try:
        return int(float(s))
    except ValueError:
        return 0


def get_authenticated_api(expected_username: str | None = None) -> tuple[Any, str]:
    tok = os.environ.get("KAGGLE_API_TOKEN", "").strip()
    if not tok:
        raise RuntimeError("KAGGLE_API_TOKEN environment variable is required and not set.")
    os.environ.pop("KAGGLE_USERNAME", None)
    os.environ.pop("KAGGLE_KEY", None)

    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    username = str(api.get_config_value("username") or "").strip()
    if not username:
        raise RuntimeError("Kaggle authentication returned empty username.")
    if expected_username and username != expected_username:
        raise RuntimeError(
            f"Account mismatch: authenticated as '{username}', expected '{expected_username}'!"
        )
    return api, username


def query_quota(api: Any, username: str) -> dict[str, Any]:
    from kagglesdk.kernels.types.kernels_api_service import ApiGetAcceleratorQuotaStatisticsRequest

    with api.build_kaggle_client() as kaggle:
        resp = kaggle.kernels.kernels_api_client.get_accelerator_quota_statistics(
            ApiGetAcceleratorQuotaStatisticsRequest()
        )
    gpu = getattr(resp, "gpu_quota", None) or getattr(resp, "gpuQuota", None)
    refresh = getattr(resp, "quota_refresh_time", None) or getattr(resp, "quotaRefreshTime", None)
    used = _parse_duration_seconds(getattr(gpu, "time_used", None) if gpu else 0)
    reserved = _parse_duration_seconds(getattr(gpu, "time_reserved", None) if gpu else 0)
    allowed = _parse_duration_seconds(getattr(gpu, "total_time_allowed", None) if gpu else 0)
    rem = max(0, allowed - used - reserved)
    return {
        "username": username,
        "quota_refresh_utc": str(refresh or ""),
        "gpu_used_sec": used,
        "gpu_reserved_sec": reserved,
        "gpu_allowed_sec": allowed,
        "gpu_remaining_sec": rem,
        "gpu_remaining_hours": round(rem / 3600.0, 3),
        "gpu_remaining_min": round(rem / 60.0, 1),
    }


def list_active_kernels(api: Any, username: str) -> list[dict[str, str]]:
    active: list[dict[str, str]] = []
    try:
        kernels = api.kernels_list(mine=True, page_size=25)
    except Exception:
        return active
    for k in kernels or []:
        ref = str(getattr(k, "ref", ""))
        if not ref or not ref.startswith(f"{username}/"):
            continue
        try:
            st = api.kernels_status(ref)
            sval = str(getattr(st, "status", "")).upper()
            if any(tok in sval for tok in ("RUNNING", "QUEUED")):
                active.append({"ref": ref, "status": sval})
        except Exception:
            continue
    return active


def build_clean_code_tarball(repo_root: Path, out_tar_gz: Path) -> dict[str, Any]:
    out_tar_gz.parent.mkdir(parents=True, exist_ok=True)
    tmp_tar = out_tar_gz.with_suffix(".gz.tmp")
    file_count = 0
    with tarfile.open(tmp_tar, "w:gz") as tf:
        for path in sorted(repo_root.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(repo_root)
            if any(part in EXCLUDE_DIR_NAMES for part in rel.parts):
                continue
            if path.suffix.lower() in EXCLUDE_FILE_SUFFIXES:
                continue
            if path.name in EXCLUDE_FILE_NAMES or "secret" in path.name.lower():
                continue
            raw = path.read_bytes()
            if _FORBIDDEN_TOKEN_BYTES in raw:
                raise RuntimeError(f"Secret token marker detected in {rel.as_posix()}!")
            tf.add(path, arcname=rel.as_posix())
            file_count += 1
    os.replace(tmp_tar, out_tar_gz)
    return {
        "archive": str(out_tar_gz),
        "file_count": file_count,
        "size_bytes": out_tar_gz.stat().st_size,
    }


def cmd_quota(args: argparse.Namespace) -> None:
    api, username = get_authenticated_api(args.expect_user)
    q = query_quota(api, username)
    act = list_active_kernels(api, username)
    q["active_kernels"] = act
    print(json.dumps(q, indent=2))


def cmd_sync_dataset(args: argparse.Namespace) -> None:
    api, username = get_authenticated_api(args.expect_user)
    dataset_ref = f"{username}/{DATASET_SLUG}"
    with tempfile.TemporaryDirectory(prefix="knrr_ds_") as tmp:
        stage = Path(tmp)
        tar_path = stage / "pf_scd_exp.tar.gz"
        info = build_clean_code_tarball(REPO_CODE_ROOT, tar_path)
        meta = {
            "title": DATASET_TITLE,
            "id": dataset_ref,
            "licenses": [{"name": "CC0-1.0"}],
        }
        (stage / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        exists = False
        try:
            mine = api.dataset_list(mine=True, search=DATASET_SLUG)
            exists = any(str(getattr(d, "ref", "")) == dataset_ref for d in (mine or []))
        except Exception:
            exists = False

        if exists and not args.skip_if_exists:
            resp = api.dataset_create_version(
                folder=str(stage),
                version_notes=f"Read-only pf_scd_exp sync ({time.strftime('%Y-%m-%d %H:%M')})",
                quiet=True,
                convert_to_csv=False,
                dir_mode="zip",
            )
            action = f"updated:{resp}"
        elif exists and args.skip_if_exists:
            action = "reused_existing"
        else:
            resp = api.dataset_create_new(
                folder=str(stage),
                public=False,
                quiet=True,
                convert_to_csv=False,
                dir_mode="zip",
            )
            action = f"created:{resp}"

        status_str = "unknown"
        for _ in range(20):
            try:
                st = api.dataset_status(dataset_ref)
                status_str = str(st)
                if status_str.lower() == "ready":
                    break
            except Exception:
                pass
            time.sleep(2.5)
        print(
            json.dumps(
                {
                    "dataset_ref": dataset_ref,
                    "action": action,
                    "status": status_str,
                    "files": info["file_count"],
                    "bytes": info["size_bytes"],
                },
                indent=2,
            )
        )


def cmd_push(args: argparse.Namespace) -> None:
    ipynb_path = Path(args.ipynb).resolve()
    if not ipynb_path.exists() or ipynb_path.suffix.lower() != ".ipynb":
        raise ValueError(f"Expected existing .ipynb notebook file, got {ipynb_path}")
    raw = ipynb_path.read_bytes()
    if _FORBIDDEN_TOKEN_BYTES in raw:
        raise RuntimeError(f"Refusing to push {ipynb_path.name}: forbidden token bytes detected!")
    # Validate valid JSON notebook
    nb_obj = json.loads(raw.decode("utf-8"))
    if "cells" not in nb_obj or "nbformat" not in nb_obj:
        raise ValueError(f"Invalid .ipynb structure in {ipynb_path}")

    api, username = get_authenticated_api(args.expect_user)
    q = query_quota(api, username)
    if q["gpu_remaining_min"] < args.min_quota_min:
        raise RuntimeError(
            f"Insufficient GPU quota on {username}: {q['gpu_remaining_min']}m < {args.min_quota_min}m"
        )
    active = list_active_kernels(api, username)
    own_ref = f"{username}/{args.slug}"
    other_active = [a for a in active if a["ref"] != own_ref]
    if other_active and not args.force:
        raise RuntimeError(f"Refusing to push while other kernel(s) active on {username}: {other_active}")

    ds_sources = [f"{username}/{DATASET_SLUG}"] if not args.no_code_dataset else []
    meta = {
        "id": own_ref,
        "title": args.title,
        "code_file": ipynb_path.name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": ds_sources,
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
        "machine_shape": "NvidiaTeslaT4",
    }

    with tempfile.TemporaryDirectory(prefix="knrr_push_") as tmp:
        stage = Path(tmp)
        shutil.copy2(ipynb_path, stage / ipynb_path.name)
        (stage / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        resp = api.kernels_push(str(stage))
        url = getattr(resp, "url", str(resp))
        ver = getattr(resp, "versionNumber", getattr(resp, "version_number", None))
        print(
            json.dumps(
                {
                    "pushed_ref": own_ref,
                    "version": ver,
                    "url": str(url),
                    "gpu_remaining_hours": q["gpu_remaining_hours"],
                    "metadata": meta,
                },
                indent=2,
            )
        )


def cmd_status(args: argparse.Namespace) -> None:
    api, username = get_authenticated_api(args.expect_user)
    ref = f"{username}/{args.slug}"
    st = api.kernels_status(ref)
    status_val = str(getattr(st, "status", st))
    fail_msg = getattr(st, "failure_message", None) or getattr(st, "failureMessage", None)
    print(
        json.dumps(
            {
                "ref": ref,
                "status": status_val,
                "failure_message": str(fail_msg) if fail_msg else None,
                "checked_at_local": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            indent=2,
        )
    )


def cmd_pull(args: argparse.Namespace) -> None:
    api, username = get_authenticated_api(args.expect_user)
    ref = f"{username}/{args.slug}"
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    downloaded: list[str] = []
    page_token: str | None = None
    while True:
        files, next_tok = api.kernels_output(
            ref,
            path=str(out_dir),
            force=True,
            quiet=True,
            page_token=page_token,
            page_size=100,
        )
        downloaded.extend([str(f) for f in (files or [])])
        if not next_tok:
            break
        page_token = next_tok
    print(
        json.dumps(
            {
                "ref": ref,
                "out_dir": str(out_dir),
                "downloaded_count": len(downloaded),
                "files": sorted([p.name for p in out_dir.rglob("*") if p.is_file()]),
            },
            indent=2,
        )
    )


def cmd_poll_pair(args: argparse.Namespace) -> None:
    tok_a = os.environ.get("KAGGLE_TOKEN_A", "").strip()
    tok_b = os.environ.get("KAGGLE_TOKEN_B", "").strip()
    if not tok_a or not tok_b:
        raise RuntimeError("KAGGLE_TOKEN_A and KAGGLE_TOKEN_B env vars required for poll-pair.")
    out = {}
    for label, usr, slug, tok in [
        ("acc_b", args.user_b, args.slug_b, tok_b),
        ("acc_a", args.user_a, args.slug_a, tok_a),
    ]:
        os.environ["KAGGLE_API_TOKEN"] = tok
        api, username = get_authenticated_api(usr)
        ref = f"{username}/{slug}"
        st = api.kernels_status(ref)
        sval = str(getattr(st, "status", st))
        fmsg = getattr(st, "failure_message", None) or getattr(st, "failureMessage", None)
        out[label] = {
            "ref": ref,
            "status": sval,
            "failure_message": str(fmsg) if fmsg else None,
        }
    out["checked_at_local"] = time.strftime("%Y-%m-%d %H:%M:%S")
    print(json.dumps(out, indent=2))


def main() -> None:
    p = argparse.ArgumentParser(description="K-NRR Overnight Kaggle Notebook Controller")
    p.add_argument("--expect-user", default=None, help="Verify exact Kaggle username")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("quota")

    p_ds = sub.add_parser("sync-dataset")
    p_ds.add_argument("--skip-if-exists", action="store_true")

    p_push = sub.add_parser("push")
    p_push.add_argument("--ipynb", required=True)
    p_push.add_argument("--slug", required=True)
    p_push.add_argument("--title", required=True)
    p_push.add_argument("--min-quota-min", type=float, default=60.0)
    p_push.add_argument("--no-code-dataset", action="store_true")
    p_push.add_argument("--force", action="store_true")

    p_st = sub.add_parser("status")
    p_st.add_argument("--slug", required=True)

    p_pp = sub.add_parser("poll-pair")
    p_pp.add_argument("--user-a", default="tnguyntinnnnnnn")
    p_pp.add_argument("--slug-a", required=True)
    p_pp.add_argument("--user-b", default="t4mch1nh")
    p_pp.add_argument("--slug-b", required=True)

    p_pull = sub.add_parser("pull")
    p_pull.add_argument("--slug", required=True)
    p_pull.add_argument("--out-dir", required=True)

    args = p.parse_args()
    {
        "quota": cmd_quota,
        "sync-dataset": cmd_sync_dataset,
        "push": cmd_push,
        "status": cmd_status,
        "poll-pair": cmd_poll_pair,
        "pull": cmd_pull,
    }[args.cmd](args)


if __name__ == "__main__":
    main()
