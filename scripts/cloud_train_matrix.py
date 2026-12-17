#!/usr/bin/env python
"""Cloud GPU / Multi-GPU experiment matrix orchestrator for C-THRU.

Runs the full Phase 4 (U-Net ablations) and Phase 5 (cGAN) experiment matrix
in parallel across all available GPUs (1 run per GPU worker — linear speedup
with zero DDP communication overhead and identical mathematical reproducibility).

Built specifically for Cloud Academic Credit VMs (GCP Spot/L4/T4/A100, AWS Spot
g5/p4d, Azure NC-series, Kaggle 2xT4):
  - Verifies colab_pack SHA-256 hashes before launching (same provenance as Colab)
  - NEVER touches held-out Test Scene 112 (strictly refuses any test/final-test flag)
  - Automatically skips runs already completed/early-stopped and resumes partial,
    time-capped, or Spot-preempted runs with --resume
  - Runs with NO --max-minutes cap by default so models converge naturally
  - Supports automatic checkpoint sync to/from GCS (gs://), AWS S3 (s3://),
    Azure (azcopy), or a mounted directory/NFS path
  - Traps SIGTERM (Spot/Preemptible warning), forwards SIGTERM to active training
    workers so they finish their epoch & checkpoint atomically, then syncs up

Example (on a 1x or 4x GPU cloud VM):
  python scripts/cloud_train_matrix.py \\
      --pack-dir /tmp/cthru_work/colab_pack \\
      --out-root /tmp/cthru_work/runs \\
      --sync-uri gs://my-cthru-bucket/runs
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import queue
import runpy
import shutil
import signal
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import yaml

from cthru.paths import resolve_path


MODEL_REGISTRY: Dict[str, Dict[str, str]] = {
    "unet_opt_mask": {
        "script": "scripts/train_unet.py",
        "config": "configs/unet_opt_mask.yaml",
        "experiment_name": "unet_opt_mask",
    },
    "unet_sar_opt_mask": {
        "script": "scripts/train_unet.py",
        "config": "configs/unet_sar_opt_mask.yaml",
        "experiment_name": "unet_sar_opt_mask",
    },
    "cgan_sar_opt_mask": {
        "script": "scripts/train_cgan.py",
        "config": "configs/cgan_sar_opt_mask.yaml",
        "experiment_name": "cgan_sar_opt_mask",
    },
    "diffusion_sar_opt_mask": {
        "script": "scripts/train_diffusion.py",
        "config": "configs/diffusion_sar_opt_mask.yaml",
        "experiment_name": "diffusion_sar_opt_mask",
    },
    "diffusion_opt_mask": {
        "script": "scripts/train_diffusion.py",
        "config": "configs/diffusion_opt_mask.yaml",
        "experiment_name": "diffusion_opt_mask",
    },
}

DEFAULT_MODELS: Tuple[str, ...] = ("unet_opt_mask", "unet_sar_opt_mask", "cgan_sar_opt_mask")
DEFAULT_DIFFUSION_MODELS: Tuple[str, ...] = ("diffusion_sar_opt_mask",)
DEFAULT_SEEDS: Tuple[int, ...] = (42, 137, 2026)
DEFAULT_DIFFUSION_SEEDS: Tuple[int, ...] = (42,)


@dataclass
class RunJob:
    model_key: str
    script_rel: str
    config_rel: str
    experiment_name: str
    seed: int
    run_id: str
    run_dir: str
    already_complete: bool = False
    existing_status: str = ""
    resume_detected: bool = False


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = path.with_name(path.name + ".tmp")
    tmp_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_p, path)


def inspect_existing_run(run_dir: Path, target_epochs: Optional[int] = None) -> Dict[str, Any]:
    """Inspect a run folder to determine if it is already completed or needs resume."""
    meta_p = run_dir / "run_meta.json"
    log_p = run_dir / "train_log.csv"
    best_p = run_dir / "checkpoints" / "best.pth"
    last_p = run_dir / "checkpoints" / "last.pth"

    has_last = last_p.exists() and last_p.stat().st_size > 0
    has_required = all(p.exists() and p.stat().st_size > 0 for p in (meta_p, log_p, best_p))
    if not has_required:
        return {
            "complete": False,
            "resume_detected": has_last,
            "training_status": "in_progress" if has_last else "not_started",
            "epochs_completed": 0,
        }

    try:
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
    except Exception:
        return {
            "complete": False,
            "resume_detected": has_last,
            "training_status": "corrupt_meta",
            "epochs_completed": 0,
        }

    cfg_meta = meta.get("config", {}) if isinstance(meta.get("config"), dict) else {}
    stopped_time = bool(meta.get("stopped_by_time_cap", cfg_meta.get("stopped_by_time_cap", False)))
    stopped_preempt = bool(meta.get("stopped_by_preemption", cfg_meta.get("stopped_by_preemption", False)))
    stopped_early = bool(cfg_meta.get("stopped_early", False))
    status = str(meta.get("training_status") or cfg_meta.get("training_status") or "")
    epochs_done = int(meta.get("epochs_completed", cfg_meta.get("epochs_completed", 0)) or 0)
    total_epochs = int(target_epochs if target_epochs is not None else (cfg_meta.get("total_epochs", 0) or 0))

    if stopped_time or stopped_preempt:
        complete = False
    elif stopped_early or status.startswith("early-stopped"):
        complete = True
    elif status.startswith("completed"):
        complete = (total_epochs <= 0) or (epochs_done >= total_epochs)
    else:
        complete = False

    return {
        "complete": complete,
        "resume_detected": has_last and not complete,
        "training_status": status or ("completed" if complete else "incomplete"),
        "epochs_completed": epochs_done,
    }


def detect_available_gpus(gpus_arg: Optional[str], device: str) -> List[Optional[str]]:
    """Return list of worker device slots (GPU IDs as strings, or [None] for CPU)."""
    if device == "cpu":
        return [None]

    if gpus_arg:
        parsed = [tok.strip() for tok in gpus_arg.split(",") if tok.strip()]
        if parsed:
            return parsed

    env_vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if env_vis:
        vis_list = [tok.strip() for tok in env_vis.split(",") if tok.strip() and tok.strip() != "-1"]
        if vis_list:
            return vis_list

    if torch.cuda.is_available():
        count = torch.cuda.device_count()
        if count > 0:
            return [str(i) for i in range(count)]

    if device == "cuda":
        raise RuntimeError("Requested --device cuda, but no CUDA GPUs were detected.")
    return [None]


def build_sync_command(
    local_dir: Path,
    sync_uri: str,
    *,
    direction: str,
    which_fn=shutil.which,
) -> Optional[List[str]]:
    """Construct a cloud sync CLI command for gs://, s3://, or az:// URIs (None for local paths)."""
    uri = sync_uri.strip()
    if not uri:
        return None
    if direction not in ("push", "pull"):
        raise ValueError(f"Unsupported sync direction: {direction}")

    local_str = str(local_dir)
    if uri.startswith("gs://"):
        src, dst = (local_str, uri) if direction == "push" else (uri, local_str)
        if which_fn("gcloud"):
            return ["gcloud", "storage", "rsync", "--recursive", src, dst]
        if which_fn("gsutil"):
            return ["gsutil", "-m", "rsync", "-r", src, dst]
        raise RuntimeError(
            f"Cannot sync with {uri}: neither 'gcloud' nor 'gsutil' found in PATH. "
            "Install Google Cloud SDK or omit --sync-uri."
        )

    if uri.startswith("s3://"):
        src, dst = (local_str, uri) if direction == "push" else (uri, local_str)
        if which_fn("aws"):
            return ["aws", "s3", "sync", src, dst]
        raise RuntimeError(
            f"Cannot sync with {uri}: 'aws' CLI not found in PATH. "
            "Install AWS CLI v2 or omit --sync-uri."
        )

    if uri.startswith("az://") or ".blob.core.windows.net" in uri:
        src, dst = (local_str, uri) if direction == "push" else (uri, local_str)
        if which_fn("azcopy"):
            return ["azcopy", "sync", src, dst, "--recursive=true"]
        raise RuntimeError(
            f"Cannot sync with {uri}: 'azcopy' not found in PATH. "
            "Install AzCopy or omit --sync-uri."
        )

    # Local filesystem / mounted Drive / NFS mirror path handled directly in Python
    return None


def sync_runs_directory(
    local_dir: Path,
    sync_uri: Optional[str],
    *,
    direction: str,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Sync local_dir to/from a cloud URI (gs://, s3://, az://) or mounted local directory."""
    if not sync_uri:
        return {"ok": True, "mode": "none", "direction": direction}

    uri = sync_uri.strip()
    if not dry_run:
        local_dir.mkdir(parents=True, exist_ok=True)
    cmd = build_sync_command(local_dir, uri, direction=direction)
    if cmd is not None:
        if dry_run:
            return {"ok": True, "mode": "cli_dry_run", "direction": direction, "cmd": cmd}
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        return {
            "ok": proc.returncode == 0,
            "mode": "cli",
            "direction": direction,
            "cmd": cmd,
            "returncode": proc.returncode,
            "stdout_tail": (proc.stdout or "")[-500:],
            "stderr_tail": (proc.stderr or "")[-500:],
        }

    # Mounted directory / local path sync (copytree with dirs_exist_ok)
    remote_path = Path(uri).expanduser().resolve()
    if dry_run:
        return {
            "ok": True,
            "mode": "local_dir_dry_run",
            "direction": direction,
            "src": str(local_dir if direction == "push" else remote_path),
            "dst": str(remote_path if direction == "push" else local_dir),
        }

    if direction == "pull":
        if remote_path.exists() and remote_path.is_dir():
            shutil.copytree(remote_path, local_dir, dirs_exist_ok=True)
    else:
        remote_path.mkdir(parents=True, exist_ok=True)
        shutil.copytree(local_dir, remote_path, dirs_exist_ok=True)

    return {
        "ok": True,
        "mode": "local_dir",
        "direction": direction,
        "remote_dir": str(remote_path),
    }


def build_job_plan(
    *,
    repo_root: Path,
    models: Sequence[str],
    seeds: Sequence[int],
    out_root: Path,
    epochs_override: Optional[int] = None,
    quick_test: bool = False,
    include_diffusion: bool = False,
    diffusion_models: Sequence[str] = DEFAULT_DIFFUSION_MODELS,
    diffusion_seeds: Optional[Sequence[int]] = None,
) -> List[RunJob]:
    """Build deterministic list of RunJob entries and detect completed/resumable runs."""
    jobs: List[RunJob] = []
    seen_ids: set[str] = set()
    suffix = "_quicktest" if quick_test else ""
    eff_seeds = list(seeds[:1]) if quick_test else list(seeds)
    eff_diff_seeds = (
        list(diffusion_seeds[:1] if quick_test else diffusion_seeds)
        if diffusion_seeds is not None
        else (list(eff_seeds[:1]) if quick_test else list(DEFAULT_DIFFUSION_SEEDS))
    )

    plan_pairs: List[Tuple[str, List[int]]] = []
    for model_key in models:
        m_seeds = eff_diff_seeds if (model_key.startswith("diffusion_") and diffusion_seeds is not None) else eff_seeds
        plan_pairs.append((model_key, m_seeds))

    if include_diffusion:
        for d_key in diffusion_models:
            if d_key not in models:
                plan_pairs.append((d_key, eff_diff_seeds))

    for model_key, model_seeds in plan_pairs:
        if model_key not in MODEL_REGISTRY:
            raise ValueError(
                f"Unknown model key {model_key!r}. Valid choices: {list(MODEL_REGISTRY.keys())}"
            )
        spec = MODEL_REGISTRY[model_key]
        cfg_path = repo_root / spec["config"]
        cfg_epochs: Optional[int] = epochs_override
        if cfg_epochs is None and cfg_path.exists():
            cfg_obj = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
            cfg_epochs = int(cfg_obj.get("training", {}).get("epochs", 80))
        if quick_test and epochs_override is None:
            cfg_epochs = 2

        for seed in model_seeds:
            run_id = f"{spec['experiment_name']}_seed{seed}{suffix}"
            if run_id in seen_ids:
                continue
            seen_ids.add(run_id)
            run_dir = out_root / run_id
            state = inspect_existing_run(run_dir, target_epochs=cfg_epochs)
            jobs.append(
                RunJob(
                    model_key=model_key,
                    script_rel=spec["script"],
                    config_rel=spec["config"],
                    experiment_name=spec["experiment_name"],
                    seed=int(seed),
                    run_id=run_id,
                    run_dir=str(run_dir),
                    already_complete=bool(state["complete"]),
                    existing_status=str(state["training_status"]),
                    resume_detected=bool(state["resume_detected"]),
                )
            )
    return jobs


def build_train_command(
    job: RunJob,
    *,
    repo_root: Path,
    pack_dir: Optional[Path],
    out_root: Path,
    device_for_child: str,
    num_workers: int,
    epochs_override: Optional[int],
    max_minutes: Optional[float],
    max_train_tiles: Optional[int],
    max_val_tiles: Optional[int],
    quick_test: bool,
    python_exe: str = sys.executable,
) -> List[str]:
    """Build exact subprocess CLI command for a single (model, seed) job."""
    cmd: List[str] = [
        python_exe,
        str(repo_root / job.script_rel),
        "--config",
        str(repo_root / job.config_rel),
        "--out-root",
        str(out_root),
        "--seeds",
        str(job.seed),
        "--resume",
        "--device",
        device_for_child,
        "--num-workers",
        str(num_workers),
    ]
    if pack_dir is not None:
        cmd.extend(["--pack-dir", str(pack_dir)])
    if epochs_override is not None:
        cmd.extend(["--epochs", str(epochs_override)])
    if max_minutes is not None:
        cmd.extend(["--max-minutes", str(max_minutes)])
    if max_train_tiles is not None:
        cmd.extend(["--max-train-tiles", str(max_train_tiles)])
    if max_val_tiles is not None:
        cmd.extend(["--max-val-tiles", str(max_val_tiles)])
    if quick_test:
        cmd.append("--quick-test")
    return cmd


def verify_pack_before_training(repo_root: Path, pack_dir: Path) -> Dict[str, Any]:
    """Run scripts/build_colab_pack.py:verify_colab_pack on pack_dir."""
    build_pack_script = repo_root / "scripts" / "build_colab_pack.py"
    mod = runpy.run_path(str(build_pack_script))
    return mod["verify_colab_pack"](pack_dir)


def orchestrate_cloud_matrix(
    *,
    repo_root: Path,
    models: Sequence[str],
    seeds: Sequence[int],
    pack_dir: Optional[Path],
    out_root: Path,
    sync_uri: Optional[str] = None,
    sync_pull: bool = True,
    gpus_arg: Optional[str] = None,
    device: str = "auto",
    max_parallel: Optional[int] = None,
    num_workers: Optional[int] = None,
    epochs_override: Optional[int] = None,
    max_minutes: Optional[float] = None,
    max_train_tiles: Optional[int] = None,
    max_val_tiles: Optional[int] = None,
    quick_test: bool = False,
    skip_pack_verify: bool = False,
    dry_run: bool = False,
    include_diffusion: bool = False,
    diffusion_models: Sequence[str] = DEFAULT_DIFFUSION_MODELS,
    diffusion_seeds: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Run all selected (model, seed) jobs across available GPUs with sync & preemption handling."""
    if not dry_run:
        out_root.mkdir(parents=True, exist_ok=True)
    status_path = out_root / "cloud_matrix_status.json"

    # 1. Pull prior checkpoints from cloud storage so Spot replacements resume seamlessly
    pull_info = None
    if sync_uri and sync_pull:
        pull_info = sync_runs_directory(out_root, sync_uri, direction="pull", dry_run=dry_run)
        if not pull_info.get("ok"):
            print(f"[cloud_matrix] WARNING: initial sync pull returned non-zero: {pull_info}", flush=True)

    # 2. Optional SHA-256 pack verification
    pack_verify_info: Optional[Dict[str, Any]] = None
    if pack_dir is not None and not skip_pack_verify and not dry_run:
        pack_verify_info = verify_pack_before_training(repo_root, pack_dir)
        if not pack_verify_info.get("ok"):
            errs = "; ".join(pack_verify_info.get("errors", [])[:5])
            raise RuntimeError(f"Pack SHA-256 verification FAILED before cloud training: {errs}")
        print(
            f"[cloud_matrix] Pack verified OK ({pack_verify_info.get('verified_files')} files) at {pack_dir}",
            flush=True,
        )

    # 3. Detect GPU worker slots
    gpu_slots = detect_available_gpus(gpus_arg, device)
    if max_parallel is not None and max_parallel > 0:
        if gpu_slots == [None]:
            worker_slots: List[Optional[str]] = [None] * max_parallel
        else:
            worker_slots = gpu_slots[:max_parallel]
    else:
        worker_slots = gpu_slots

    # Default DataLoader num_workers: 2 on Linux CUDA, 0 on Windows or CPU
    if num_workers is None:
        is_windows = os.name == "nt"
        eff_num_workers = 0 if (is_windows or worker_slots == [None]) else 2
    else:
        eff_num_workers = max(0, int(num_workers))

    # 4. Build job plan
    jobs = build_job_plan(
        repo_root=repo_root,
        models=models,
        seeds=seeds,
        out_root=out_root,
        epochs_override=epochs_override,
        quick_test=quick_test,
        include_diffusion=include_diffusion,
        diffusion_models=diffusion_models,
        diffusion_seeds=diffusion_seeds,
    )

    plan_summary: Dict[str, Any] = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "repo_root": str(repo_root),
        "pack_dir": str(pack_dir) if pack_dir is not None else None,
        "out_root": str(out_root),
        "sync_uri": sync_uri,
        "test_split_touched": False,
        "worker_slots": worker_slots,
        "num_workers": eff_num_workers,
        "dry_run": dry_run,
        "quick_test": quick_test,
        "max_minutes": max_minutes,
        "pull_sync": pull_info,
        "jobs": {},
    }

    for j in jobs:
        plan_summary["jobs"][j.run_id] = {
            **asdict(j),
            "state": "skipped_completed" if j.already_complete else "pending",
            "assigned_gpu": None,
            "returncode": 0 if j.already_complete else None,
            "elapsed_sec": 0.0,
        }

    if dry_run:
        for j in jobs:
            dev_child = "cpu" if worker_slots == [None] else "cuda"
            plan_summary["jobs"][j.run_id]["command"] = build_train_command(
                j,
                repo_root=repo_root,
                pack_dir=pack_dir,
                out_root=out_root,
                device_for_child=dev_child,
                num_workers=eff_num_workers,
                epochs_override=epochs_override,
                max_minutes=max_minutes,
                max_train_tiles=max_train_tiles,
                max_val_tiles=max_val_tiles,
                quick_test=quick_test,
            )
        plan_summary["push_sync_preview"] = (
            sync_runs_directory(out_root, sync_uri, direction="push", dry_run=True) if sync_uri else None
        )
        return plan_summary

    _atomic_write_json(status_path, plan_summary)

    pending_jobs = [j for j in jobs if not j.already_complete]
    if not pending_jobs:
        print("[cloud_matrix] All requested runs are already completed. Nothing to train.", flush=True)
        plan_summary["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        plan_summary["ok"] = True
        _atomic_write_json(status_path, plan_summary)
        return plan_summary

    # Thread-safe tracking of active child processes and preemption flag
    state_lock = threading.Lock()
    sync_lock = threading.Lock()
    active_procs: Dict[str, subprocess.Popen] = {}
    preempt_flag = {"requested": False}

    prev_sigterm = None
    sigterm_registered = False
    if hasattr(signal, "SIGTERM") and threading.current_thread() is threading.main_thread():
        def _handle_sigterm(signum: int, _frame: Any) -> None:
            preempt_flag["requested"] = True
            print(
                "[cloud_matrix] SIGTERM received! Forwarding SIGTERM to active training workers "
                "so they checkpoint atomically before final sync...",
                flush=True,
            )
            with state_lock:
                for rid, proc in list(active_procs.items()):
                    if proc.poll() is None:
                        try:
                            proc.terminate()
                            print(f"[cloud_matrix] Forwarded SIGTERM -> {rid} (pid={proc.pid})", flush=True)
                        except Exception:
                            pass

        prev_sigterm = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, _handle_sigterm)
        sigterm_registered = True

    slot_queue: "queue.Queue[Optional[str]]" = queue.Queue()
    for slot in worker_slots:
        slot_queue.put(slot)

    logs_dir = out_root / "_cloud_logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    def _run_one_job(job: RunJob) -> Dict[str, Any]:
        if preempt_flag["requested"]:
            with state_lock:
                plan_summary["jobs"][job.run_id]["state"] = "deferred_preempted"
                _atomic_write_json(status_path, plan_summary)
            return {"run_id": job.run_id, "ok": False, "state": "deferred_preempted"}

        gpu_slot = slot_queue.get()
        t_start = time.monotonic()
        try:
            if preempt_flag["requested"]:
                with state_lock:
                    plan_summary["jobs"][job.run_id]["state"] = "deferred_preempted"
                    _atomic_write_json(status_path, plan_summary)
                return {"run_id": job.run_id, "ok": False, "state": "deferred_preempted"}

            dev_child = "cpu" if gpu_slot is None else "cuda"
            cmd = build_train_command(
                job,
                repo_root=repo_root,
                pack_dir=pack_dir,
                out_root=out_root,
                device_for_child=dev_child,
                num_workers=eff_num_workers,
                epochs_override=epochs_override,
                max_minutes=max_minutes,
                max_train_tiles=max_train_tiles,
                max_val_tiles=max_val_tiles,
                quick_test=quick_test,
            )

            env = os.environ.copy()
            if gpu_slot is not None:
                env["CUDA_VISIBLE_DEVICES"] = gpu_slot
            env["PYTHONUNBUFFERED"] = "1"

            log_file = logs_dir / f"{job.run_id}.log"
            with state_lock:
                plan_summary["jobs"][job.run_id]["state"] = "running"
                plan_summary["jobs"][job.run_id]["assigned_gpu"] = gpu_slot if gpu_slot is not None else "cpu"
                plan_summary["jobs"][job.run_id]["log_file"] = str(log_file)
                _atomic_write_json(status_path, plan_summary)

            print(
                f"[cloud_matrix] START {job.run_id} on {'GPU ' + gpu_slot if gpu_slot is not None else 'CPU'} "
                f"(log: {log_file.name})",
                flush=True,
            )

            with open(log_file, "a", encoding="utf-8") as lf:
                lf.write(f"\n=== START {datetime.now(timezone.utc).isoformat()} | GPU={gpu_slot} ===\n")
                lf.write("CMD: " + " ".join(cmd) + "\n")
                lf.flush()
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(repo_root),
                    env=env,
                    stdout=lf,
                    stderr=subprocess.STDOUT,
                )
                with state_lock:
                    active_procs[job.run_id] = proc
                rc = proc.wait()
                with state_lock:
                    active_procs.pop(job.run_id, None)

            elapsed_s = round(time.monotonic() - t_start, 2)
            post_state = inspect_existing_run(Path(job.run_dir), target_epochs=epochs_override)
            t_status = post_state["training_status"]
            if rc == 0 and t_status.startswith("preempted"):
                final_state = "preempted"
            elif rc == 0 and t_status.startswith("time-capped"):
                final_state = "time_capped"
            elif rc == 0:
                final_state = "completed"
            else:
                final_state = "failed"

            with state_lock:
                plan_summary["jobs"][job.run_id]["state"] = final_state
                plan_summary["jobs"][job.run_id]["returncode"] = rc
                plan_summary["jobs"][job.run_id]["elapsed_sec"] = elapsed_s
                plan_summary["jobs"][job.run_id]["training_status"] = t_status
                plan_summary["jobs"][job.run_id]["epochs_completed"] = post_state["epochs_completed"]
                _atomic_write_json(status_path, plan_summary)

            print(
                f"[cloud_matrix] END   {job.run_id} | state={final_state} | status={t_status} | "
                f"rc={rc} | {elapsed_s:.1f}s",
                flush=True,
            )

            # Push checkpoints immediately after each run finishes (or gets preempted)
            if sync_uri:
                with sync_lock:
                    sync_res = sync_runs_directory(out_root, sync_uri, direction="push", dry_run=False)
                    if not sync_res.get("ok"):
                        print(f"[cloud_matrix] WARNING: sync push failed after {job.run_id}: {sync_res}", flush=True)

            return {
                "run_id": job.run_id,
                "ok": (rc == 0 and final_state in ("completed", "time_capped")),
                "state": final_state,
                "returncode": rc,
            }
        finally:
            slot_queue.put(gpu_slot)

    try:
        with ThreadPoolExecutor(max_workers=len(worker_slots)) as ex:
            futures = [ex.submit(_run_one_job, job) for job in pending_jobs]
            for fut in as_completed(futures):
                fut.result()
    finally:
        if sigterm_registered:
            signal.signal(signal.SIGTERM, prev_sigterm)

    # Final push sync (especially important after preemption)
    final_sync = None
    if sync_uri:
        final_sync = sync_runs_directory(out_root, sync_uri, direction="push", dry_run=False)

    job_states = [v["state"] for v in plan_summary["jobs"].values()]
    all_ok = all(st in ("completed", "skipped_completed") for st in job_states)
    plan_summary["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    plan_summary["final_push_sync"] = final_sync
    plan_summary["preempted"] = preempt_flag["requested"]
    plan_summary["ok"] = all_ok
    _atomic_write_json(status_path, plan_summary)
    return plan_summary


def main(argv: Optional[Sequence[str]] = None) -> None:
    raw_argv = list(sys.argv[1:] if argv is None else argv)

    # STRICT GUARD: Refuse any attempt to touch held-out test split (Scene 112)
    for tok in raw_argv:
        low = tok.strip().lower()
        if "final-test" in low or "finaltest" in low or low in ("--split", "--test-split"):
            print(
                f"REFUSED: cloud_train_matrix.py trains on train/val ONLY and NEVER accepts '{tok}'. "
                "Held-out Test Scene 112 must only be evaluated locally once after model selection.",
                file=sys.stderr,
            )
            sys.exit(2)

    parser = argparse.ArgumentParser(
        description="Run C-THRU Phase 4/5 experiment matrix across cloud GPUs with Spot-safe resume & bucket sync."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        choices=list(MODEL_REGISTRY.keys()),
        help="Model configs to train (default: unet_opt_mask, unet_sar_opt_mask, cgan_sar_opt_mask + diffusion_sar_opt_mask 1 seed)",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(DEFAULT_SEEDS),
        help="Random seeds for core models (default: 42 137 2026)",
    )
    parser.add_argument(
        "--no-diffusion",
        action="store_true",
        default=False,
        help="Exclude diffusion_sar_opt_mask from the default matrix",
    )
    parser.add_argument(
        "--include-diffusion-opt",
        action="store_true",
        default=False,
        help="Also include the SAR-off diffusion_opt_mask ablation in the default matrix",
    )
    parser.add_argument(
        "--diffusion-all-seeds",
        action="store_true",
        default=False,
        help="Train diffusion across all 3 seeds (42, 137, 2026) instead of 1 seed (42) by default",
    )
    parser.add_argument(
        "--diffusion-seeds",
        type=int,
        nargs="+",
        default=None,
        help="Explicit seed list for diffusion runs (default: [42], or all 3 with --diffusion-all-seeds)",
    )
    parser.add_argument(
        "--pack-dir",
        type=Path,
        default=Path("data/processed/colab_pack"),
        help="Unpacked lossless colab_pack directory (set --no-pack to read raw GeoTIFFs)",
    )
    parser.add_argument("--no-pack", action="store_true", default=False, help="Read raw GeoTIFFs instead of colab_pack")
    parser.add_argument(
        "--out-root",
        type=Path,
        default=Path("experiments/cloud_runs"),
        help="Output root folder where <experiment>_seed<N>/ folders are written",
    )
    parser.add_argument(
        "--sync-uri",
        type=str,
        default=None,
        help="Optional remote bucket/dir to pull at start & push after every run (gs://..., s3://..., az://..., or local dir)",
    )
    parser.add_argument(
        "--no-sync-pull",
        action="store_true",
        default=False,
        help="Do not pull existing checkpoints from --sync-uri before starting",
    )
    parser.add_argument("--gpus", type=str, default=None, help="Explicit comma-separated GPU IDs (e.g. '0,1,2,3')")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--max-parallel", type=int, default=None, help="Cap simultaneous jobs (default: 1 per GPU)")
    parser.add_argument("--num-workers", type=int, default=None, help="DataLoader workers per job (default: 2 Linux CUDA, 0 Windows/CPU)")
    parser.add_argument("--epochs", type=int, default=None, help="Optional epoch override (default: config epochs=80)")
    parser.add_argument(
        "--max-minutes",
        type=float,
        default=None,
        help="Optional per-run wall-clock cap in minutes (default: None — train to full convergence / early stopping)",
    )
    parser.add_argument("--max-train-tiles", type=int, default=None, help="Optional train tile cap (smoke tests only)")
    parser.add_argument("--max-val-tiles", type=int, default=None, help="Optional val tile cap (smoke tests only)")
    parser.add_argument("--quick-test", action="store_true", default=False, help="2-epoch, 1-seed sanity check (NOT REPORTABLE)")
    parser.add_argument("--skip-pack-verify", action="store_true", default=False, help="Skip pack SHA-256 verification before training")
    parser.add_argument("--dry-run", action="store_true", default=False, help="Print exact plan & commands without training")
    args = parser.parse_args(raw_argv)

    repo_root = resolve_path(".")
    pack_dir = None if args.no_pack else resolve_path(args.pack_dir)
    out_root = resolve_path(args.out_root)

    if args.models is None:
        eff_models = list(DEFAULT_MODELS)
        include_diff = not args.no_diffusion
    else:
        eff_models = list(args.models)
        include_diff = False

    diff_models_list = list(DEFAULT_DIFFUSION_MODELS)
    if args.include_diffusion_opt and "diffusion_opt_mask" not in diff_models_list:
        diff_models_list.append("diffusion_opt_mask")

    if args.diffusion_seeds is not None:
        eff_diff_seeds: Optional[List[int]] = list(args.diffusion_seeds)
    elif args.diffusion_all_seeds:
        eff_diff_seeds = list(args.seeds)
    elif include_diff or any(m.startswith("diffusion_") for m in eff_models):
        eff_diff_seeds = list(DEFAULT_DIFFUSION_SEEDS) if args.models is None else None
    else:
        eff_diff_seeds = None

    summary = orchestrate_cloud_matrix(
        repo_root=repo_root,
        models=eff_models,
        seeds=args.seeds,
        pack_dir=pack_dir,
        out_root=out_root,
        sync_uri=args.sync_uri,
        sync_pull=not args.no_sync_pull,
        gpus_arg=args.gpus,
        device=args.device,
        max_parallel=args.max_parallel,
        num_workers=args.num_workers,
        epochs_override=args.epochs,
        max_minutes=args.max_minutes,
        max_train_tiles=args.max_train_tiles,
        max_val_tiles=args.max_val_tiles,
        quick_test=args.quick_test,
        skip_pack_verify=args.skip_pack_verify,
        dry_run=args.dry_run,
        include_diffusion=include_diff,
        diffusion_models=diff_models_list,
        diffusion_seeds=eff_diff_seeds,
    )

    print("=" * 84)
    print("C-THRU CLOUD MATRIX SUMMARY")
    print("=" * 84)
    print(f"  Worker slots : {summary['worker_slots']}")
    print(f"  Out root     : {summary['out_root']}")
    print(f"  Sync URI     : {summary['sync_uri'] or '(none)'}")
    print(f"  Dry run      : {summary['dry_run']}")
    for rid, info in summary["jobs"].items():
        print(
            f"  - {rid:30s} | state={info['state']:18s} | gpu={str(info.get('assigned_gpu')):>4s} | "
            f"status={info.get('training_status', info.get('existing_status', ''))}"
        )
    print("=" * 84)

    if args.dry_run:
        sys.exit(0)
    sys.exit(0 if summary.get("ok") else 1)


if __name__ == "__main__":
    main()
