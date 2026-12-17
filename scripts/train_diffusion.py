#!/usr/bin/env python
"""Stage 3 SAR-Conditioned Diffusion training script (Kaggle 2xT4 / HPC / CPU smoke ready).

Supports both ablations via config:
  - configs/diffusion_sar_opt_mask.yaml : cloudy optical (3) + mask (1) + SAR VV/VH (2)
  - configs/diffusion_opt_mask.yaml     : cloudy optical (3) + mask (1), NO SAR

Strict guarantees:
  - Uses configs/preprocess.yaml (v2.0: VV [-25, 0] dB, VH [-32.5, 0] dB, dtype-based S2 scaling)
  - NEVER touches held-out Test Scene 112 (refuses --final-test / --split test / test tile IDs)
  - Loss: cloud-weighted eps-prediction MSE on [0, 1] targets (internally mapped to [-1, 1])
  - EMA weights updated after every optimizer step; validation sampling and best.pth use EMA
  - Every epoch: logs train eps-MSE and VAL eps-MSE (Scene 108)
  - Every K epochs (val_sample_every_epochs): runs fast DDIM sampling on a VAL subset,
    composites through teaf/fusion.py (byte-identical clear pixels), logs cloud-region SSIM & SAM
  - Selects best.pth strictly by VAL cloud-region SSIM (higher) then SAM (lower), never PSNR alone
  - Self-describing train_log.csv with stop_reason (completed / early_stopped / time_cap / preempted)
  - Atomic checkpoints, --resume, --max-minutes, --quick-test, --amp/--no-amp, --ddp, SIGTERM trap
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
from pathlib import Path
import random
import signal
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
import yaml

from cthru.data.dataset import SatelliteFusionDataset
from cthru.data.preprocess import DEFAULT_PREPROCESS_CONFIG_PATH, load_preprocess_config
from cthru.models.diffusion import SARConditionedDiffusion, count_parameters
from cthru.paths import resolve_path
from cthru.teaf.fusion import fuse_evidence_preserving
from cthru.utils.metrics import DATA_RANGE, compute_all_metrics_safe
from cthru.utils.run_meta import compute_sha256, write_run_metadata

VALID_STOP_REASONS = ("", "completed", "early_stopped", "time_cap", "preempted")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _atomic_torch_save(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp_path)
    os.replace(tmp_path, path)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, path)


def build_diffusion_cond(batch: Dict[str, Any], use_sar: bool) -> torch.Tensor:
    """Assemble (B, 6, H, W) [opt+mask+SAR] or (B, 4, H, W) [opt+mask] conditioning tensor."""
    x_full = batch["x"]
    return x_full if use_sar else x_full[:, 0:4, :, :]


@torch.no_grad()
def update_ema(ema_model: nn.Module, raw_model: nn.Module, decay: float) -> None:
    """Exponential moving average update of parameters + copy of non-trainable buffers (e.g. BN stats)."""
    d = float(decay)
    for p_ema, p_raw in zip(ema_model.parameters(), raw_model.parameters()):
        p_ema.data.mul_(d).add_(p_raw.data, alpha=1.0 - d)
    for b_ema, b_raw in zip(ema_model.buffers(), raw_model.buffers()):
        b_ema.data.copy_(b_raw.data)


def is_better_ssim_sam(
    cur_ssim: Optional[float],
    cur_sam: Optional[float],
    best_ssim: Optional[float],
    best_sam: Optional[float],
    *,
    ssim_tol: float = 1e-4,
) -> bool:
    """Model selection comparator: cloud-region SSIM (higher) then SAM (lower), never PSNR alone."""
    if cur_ssim is None or not math.isfinite(cur_ssim):
        return False
    if best_ssim is None or not math.isfinite(best_ssim):
        return True
    if cur_ssim > best_ssim + ssim_tol:
        return True
    if abs(cur_ssim - best_ssim) <= ssim_tol:
        if cur_sam is not None and math.isfinite(cur_sam):
            if best_sam is None or not math.isfinite(best_sam) or cur_sam < best_sam:
                return True
    return False


@torch.no_grad()
def validate_eps_mse(
    diffusion_model: SARConditionedDiffusion,
    val_loader: DataLoader,
    *,
    use_sar: bool,
    device: torch.device,
    val_seed: int = 108,
) -> float:
    """Compute deterministic VAL cloud-weighted eps-MSE on Scene 108 using EMA weights."""
    diffusion_model.eval()
    gen = torch.Generator(device=device)
    gen.manual_seed(int(val_seed))

    loss_sum = 0.0
    n_samples = 0
    for batch in val_loader:
        cond = build_diffusion_cond(batch, use_sar=use_sar).to(device)
        target = batch["clear_optical"].to(device)
        mask = batch["mask"].to(device)
        bsz = int(target.shape[0])

        t = torch.randint(0, diffusion_model.timesteps, (bsz,), generator=gen, device=device, dtype=torch.long)
        noise = torch.randn(target.shape, generator=gen, device=device, dtype=target.dtype)
        loss_t = diffusion_model.training_loss(target, cond, cloud_mask=mask, timesteps=t, noise=noise)
        loss_sum += float(loss_t.item()) * bsz
        n_samples += bsz

    return loss_sum / max(1, n_samples)


@torch.no_grad()
def validate_ddim_sampling(
    diffusion_model: SARConditionedDiffusion,
    val_dataset: Any,
    *,
    use_sar: bool,
    device: torch.device,
    num_steps: int = 20,
    n_samples: int = 2,
    max_tiles: int = 16,
    eta: float = 0.0,
    seed: int = 42,
) -> Dict[str, float]:
    """Run fast DDIM sampling on a deterministic VAL subset and composite through teaf/fusion.py."""
    diffusion_model.eval()
    n_total = len(val_dataset)
    if n_total == 0 or max_tiles <= 0:
        return {}

    n_eval = min(n_total, int(max_tiles))
    # Deterministic evenly spaced indices across the validation dataset
    indices = np.linspace(0, n_total - 1, n_eval, dtype=int).tolist()

    comp_acc: Dict[str, List[float]] = {}
    std_cloud_acc: List[float] = []

    for offset, idx in enumerate(indices):
        item = val_dataset[idx]
        x_full = item["x"]
        cond = (x_full if use_sar else x_full[0:4]).to(device)
        cloudy_np = item["cloudy_optical"].numpy().astype(np.float32)
        target_t = item["clear_optical"]
        mask_t = item["mask"]
        mask_np = mask_t[0].numpy().astype(np.float32)

        stats = diffusion_model.sample_mean_std(
            cond,
            n_samples=max(1, int(n_samples)),
            seed=int(seed) + offset,
            num_steps=int(num_steps),
            eta=float(eta),
        )
        mean_np = stats["mean"].detach().cpu().numpy().astype(np.float32)
        unc_np = stats["std"].detach().cpu().numpy().astype(np.float32) if int(n_samples) > 1 else None

        # Route through existing TEAF compositing so clear pixels remain byte-identical
        fused_res = fuse_evidence_preserving(
            cloudy_optical=cloudy_np,
            estimated_optical=mean_np,
            cloud_mask=mask_np,
        )
        comp_t = torch.from_numpy(fused_res["fused"].astype(np.float32))
        valid_mask = (target_t.sum(dim=0, keepdim=True) > 1e-4).float()

        m_comp = compute_all_metrics_safe(
            comp_t, target_t, cloud_mask=mask_t, nodata_mask=valid_mask, data_range=DATA_RANGE
        )
        for k, v in m_comp.items():
            if v is not None and math.isfinite(v):
                comp_acc.setdefault(k, []).append(float(v))

        if unc_np is not None:
            is_cloud = mask_np > 0.5
            if np.any(is_cloud):
                std_cloud_acc.append(float(np.mean(unc_np[is_cloud])))

    out: Dict[str, float] = {}
    for k in (
        "ssim_cloud",
        "sam_cloud",
        "psnr_cloud",
        "mae_cloud",
        "rmse_cloud",
        "ssim_full",
        "sam_full",
        "psnr_full",
    ):
        out[f"val_comp_{k}"] = float(np.mean(comp_acc[k])) if comp_acc.get(k) else float("nan")
    out["val_diff_std_cloud"] = float(np.mean(std_cloud_acc)) if std_cloud_acc else float("nan")
    out["val_sampled_tiles"] = float(n_eval)
    return out


def _assert_no_test_leakage(train_ids: Sequence[str], val_ids: Sequence[str], test_ids: Sequence[str]) -> None:
    test_set = set(test_ids)
    leak_tr = set(train_ids) & test_set
    leak_va = set(val_ids) & test_set
    if leak_tr or leak_va:
        raise PermissionError(
            f"REFUSED: Held-out test split leakage detected (train overlap={len(leak_tr)}, val overlap={len(leak_va)}). "
            "Test Scene 112 must never be touched during training."
        )
    if any("_112_" in pid for pid in train_ids) or any("_112_" in pid for pid in val_ids):
        raise PermissionError("REFUSED: Scene 112 tile detected in train/val split. Scene 112 stays locked.")


def train_diffusion_single_seed(
    *,
    cfg: Dict[str, Any],
    seed: int,
    out_dir: Path,
    manifest_path: Path,
    splits_path: Path,
    preprocess_config_path: Path,
    pack_dir: Optional[Path] = None,
    data_root: Path = Path("."),
    device_str: str = "auto",
    resume: bool = False,
    epochs_override: Optional[int] = None,
    max_train_tiles: Optional[int] = None,
    max_val_tiles: Optional[int] = None,
    num_workers: int = 0,
    quick_test: bool = False,
    max_minutes: Optional[float] = None,
    amp_override: Optional[bool] = None,
    ddp: bool = False,
    split_guard: str = "train_val",
    final_test: bool = False,
) -> Dict[str, Any]:
    """Train one SAR-conditioned diffusion seed run with EMA, fast VAL DDIM checks, and full provenance."""
    if split_guard == "test" or final_test:
        raise PermissionError(
            "REFUSED: scripts/train_diffusion.py trains on train/val ONLY and NEVER touches Test Scene 112."
        )

    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    from torch.utils.data.distributed import DistributedSampler

    ddp_active = False
    rank = 0
    local_rank = 0
    world_size = 1
    if ddp and "WORLD_SIZE" in os.environ and int(os.environ.get("WORLD_SIZE", "1")) > 1:
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        rank = int(os.environ.get("RANK", "0"))
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        use_cuda_ddp = (device_str != "cpu") and torch.cuda.is_available()
        backend = "nccl" if use_cuda_ddp else "gloo"
        if not dist.is_initialized():
            dist.init_process_group(backend=backend)
        if use_cuda_ddp:
            torch.cuda.set_device(local_rank)
        ddp_active = True
    is_main = (rank == 0)

    set_seed(seed + rank)
    run_start_mono = time.monotonic()
    max_minutes_eff = float(max_minutes) if (max_minutes is not None and float(max_minutes) > 0) else None

    model_cfg = cfg["model"]
    diff_cfg = cfg.get("diffusion", {})
    loss_cfg = cfg.get("loss", {})
    train_cfg = cfg["training"]

    exp_name = str(cfg.get("experiment_name", "diffusion"))
    run_id = out_dir.name
    is_quick_test = bool(quick_test) or ("quicktest" in run_id.lower())
    reportable = not is_quick_test

    if is_quick_test and is_main:
        print("=" * 84, flush=True)
        print(
            f"WARNING [{run_id}]: QUICK_TEST MODE — NOT REPORTABLE.\n"
            "  Sanity check only; NEVER cite quicktest runs as model accuracy.",
            flush=True,
        )
        print("=" * 84, flush=True)

    if device_str == "auto":
        device = torch.device(f"cuda:{local_rank}" if (ddp_active and torch.cuda.is_available()) else ("cuda" if torch.cuda.is_available() else "cpu"))
    elif device_str == "cuda" and ddp_active:
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device(device_str)

    amp_requested = bool(train_cfg.get("mixed_precision", True)) if amp_override is None else bool(amp_override)
    use_amp = amp_requested and device.type == "cuda"

    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    train_ids = list(splits["train"])
    val_ids = list(splits["val"])
    test_ids = list(splits.get("test", []))
    _assert_no_test_leakage(train_ids, val_ids, test_ids)

    pre_cfg = load_preprocess_config(preprocess_config_path)
    crop_size = int(train_cfg.get("crop_size", 128))
    batch_size = int(train_cfg.get("batch_size", 16))
    total_epochs = int(epochs_override if epochs_override is not None else train_cfg.get("epochs", 80))
    patience = int(train_cfg.get("early_stopping_patience", 15))
    ema_decay = float(train_cfg.get("ema_decay", 0.995))
    grad_clip_norm = float(train_cfg.get("grad_clip_norm", 1.0))

    val_sample_every = int(train_cfg.get("val_sample_every_epochs", 5))
    val_ddim_steps = int(train_cfg.get("val_ddim_steps", 20))
    val_num_samples = int(train_cfg.get("val_num_samples", 2))
    val_sample_max_tiles = int(train_cfg.get("val_sample_max_tiles", 16))
    val_sample_eta = float(train_cfg.get("val_sample_eta", 0.0))

    if is_quick_test:
        val_sample_every = 1
        val_ddim_steps = min(val_ddim_steps, 4)
        val_num_samples = min(val_num_samples, 2)
        val_sample_max_tiles = min(val_sample_max_tiles, 2)

    train_ds: Any = SatelliteFusionDataset(
        manifest_csv=manifest_path,
        split_pair_ids=train_ids,
        data_root=data_root,
        pack_dir=pack_dir,
        preprocess_config=pre_cfg,
        augment=bool(train_cfg.get("augment", True)),
        crop_size=crop_size,
    )
    val_ds: Any = SatelliteFusionDataset(
        manifest_csv=manifest_path,
        split_pair_ids=val_ids,
        data_root=data_root,
        pack_dir=pack_dir,
        preprocess_config=pre_cfg,
        augment=False,
        crop_size=crop_size if is_quick_test and crop_size < 256 else None,
    )

    if max_train_tiles is not None:
        train_ds = Subset(train_ds, list(range(min(len(train_ds), int(max_train_tiles)))))
    if max_val_tiles is not None:
        val_ds = Subset(val_ds, list(range(min(len(val_ds), int(max_val_tiles)))))

    pin_mem = device.type == "cuda"
    train_sampler = (
        DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=seed)
        if ddp_active
        else None
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=min(batch_size, max(1, len(train_ds))),
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=pin_mem,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=min(max(1, batch_size // 2), max(1, len(val_ds))),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_mem,
        drop_last=False,
    )

    use_sar = bool(model_cfg.get("use_sar", True))
    raw_model = SARConditionedDiffusion(
        timesteps=int(diff_cfg.get("timesteps", 1000)),
        schedule=str(diff_cfg.get("schedule", "cosine")),  # type: ignore[arg-type]
        use_sar=use_sar,
        base_channels=int(model_cfg.get("base_channels", 48)),
        depth=int(model_cfg.get("depth", 4)),
        time_emb_dim=int(model_cfg.get("time_emb_dim", 192)),
        dropout=float(model_cfg.get("dropout", 0.1)),
        default_ddim_steps=int(diff_cfg.get("default_ddim_steps", 50)),
        default_eta=float(diff_cfg.get("default_eta", 0.0)),
        cloud_loss_weight=float(loss_cfg.get("cloud_weight", 5.0)),
        clear_loss_weight=float(loss_cfg.get("clear_weight", 1.0)),
    ).to(device)
    denoiser_param_count = count_parameters(raw_model.denoiser)

    ema_model = copy.deepcopy(raw_model).to(device)
    for p in ema_model.parameters():
        p.requires_grad_(False)
    ema_model.eval()

    ddp_denoiser: nn.Module = (
        DDP(raw_model.denoiser, device_ids=[local_rank] if device.type == "cuda" else None)
        if ddp_active
        else raw_model.denoiser
    )

    optimizer = torch.optim.AdamW(
        raw_model.parameters(),
        lr=float(train_cfg.get("lr", 2e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_dir = out_dir / "checkpoints"
    if is_main:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt_path = ckpt_dir / "last.pth"
    best_ckpt_path = ckpt_dir / "best.pth"
    log_csv_path = out_dir / "train_log.csv"

    pre_sha = compute_sha256(preprocess_config_path)
    splits_sha = compute_sha256(splits_path)
    pack_manifest_path = (pack_dir / "pack_manifest.json") if pack_dir is not None else None
    pack_manifest_sha = compute_sha256(pack_manifest_path) if (pack_manifest_path and pack_manifest_path.exists()) else None

    run_meta_cfg = {
        "experiment_name": exp_name,
        "seed": seed,
        "quick_test": is_quick_test,
        "reportable": reportable,
        "max_minutes": max_minutes_eff,
        "stopped_by_time_cap": False,
        "stopped_by_preemption": False,
        "stop_reason": "",
        "epochs_completed": 0,
        "training_status": "in_progress",
        "device": str(device),
        "mixed_precision_active": use_amp,
        "ddp_active": ddp_active,
        "world_size": world_size,
        "use_sar": use_sar,
        "denoiser_param_count": denoiser_param_count,
        "ema_decay": ema_decay,
        "timesteps": raw_model.timesteps,
        "schedule": raw_model.schedule,
        "train_tiles": len(train_ds),
        "val_tiles": len(val_ds),
        "test_tiles_touched": 0,
        "crop_size": crop_size,
        "batch_size": batch_size,
        "total_epochs": total_epochs,
        "val_sample_every_epochs": val_sample_every,
        "val_ddim_steps": val_ddim_steps,
        "val_num_samples": val_num_samples,
        "val_sample_max_tiles": val_sample_max_tiles,
        "selection_metric": "val_comp_ssim_cloud_then_sam_cloud",
        "pack_manifest_sha256": pack_manifest_sha,
        "config": cfg,
    }
    if is_main:
        write_run_metadata(
            out_dir / "run_meta.json",
            run_id=run_id,
            config=run_meta_cfg,
            preprocess_config_path=preprocess_config_path,
            splits_path=splits_path,
            manifest_path=manifest_path,
        )

    start_epoch = 1
    best_val_ssim: Optional[float] = None
    best_val_sam: Optional[float] = None
    best_val_eps_mse: float = float("inf")
    best_epoch = 0
    epochs_no_improve = 0
    global_step = 0

    if resume and last_ckpt_path.exists():
        ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=False)
        raw_model.load_state_dict(ckpt["raw_model_state_dict"])
        ema_model.load_state_dict(ckpt["ema_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if use_amp and ckpt.get("scaler_state_dict"):
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_ssim = ckpt.get("best_val_ssim_cloud")
        best_val_sam = ckpt.get("best_val_sam_cloud")
        best_val_eps_mse = float(ckpt.get("best_val_eps_mse", float("inf")))
        best_epoch = int(ckpt.get("best_epoch", 0))
        epochs_no_improve = int(ckpt.get("epochs_without_improvement", 0))
        global_step = int(ckpt.get("global_step", 0))
        if is_main:
            print(
                f"[{run_id}] Resumed diffusion from epoch {start_epoch - 1} "
                f"(best_ssim_cld={best_val_ssim}, best_sam_cld={best_val_sam}, step={global_step})",
                flush=True,
            )

    log_fields = [
        "epoch",
        "seconds",
        "train_loss",
        "val_eps_mse",
        "val_sampled",
        "val_comp_ssim_cloud",
        "val_comp_sam_cloud",
        "val_comp_psnr_cloud",
        "val_comp_mae_cloud",
        "val_comp_rmse_cloud",
        "val_comp_ssim_full",
        "val_comp_sam_full",
        "val_comp_psnr_full",
        "val_diff_std_cloud",
        "is_best",
        "stop_reason",
    ]
    if is_main and (not log_csv_path.exists() or not resume):
        with open(log_csv_path, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=log_fields).writeheader()

    common_ckpt_meta = {
        "run_id": run_id,
        "experiment_name": exp_name,
        "seed": seed,
        "quick_test": is_quick_test,
        "reportable": reportable,
        "architecture": "SARConditionedDiffusion",
        "denoiser_architecture": "SARConditionedDiffusionUNet",
        "use_sar": use_sar,
        "out_channels": 3,
        "base_channels": raw_model.denoiser.base_channels,
        "depth": raw_model.denoiser.depth,
        "time_emb_dim": raw_model.denoiser.time_emb_dim,
        "dropout": raw_model.denoiser.dropout,
        "timesteps": raw_model.timesteps,
        "schedule": raw_model.schedule,
        "default_ddim_steps": raw_model.default_ddim_steps,
        "default_eta": raw_model.default_eta,
        "cloud_loss_weight": raw_model.cloud_loss_weight,
        "clear_loss_weight": raw_model.clear_loss_weight,
        "ema_decay": ema_decay,
        "denoiser_param_count": denoiser_param_count,
        "preprocess_config_sha256": pre_sha,
        "splits_sha256": splits_sha,
        "pack_manifest_sha256": pack_manifest_sha,
        "max_minutes": max_minutes_eff,
        "stopped_by_time_cap": False,
        "stopped_by_preemption": False,
        "stop_reason": "",
        "epochs_completed": 0,
        "training_status": "in_progress",
        "config": cfg,
    }

    last_epoch_ran = start_epoch - 1
    stopped_early = bool(resume and last_ckpt_path.exists() and patience > 0 and epochs_no_improve >= patience)
    stopped_by_time_cap = False
    stopped_by_preemption = False
    preempt_state = {"requested": False}

    prev_sigterm = None
    sigterm_registered = False
    if hasattr(signal, "SIGTERM") and threading.current_thread() is threading.main_thread():
        def _handle_sigterm(signum: int, _frame: Any) -> None:
            preempt_state["requested"] = True
            print(
                f"[{run_id}] SIGTERM received. Finishing current epoch, saving atomic EMA checkpoint, and exiting cleanly.",
                flush=True,
            )

        prev_sigterm = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, _handle_sigterm)
        sigterm_registered = True

    try:
        if stopped_early:
            if is_main:
                print(
                    f"[{run_id}] Already reached early stopping at epoch {last_epoch_ran} "
                    f"(epochs_without_improvement={epochs_no_improve} >= patience={patience}); skipping extra epochs.",
                    flush=True,
                )
        else:
            for epoch in range(start_epoch, total_epochs + 1):
                if train_sampler is not None:
                    train_sampler.set_epoch(epoch)
                t0 = time.time()
                raw_model.train()
                ddp_denoiser.train()
                tr_loss_sum = 0.0
                tr_n = 0

                for batch in train_loader:
                    cond = build_diffusion_cond(batch, use_sar=use_sar).to(device)
                    target = batch["clear_optical"].to(device)
                    mask = batch["mask"].to(device)

                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                        if ddp_active:
                            bsz_local = target.shape[0]
                            t_step = torch.randint(0, raw_model.timesteps, (bsz_local,), device=device, dtype=torch.long)
                            x_0 = raw_model._to_diffusion_range(target)
                            eps = torch.randn_like(x_0)
                            x_t = raw_model.q_sample(x_0, t_step, noise=eps)
                            eps_pred = ddp_denoiser(x_t, t_step, cond)
                            sq_err = (eps_pred - eps).pow(2)
                            is_cld = (mask > 0.5).to(dtype=sq_err.dtype)
                            w = raw_model.clear_loss_weight + (raw_model.cloud_loss_weight - raw_model.clear_loss_weight) * is_cld
                            loss_t = (sq_err * w).sum() / (w.sum() * sq_err.shape[1]).clamp_min(1e-8)
                        else:
                            loss_t = raw_model.training_loss(target, cond, cloud_mask=mask)

                    scaler.scale(loss_t).backward()
                    if grad_clip_norm > 0.0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), grad_clip_norm)
                    scaler.step(optimizer)
                    scaler.update()

                    # Update EMA weights after every optimizer step
                    update_ema(ema_model, raw_model, decay=ema_decay)
                    global_step += 1

                    bsz = int(target.shape[0])
                    tr_loss_sum += float(loss_t.detach().item()) * bsz
                    tr_n += bsz

                # Per-epoch VAL eps-MSE on Scene 108 using EMA model
                val_eps_mse = validate_eps_mse(
                    ema_model, val_loader, use_sar=use_sar, device=device, val_seed=108
                )

                # Determine whether preemption or time-cap will stop after this epoch
                hit_preempt = bool(preempt_state["requested"] and epoch < total_epochs)
                hit_time_cap = False
                if not hit_preempt and max_minutes_eff is not None and epoch < total_epochs:
                    elapsed_min = (time.monotonic() - run_start_mono) / 60.0
                    if elapsed_min >= max_minutes_eff:
                        hit_time_cap = True

                # Run fast DDIM sampling every K epochs (and on epoch 1, final epoch, or before early exit if never sampled)
                should_sample = (
                    (val_sample_every > 0 and epoch % val_sample_every == 0)
                    or (epoch == 1)
                    or (epoch == total_epochs)
                    or ((hit_preempt or hit_time_cap) and best_val_ssim is None)
                )

                val_sample_metrics: Dict[str, float] = {}
                is_best = False
                if should_sample and is_main:
                    val_sample_metrics = validate_ddim_sampling(
                        ema_model,
                        val_ds,
                        use_sar=use_sar,
                        device=device,
                        num_steps=val_ddim_steps,
                        n_samples=val_num_samples,
                        max_tiles=val_sample_max_tiles,
                        eta=val_sample_eta,
                        seed=seed,
                    )
                    cur_ssim = val_sample_metrics.get("val_comp_ssim_cloud")
                    cur_sam = val_sample_metrics.get("val_comp_sam_cloud")
                    if is_better_ssim_sam(cur_ssim, cur_sam, best_val_ssim, best_val_sam):
                        is_best = True
                        best_val_ssim = float(cur_ssim)  # type: ignore[arg-type]
                        best_val_sam = float(cur_sam) if (cur_sam is not None and math.isfinite(cur_sam)) else None
                        best_val_eps_mse = min(best_val_eps_mse, val_eps_mse)
                        best_epoch = epoch
                        epochs_no_improve = 0
                    else:
                        epochs_no_improve += 1
                else:
                    if val_eps_mse < best_val_eps_mse:
                        best_val_eps_mse = val_eps_mse
                        epochs_no_improve = 0
                    else:
                        epochs_no_improve += 1

                elapsed = time.time() - t0
                last_epoch_ran = epoch

                # Determine stop_reason BEFORE writing train_log.csv so CSV is self-describing
                row_stop_reason = ""
                if patience > 0 and epochs_no_improve >= patience:
                    stopped_early = True
                    row_stop_reason = "early_stopped"
                elif hit_preempt:
                    stopped_by_preemption = True
                    row_stop_reason = "preempted"
                elif hit_time_cap:
                    stopped_by_time_cap = True
                    row_stop_reason = "time_cap"
                elif epoch == total_epochs:
                    row_stop_reason = "completed"

                row: Dict[str, Any] = {
                    "epoch": epoch,
                    "seconds": round(elapsed, 2),
                    "train_loss": round(tr_loss_sum / max(1, tr_n), 6),
                    "val_eps_mse": round(val_eps_mse, 6),
                    "val_sampled": int(bool(should_sample and val_sample_metrics)),
                    "is_best": int(is_best),
                    "stop_reason": row_stop_reason,
                }
                for k in (
                    "val_comp_ssim_cloud",
                    "val_comp_sam_cloud",
                    "val_comp_psnr_cloud",
                    "val_comp_mae_cloud",
                    "val_comp_rmse_cloud",
                    "val_comp_ssim_full",
                    "val_comp_sam_full",
                    "val_comp_psnr_full",
                    "val_diff_std_cloud",
                ):
                    v = val_sample_metrics.get(k)
                    row[k] = round(v, 6) if (isinstance(v, float) and math.isfinite(v)) else ""

                if is_main:
                    with open(log_csv_path, "a", newline="", encoding="utf-8") as f:
                        csv.DictWriter(f, fieldnames=log_fields).writerow(row)

                    last_payload = {
                        **common_ckpt_meta,
                        "epoch": epoch,
                        "global_step": global_step,
                        "best_epoch": best_epoch,
                        "best_val_ssim_cloud": best_val_ssim,
                        "best_val_sam_cloud": best_val_sam,
                        "best_val_loss": best_val_eps_mse,
                        "best_val_eps_mse": best_val_eps_mse,
                        "epochs_without_improvement": epochs_no_improve,
                        "val_eps_mse": val_eps_mse,
                        "val_metrics": val_sample_metrics,
                        "raw_model_state_dict": raw_model.state_dict(),
                        "ema_state_dict": ema_model.state_dict(),
                        "model_state_dict": ema_model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scaler_state_dict": scaler.state_dict() if use_amp else None,
                    }
                    _atomic_torch_save(last_payload, last_ckpt_path)

                    if is_best or not best_ckpt_path.exists():
                        best_payload = {
                            **common_ckpt_meta,
                            "epoch": epoch,
                            "global_step": global_step,
                            "best_epoch": best_epoch if best_epoch > 0 else epoch,
                            "best_val_ssim_cloud": best_val_ssim,
                            "best_val_sam_cloud": best_val_sam,
                            "best_val_loss": best_val_eps_mse,
                            "best_val_eps_mse": best_val_eps_mse,
                            "val_eps_mse": val_eps_mse,
                            "val_metrics": val_sample_metrics,
                            # best.pth uses EMA weights for sampling/evaluation
                            "model_state_dict": ema_model.state_dict(),
                            "ema_state_dict": ema_model.state_dict(),
                        }
                        _atomic_torch_save(best_payload, best_ckpt_path)

                    ssim_str = f"{val_sample_metrics['val_comp_ssim_cloud']:.4f}" if val_sample_metrics else "n/a"
                    sam_str = f"{val_sample_metrics['val_comp_sam_cloud']:.2f}" if val_sample_metrics else "n/a"
                    print(
                        f"[{run_id}] Epoch {epoch:03d}/{total_epochs:03d} ({elapsed:.1f}s) | "
                        f"tr_eps={row['train_loss']:.5f} | val_eps={val_eps_mse:.5f} | "
                        f"val_ssim_cld={ssim_str} | val_sam_cld={sam_str} | "
                        f"best_ep={best_epoch}" + (f" | stop={row_stop_reason}" if row_stop_reason else ""),
                        flush=True,
                    )

                if ddp_active:
                    dist.barrier()

                if stopped_early:
                    if is_main:
                        print(f"[{run_id}] Early stopping triggered after {patience} epochs without improvement.", flush=True)
                    break
                if stopped_by_preemption:
                    if is_main:
                        print(f"[{run_id}] Preemption shutdown after epoch {epoch}/{total_epochs}.", flush=True)
                    break
                if stopped_by_time_cap:
                    if is_main:
                        print(f"[{run_id}] Time cap reached after epoch {epoch}/{total_epochs}.", flush=True)
                    break
    finally:
        if sigterm_registered:
            signal.signal(signal.SIGTERM, prev_sigterm)

    if stopped_by_preemption:
        stop_reason = "preempted"
        training_status = f"preempted training, {last_epoch_ran} epochs"
    elif stopped_by_time_cap:
        stop_reason = "time_cap"
        training_status = f"time-capped training, {last_epoch_ran} epochs"
    elif stopped_early:
        stop_reason = "early_stopped"
        training_status = f"early-stopped training, {last_epoch_ran} epochs"
    else:
        stop_reason = "completed"
        training_status = f"completed training, {last_epoch_ran} epochs"

    run_meta_cfg["stopped_by_time_cap"] = stopped_by_time_cap
    run_meta_cfg["stopped_by_preemption"] = stopped_by_preemption
    run_meta_cfg["stopped_early"] = stopped_early
    run_meta_cfg["stop_reason"] = stop_reason
    run_meta_cfg["epochs_completed"] = last_epoch_ran
    run_meta_cfg["best_epoch"] = best_epoch
    run_meta_cfg["best_val_ssim_cloud"] = best_val_ssim
    run_meta_cfg["best_val_sam_cloud"] = best_val_sam
    run_meta_cfg["best_val_eps_mse"] = best_val_eps_mse if math.isfinite(best_val_eps_mse) else None
    run_meta_cfg["training_status"] = training_status

    if is_main:
        run_meta = write_run_metadata(
            out_dir / "run_meta.json",
            run_id=run_id,
            config=run_meta_cfg,
            preprocess_config_path=preprocess_config_path,
            splits_path=splits_path,
            manifest_path=manifest_path,
        )
        run_meta["stopped_by_time_cap"] = stopped_by_time_cap
        run_meta["stopped_by_preemption"] = stopped_by_preemption
        run_meta["stop_reason"] = stop_reason
        run_meta["epochs_completed"] = last_epoch_ran
        run_meta["training_status"] = training_status
        _atomic_write_text(out_dir / "run_meta.json", json.dumps(run_meta, indent=2))

        for ckpt_p in (last_ckpt_path, best_ckpt_path):
            if ckpt_p.exists():
                payload = torch.load(ckpt_p, map_location="cpu", weights_only=False)
                payload["stopped_by_time_cap"] = stopped_by_time_cap
                payload["stopped_by_preemption"] = stopped_by_preemption
                payload["stop_reason"] = stop_reason
                payload["epochs_completed"] = last_epoch_ran
                payload["training_status"] = training_status
                _atomic_torch_save(payload, ckpt_p)

    if ddp_active and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()

    return {
        "run_id": run_id,
        "out_dir": str(out_dir),
        "best_ckpt": str(best_ckpt_path),
        "last_ckpt": str(last_ckpt_path),
        "last_epoch": last_epoch_ran,
        "epochs_completed": last_epoch_ran,
        "best_epoch": best_epoch,
        "best_val_ssim_cloud": best_val_ssim,
        "best_val_sam_cloud": best_val_sam,
        "best_val_eps_mse": best_val_eps_mse,
        "denoiser_param_count": denoiser_param_count,
        "stopped_early": stopped_early,
        "stopped_by_time_cap": stopped_by_time_cap,
        "stopped_by_preemption": stopped_by_preemption,
        "stop_reason": stop_reason,
        "training_status": training_status,
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    raw_argv = list(sys.argv[1:] if argv is None else argv)

    # STRICT GUARD: Refuse any attempt to touch held-out Test Scene 112
    for tok in raw_argv:
        low = tok.strip().lower()
        if "final-test" in low or "finaltest" in low or low in ("--split", "--test-split"):
            print(
                f"REFUSED: train_diffusion.py trains on train/val ONLY and NEVER accepts '{tok}'. "
                "Held-out Test Scene 112 stays locked until explicit --final-test evaluation.",
                file=sys.stderr,
            )
            sys.exit(2)

    parser = argparse.ArgumentParser(description="Train Stage 3 SAR-conditioned Diffusion model (Kaggle/HPC/CPU).")
    parser.add_argument("--config", type=Path, required=True, help="Diffusion YAML config (diffusion_sar_opt_mask.yaml or diffusion_opt_mask.yaml)")
    parser.add_argument("--pack-dir", type=Path, default=None, help="Path to unpacked lossless colab_pack directory")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--splits", type=Path, default=None)
    parser.add_argument("--preprocess-config", type=Path, default=None)
    parser.add_argument("--data-root", type=Path, default=Path("."))
    parser.add_argument("--out-root", type=Path, default=Path("experiments/stage3_diffusion"))
    parser.add_argument("--num-seeds", type=int, default=1)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--resume", action="store_true", default=False)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-train-tiles", type=int, default=None)
    parser.add_argument("--max-val-tiles", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--quick-test", action="store_true", default=False)
    parser.add_argument("--max-minutes", type=float, default=None)
    parser.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Explicitly enable (--amp) or disable (--no-amp) CUDA mixed precision (defaults to config mixed_precision)",
    )
    parser.add_argument(
        "--ddp",
        action="store_true",
        default=False,
        help="Enable DistributedDataParallel multi-GPU training when launched via torchrun",
    )
    args = parser.parse_args(raw_argv)

    cfg_path = resolve_path(args.config)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    exp_name = str(cfg.get("experiment_name", cfg_path.stem))

    pack_dir = resolve_path(args.pack_dir) if args.pack_dir is not None else None
    manifest_p = resolve_path(args.manifest) if args.manifest else (
        pack_dir / "meta" / "manifest.csv" if pack_dir else resolve_path("data/manifest.csv")
    )
    splits_p = resolve_path(args.splits) if args.splits else (
        pack_dir / "meta" / "splits.json" if pack_dir else resolve_path("data/splits.json")
    )
    pre_p = resolve_path(args.preprocess_config) if args.preprocess_config else (
        pack_dir / "meta" / "preprocess.yaml" if pack_dir else resolve_path(DEFAULT_PREPROCESS_CONFIG_PATH)
    )

    cfg_seeds = [int(s) for s in cfg.get("training", {}).get("seeds", [42, 137, 2026])]
    seeds = [int(s) for s in args.seeds] if args.seeds else cfg_seeds[: max(1, args.num_seeds)]
    epochs_eff = args.epochs
    if args.quick_test:
        seeds = seeds[:1]
        epochs_eff = 2 if epochs_eff is None else epochs_eff

    out_root = resolve_path(args.out_root)
    for seed in seeds:
        suffix = "_quicktest" if args.quick_test else ""
        run_dir = out_root / f"{exp_name}_seed{seed}{suffix}"
        train_diffusion_single_seed(
            cfg=cfg,
            seed=seed,
            out_dir=run_dir,
            manifest_path=manifest_p,
            splits_path=splits_p,
            preprocess_config_path=pre_p,
            pack_dir=pack_dir,
            data_root=resolve_path(args.data_root),
            device_str=args.device,
            resume=args.resume,
            epochs_override=epochs_eff,
            max_train_tiles=args.max_train_tiles,
            max_val_tiles=args.max_val_tiles,
            num_workers=args.num_workers,
            quick_test=args.quick_test,
            max_minutes=args.max_minutes,
            amp_override=args.amp,
            ddp=args.ddp,
        )


if __name__ == "__main__":
    main()
