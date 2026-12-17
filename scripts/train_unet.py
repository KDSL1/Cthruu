#!/usr/bin/env python
"""Phase 4 SAR-Conditioned U-Net training script (Colab GPU & local CPU smoke-test ready).

Supports both required ablations via config:
  - configs/unet_opt_mask.yaml     : cloudy optical (3) + cloud mask (1) -> 4 channels
  - configs/unet_sar_opt_mask.yaml : cloudy optical (3) + cloud mask (1) + SAR VV/VH (2) -> 6 channels

Strict guarantees:
  - Uses configs/preprocess.yaml (v2.0: VV [-25, 0] dB, VH [-32.5, 0] dB, dtype-based S2 scaling)
  - NEVER touches the test split (Scene 112) during training or model selection
  - Loss: l1_weight * L1 + ssim_weight * (1 - SSIM)
  - Mixed precision (AMP) on CUDA; runs cleanly in float32 on CPU
  - Random crops + flips/90-deg rotations for training; full 256x256 unaugmented validation
  - Per-epoch validation, best checkpoint by val_loss, early stopping, resume support
  - Embeds preprocess config, split hash, pack manifest hash, seed, and full config in
    every checkpoint and writes standardized run_meta.json alongside train_log.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
import yaml

from cthru.data.dataset import SatelliteFusionDataset
from cthru.data.preprocess import DEFAULT_PREPROCESS_CONFIG_PATH, load_preprocess_config
from cthru.models.unet import SARConditionedUNet
from cthru.paths import resolve_path
from cthru.utils.metrics import DATA_RANGE, compute_all_metrics_safe
from cthru.utils.run_meta import compute_sha256, write_run_metadata


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _atomic_torch_save(obj: Any, path: Path) -> None:
    """Atomically write a PyTorch checkpoint via a sibling temp file (Spot-VM preemption safe)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp_path)
    os.replace(tmp_path, path)


def _atomic_write_text(path: Path, text: str) -> None:
    """Atomically write a UTF-8 text/JSON file via a sibling temp file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, path)


class L1SSIMLoss(nn.Module):
    """Differentiable L1 + (1 - SSIM) loss over [0, 1] optical reflectance."""

    def __init__(
        self,
        l1_weight: float = 1.0,
        ssim_weight: float = 0.5,
        data_range: float = DATA_RANGE,
        window_size: int = 11,
        sigma: float = 1.5,
    ):
        super().__init__()
        self.l1_weight = float(l1_weight)
        self.ssim_weight = float(ssim_weight)
        self.data_range = float(data_range)
        self.window_size = int(window_size)
        self.c1 = (0.01 * self.data_range) ** 2
        self.c2 = (0.03 * self.data_range) ** 2

        coords = torch.arange(window_size, dtype=torch.float32) - (window_size - 1) / 2.0
        g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
        g = g / g.sum()
        k2d = g.unsqueeze(1) * g.unsqueeze(0)
        self.register_buffer("kernel_2d", k2d)

    def _ssim_mean(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        p = pred.float()
        t = target.float()
        c = p.shape[1]
        kernel = self.kernel_2d.to(device=p.device, dtype=torch.float32).view(1, 1, self.window_size, self.window_size)
        kernel = kernel.expand(c, 1, self.window_size, self.window_size).contiguous()
        pad = self.window_size // 2

        mu1 = F.conv2d(p, kernel, padding=pad, groups=c)
        mu2 = F.conv2d(t, kernel, padding=pad, groups=c)
        mu1_sq = mu1 * mu1
        mu2_sq = mu2 * mu2
        mu1_mu2 = mu1 * mu2

        sigma1_sq = torch.clamp(F.conv2d(p * p, kernel, padding=pad, groups=c) - mu1_sq, min=0.0)
        sigma2_sq = torch.clamp(F.conv2d(t * t, kernel, padding=pad, groups=c) - mu2_sq, min=0.0)
        sigma12 = F.conv2d(p * t, kernel, padding=pad, groups=c) - mu1_mu2

        num = (2.0 * mu1_mu2 + self.c1) * (2.0 * sigma12 + self.c2)
        den = (mu1_sq + mu2_sq + self.c1) * (sigma1_sq + sigma2_sq + self.c2)
        return (num / den).mean()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, float, float]:
        l1 = F.l1_loss(pred, target)
        ssim_loss = 1.0 - self._ssim_mean(pred, target)
        total = self.l1_weight * l1 + self.ssim_weight * ssim_loss
        return total, float(l1.detach().item()), float(ssim_loss.detach().item())


def build_model_input(batch: Dict[str, Any], use_sar: bool) -> torch.Tensor:
    """Assemble (B, 4, H, W) [opt+mask] or (B, 6, H, W) [opt+mask+SAR] input tensor."""
    x_full = batch["x"]  # (B, 6, H, W): [G, R, NIR, Mask, VV, VH]
    if use_sar:
        return x_full
    return x_full[:, 0:4, :, :]


def validate_epoch(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: L1SSIMLoss,
    use_sar: bool,
    device: torch.device,
) -> Dict[str, float]:
    """Run full-256x256 validation epoch; return val_loss + raw & composited metrics."""
    model.eval()
    loss_sum = 0.0
    l1_sum = 0.0
    ssim_loss_sum = 0.0
    n_samples = 0

    raw_acc: Dict[str, List[float]] = {}
    comp_acc: Dict[str, List[float]] = {}

    with torch.no_grad():
        for batch in val_loader:
            x_in = build_model_input(batch, use_sar=use_sar).to(device)
            cloudy = batch["cloudy_optical"].to(device)
            mask = batch["mask"].to(device)
            target = batch["clear_optical"].to(device)

            pred = model(x_in)
            loss_t, l1_v, ssim_l_v = criterion(pred, target)
            bsz = int(target.shape[0])
            loss_sum += float(loss_t.item()) * bsz
            l1_sum += l1_v * bsz
            ssim_loss_sum += ssim_l_v * bsz
            n_samples += bsz

            comp = mask * pred + (1.0 - mask) * cloudy
            valid_mask = (target.sum(dim=1, keepdim=True) > 1e-4).float()

            for j in range(bsz):
                m_raw = compute_all_metrics_safe(
                    pred[j], target[j], cloud_mask=mask[j], nodata_mask=valid_mask[j], data_range=DATA_RANGE
                )
                m_comp = compute_all_metrics_safe(
                    comp[j], target[j], cloud_mask=mask[j], nodata_mask=valid_mask[j], data_range=DATA_RANGE
                )
                for k, v in m_raw.items():
                    if v is not None and math.isfinite(v):
                        raw_acc.setdefault(k, []).append(v)
                for k, v in m_comp.items():
                    if v is not None and math.isfinite(v):
                        comp_acc.setdefault(k, []).append(v)

    out: Dict[str, float] = {
        "val_loss": loss_sum / max(1, n_samples),
        "val_l1_loss": l1_sum / max(1, n_samples),
        "val_ssim_loss": ssim_loss_sum / max(1, n_samples),
    }
    for k in ("psnr_full", "ssim_full", "mae_full", "rmse_full", "sam_full", "psnr_cloud", "ssim_cloud", "mae_cloud", "rmse_cloud", "sam_cloud"):
        out[f"val_raw_{k}"] = float(np.mean(raw_acc[k])) if raw_acc.get(k) else float("nan")
        out[f"val_comp_{k}"] = float(np.mean(comp_acc[k])) if comp_acc.get(k) else float("nan")
    return out


def train_single_seed(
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
) -> Dict[str, Any]:
    """Train one U-Net seed run with full checkpoint provenance, logging, early stopping, time cap, resume, AMP, and optional DDP."""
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
    loss_cfg = cfg["loss"]
    train_cfg = cfg["training"]
    exp_name = str(cfg.get("experiment_name", "unet"))
    run_id = out_dir.name
    is_quick_test = bool(quick_test) or ("quicktest" in run_id.lower())
    reportable = not is_quick_test

    use_sar = bool(model_cfg["use_sar"])
    expected_in_ch = 6 if use_sar else 4
    in_channels = int(model_cfg.get("in_channels", expected_in_ch))
    if in_channels != expected_in_ch:
        raise ValueError(f"Config mismatch: use_sar={use_sar} requires in_channels={expected_in_ch}, got {in_channels}")

    preprocess_cfg = load_preprocess_config(preprocess_config_path)
    splits = json.loads(splits_path.read_text(encoding="utf-8"))

    # STRICT TEST ISOLATION: verify train/val never touch test scenes or test pair_ids
    test_ids = set(splits.get("test", []))
    train_ids = [str(p) for p in splits.get("train", [])]
    val_ids = [str(p) for p in splits.get("val", [])]
    if set(train_ids) & test_ids or set(val_ids) & test_ids:
        raise RuntimeError("CRITICAL: test pair_id overlap detected in train/val splits. Refusing to train.")

    train_ds_full = SatelliteFusionDataset(
        manifest_csv=manifest_path,
        split_pair_ids=train_ids,
        data_root=data_root,
        pack_dir=pack_dir,
        preprocess_config=preprocess_cfg,
        augment=bool(train_cfg.get("augment", True)),
        crop_size=train_cfg.get("crop_size", 128),
    )
    val_ds_full = SatelliteFusionDataset(
        manifest_csv=manifest_path,
        split_pair_ids=val_ids,
        data_root=data_root,
        pack_dir=pack_dir,
        preprocess_config=preprocess_cfg,
        augment=False,
        crop_size=None,  # ALWAYS full 256x256 for validation
    )

    train_ds = Subset(train_ds_full, list(range(min(len(train_ds_full), max_train_tiles)))) if max_train_tiles else train_ds_full
    val_ds = Subset(val_ds_full, list(range(min(len(val_ds_full), max_val_tiles)))) if max_val_tiles else val_ds_full

    use_cuda = (device_str == "cuda") or (device_str == "auto" and torch.cuda.is_available())
    device = torch.device(f"cuda:{local_rank}" if (use_cuda and ddp_active) else ("cuda" if use_cuda else "cpu"))
    amp_cfg = bool(train_cfg.get("mixed_precision", True)) if amp_override is None else bool(amp_override)
    use_amp = amp_cfg and device.type == "cuda"

    batch_size = int(train_cfg.get("batch_size", 16))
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
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=min(batch_size, max(1, len(val_ds))),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
    )

    raw_model = SARConditionedUNet(
        in_channels=in_channels,
        out_channels=int(model_cfg.get("out_channels", 3)),
        base_channels=int(model_cfg.get("base_channels", 64)),
        depth=int(model_cfg.get("depth", 4)),
        dropout=float(model_cfg.get("dropout", 0.2)),
    ).to(device)
    model: nn.Module = (
        DDP(raw_model, device_ids=[local_rank] if device.type == "cuda" else None)
        if ddp_active
        else raw_model
    )

    criterion = L1SSIMLoss(
        l1_weight=float(loss_cfg.get("l1_weight", 1.0)),
        ssim_weight=float(loss_cfg.get("ssim_weight", 0.5)),
        data_range=float(loss_cfg.get("data_range", DATA_RANGE)),
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg.get("lr", 2e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    total_epochs = int(epochs_override if epochs_override is not None else train_cfg.get("epochs", 80))
    patience = int(train_cfg.get("early_stopping_patience", 15))

    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt_path = ckpt_dir / "last.pth"
    best_ckpt_path = ckpt_dir / "best.pth"
    log_csv_path = out_dir / "train_log.csv"

    pack_manifest_path = (pack_dir / "pack_manifest.json") if pack_dir is not None else None
    pack_manifest_sha256 = compute_sha256(pack_manifest_path) if (pack_manifest_path and pack_manifest_path.exists()) else None
    splits_sha256 = compute_sha256(splits_path)
    manifest_sha256 = compute_sha256(manifest_path)

    # Save standardized run_meta.json (updated again at end of training with epochs_completed & time-cap status)
    run_meta_cfg = {
        "experiment_name": exp_name,
        "seed": seed,
        "quick_test": is_quick_test,
        "reportable": reportable,
        "total_epochs": total_epochs,
        "max_minutes": max_minutes_eff,
        "stopped_by_time_cap": False,
        "epochs_completed": 0,
        "training_status": "in_progress",
        "device": str(device),
        "mixed_precision_active": use_amp,
        "train_tiles": len(train_ds),
        "val_tiles": len(val_ds),
        "test_split_touched": False,
        "pack_manifest_sha256": pack_manifest_sha256,
        "full_config": cfg,
    }
    run_meta = write_run_metadata(
        out_dir / "run_meta.json",
        run_id=run_id,
        config=run_meta_cfg,
        preprocess_config_path=preprocess_config_path,
        splits_path=splits_path,
        manifest_path=manifest_path,
    )
    if is_quick_test:
        print(
            f"[{run_id}] WARNING: QUICKTEST MODE ACTIVE ({total_epochs} epochs, 1 seed) — "
            "NOT REPORTABLE (pipeline sanity check only).",
            flush=True,
        )

    start_epoch = 1
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_no_improve = 0

    if resume and last_ckpt_path.exists():
        ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=False)
        raw_model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if use_amp and ckpt.get("scaler_state_dict"):
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        best_epoch = int(ckpt.get("best_epoch", 0))
        epochs_no_improve = int(ckpt.get("epochs_without_improvement", 0))
        print(f"[{run_id}] Resumed from epoch {start_epoch - 1} (best_val_loss={best_val_loss:.6f})", flush=True)

    log_fields = [
        "epoch", "seconds", "train_loss", "train_l1_loss", "train_ssim_loss",
        "val_loss", "val_l1_loss", "val_ssim_loss",
        "val_raw_psnr_full", "val_raw_ssim_full", "val_raw_mae_full", "val_raw_rmse_full", "val_raw_sam_full",
        "val_raw_psnr_cloud", "val_raw_ssim_cloud", "val_raw_mae_cloud", "val_raw_rmse_cloud", "val_raw_sam_cloud",
        "val_comp_psnr_full", "val_comp_ssim_full", "val_comp_mae_full", "val_comp_rmse_full", "val_comp_sam_full",
        "val_comp_psnr_cloud", "val_comp_ssim_cloud", "val_comp_mae_cloud", "val_comp_rmse_cloud", "val_comp_sam_cloud",
        "is_best", "stop_reason",
    ]
    if not log_csv_path.exists() or not resume:
        with open(log_csv_path, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=log_fields).writeheader()

    common_ckpt_meta = {
        "run_id": run_id,
        "experiment_name": exp_name,
        "seed": seed,
        "quick_test": is_quick_test,
        "reportable": reportable,
        "architecture": "SARConditionedUNet",
        "use_sar": use_sar,
        "in_channels": in_channels,
        "out_channels": int(model_cfg.get("out_channels", 3)),
        "base_channels": int(model_cfg.get("base_channels", 64)),
        "depth": int(model_cfg.get("depth", 4)),
        "dropout": float(model_cfg.get("dropout", 0.2)),
        "mask_mode": preprocess_cfg.default_mask_mode,
        "sar_off": (not use_sar),
        "cirrus_threshold": preprocess_cfg.cloud_cirrus_thresh,
        "preprocess_config": preprocess_cfg.to_checkpoint_metadata(),
        "preprocess_config_sha256": preprocess_cfg.config_sha256,
        "splits_sha256": splits_sha256,
        "manifest_sha256": manifest_sha256,
        "pack_manifest_sha256": pack_manifest_sha256,
        "max_minutes": max_minutes_eff,
        "stopped_by_time_cap": False,
        "epochs_completed": 0,
        "training_status": "in_progress",
        "config": cfg,
        "git_commit": run_meta["git_commit"],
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
                f"[{run_id}] SIGTERM received (cloud Spot/Preemptible warning). "
                "Will finish current epoch, checkpoint atomically, and exit cleanly.",
                flush=True,
            )

        prev_sigterm = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, _handle_sigterm)
        sigterm_registered = True

    try:
        if stopped_early:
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
                model.train()
                tr_loss_sum = 0.0
                tr_l1_sum = 0.0
                tr_ssim_sum = 0.0
                tr_n = 0

                for batch in train_loader:
                    x_in = build_model_input(batch, use_sar=use_sar).to(device)
                    target = batch["clear_optical"].to(device)

                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                        pred = model(x_in)
                        loss_t, l1_v, ssim_l_v = criterion(pred, target)

                    scaler.scale(loss_t).backward()
                    scaler.step(optimizer)
                    scaler.update()

                    bsz = int(target.shape[0])
                    tr_loss_sum += float(loss_t.detach().item()) * bsz
                    tr_l1_sum += l1_v * bsz
                    tr_ssim_sum += ssim_l_v * bsz
                    tr_n += bsz

                val_metrics = validate_epoch(raw_model, val_loader, criterion, use_sar=use_sar, device=device)
                elapsed = time.time() - t0
                last_epoch_ran = epoch

                val_loss = val_metrics["val_loss"]
                is_best = val_loss < best_val_loss
                if is_best:
                    best_val_loss = val_loss
                    best_epoch = epoch
                    epochs_no_improve = 0
                else:
                    epochs_no_improve += 1

                row_stop_reason = ""
                if patience > 0 and epochs_no_improve >= patience:
                    stopped_early = True
                    row_stop_reason = "early_stopped"
                elif preempt_state["requested"] and epoch < total_epochs:
                    stopped_by_preemption = True
                    row_stop_reason = "preempted"
                elif max_minutes_eff is not None and epoch < total_epochs:
                    elapsed_min = (time.monotonic() - run_start_mono) / 60.0
                    if elapsed_min >= max_minutes_eff:
                        stopped_by_time_cap = True
                        row_stop_reason = "time_cap"
                elif epoch == total_epochs:
                    row_stop_reason = "completed"

                row = {
                    "epoch": epoch,
                    "seconds": round(elapsed, 2),
                    "train_loss": round(tr_loss_sum / max(1, tr_n), 6),
                    "train_l1_loss": round(tr_l1_sum / max(1, tr_n), 6),
                    "train_ssim_loss": round(tr_ssim_sum / max(1, tr_n), 6),
                    "is_best": int(is_best),
                    "stop_reason": row_stop_reason,
                }
                for k, v in val_metrics.items():
                    row[k] = round(v, 6) if (isinstance(v, float) and math.isfinite(v)) else ""
                if is_main:
                    with open(log_csv_path, "a", newline="", encoding="utf-8") as f:
                        csv.DictWriter(f, fieldnames=log_fields).writerow(row)

                    last_payload = {
                        **common_ckpt_meta,
                        "epoch": epoch,
                        "best_epoch": best_epoch,
                        "best_val_loss": best_val_loss,
                        "epochs_without_improvement": epochs_no_improve,
                        "val_metrics": val_metrics,
                        "model_state_dict": raw_model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scaler_state_dict": scaler.state_dict() if use_amp else None,
                    }
                    _atomic_torch_save(last_payload, last_ckpt_path)

                    if is_best:
                        best_payload = {
                            **common_ckpt_meta,
                            "epoch": epoch,
                            "best_epoch": best_epoch,
                            "best_val_loss": best_val_loss,
                            "val_metrics": val_metrics,
                            "model_state_dict": raw_model.state_dict(),
                        }
                        _atomic_torch_save(best_payload, best_ckpt_path)

                    print(
                        f"[{run_id}] Epoch {epoch:03d}/{total_epochs:03d} ({elapsed:.1f}s) | "
                        f"tr_loss={row['train_loss']:.5f} | val_loss={val_loss:.5f} | "
                        f"val_comp_psnr_cld={val_metrics['val_comp_psnr_cloud']:.2f} dB | "
                        f"best={best_val_loss:.5f} (ep {best_epoch})"
                        + (f" | stop={row_stop_reason}" if row_stop_reason else ""),
                        flush=True,
                    )
                if ddp_active:
                    dist.barrier()

                if stopped_early:
                    print(f"[{run_id}] Early stopping triggered after {patience} epochs without val_loss improvement.", flush=True)
                    break

                if stopped_by_preemption:
                    print(
                        f"[{run_id}] Preemption shutdown after epoch {epoch}/{total_epochs}. "
                        "Checkpoints saved atomically; safe to resume with --resume.",
                        flush=True,
                    )
                    break

                if stopped_by_time_cap:
                    print(
                        f"[{run_id}] Time cap reached (>= {max_minutes_eff:.2f} min) "
                        f"after epoch {epoch}/{total_epochs}. Finished current epoch, validated, and saved best checkpoint.",
                        flush=True,
                    )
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

    # Update final run_meta.json and checkpoint metadata with stopped_by_time_cap & epochs_completed
    run_meta_cfg["stopped_by_time_cap"] = stopped_by_time_cap
    run_meta_cfg["stopped_by_preemption"] = stopped_by_preemption
    run_meta_cfg["stop_reason"] = stop_reason
    run_meta_cfg["epochs_completed"] = last_epoch_ran
    run_meta_cfg["best_epoch"] = best_epoch
    run_meta_cfg["best_val_loss"] = best_val_loss if math.isfinite(best_val_loss) else None
    run_meta_cfg["stopped_early"] = stopped_early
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
        # Also write top-level convenience keys into run_meta.json as requested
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
        "best_val_loss": best_val_loss,
        "stopped_early": stopped_early,
        "stopped_by_time_cap": stopped_by_time_cap,
        "stopped_by_preemption": stopped_by_preemption,
        "stop_reason": stop_reason,
        "training_status": training_status,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Phase 4 SAR-conditioned U-Net (Colab/CPU).")
    parser.add_argument("--config", type=Path, required=True, help="Ablation YAML config (unet_opt_mask.yaml or unet_sar_opt_mask.yaml)")
    parser.add_argument("--pack-dir", type=Path, default=None, help="Path to unpacked Colab pack directory (optional; falls back to raw GeoTIFFs)")
    parser.add_argument("--manifest", type=Path, default=None, help="Manifest CSV (defaults to pack/meta/manifest.csv or data/manifest.csv)")
    parser.add_argument("--splits", type=Path, default=None, help="Splits JSON (defaults to pack/meta/splits.json or data/splits.json)")
    parser.add_argument("--preprocess-config", type=Path, default=None, help="Preprocess YAML (defaults to pack/meta/preprocess.yaml or configs/preprocess.yaml)")
    parser.add_argument("--data-root", type=Path, default=Path("."), help="Data root when reading raw GeoTIFFs")
    parser.add_argument("--out-root", type=Path, default=Path("experiments/phase4_unet"), help="Root directory for run folders")
    parser.add_argument("--num-seeds", type=int, default=1, help="Number of seeds from config['training']['seeds'] to run (1..3)")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Explicit seed list (overrides --num-seeds)")
    parser.add_argument("--resume", action="store_true", default=False, help="Resume existing seed run folders from last.pth")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--epochs", type=int, default=None, help="Optional epoch override (e.g. for smoke tests)")
    parser.add_argument("--max-train-tiles", type=int, default=None, help="Optional train tile cap for smoke tests")
    parser.add_argument("--max-val-tiles", type=int, default=None, help="Optional val tile cap for smoke tests")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader worker count (0 on Windows; 2 on Colab Linux)")
    parser.add_argument(
        "--quick-test",
        action="store_true",
        default=False,
        help="Quick 2-epoch, 1-seed Colab sanity check written to a *_quicktest folder (flagged NOT REPORTABLE)",
    )
    parser.add_argument(
        "--max-minutes",
        type=float,
        default=None,
        help="Wall-clock time cap in minutes per seed run; finishes current epoch, validates, and saves best checkpoint",
    )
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
    args = parser.parse_args()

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
        train_single_seed(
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
