#!/usr/bin/env python
"""Phase 5 SAR-Conditioned cGAN training script (Colab GPU ready; runs on CPU for tiny tests).

Architecture:
  - Generator: SARConditionedUNet (input = cloudy optical 3ch + mask 1ch + SAR 2ch = 6ch, output = 3ch)
  - Discriminator: 70x70 PatchGANDiscriminator (input = X 6ch + optical 3ch = 9ch)
  - Generator Loss: l1_weight * L1 + ssim_weight * (1 - SSIM) + adv_weight * BCEWithLogits(D(x, fake), 1)
  - Discriminator Loss: 0.5 * (BCEWithLogits(D(x, real), 1) + BCEWithLogits(D(x, fake.detach()), 0))

Guarantees:
  - Same lossless Colab pack, preprocess config, run_meta.json, checkpoint metadata,
    --resume, --max-minutes time cap, --quick-test flag, and strict test-split isolation as Phase 4.
  - checkpoints/best.pth stores GENERATOR weights only (compatible with import_colab_run.py and eval_unet.py).
  - checkpoints/last.pth stores generator + discriminator + optimizers + scalers for exact resume.
  - Legacy GAN code (src/cthru/models/gan_model.py, scripts/train.py) and legacy checkpoints stay untouched.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import random
import signal
import threading
import time
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
import yaml

from cthru.data.dataset import SatelliteFusionDataset
from cthru.data.preprocess import DEFAULT_PREPROCESS_CONFIG_PATH, load_preprocess_config
from cthru.models.patchgan import PatchGANDiscriminator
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


def _gaussian_kernel_2d(window_size: int = 11, sigma: float = 1.5, channels: int = 3) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
    g = torch.exp(-(coords**2) / (2.0 * sigma**2))
    g = g / g.sum()
    k2d = (g[:, None] * g[None, :]).unsqueeze(0).unsqueeze(0)
    return k2d.repeat(channels, 1, 1, 1)


class L1SSIMLoss(nn.Module):
    """Differentiable L1 + (1 - SSIM) reconstruction loss."""

    def __init__(self, l1_weight: float = 1.0, ssim_weight: float = 0.5, data_range: float = DATA_RANGE):
        super().__init__()
        self.l1_weight = float(l1_weight)
        self.ssim_weight = float(ssim_weight)
        self.data_range = float(data_range)
        self.register_buffer("kernel", _gaussian_kernel_2d(11, 1.5, 3))

    def ssim_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        p = pred.float()
        t = target.float()
        k = self.kernel.to(device=p.device, dtype=torch.float32)
        pad = 5
        mu_p = F.conv2d(p, k, padding=pad, groups=3)
        mu_t = F.conv2d(t, k, padding=pad, groups=3)
        mu_p2 = mu_p * mu_p
        mu_t2 = mu_t * mu_t
        mu_pt = mu_p * mu_t

        sig_p2 = torch.clamp(F.conv2d(p * p, k, padding=pad, groups=3) - mu_p2, min=0.0)
        sig_t2 = torch.clamp(F.conv2d(t * t, k, padding=pad, groups=3) - mu_t2, min=0.0)
        sig_pt = F.conv2d(p * t, k, padding=pad, groups=3) - mu_pt

        c1 = (0.01 * self.data_range) ** 2
        c2 = (0.03 * self.data_range) ** 2
        ssim_map = ((2.0 * mu_pt + c1) * (2.0 * sig_pt + c2)) / (
            (mu_p2 + mu_t2 + c1) * (sig_p2 + sig_t2 + c2)
        )
        return 1.0 - ssim_map.mean()

    def forward(self, pred: torch.Tensor, target: torch.Tensor):
        l1 = F.l1_loss(pred, target)
        sl = self.ssim_loss(pred, target)
        total = self.l1_weight * l1 + self.ssim_weight * sl
        return total, float(l1.detach().item()), float(sl.detach().item())


def build_model_input(batch: Dict[str, Any], *, use_sar: bool) -> torch.Tensor:
    x = batch["x"]  # (B, 6, H, W): [G, R, NIR, mask, VV, VH]
    if use_sar:
        return x
    return x[:, 0:4, :, :]


@torch.no_grad()
def validate_generator_epoch(
    gen: nn.Module,
    val_loader: DataLoader,
    recon_criterion: L1SSIMLoss,
    *,
    use_sar: bool,
    device: torch.device,
) -> Dict[str, float]:
    """Full 256x256 validation on val split using generator only."""
    gen.eval()
    total_loss = 0.0
    total_l1 = 0.0
    total_ssim_loss = 0.0
    n_samples = 0

    raw_acc: Dict[str, List[float]] = {k: [] for k in (
        "psnr_full", "ssim_full", "mae_full", "rmse_full", "sam_full",
        "psnr_cloud", "ssim_cloud", "mae_cloud", "rmse_cloud", "sam_cloud",
    )}
    comp_acc: Dict[str, List[float]] = {k: [] for k in raw_acc}

    for batch in val_loader:
        x_in = build_model_input(batch, use_sar=use_sar).to(device)
        target = batch["clear_optical"].to(device)
        cloudy = batch["cloudy_optical"].to(device)
        mask = batch["mask"].to(device)

        pred = gen(x_in).clamp(0.0, 1.0)
        loss_t, l1_v, ssim_l_v = recon_criterion(pred, target)
        bsz = int(target.shape[0])
        total_loss += float(loss_t.item()) * bsz
        total_l1 += l1_v * bsz
        total_ssim_loss += ssim_l_v * bsz
        n_samples += bsz

        comp = (mask * pred + (1.0 - mask) * cloudy).clamp(0.0, 1.0)
        pred_cpu = pred.cpu()
        comp_cpu = comp.cpu()
        target_cpu = target.cpu()
        mask_cpu = mask.cpu()

        for i in range(bsz):
            valid_mask = (target_cpu[i].sum(dim=0, keepdim=True) > 1e-4).float()
            m_raw = compute_all_metrics_safe(
                pred_cpu[i], target_cpu[i], cloud_mask=mask_cpu[i], nodata_mask=valid_mask, data_range=DATA_RANGE
            )
            m_comp = compute_all_metrics_safe(
                comp_cpu[i], target_cpu[i], cloud_mask=mask_cpu[i], nodata_mask=valid_mask, data_range=DATA_RANGE
            )
            for k in raw_acc:
                if m_raw.get(k) is not None and math.isfinite(m_raw[k]):
                    raw_acc[k].append(float(m_raw[k]))
                if m_comp.get(k) is not None and math.isfinite(m_comp[k]):
                    comp_acc[k].append(float(m_comp[k]))

    out: Dict[str, float] = {
        "val_loss": total_loss / max(1, n_samples),
        "val_l1_loss": total_l1 / max(1, n_samples),
        "val_ssim_loss": total_ssim_loss / max(1, n_samples),
    }
    for k, vals in raw_acc.items():
        out[f"val_raw_{k}"] = float(np.mean(vals)) if vals else float("nan")
    for k, vals in comp_acc.items():
        out[f"val_comp_{k}"] = float(np.mean(vals)) if vals else float("nan")
    return out


def train_cgan_single_seed(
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
    """Train one cGAN seed run with generator-only best.pth, full resume, time cap, AMP, optional DDP, and test-split isolation."""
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
    exp_name = str(cfg.get("experiment_name", "cgan_sar_opt_mask"))
    run_id = out_dir.name
    is_quick_test = bool(quick_test) or ("quicktest" in run_id.lower())
    reportable = not is_quick_test

    use_sar = bool(model_cfg.get("use_sar", True))
    expected_in_ch = 6 if use_sar else 4
    in_channels = int(model_cfg.get("in_channels", expected_in_ch))
    out_channels = int(model_cfg.get("out_channels", 3))
    ndf = int(model_cfg.get("ndf", 64))
    if in_channels != expected_in_ch:
        raise ValueError(f"Config mismatch: use_sar={use_sar} requires in_channels={expected_in_ch}, got {in_channels}")

    preprocess_cfg = load_preprocess_config(preprocess_config_path)
    splits = json.loads(splits_path.read_text(encoding="utf-8"))

    # STRICT TEST ISOLATION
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
        crop_size=None,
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

    raw_gen = SARConditionedUNet(
        in_channels=in_channels,
        out_channels=out_channels,
        base_channels=int(model_cfg.get("base_channels", 64)),
        depth=int(model_cfg.get("depth", 4)),
        dropout=float(model_cfg.get("dropout", 0.2)),
    ).to(device)

    raw_disc = PatchGANDiscriminator(
        in_channels=in_channels + out_channels,
        ndf=ndf,
    ).to(device)

    gen: nn.Module = DDP(raw_gen, device_ids=[local_rank] if device.type == "cuda" else None) if ddp_active else raw_gen
    disc: nn.Module = DDP(raw_disc, device_ids=[local_rank] if device.type == "cuda" else None) if ddp_active else raw_disc

    recon_criterion = L1SSIMLoss(
        l1_weight=float(loss_cfg.get("l1_weight", 1.0)),
        ssim_weight=float(loss_cfg.get("ssim_weight", 0.5)),
        data_range=float(loss_cfg.get("data_range", DATA_RANGE)),
    ).to(device)
    adv_weight = float(loss_cfg.get("adv_weight", 0.01))
    bce_logits = nn.BCEWithLogitsLoss()

    betas = (float(train_cfg.get("beta1", 0.5)), float(train_cfg.get("beta2", 0.999)))
    wd = float(train_cfg.get("weight_decay", 1e-4))
    opt_g = torch.optim.AdamW(gen.parameters(), lr=float(train_cfg.get("lr_g", 2e-4)), betas=betas, weight_decay=wd)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=float(train_cfg.get("lr_d", 2e-4)), betas=betas, weight_decay=wd)

    scaler_g = torch.amp.GradScaler("cuda", enabled=use_amp)
    scaler_d = torch.amp.GradScaler("cuda", enabled=use_amp)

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

    run_meta_cfg = {
        "experiment_name": exp_name,
        "architecture": "SARConditionedCGAN",
        "generator_architecture": "SARConditionedUNet",
        "discriminator_architecture": "PatchGANDiscriminator",
        "seed": seed,
        "quick_test": is_quick_test,
        "reportable": reportable,
        "total_epochs": total_epochs,
        "max_minutes": max_minutes_eff,
        "stopped_by_time_cap": False,
        "epochs_completed": 0,
        "training_status": "in_progress",
        "adv_weight": adv_weight,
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
        raw_gen.load_state_dict(ckpt["model_state_dict"])
        raw_disc.load_state_dict(ckpt["discriminator_state_dict"])
        opt_g.load_state_dict(ckpt["optimizer_g_state_dict"])
        opt_d.load_state_dict(ckpt["optimizer_d_state_dict"])
        if use_amp and ckpt.get("scaler_g_state_dict"):
            scaler_g.load_state_dict(ckpt["scaler_g_state_dict"])
        if use_amp and ckpt.get("scaler_d_state_dict"):
            scaler_d.load_state_dict(ckpt["scaler_d_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        best_epoch = int(ckpt.get("best_epoch", 0))
        epochs_no_improve = int(ckpt.get("epochs_without_improvement", 0))
        print(f"[{run_id}] Resumed cGAN from epoch {start_epoch - 1} (best_val_loss={best_val_loss:.6f})", flush=True)

    log_fields = [
        "epoch", "seconds", "train_g_loss", "train_d_loss", "train_adv_loss", "train_l1_loss", "train_ssim_loss",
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
        "architecture": "SARConditionedCGAN",
        "generator_architecture": "SARConditionedUNet",
        "discriminator_architecture": "PatchGANDiscriminator",
        "use_sar": use_sar,
        "in_channels": in_channels,
        "out_channels": out_channels,
        "base_channels": int(model_cfg.get("base_channels", 64)),
        "depth": int(model_cfg.get("depth", 4)),
        "dropout": float(model_cfg.get("dropout", 0.2)),
        "ndf": ndf,
        "adv_weight": adv_weight,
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
                gen.train()
                disc.train()
                tr_g_sum = 0.0
                tr_d_sum = 0.0
                tr_adv_sum = 0.0
                tr_l1_sum = 0.0
                tr_ssim_sum = 0.0
                tr_n = 0

                for batch in train_loader:
                    x_in = build_model_input(batch, use_sar=use_sar).to(device)
                    real = batch["clear_optical"].to(device)
                    bsz = int(real.shape[0])

                    # 1. Discriminator update
                    opt_d.zero_grad(set_to_none=True)
                    with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                        fake = gen(x_in)
                        d_real_logits = disc(torch.cat([x_in, real], dim=1))
                        d_fake_logits = disc(torch.cat([x_in, fake.detach()], dim=1))
                        d_loss_real = bce_logits(d_real_logits, torch.ones_like(d_real_logits))
                        d_loss_fake = bce_logits(d_fake_logits, torch.zeros_like(d_fake_logits))
                        d_loss = 0.5 * (d_loss_real + d_loss_fake)

                    scaler_d.scale(d_loss).backward()
                    scaler_d.step(opt_d)
                    scaler_d.update()

                    # 2. Generator update
                    opt_g.zero_grad(set_to_none=True)
                    with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                        fake_for_g = gen(x_in)
                        g_rec_loss, l1_v, ssim_l_v = recon_criterion(fake_for_g, real)
                        d_fake_for_g = disc(torch.cat([x_in, fake_for_g], dim=1))
                        g_adv_loss = bce_logits(d_fake_for_g, torch.ones_like(d_fake_for_g))
                        g_loss = g_rec_loss + adv_weight * g_adv_loss

                    scaler_g.scale(g_loss).backward()
                    scaler_g.step(opt_g)
                    scaler_g.update()

                    tr_g_sum += float(g_loss.detach().item()) * bsz
                    tr_d_sum += float(d_loss.detach().item()) * bsz
                    tr_adv_sum += float(g_adv_loss.detach().item()) * bsz
                    tr_l1_sum += l1_v * bsz
                    tr_ssim_sum += ssim_l_v * bsz
                    tr_n += bsz

                val_metrics = validate_generator_epoch(raw_gen, val_loader, recon_criterion, use_sar=use_sar, device=device)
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
                    "train_g_loss": round(tr_g_sum / max(1, tr_n), 6),
                    "train_d_loss": round(tr_d_sum / max(1, tr_n), 6),
                    "train_adv_loss": round(tr_adv_sum / max(1, tr_n), 6),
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
                        "model_state_dict": raw_gen.state_dict(),
                        "discriminator_state_dict": raw_disc.state_dict(),
                        "optimizer_g_state_dict": opt_g.state_dict(),
                        "optimizer_d_state_dict": opt_d.state_dict(),
                        "scaler_g_state_dict": scaler_g.state_dict() if use_amp else None,
                        "scaler_d_state_dict": scaler_d.state_dict() if use_amp else None,
                    }
                    _atomic_torch_save(last_payload, last_ckpt_path)

                    if is_best:
                        # Generator weights ONLY in best.pth (directly loadable by eval_unet.py & import_colab_run.py)
                        best_payload = {
                            **common_ckpt_meta,
                            "epoch": epoch,
                            "best_epoch": best_epoch,
                            "best_val_loss": best_val_loss,
                            "val_metrics": val_metrics,
                            "model_state_dict": raw_gen.state_dict(),
                        }
                        _atomic_torch_save(best_payload, best_ckpt_path)

                    print(
                        f"[{run_id}] Epoch {epoch:03d}/{total_epochs:03d} ({elapsed:.1f}s) | "
                        f"G={row['train_g_loss']:.5f} D={row['train_d_loss']:.4f} | val_loss={val_loss:.5f} | "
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
    parser = argparse.ArgumentParser(description="Train Phase 5 SAR-conditioned cGAN (Colab/CPU).")
    parser.add_argument("--config", type=Path, default=Path("configs/cgan_sar_opt_mask.yaml"), help="cGAN YAML config")
    parser.add_argument("--pack-dir", type=Path, default=None, help="Path to unpacked Colab pack directory")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--splits", type=Path, default=None)
    parser.add_argument("--preprocess-config", type=Path, default=None)
    parser.add_argument("--data-root", type=Path, default=Path("."))
    parser.add_argument("--out-root", type=Path, default=Path("experiments/phase5_cgan"))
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
        train_cgan_single_seed(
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
