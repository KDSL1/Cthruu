#!/usr/bin/env python
"""CLI training script for C-THRU: cGAN Pix2Pix cloud removal.

Supports training on train split, validation on val split, metrics calculation
(full image & cloud region), sample grids, checkpointing, and CSV logging.
Runs identically on local Windows and Google Colab (Linux, GPU).
"""

import argparse
import csv
import json
import os
from pathlib import Path
import random
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import torch

from cthru.data.dataset import SatelliteFusionDataset, create_dataloader
from cthru.models.gan_model import Pix2PixModel
from cthru.utils.metrics import compute_all_metrics


def set_seed(seed: int = 42):
    """Ensure strict reproducibility across runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def save_val_sample_grid(
    inputs_x: torch.Tensor,
    targets_y: torch.Tensor,
    preds_y: torch.Tensor,
    composite_y: torch.Tensor,
    masks: torch.Tensor,
    output_png: Path,
    num_samples: int = 4,
):
    """Save 5-panel validation grid: [Cloudy | SAR VV | Mask | Prediction | Cloud-free Target]."""
    output_png.parent.mkdir(parents=True, exist_ok=True)
    n = min(num_samples, inputs_x.shape[0])

    fig, axes = plt.subplots(n, 5, figsize=(20, 4 * n))
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    for i in range(n):
        x = inputs_x[i].detach().cpu().numpy()
        y = targets_y[i].detach().cpu().numpy()
        pred = preds_y[i].detach().cpu().numpy()
        comp = composite_y[i].detach().cpu().numpy()
        mask = masks[i, 0].detach().cpu().numpy()

        # False-colour optical (NIR, Red, Green)
        c_fcc = np.stack([x[2], x[1], x[0]], axis=-1).clip(0.0, 1.0)
        t_fcc = np.stack([y[2], y[1], y[0]], axis=-1).clip(0.0, 1.0)
        p_fcc = np.stack([pred[2], pred[1], pred[0]], axis=-1).clip(0.0, 1.0)
        sar_vv = x[4].clip(0.0, 1.0)

        # 1. Cloudy input
        axes[i, 0].imshow(c_fcc)
        axes[i, 0].set_title("Input Optical (NIR/R/G)", fontsize=10)
        axes[i, 0].axis("off")

        # 2. SAR VV
        axes[i, 1].imshow(sar_vv, cmap="gray")
        axes[i, 1].set_title("Sentinel-1 SAR VV (norm)", fontsize=10)
        axes[i, 1].axis("off")

        # 3. Mask
        axes[i, 2].imshow(mask, cmap="gray")
        axes[i, 2].set_title(f"Cloud Mask ({mask.mean()*100:.1f}%)", fontsize=10)
        axes[i, 2].axis("off")

        # 4. Prediction
        axes[i, 3].imshow(p_fcc)
        axes[i, 3].set_title("cGAN Prediction (NIR/R/G)", fontsize=10)
        axes[i, 3].axis("off")

        # 5. Target
        axes[i, 4].imshow(t_fcc)
        axes[i, 4].set_title("Target Ground Truth (NIR/R/G)", fontsize=10)
        axes[i, 4].axis("off")

    plt.tight_layout()
    plt.savefig(output_png, dpi=120, bbox_inches="tight")
    plt.close(fig)


def train_one_epoch(model, loader, scaler=None):
    """Train for one epoch, returning average loss dictionary."""
    model.train()
    loss_accum = {}
    steps = 0

    for batch in loader:
        x = batch["x"]
        y = batch["y"]
        losses = model.train_step(x, y, scaler=scaler)

        for k, v in losses.items():
            loss_accum[k] = loss_accum.get(k, 0.0) + v
        steps += 1

    return {k: v / max(1, steps) for k, v in loss_accum.items()}


def validate(model, loader, device, max_val_tiles=None):
    """Validate on held-out val split, calculating metrics for raw prediction and composite."""
    model.eval()
    metric_keys = [
        "psnr_full", "ssim_full", "sam_full", "mse_full",
        "psnr_cloud", "ssim_cloud", "sam_cloud", "mse_cloud",
        "comp_psnr_full", "comp_ssim_full", "comp_sam_full", "comp_mse_full",
        "comp_psnr_cloud", "comp_ssim_cloud", "comp_sam_cloud", "comp_mse_cloud",
    ]
    accum = {k: [] for k in metric_keys}

    sample_batch = None
    tiles_processed = 0

    with torch.no_grad():
        for batch in loader:
            x = batch["x"].to(device)
            y = batch["y"].to(device)
            mask = batch["mask"].to(device)  # (B, 1, 256, 256)

            pred = model(x)  # (B, 3, 256, 256) in [0, 1]

            # Composite: out = mask * pred + (1 - mask) * input_optical
            # x[:, :3] is Green, Red, NIR
            composite = mask * pred + (1.0 - mask) * x[:, :3]

            if sample_batch is None:
                sample_batch = {
                    "x": x[:4],
                    "y": y[:4],
                    "pred": pred[:4],
                    "composite": composite[:4],
                    "mask": mask[:4],
                }

            b = x.shape[0]
            for j in range(b):
                # Raw prediction metrics
                m_raw = compute_all_metrics(pred[j], y[j], mask[j])
                for k in ["psnr_full", "ssim_full", "sam_full", "mse_full",
                          "psnr_cloud", "ssim_cloud", "sam_cloud", "mse_cloud"]:
                    val = m_raw[k]
                    if not np.isnan(val) and not np.isinf(val):
                        accum[k].append(val)

                # Composite metrics
                m_comp = compute_all_metrics(composite[j], y[j], mask[j])
                for k in ["psnr_full", "ssim_full", "sam_full", "mse_full",
                          "psnr_cloud", "ssim_cloud", "sam_cloud", "mse_cloud"]:
                    val = m_comp[k]
                    if not np.isnan(val) and not np.isinf(val):
                        accum[f"comp_{k}"].append(val)

            tiles_processed += b
            if max_val_tiles is not None and tiles_processed >= max_val_tiles:
                break

    mean_metrics = {}
    for k, v in accum.items():
        mean_metrics[k] = float(np.mean(v)) if len(v) > 0 else float("nan")

    return mean_metrics, sample_batch


def main():
    parser = argparse.ArgumentParser(description="Train C-THRU cGAN for satellite cloud removal.")
    parser.add_argument("--model", type=str, default="gan", choices=["gan"], help="Model type")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate (Adam)")
    parser.add_argument("--img_size", type=int, default=256, help="Tile resolution")
    parser.add_argument("--data_dir", type=Path, default=Path("data/manifest.csv"), help="Manifest CSV")
    parser.add_argument("--splits", type=Path, default=Path("data/splits.json"), help="Splits JSON")
    parser.add_argument("--data_root", type=Path, default=Path("."), help="Root directory to resolve relative manifest paths")
    parser.add_argument("--out_dir", type=Path, default=Path("experiments/gan_run1"), help="Output directory")
    parser.add_argument("--resume", type=Path, default=None, help="Checkpoint to resume")
    parser.add_argument("--device", type=str, default="auto", help="Device (auto, cuda, cpu)")
    parser.add_argument("--max_train_tiles", type=int, default=None, help="Limit train tiles for smoke test")
    parser.add_argument("--max_val_tiles", type=int, default=None, help="Limit val tiles for smoke test")
    parser.add_argument("--val_max_tiles", type=int, default=None, help="Alias for max_val_tiles (fixed seeded subset)")
    parser.add_argument("--cirrus_threshold", type=float, default=0.015, help="Cirrus band B10 threshold for cloud mask")
    parser.add_argument(
        "--mask_mode",
        type=str,
        default="brightness_cirrus",
        choices=["brightness_cirrus", "brightness_only"],
        help="Cloud mask rule: brightness_cirrus (B3/B4/B8 + B10) or brightness_only (B3/B4/B8 only)",
    )
    parser.add_argument(
        "--sar_off",
        action="store_true",
        default=False,
        help="Zero out SAR VV/VH channels (channels 4 and 5) for optical-only ablation",
    )
    parser.add_argument("--keep_full_best", action="store_true", help="Keep separate full best.pth (with discriminator/optimizer)")
    parser.add_argument("--save_every", type=int, default=1, help="Save sample grid every N epochs")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    set_seed(args.seed)

    # Device selection
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    print("=" * 65)
    print(" C-THRU: cGAN Cloud Removal Training Pipeline")
    print("=" * 65)
    print(f"Device:           {device}")
    print(f"Manifest path:    {args.data_dir.resolve()}")
    print(f"Splits path:      {args.splits.resolve()}")
    print(f"Output directory: {args.out_dir.resolve()}")
    print(f"Epochs:           {args.epochs} | Batch size: {args.batch_size} | LR: {args.lr}")
    print(f"Mask mode:        {args.mask_mode} (cirrus_threshold={args.cirrus_threshold}) | SAR off: {args.sar_off}")

    if not args.data_dir.exists():
        print(f"[!] Manifest not found at {args.data_dir}. Run scripts/build_manifest.py first.")
        sys.exit(1)
    if not args.splits.exists():
        print(f"[!] Splits JSON not found at {args.splits}. Run scripts/build_manifest.py first.")
        sys.exit(1)

    with open(args.splits, "r") as f:
        splits = json.load(f)

    train_ids = splits.get("train", [])
    val_ids = splits.get("val", [])

    if args.val_max_tiles is not None:
        args.max_val_tiles = args.val_max_tiles

    if args.max_train_tiles is not None:
        train_ids = train_ids[: args.max_train_tiles]
    if args.max_val_tiles is not None:
        # Use a reproducible deterministic sample if val_max_tiles is specified
        rng = np.random.RandomState(args.seed)
        if args.max_val_tiles < len(val_ids):
            indices = rng.choice(len(val_ids), size=args.max_val_tiles, replace=False)
            val_ids = [val_ids[i] for i in sorted(indices)]
        else:
            val_ids = val_ids[: args.max_val_tiles]

    print(f"Train tiles:      {len(train_ids)} (scenes {splits['scenes']['train']})")
    print(f"Val tiles:        {len(val_ids)} (scenes {splits['scenes']['val']})")
    print(f"Test tiles:       {len(splits.get('test', []))} (scenes {splits['scenes']['test']}) [NEVER touched during training!]\n")

    is_windows = os.name == "nt"

    # Datasets
    train_dataset = SatelliteFusionDataset(
        manifest_csv=args.data_dir,
        split_pair_ids=train_ids,
        data_root=args.data_root,
        cloud_cirrus_thresh=args.cirrus_threshold,
        mask_mode=args.mask_mode,
        sar_off=args.sar_off,
        augment=True,
    )
    val_dataset = SatelliteFusionDataset(
        manifest_csv=args.data_dir,
        split_pair_ids=val_ids,
        data_root=args.data_root,
        cloud_cirrus_thresh=args.cirrus_threshold,
        mask_mode=args.mask_mode,
        sar_off=args.sar_off,
        augment=False,
    )

    train_loader = create_dataloader(
        train_dataset, batch_size=args.batch_size, shuffle=True, is_windows=is_windows
    )
    val_loader = create_dataloader(
        val_dataset, batch_size=args.batch_size, shuffle=False, is_windows=is_windows
    )

    # Initialize model
    model = Pix2PixModel(in_channels=6, out_channels=3, lr=args.lr, device=device)

    # AMP scaler (CUDA only)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    # Checkpoint output directories
    args.out_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir = args.out_dir / "checkpoints"
    samples_dir = args.out_dir / "samples"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    samples_dir.mkdir(parents=True, exist_ok=True)

    csv_log_path = args.out_dir / "train_log.csv"
    start_epoch = 1
    best_val_psnr_cloud = -float("inf")
    best_val_ssim_cloud = -float("inf")
    best_epoch_psnr = None
    best_epoch_ssim = None

    # Handle resume
    if args.resume is not None:
        if not args.resume.exists():
            print(f"[!] ERROR: Checkpoint file to resume does not exist: {args.resume}")
            sys.exit(1)
        try:
            ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        except Exception as e:
            print(f"[!] ERROR: Failed to read checkpoint {args.resume}: {e}")
            sys.exit(1)

        saved_epoch = ckpt.get("epoch", 0)
        if args.epochs <= saved_epoch:
            print(f"[!] Checkpoint at {args.resume} has already completed {saved_epoch} epochs (requested --epochs {args.epochs}). Nothing to train.")
            sys.exit(0)

        saved_mask_mode = ckpt.get("mask_mode", "brightness_cirrus")
        saved_sar_off = bool(ckpt.get("sar_off", False))
        if saved_mask_mode != args.mask_mode or saved_sar_off != bool(args.sar_off):
            print(
                f"[!] ERROR: Resume config mismatch! Checkpoint has mask_mode={saved_mask_mode!r}, sar_off={saved_sar_off}; "
                f"requested mask_mode={args.mask_mode!r}, sar_off={bool(args.sar_off)}."
            )
            sys.exit(1)

        model.net_g.load_state_dict(ckpt["net_g"])
        model.net_d.load_state_dict(ckpt["net_d"])
        model.optimizer_g.load_state_dict(ckpt["opt_g"])
        model.optimizer_d.load_state_dict(ckpt["opt_d"])

        if scaler is not None and "scaler" in ckpt and ckpt["scaler"] is not None:
            scaler.load_state_dict(ckpt["scaler"])

        if "rng_state" in ckpt and ckpt["rng_state"] is not None:
            torch.set_rng_state(ckpt["rng_state"])
        if "cuda_rng_state" in ckpt and ckpt["cuda_rng_state"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state(ckpt["cuda_rng_state"])
        if "np_rng_state" in ckpt and ckpt["np_rng_state"] is not None:
            np.random.set_state(ckpt["np_rng_state"])

        best_val_psnr_cloud = ckpt.get("best_val_psnr_cloud", -float("inf"))
        best_val_ssim_cloud = ckpt.get("best_val_ssim_cloud", -float("inf"))
        best_epoch_psnr = ckpt.get("best_epoch_psnr", None)
        best_epoch_ssim = ckpt.get("best_epoch_ssim", None)

        start_epoch = saved_epoch + 1
        print(f"Resumed from epoch {saved_epoch} ({args.resume})")

    # CSV headers
    csv_fields = [
        "epoch", "seconds",
        "loss_d", "loss_d_real", "loss_d_fake",
        "loss_g_total", "loss_g_adv", "loss_g_l1", "loss_g_perceptual",
        "val_psnr_full", "val_ssim_full", "val_sam_full", "val_mse_full",
        "val_psnr_cloud", "val_ssim_cloud", "val_sam_cloud", "val_mse_cloud",
        "val_comp_psnr_full", "val_comp_ssim_full", "val_comp_psnr_cloud", "val_comp_ssim_cloud",
    ]

    if not csv_log_path.exists():
        with open(csv_log_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(csv_fields)

    print("Starting training loop...")
    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        train_losses = train_one_epoch(model, train_loader, scaler=scaler)
        val_metrics, sample_batch = validate(model, val_loader, device, max_val_tiles=args.max_val_tiles)
        elapsed = time.time() - t0

        # Log to CSV
        log_row = [
            epoch, round(elapsed, 2),
            round(train_losses.get("loss_d", 0), 4),
            round(train_losses.get("loss_d_real", 0), 4),
            round(train_losses.get("loss_d_fake", 0), 4),
            round(train_losses.get("loss_g_total", 0), 4),
            round(train_losses.get("loss_g_adv", 0), 4),
            round(train_losses.get("loss_g_l1", 0), 4),
            round(train_losses.get("loss_g_perceptual", 0), 4),
            round(val_metrics.get("psnr_full", 0), 3),
            round(val_metrics.get("ssim_full", 0), 4),
            round(val_metrics.get("sam_full", 0), 4),
            round(val_metrics.get("mse_full", 0), 6),
            round(val_metrics.get("psnr_cloud", 0), 3),
            round(val_metrics.get("ssim_cloud", 0), 4),
            round(val_metrics.get("sam_cloud", 0), 4),
            round(val_metrics.get("mse_cloud", 0), 6),
            round(val_metrics.get("comp_psnr_full", 0), 3),
            round(val_metrics.get("comp_ssim_full", 0), 4),
            round(val_metrics.get("comp_psnr_cloud", 0), 3),
            round(val_metrics.get("comp_ssim_cloud", 0), 4),
        ]

        with open(csv_log_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(log_row)

        print(
            f"Epoch {epoch:03d}/{args.epochs:03d} [{elapsed:.1f}s] | "
            f"Loss_G: {train_losses.get('loss_g_total', 0):.3f} (L1: {train_losses.get('loss_g_l1', 0):.3f}, VGG: {train_losses.get('loss_g_perceptual', 0):.3f}, Adv: {train_losses.get('loss_g_adv', 0):.3f}) | "
            f"Loss_D: {train_losses.get('loss_d', 0):.3f} | "
            f"Val Cloud PSNR: {val_metrics.get('psnr_cloud', 0):.2f} dB (Comp: {val_metrics.get('comp_psnr_cloud', 0):.2f} dB) | "
            f"Val Full PSNR: {val_metrics.get('psnr_full', 0):.2f} dB"
        )

        # Save last checkpoint (full, for --resume)
        checkpoint_data = {
            "epoch": epoch,
            "cirrus_threshold": float(args.cirrus_threshold),
            "mask_mode": args.mask_mode,
            "sar_off": bool(args.sar_off),
            "net_g": model.net_g.state_dict(),
            "net_d": model.net_d.state_dict(),
            "opt_g": model.optimizer_g.state_dict(),
            "opt_d": model.optimizer_d.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None else None,
            "rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
            "np_rng_state": np.random.get_state(),
            "val_metrics": val_metrics,
            "best_epoch_psnr": best_epoch_psnr,
            "best_epoch_ssim": best_epoch_ssim,
            "best_val_psnr_cloud": best_val_psnr_cloud,
            "best_val_ssim_cloud": best_val_ssim_cloud,
        }
        torch.save(checkpoint_data, checkpoints_dir / "last.pth")

        cur_cloud_psnr = val_metrics.get("psnr_cloud", -float("inf"))
        cur_cloud_ssim = val_metrics.get("ssim_cloud", -float("inf"))

        # Save gen_only_best_psnr.pth
        if not np.isnan(cur_cloud_psnr) and cur_cloud_psnr > best_val_psnr_cloud:
            best_val_psnr_cloud = cur_cloud_psnr
            best_epoch_psnr = epoch
            gen_psnr_data = {
                "model_type": args.model,
                "in_channels": 6,
                "out_channels": 3,
                "ngf": 64,
                "cirrus_threshold": float(args.cirrus_threshold),
                "mask_mode": args.mask_mode,
                "sar_off": bool(args.sar_off),
                "state_dict": model.net_g.state_dict(),
                "best_epoch": best_epoch_psnr,
                "best_val_psnr_cloud": best_val_psnr_cloud,
                "val_metrics": val_metrics,
            }
            torch.save(gen_psnr_data, checkpoints_dir / "gen_only_best_psnr.pth")
            if args.keep_full_best:
                torch.save(checkpoint_data, checkpoints_dir / "best.pth")

        # Save gen_only_best_ssim.pth (default for reporting)
        if not np.isnan(cur_cloud_ssim) and cur_cloud_ssim > best_val_ssim_cloud:
            best_val_ssim_cloud = cur_cloud_ssim
            best_epoch_ssim = epoch
            gen_ssim_data = {
                "model_type": args.model,
                "in_channels": 6,
                "out_channels": 3,
                "ngf": 64,
                "cirrus_threshold": float(args.cirrus_threshold),
                "mask_mode": args.mask_mode,
                "sar_off": bool(args.sar_off),
                "state_dict": model.net_g.state_dict(),
                "best_epoch": best_epoch_ssim,
                "best_val_ssim_cloud": best_val_ssim_cloud,
                "val_metrics": val_metrics,
            }
            torch.save(gen_ssim_data, checkpoints_dir / "gen_only_best_ssim.pth")
            # gen_only.pth symlink / alias to default best (SSIM)
            torch.save(gen_ssim_data, checkpoints_dir / "gen_only.pth")

        # Save sample grid
        if sample_batch is not None and (epoch % args.save_every == 0 or epoch == args.epochs):
            grid_path = samples_dir / f"val_epoch_{epoch:03d}.png"
            save_val_sample_grid(
                inputs_x=sample_batch["x"],
                targets_y=sample_batch["y"],
                preds_y=sample_batch["pred"],
                composite_y=sample_batch["composite"],
                masks=sample_batch["mask"],
                output_png=grid_path,
            )

    print("\nTraining completed successfully!")
    print(f"Checkpoints: {checkpoints_dir.resolve()}")
    print(f"Log CSV:     {csv_log_path.resolve()}")
    if best_epoch_ssim is not None:
        print(f"Best SSIM (val cloud): {best_val_ssim_cloud:.4f} from Epoch {best_epoch_ssim}")
    if best_epoch_psnr is not None:
        print(f"Best PSNR (val cloud): {best_val_psnr_cloud:.2f} dB from Epoch {best_epoch_psnr}")

    # Ensure gen_only_best_ssim.pth and gen_only_best_psnr.pth are present
    if not (checkpoints_dir / "gen_only_best_ssim.pth").exists():
        fallback_gen = {
            "model_type": args.model,
            "in_channels": 6,
            "out_channels": 3,
            "ngf": 64,
            "cirrus_threshold": float(args.cirrus_threshold),
            "mask_mode": args.mask_mode,
            "sar_off": bool(args.sar_off),
            "state_dict": model.net_g.state_dict(),
            "best_epoch": args.epochs,
            "best_val_ssim_cloud": best_val_ssim_cloud,
            "val_metrics": val_metrics if 'val_metrics' in locals() else {},
        }
        torch.save(fallback_gen, checkpoints_dir / "gen_only_best_ssim.pth")
        torch.save(fallback_gen, checkpoints_dir / "gen_only_best_psnr.pth")
        torch.save(fallback_gen, checkpoints_dir / "gen_only.pth")

    # Compute and print disk usage
    total_bytes = sum(f.stat().st_size for f in args.out_dir.rglob("*") if f.is_file())
    total_mb = total_bytes / (1024 * 1024)
    print(f"\nTotal run disk usage ({args.out_dir.name}): {total_mb:.2f} MB")
    for ckpt_file in sorted(checkpoints_dir.glob("*.pth")):
        sz_mb = ckpt_file.stat().st_size / (1024 * 1024)
        print(f"  - {ckpt_file.name}: {sz_mb:.2f} MB")


if __name__ == "__main__":
    main()
