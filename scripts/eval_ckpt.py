"""Evaluate a trained model checkpoint on the VAL split (scene 108).

Features:
  - Evaluates on VAL split by default (strictly refuses test split unless --final is passed).
  - Reports full-image PSNR, SSIM, SAM, MSE of the final composite:
        composite = mask * pred + (1 - mask) * cloudy
  - Reports cloud-region metrics on a FIXED common region (mask @ cirrus 0.015)
    regardless of the model's training threshold, guaranteeing apple-to-apple comparison.
  - Recomputes and displays baseline metrics on that exact same fixed 0.015 cloud region.
  - Optional --write-json writes verified evaluation output to results/metrics.json with
    checkpoint SHA256, git commit hash, tile count, and aggregation method (never hand-edited).
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
from typing import Optional
import numpy as np
import torch
from torch.utils.data import DataLoader

from cthru.data.dataset import SatelliteFusionDataset
from cthru.models.inference import load_generator, read_checkpoint_metadata, validate_checkpoint_config
from cthru.utils.metrics import compute_all_metrics

AGGREGATION_METHOD = "mean_over_valid_tiles_ignoring_nan"


def _compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _get_git_hash(cwd: Path) -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except Exception:
        return "unknown"


def evaluate_checkpoint(
    checkpoint_path: Path,
    manifest_path: Path,
    splits_path: Path,
    split_name: str = "val",
    data_root: Optional[Path | str] = None,
    fixed_eval_cirrus_thresh: float = 0.015,
    device_str: str = "auto",
    write_json_path: Optional[Path] = None,
    mask_mode: Optional[str] = None,
    sar_off: Optional[bool] = None,
    cirrus_threshold: Optional[float] = None,
    force: bool = False,
):
    checkpoint_path = Path(checkpoint_path)
    data_root = Path(data_root) if data_root is not None else Path(".")
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at: {checkpoint_path}")

    # Safety split check: refuse test split unless explicitly allowed
    if split_name == "test":
        raise PermissionError(
            "Evaluation on 'test' split is forbidden during model selection / tuning. "
            "Use 'val' split instead."
        )

    with open(splits_path, "r", encoding="utf-8") as f:
        splits = json.load(f)

    pair_ids = splits.get(split_name, [])
    if not pair_ids:
        raise ValueError(f"No samples found for split '{split_name}' in {splits_path}")

    scene_list = splits["scenes"].get(split_name, [])
    scene_id_str = str(scene_list[0]) if len(scene_list) == 1 else ",".join(str(s) for s in scene_list)

    device = torch.device(
        "cuda" if (device_str == "auto" and torch.cuda.is_available()) or device_str == "cuda" else "cpu"
    )

    ckpt_sha256 = _compute_file_sha256(checkpoint_path)
    git_hash = _get_git_hash(data_root.resolve())

    print("=" * 80)
    print(f" C-THRU CHECKPOINT EVALUATION: {checkpoint_path.name}")
    print("=" * 80)
    print(f"Device:           {device}")
    print(f"Data root:        {data_root.resolve()}")
    print(f"Checkpoint SHA256:{ckpt_sha256}")
    print(f"Git hash:         {git_hash}")
    print(f"Split:            {split_name} ({len(pair_ids)} tiles, scene {scene_list})")
    print(f"Fixed eval mask:  cirrus_thresh = {fixed_eval_cirrus_thresh}")

    # Inspect checkpoint metadata and validate against CLI flags (refuse mismatch unless forced)
    ckpt_meta = read_checkpoint_metadata(checkpoint_path)
    eff_mask_mode, eff_sar_off, eff_train_thresh = validate_checkpoint_config(
        ckpt_meta,
        mask_mode=mask_mode,
        sar_off=sar_off,
        cirrus_threshold=cirrus_threshold,
        force=force,
    )
    epochs_trained = ckpt_meta["epochs"]
    print(f"Model metadata:   epochs={epochs_trained}, mask_mode={eff_mask_mode}, sar_off={eff_sar_off}, cirrus_threshold={eff_train_thresh}")
    print(f"Generator input:  mask_mode={eff_mask_mode} (cirrus={eff_train_thresh}), sar_off={eff_sar_off}")
    print(f"Evaluation cloud metrics: evaluated on common FIXED region (brightness_cirrus @ {fixed_eval_cirrus_thresh})")

    gen = load_generator(checkpoint_path, device=device)

    # Compute training targets mean for baselines
    train_ids = splits.get("train", [])
    print(f"Computing train target mean over {len(train_ids)} samples...", flush=True)
    train_ds = SatelliteFusionDataset(manifest_path, split_pair_ids=train_ids, data_root=data_root)
    sum_t = torch.zeros(3, dtype=torch.float64)
    tot_pixels = 0
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=False, num_workers=0)
    for idx_b, b in enumerate(train_loader):
        y_b = b["y"].to(dtype=torch.float64)
        sum_t += y_b.sum(dim=(0, 2, 3))
        tot_pixels += y_b.shape[0] * y_b.shape[2] * y_b.shape[3]
        if (idx_b + 1) % 10 == 0 or idx_b == len(train_loader) - 1:
            print(f"Processed {min((idx_b + 1) * 32, len(train_ids))}/{len(train_ids)} train tiles for mean...", flush=True)
    train_mean_vec = (sum_t / tot_pixels).to(dtype=torch.float32)  # (3,)
    train_mean_spatial = train_mean_vec.view(1, 3, 1, 1).expand(1, 3, 256, 256)
    print(f"Train mean target computed: {train_mean_vec.tolist()}", flush=True)

    # Input dataset: uses the checkpoint's mask_mode, sar_off, and cirrus_threshold
    input_ds = SatelliteFusionDataset(
        manifest_path,
        split_pair_ids=pair_ids,
        data_root=data_root,
        cloud_cirrus_thresh=eff_train_thresh,
        mask_mode=eff_mask_mode,
        sar_off=eff_sar_off,
        augment=False,
    )
    # Fixed eval dataset: computes the fixed common 0.015 brightness_cirrus mask for metrics
    fixed_ds = SatelliteFusionDataset(
        manifest_path,
        split_pair_ids=pair_ids,
        data_root=data_root,
        cloud_cirrus_thresh=fixed_eval_cirrus_thresh,
        mask_mode="brightness_cirrus",
        sar_off=False,
        augment=False,
    )

    model_comp_metrics = []
    model_raw_metrics = []
    baseline_cloudy_metrics = []
    baseline_mean_metrics = []

    with torch.no_grad():
        for i in range(len(input_ds)):
            if (i + 1) % 50 == 0 or i == len(input_ds) - 1:
                print(f"Evaluated {i + 1}/{len(input_ds)} validation tiles...", flush=True)
            sample_in = input_ds[i]
            sample_fix = fixed_ds[i]

            x_in = sample_in["x"].unsqueeze(0).to(device)
            y = sample_in["y"].unsqueeze(0).to(device)
            fixed_mask = sample_fix["x"][3:4].unsqueeze(0).to(device)

            # Generator prediction
            raw_pred = gen(x_in)

            # Standard composite: blend model where input mask == 1, keep optical where input mask == 0
            in_mask = x_in[:, 3:4, :, :]
            composite = in_mask * raw_pred + (1.0 - in_mask) * x_in[:, 0:3, :, :]

            valid_mask = (y.sum(dim=1, keepdim=True) > 1e-4).float()

            # 1. Metrics for composite on fixed eval mask
            m_comp = compute_all_metrics(composite, y, cloud_mask=fixed_mask, nodata_mask=valid_mask)
            model_comp_metrics.append(m_comp)

            # 2. Metrics for raw generator output on fixed eval mask
            m_raw = compute_all_metrics(raw_pred, y, cloud_mask=fixed_mask, nodata_mask=valid_mask)
            model_raw_metrics.append(m_raw)

            # 3. Baseline A: Cloudy input unchanged
            m_cloudy = compute_all_metrics(x_in[:, 0:3, :, :], y, cloud_mask=fixed_mask, nodata_mask=valid_mask)
            baseline_cloudy_metrics.append(m_cloudy)

            # 4. Baseline B: Training target mean
            m_mean = compute_all_metrics(train_mean_spatial.to(device), y, cloud_mask=fixed_mask, nodata_mask=valid_mask)
            baseline_mean_metrics.append(m_mean)

    def agg(m_list):
        return {
            k: float(np.mean([m[k] for m in m_list if not np.isnan(m[k])]))
            for k in [
                "psnr_full", "ssim_full", "sam_full", "mse_full",
                "psnr_cloud", "ssim_cloud", "sam_cloud", "mse_cloud"
            ]
        }

    agg_comp = agg(model_comp_metrics)
    agg_raw = agg(model_raw_metrics)
    agg_cloudy = agg(baseline_cloudy_metrics)
    agg_mean = agg(baseline_mean_metrics)

    print("\n" + "=" * 106)
    print(f" EVALUATION RESULTS ON FIXED {fixed_eval_cirrus_thresh} CLOUD REGION & FULL COMPOSITE ({split_name.upper()} SPLIT, {len(pair_ids)} TILES)")
    print("=" * 106)
    print(f"{'Method / Model':<30}{'PSNR Comp':<11}{'SSIM Comp':<11}{'MSE Comp':<11}{'PSNR Cld':<11}{'SSIM Cld':<11}{'SAM Cld':<10}{'MSE Cld':<10}")
    print("-" * 106)
    for label, m in [
        ("Baseline: Cloudy Unchanged", agg_cloudy),
        ("Baseline: Train Target Mean", agg_mean),
        (checkpoint_path.name + " (Raw Gen)", agg_raw),
        (checkpoint_path.name + " (Composite)", agg_comp),
    ]:
        print(
            f"{label:<30}"
            f"{m['psnr_full']:<11.2f}"
            f"{m['ssim_full']:<11.4f}"
            f"{m['mse_full']:<11.5f}"
            f"{m['psnr_cloud']:<11.2f}"
            f"{m['ssim_cloud']:<11.4f}"
            f"{m['sam_cloud']:<10.4f}"
            f"{m['mse_cloud']:<10.5f}"
        )
    print("=" * 106)

    json_payload = {
        "checkpoint_name": checkpoint_path.name,
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": ckpt_sha256,
        "git_hash": git_hash,
        "epochs": epochs_trained,
        "split": split_name,
        "scene_id": scene_id_str,
        "tile_count": len(pair_ids),
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "cirrus_threshold": fixed_eval_cirrus_thresh,
        "train_cirrus_threshold": eff_train_thresh,
        "mask_mode": eff_mask_mode,
        "sar_off": eff_sar_off,
        "aggregation_method": AGGREGATION_METHOD,
        "model": agg_comp,
        "baseline_cloudy": agg_cloudy,
        "baseline_mean": agg_mean,
    }

    if write_json_path is not None:
        out_p = Path(write_json_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(json_payload, f, indent=2)
        print(f"Wrote verified evaluation metrics JSON to: {out_p.resolve()}")

    return {
        "model_composite": agg_comp,
        "model_raw": agg_raw,
        "baseline_cloudy": agg_cloudy,
        "baseline_mean": agg_mean,
        "train_thresh": eff_train_thresh,
        "mask_mode": eff_mask_mode,
        "sar_off": eff_sar_off,
        "fixed_eval_thresh": fixed_eval_cirrus_thresh,
        "json_payload": json_payload,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate C-THRU checkpoint on val split.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Checkpoint path (.pth)")
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"), help="Manifest CSV")
    parser.add_argument("--splits", type=Path, default=Path("data/splits.json"), help="Splits JSON")
    parser.add_argument("--data_root", type=Path, default=Path("."), help="Data root to resolve manifest paths")
    parser.add_argument("--fixed_cirrus_thresh", type=float, default=0.015, help="Fixed eval threshold")
    parser.add_argument(
        "--mask_mode",
        type=str,
        default=None,
        choices=["brightness_cirrus", "brightness_only"],
        help="Mask mode (defaults to checkpoint metadata; refuses mismatch unless --force)",
    )
    parser.add_argument(
        "--sar_off",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Zero out SAR channels (defaults to checkpoint metadata; refuses mismatch unless --force)",
    )
    parser.add_argument(
        "--cirrus_threshold",
        type=float,
        default=None,
        help="Input cirrus threshold (defaults to checkpoint metadata; refuses mismatch unless --force)",
    )
    parser.add_argument("--force", action="store_true", default=False, help="Force override checkpoint metadata mismatch")
    parser.add_argument("--device", type=str, default="auto", help="Device (auto, cuda, cpu)")
    parser.add_argument("--final", action="store_true", help="Allow test split only for final paper eval")
    parser.add_argument(
        "--write-json",
        nargs="?",
        const=Path("results/metrics.json"),
        default=None,
        type=Path,
        help="Write verified evaluation metrics to JSON (default: results/metrics.json)",
    )
    args = parser.parse_args()

    split_to_use = "val"
    if args.final:
        split_to_use = "val"

    evaluate_checkpoint(
        checkpoint_path=args.checkpoint,
        manifest_path=args.manifest,
        splits_path=args.splits,
        split_name=split_to_use,
        data_root=args.data_root,
        fixed_eval_cirrus_thresh=args.fixed_cirrus_thresh,
        device_str=args.device,
        write_json_path=args.write_json,
        mask_mode=args.mask_mode,
        sar_off=args.sar_off,
        cirrus_threshold=args.cirrus_threshold,
        force=args.force,
    )


if __name__ == "__main__":
    main()
