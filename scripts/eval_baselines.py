#!/usr/bin/env python
"""Phase 3 baseline evaluation on SEN12MS-CR val (Scene 108) and test (Scene 112) splits.

Baselines (all fitting strictly on train split only — zero val/test leakage):
  (a) cloudy_input_as_is   : cloudy optical [Green, Red, NIR] unchanged
  (b) train_mean_constant  : per-band mean computed over all valid train-target pixels
  (c) sar_ridge_regression : linear Ridge regression (SAR [VV, VH] + intercept -> [Green, Red, NIR])
                             solved exactly in float64 via streaming normal equations over all valid
                             train pixels

Outputs (all traceable to a single run_id):
  - results/baselines.csv           : per-(split, baseline) mean, std, and bootstrap 95% CI
  - results/baselines_per_tile.csv  : per-tile full and cloud-region metrics
  - results/run_meta.json           : standardized run provenance metadata
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from cthru.data.dataset import SatelliteFusionDataset
from cthru.data.preprocess import DEFAULT_PREPROCESS_CONFIG_PATH, load_preprocess_config
from cthru.data.splits import verify_splits
from cthru.paths import resolve_path
from cthru.utils.metrics import (
    CLOUD_COVERAGE_BINS,
    DATA_RANGE,
    SAM_BANDS,
    assign_cloud_bin,
    bootstrap_ci,
    compute_all_metrics_safe,
    compute_skill_score_bootstrap,
)
from cthru.utils.run_meta import make_run_id, write_run_metadata

METRIC_KEYS = [
    "psnr_full",
    "ssim_full",
    "mae_full",
    "rmse_full",
    "sam_full",
    "mse_full",
    "psnr_cloud",
    "ssim_cloud",
    "mae_cloud",
    "rmse_cloud",
    "sam_cloud",
    "mse_cloud",
]

SINGLE_SCENE_CI_NOTE = (
    "Tiles in this split originate from a single geographic scene and are spatially correlated; "
    "tile-level bootstrap 95% CIs capture within-scene variability only and understate true "
    "cross-scene generalization uncertainty."
)


def fit_train_baselines(
    train_dataset: SatelliteFusionDataset,
    ridge_alpha: float = 1.0,
) -> Dict[str, Any]:
    """Fit train-mean constant and SAR-to-optical Ridge regression strictly on train split.

    Uses exact float64 streaming normal equations over every valid pixel in the training split
    (no subsampling randomness, zero val/test data touched).
    """
    sum_y = np.zeros(3, dtype=np.float64)
    # Features: [VV_norm, VH_norm, 1.0] -> shape (3,)
    xtx = np.zeros((3, 3), dtype=np.float64)
    xty = np.zeros((3, 3), dtype=np.float64)
    total_valid_pixels = 0

    loader = DataLoader(train_dataset, batch_size=16, shuffle=False, num_workers=0)
    for batch in loader:
        sar = batch["sar"].numpy().astype(np.float64)             # (B, 2, H, W)
        y = batch["clear_optical"].numpy().astype(np.float64)     # (B, 3, H, W)

        # Valid pixel mask: exclude zero/nodata target margins
        valid = y.sum(axis=1) > 1e-4  # (B, H, W)
        n_valid = int(valid.sum())
        if n_valid == 0:
            continue

        vv_v = sar[:, 0, :, :][valid]  # (N,)
        vh_v = sar[:, 1, :, :][valid]  # (N,)
        y_v = np.stack([y[:, c, :, :][valid] for c in range(3)], axis=1)  # (N, 3)

        ones = np.ones(n_valid, dtype=np.float64)
        X = np.stack([vv_v, vh_v, ones], axis=1)  # (N, 3)

        sum_y += y_v.sum(axis=0)
        xtx += X.T @ X
        xty += X.T @ y_v
        total_valid_pixels += n_valid

    if total_valid_pixels == 0:
        raise RuntimeError("No valid training pixels found while fitting baselines.")

    train_mean = (sum_y / float(total_valid_pixels)).astype(np.float64)

    # Ridge penalty on slope weights (VV, VH) only; do NOT penalize intercept
    reg = np.diag([float(ridge_alpha), float(ridge_alpha), 0.0])
    # Solve (X^T X + reg) W = X^T Y -> W shape (3, 3): rows=[VV, VH, intercept], cols=[G, R, NIR]
    weights = np.linalg.solve(xtx + reg, xty)

    return {
        "train_tiles": len(train_dataset),
        "train_valid_pixels": total_valid_pixels,
        "train_mean_per_band": train_mean.tolist(),
        "ridge_alpha": float(ridge_alpha),
        "sar_ridge_feature_names": ["SAR_VV_norm", "SAR_VH_norm", "intercept"],
        "sar_ridge_target_bands": list(SAM_BANDS),
        "sar_ridge_weights": weights[:2, :].tolist(),      # (2, 3)
        "sar_ridge_intercept": weights[2, :].tolist(),     # (3,)
    }


def predict_sar_ridge(sar_tensor: torch.Tensor, fitted: Dict[str, Any]) -> torch.Tensor:
    """Predict (3, H, W) optical reflectance in [0, 1] from (2, H, W) normalized SAR."""
    w = torch.tensor(fitted["sar_ridge_weights"], dtype=torch.float32)      # (2, 3)
    b = torch.tensor(fitted["sar_ridge_intercept"], dtype=torch.float32)    # (3,)
    # sar_tensor: (2, H, W) -> einsum 'khw,kc->chw'
    pred = torch.einsum("khw,kc->chw", sar_tensor.float(), w) + b.view(3, 1, 1)
    return pred.clamp(0.0, 1.0)


def evaluate_baselines(
    *,
    manifest_path: Path | str = "data/manifest.csv",
    splits_path: Path | str = "data/splits.json",
    preprocess_config_path: Path | str = DEFAULT_PREPROCESS_CONFIG_PATH,
    pack_dir: Optional[Path | str] = None,
    data_root: Path | str = ".",
    out_dir: Path | str = "results",
    ridge_alpha: float = 1.0,
    bootstrap_resamples: int = 2000,
    bootstrap_seed: int = 42,
    splits_to_eval: Tuple[str, ...] = ("val", "test"),
) -> Dict[str, Any]:
    """Fit baselines on train split and evaluate on val and test splits."""
    manifest_p = resolve_path(manifest_path)
    splits_p = resolve_path(splits_path)
    pre_p = resolve_path(preprocess_config_path)
    pack_p = resolve_path(pack_dir) if pack_dir is not None else None
    root_p = resolve_path(data_root)
    out_p = resolve_path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    # Hard guard: verify zero leakage before evaluating anything
    split_check = verify_splits(splits_json=splits_p, manifest_csv=manifest_p, data_root=root_p)
    if not split_check["ok"]:
        raise RuntimeError(f"Split verification failed prior to baseline eval: {split_check['errors']}")

    preprocess_cfg = load_preprocess_config(pre_p)
    splits = json.loads(splits_p.read_text(encoding="utf-8"))
    run_id = make_run_id("baselines")

    train_ds = SatelliteFusionDataset(
        manifest_csv=manifest_p,
        split_pair_ids=splits["train"],
        data_root=root_p,
        pack_dir=pack_p,
        preprocess_config=preprocess_cfg,
        augment=False,
    )
    print(f"[{run_id}] Fitting train-mean & SAR Ridge (alpha={ridge_alpha}) on {len(train_ds)} train tiles...", flush=True)
    fitted = fit_train_baselines(train_ds, ridge_alpha=ridge_alpha)
    print(f"  Train mean [B3_Green, B4_Red, B8_NIR]: {[round(v, 6) for v in fitted['train_mean_per_band']]}", flush=True)
    print(f"  SAR Ridge weights (VV, VH -> G, R, NIR): {fitted['sar_ridge_weights']}", flush=True)
    print(f"  SAR Ridge intercept: {[round(v, 6) for v in fitted['sar_ridge_intercept']]}", flush=True)

    train_mean_t = torch.tensor(fitted["train_mean_per_band"], dtype=torch.float32).view(3, 1, 1)

    per_tile_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []

    baseline_names = ("cloudy_input_as_is", "train_mean_constant", "sar_ridge_regression")

    for split_name in splits_to_eval:
        ds = SatelliteFusionDataset(
            manifest_csv=manifest_p,
            split_pair_ids=splits[split_name],
            data_root=root_p,
            pack_dir=pack_p,
            preprocess_config=preprocess_cfg,
            augment=False,
        )
        scenes_in_split = split_check["per_split_scenes"][split_name]
        print(f"\nEvaluating {split_name.upper()} split ({len(ds)} tiles, scenes={scenes_in_split})...", flush=True)

        grouped: Dict[str, List[Dict[str, Any]]] = {b: [] for b in baseline_names}

        for i in range(len(ds)):
            sample = ds[i]
            cloudy = sample["cloudy_optical"]   # (3, H, W)
            clear = sample["clear_optical"]     # (3, H, W)
            sar = sample["sar"]                 # (2, H, W)
            cloud_mask = sample["mask"]         # (1, H, W)

            valid_mask = (clear.sum(dim=0, keepdim=True) > 1e-4).float()
            valid_px = float(valid_mask.sum().item())
            cloud_valid_px = float(((cloud_mask > 0.5) & (valid_mask > 0.5)).sum().item())
            cloud_pct = (cloud_valid_px / valid_px * 100.0) if valid_px > 0 else 0.0
            cloud_bin = assign_cloud_bin(cloud_pct)

            preds = {
                "cloudy_input_as_is": cloudy,
                "train_mean_constant": train_mean_t.expand_as(clear),
                "sar_ridge_regression": predict_sar_ridge(sar, fitted),
            }

            tile_metrics: Dict[str, Dict[str, Optional[float]]] = {}
            for b_name, pred_t in preds.items():
                tile_metrics[b_name] = compute_all_metrics_safe(
                    pred_t,
                    clear,
                    cloud_mask=cloud_mask,
                    nodata_mask=valid_mask,
                    data_range=DATA_RANGE,
                )

            ref_mse_full = tile_metrics["train_mean_constant"]["mse_full"]
            ref_mse_cloud = tile_metrics["train_mean_constant"]["mse_cloud"]

            for b_name in baseline_names:
                m = tile_metrics[b_name]
                skill_f = (
                    (1.0 - m["mse_full"] / ref_mse_full)
                    if (m["mse_full"] is not None and ref_mse_full is not None and ref_mse_full > 1e-12)
                    else None
                )
                skill_c = (
                    (1.0 - m["mse_cloud"] / ref_mse_cloud)
                    if (m["mse_cloud"] is not None and ref_mse_cloud is not None and ref_mse_cloud > 1e-12)
                    else None
                )
                rec = dict(m)
                rec["cloud_bin"] = cloud_bin
                rec["skill_full"] = skill_f
                rec["skill_cloud"] = skill_c
                grouped[b_name].append(rec)

                row = {
                    "run_id": run_id,
                    "split": split_name,
                    "scene_id": sample["scene_id"],
                    "patch_id": sample["patch_id"],
                    "pair_id": sample["pair_id"],
                    "baseline": b_name,
                    "cloud_pct": round(cloud_pct, 4),
                    "cloud_bin": cloud_bin,
                }
                for mk in METRIC_KEYS:
                    row[mk] = "" if m[mk] is None else f"{m[mk]:.6f}"
                row["skill_full"] = "" if skill_f is None else f"{skill_f:.6f}"
                row["skill_cloud"] = "" if skill_c is None else f"{skill_c:.6f}"
                per_tile_rows.append(row)

            if (i + 1) % 100 == 0 or (i + 1) == len(ds):
                print(f"  {split_name}: {i + 1}/{len(ds)} tiles done", flush=True)

        # Aggregate mean + bootstrap 95% CI + skill score per baseline and per cloud bin
        ci_note = SINGLE_SCENE_CI_NOTE if len(scenes_in_split) == 1 else "Multi-scene tile-level bootstrap 95% CI."
        bin_slices: List[Tuple[str, List[int]]] = [("all", list(range(len(ds))))]
        for b_label in CLOUD_COVERAGE_BINS:
            idxs = [idx for idx, rec in enumerate(grouped["train_mean_constant"]) if rec["cloud_bin"] == b_label]
            bin_slices.append((b_label, idxs))

        for bin_label, idxs in bin_slices:
            ref_recs = [grouped["train_mean_constant"][idx] for idx in idxs]
            ref_mse_f_list = [r["mse_full"] for r in ref_recs]
            ref_mse_c_list = [r["mse_cloud"] for r in ref_recs]

            for b_name in baseline_names:
                b_recs = [grouped[b_name][idx] for idx in idxs]
                srow: Dict[str, Any] = {
                    "run_id": run_id,
                    "split": split_name,
                    "cloud_bin": bin_label,
                    "scenes": ",".join(scenes_in_split),
                    "n_tiles": len(idxs),
                    "baseline": b_name,
                    "data_range": DATA_RANGE,
                    "sam_bands": "+".join(SAM_BANDS),
                    "ci_note": ci_note,
                }
                for mk in METRIC_KEYS:
                    stats = bootstrap_ci(
                        [r[mk] for r in b_recs],
                        n_resamples=bootstrap_resamples,
                        ci=0.95,
                        seed=bootstrap_seed,
                    )
                    srow[f"{mk}_mean"] = "" if stats["mean"] is None else f"{stats['mean']:.6f}"
                    srow[f"{mk}_ci95_low"] = "" if stats["ci_low"] is None else f"{stats['ci_low']:.6f}"
                    srow[f"{mk}_ci95_high"] = "" if stats["ci_high"] is None else f"{stats['ci_high']:.6f}"
                    srow[f"{mk}_std"] = "" if stats["std"] is None else f"{stats['std']:.6f}"
                    srow[f"{mk}_n_valid"] = stats["n_valid"]

                sk_f = compute_skill_score_bootstrap(
                    [r["mse_full"] for r in b_recs],
                    ref_mse_f_list,
                    n_resamples=bootstrap_resamples,
                    ci=0.95,
                    seed=bootstrap_seed,
                )
                sk_c = compute_skill_score_bootstrap(
                    [r["mse_cloud"] for r in b_recs],
                    ref_mse_c_list,
                    n_resamples=bootstrap_resamples,
                    ci=0.95,
                    seed=bootstrap_seed,
                )
                for reg_label, sk in (("full", sk_f), ("cloud", sk_c)):
                    srow[f"skill_{reg_label}"] = "" if sk["skill"] is None else f"{sk['skill']:.6f}"
                    srow[f"skill_{reg_label}_ci95_low"] = "" if sk["ci_low"] is None else f"{sk['ci_low']:.6f}"
                    srow[f"skill_{reg_label}_ci95_high"] = "" if sk["ci_high"] is None else f"{sk['ci_high']:.6f}"
                summary_rows.append(srow)

    # Write results/baselines_per_tile.csv
    per_tile_csv = out_p / "baselines_per_tile.csv"
    per_tile_fields = (
        ["run_id", "split", "scene_id", "patch_id", "pair_id", "baseline", "cloud_pct", "cloud_bin"]
        + METRIC_KEYS
        + ["skill_full", "skill_cloud"]
    )
    with open(per_tile_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=per_tile_fields)
        w.writeheader()
        w.writerows(per_tile_rows)

    # Write results/baselines.csv
    summary_csv = out_p / "baselines.csv"
    summary_fields = ["run_id", "split", "cloud_bin", "scenes", "n_tiles", "baseline", "data_range", "sam_bands", "ci_note"]
    for mk in METRIC_KEYS:
        summary_fields.extend([f"{mk}_mean", f"{mk}_ci95_low", f"{mk}_ci95_high", f"{mk}_std", f"{mk}_n_valid"])
    for reg_label in ("full", "cloud"):
        summary_fields.extend([f"skill_{reg_label}", f"skill_{reg_label}_ci95_low", f"skill_{reg_label}_ci95_high"])
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=summary_fields)
        w.writeheader()
        w.writerows(summary_rows)

    # Write standardized run_meta.json alongside results/baselines*.csv
    run_meta_path = out_p / "run_meta.json"
    run_meta = write_run_metadata(
        run_meta_path,
        run_id=run_id,
        config={
            "script": "scripts/eval_baselines.py",
            "splits_evaluated": list(splits_to_eval),
            "baselines": list(baseline_names),
            "data_range": DATA_RANGE,
            "sam_bands": list(SAM_BANDS),
            "bootstrap_resamples": bootstrap_resamples,
            "bootstrap_seed": bootstrap_seed,
            "evaluation_mode": "raw_baseline_prediction_full_and_cloud_region",
            "ci_caveat": SINGLE_SCENE_CI_NOTE,
            "fitted_on_train_only": fitted,
        },
        preprocess_config_path=pre_p,
        splits_path=splits_p,
        manifest_path=manifest_p,
        extra={
            "outputs": {
                "baselines_csv": str(summary_csv),
                "baselines_per_tile_csv": str(per_tile_csv),
            },
            "split_counts": split_check["split_counts"],
            "per_scene_counts": split_check["per_scene_counts"],
        },
    )

    # Print formatted summary table (overall "all" bin + skill score)
    print("\n" + "=" * 140)
    print("C-THRU PHASE 3/4 BASELINE RESULTS (MEAN [95% TILE BOOTSTRAP CI] — DATA RANGE = 1.0, SAM ON 3 BANDS G/R/NIR)")
    print("NOTE: Val (Scene 108) and Test (Scene 112) each have 1 scene; tiles are correlated, so CI understates cross-scene uncertainty.")
    print("=" * 140)
    for split_name in splits_to_eval:
        print(f"\n--- {split_name.upper()} SPLIT (scenes={split_check['per_split_scenes'][split_name]}, n_tiles={split_check['split_counts'][split_name]}) ---")
        print(f"{'Baseline':<22} {'Reg':<5} {'PSNR (dB)':<20} {'SSIM':<20} {'MAE':<20} {'RMSE':<20} {'SAM (rad)':<20} {'Skill vs TrainMean':<22}")
        print("-" * 150)
        for row in [r for r in summary_rows if r["split"] == split_name and r["cloud_bin"] == "all"]:
            for reg in ("full", "cloud"):
                def _fmt(m: str, dec: int = 4) -> str:
                    mu = float(row[f"{m}_{reg}_mean"])
                    lo = float(row[f"{m}_{reg}_ci95_low"])
                    hi = float(row[f"{m}_{reg}_ci95_high"])
                    return f"{mu:.{dec}f} [{lo:.{dec}f},{hi:.{dec}f}]"
                sk_s = f"{float(row[f'skill_{reg}']):.4f} [{float(row[f'skill_{reg}_ci95_low']):.4f},{float(row[f'skill_{reg}_ci95_high']):.4f}]"
                print(
                    f"{row['baseline']:<22} {reg:<5} "
                    f"{_fmt('psnr', 2):<20} {_fmt('ssim', 4):<20} "
                    f"{_fmt('mae', 4):<20} {_fmt('rmse', 4):<20} {_fmt('sam', 4):<20} {sk_s:<22}"
                )
    print("\nWrote:", summary_csv)
    print("Wrote:", per_tile_csv)
    print("Wrote:", run_meta_path)
    return {"run_id": run_id, "summary_rows": summary_rows, "run_meta": run_meta}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Phase 3 baselines on val and test splits.")
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument("--splits", type=Path, default=Path("data/splits.json"))
    parser.add_argument("--preprocess-config", type=Path, default=Path(DEFAULT_PREPROCESS_CONFIG_PATH))
    parser.add_argument("--pack-dir", type=Path, default=None)
    parser.add_argument("--data-root", type=Path, default=Path("."))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--ridge-alpha", type=float, default=1.0)
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    args = parser.parse_args()

    evaluate_baselines(
        manifest_path=args.manifest,
        splits_path=args.splits,
        preprocess_config_path=args.preprocess_config,
        pack_dir=args.pack_dir,
        data_root=args.data_root,
        out_dir=args.out_dir,
        ridge_alpha=args.ridge_alpha,
        bootstrap_resamples=args.bootstrap_resamples,
        bootstrap_seed=args.bootstrap_seed,
    )


if __name__ == "__main__":
    main()
