#!/usr/bin/env python
"""Paper-grade evaluation suite for C-THRU (Phase A4).

Evaluates deterministic baselines (cloudy_input_as_is, train_mean_constant, sar_ridge_regression)
plus any reportable Phase 4/5 trained runs under experiments/phase4_unet and experiments/phase5_cgan
(excluding *_quicktest runs and legacy smoke runs).

Computes strictly from real tiles (VAL Scene 108 by default; refuses TEST Scene 112 without --final-test):
  1. Cloud-region metrics (primary) and Full-patch metrics (reference):
     SSIM, PSNR, RMSE, MAE, SAM, ERGAS, per-band MAE (B3_Green, B4_Red, B8_NIR), NDVI error.
  2. Breakdown by paper cloud-cover bins: low (<20%), medium (20-50%), high (>50%).
  3. Hallucination metric: fraction of cloud-mask pixels whose cross-band MAE > tau,
     where tau is calibrated strictly on VAL clear-pixel cross-date error (95th percentile),
     with paired bootstrap 95% CI for percentage reduction vs baselines.
  4. Statistics: tile-level bootstrap 95% CIs (multiprocessing), multi-seed mean +/- std,
     and paired significance tests (Wilcoxon signed-rank + paired bootstrap).
  5. Heuristic cloud-shadow mask evaluation (separate shadow-region metrics) AND empirical
     validation on VAL (true darkening precision & NIR shift) so we state plainly whether
     the shadow mask is validated.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from cthru.data.dataset import SatelliteFusionDataset
from cthru.data.preprocess import DEFAULT_PREPROCESS_CONFIG_PATH, load_preprocess_config
from cthru.data.shadow import detect_heuristic_cloud_shadow, validate_shadow_mask_against_clear
from cthru.data.splits import verify_splits
from cthru.models.unet import SARConditionedUNet
from cthru.paths import resolve_path
from cthru.utils.metrics import (
    DATA_RANGE,
    PAPER_CLOUD_BINS,
    assign_paper_cloud_bin,
    bootstrap_ci,
    compute_all_metrics_safe,
    compute_ergas,
    compute_hallucination_rate,
    compute_ndvi_error,
    compute_per_band_mae,
)
from cthru.utils.stats import paired_significance_tests


PAPER_METRIC_KEYS = [
    "psnr_cloud", "ssim_cloud", "rmse_cloud", "mae_cloud", "sam_cloud",
    "ergas_cloud", "mae_green_cloud", "mae_red_cloud", "mae_nir_cloud", "ndvi_err_cloud",
    "hallucination_rate",
    "psnr_full", "ssim_full", "rmse_full", "mae_full", "sam_full",
    "ergas_full", "ndvi_err_full",
    "psnr_shadow", "ssim_shadow", "rmse_shadow", "mae_shadow", "sam_shadow", "ndvi_err_shadow",
]


def _load_fitted_baselines(run_meta_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load exact train-fitted mean and SAR-ridge weights from results/run_meta.json."""
    obj = json.loads(run_meta_path.read_text(encoding="utf-8"))
    fit = obj["config"]["fitted_on_train_only"]
    train_mean = np.array(fit["train_mean_per_band"], dtype=np.float32)  # (3,)
    ridge_w = np.array(fit["sar_ridge_weights"], dtype=np.float32)       # (2, 3)
    ridge_b = np.array(fit["sar_ridge_intercept"], dtype=np.float32)     # (3,)
    return train_mean, ridge_w, ridge_b


def _compute_tile_record(
    pred: np.ndarray,
    clear: np.ndarray,
    cloud_mask: np.ndarray,
    shadow_mask: np.ndarray,
    valid_mask: np.ndarray,
    *,
    tau: float,
    pair_id: str,
    cloud_pct: float,
) -> Dict[str, Any]:
    """Compute all paper-grade metrics for one tile across cloud, full, and shadow regions."""
    pred_t = torch.from_numpy(pred).float()
    clear_t = torch.from_numpy(clear).float()
    cmask_t = torch.from_numpy(cloud_mask).float()
    nodata_t = torch.from_numpy((valid_mask <= 0.5).astype(np.float32)).unsqueeze(0)

    base = compute_all_metrics_safe(pred_t, clear_t, cmask_t, nodata_mask=nodata_t, data_range=DATA_RANGE)
    c_sel = (cloud_mask[0] > 0.5) & (valid_mask > 0.5)
    f_sel = valid_mask > 0.5
    s_sel = (shadow_mask[0] > 0.5) & (valid_mask > 0.5)

    mg_c, mr_c, mn_c = compute_per_band_mae(pred, clear, c_sel)
    erg_c = compute_ergas(pred, clear, c_sel)
    ndvi_c = compute_ndvi_error(pred, clear, c_sel)
    hall = compute_hallucination_rate(pred, clear, cloud_mask, tau=tau, valid_mask=valid_mask)

    erg_f = compute_ergas(pred, clear, f_sel)
    ndvi_f = compute_ndvi_error(pred, clear, f_sel)

    # Separate shadow-region metrics
    if np.any(s_sel):
        smask_t = torch.from_numpy(shadow_mask).float()
        sh_m = compute_all_metrics_safe(pred_t, clear_t, smask_t, nodata_mask=nodata_t, data_range=DATA_RANGE)
        ndvi_s = compute_ndvi_error(pred, clear, s_sel)
        psnr_s, ssim_s = sh_m["psnr_cloud"], sh_m["ssim_cloud"]
        rmse_s, mae_s, sam_s = sh_m["rmse_cloud"], sh_m["mae_cloud"], sh_m["sam_cloud"]
    else:
        psnr_s = ssim_s = rmse_s = mae_s = sam_s = ndvi_s = None

    return {
        "pair_id": pair_id,
        "cloud_pct": round(float(cloud_pct), 4),
        "paper_bin": assign_paper_cloud_bin(cloud_pct),
        "psnr_cloud": base["psnr_cloud"],
        "ssim_cloud": base["ssim_cloud"],
        "rmse_cloud": base["rmse_cloud"],
        "mae_cloud": base["mae_cloud"],
        "sam_cloud": base["sam_cloud"],
        "ergas_cloud": erg_c,
        "mae_green_cloud": mg_c,
        "mae_red_cloud": mr_c,
        "mae_nir_cloud": mn_c,
        "ndvi_err_cloud": ndvi_c,
        "hallucination_rate": hall,
        "psnr_full": base["psnr_full"],
        "ssim_full": base["ssim_full"],
        "rmse_full": base["rmse_full"],
        "mae_full": base["mae_full"],
        "sam_full": base["sam_full"],
        "ergas_full": erg_f,
        "ndvi_err_full": ndvi_f,
        "psnr_shadow": psnr_s,
        "ssim_shadow": ssim_s,
        "rmse_shadow": rmse_s,
        "mae_shadow": mae_s,
        "sam_shadow": sam_s,
        "ndvi_err_shadow": ndvi_s,
    }


def _discover_reportable_runs(run_dirs: Optional[List[Path]] = None) -> List[Path]:
    """Find reportable Phase 4/5 run folders (excluding *_quicktest)."""
    if run_dirs:
        return [resolve_path(p) for p in run_dirs if (resolve_path(p) / "checkpoints" / "best.pth").exists()]
    found: List[Path] = []
    for root_rel in ("experiments/phase4_unet", "experiments/phase5_cgan"):
        root = resolve_path(root_rel)
        if not root.exists():
            continue
        for run_p in sorted(root.iterdir()):
            if not run_p.is_dir():
                continue
            if "quicktest" in run_p.name.lower():
                continue
            if not (run_p / "checkpoints" / "best.pth").exists():
                continue
            meta_p = run_p / "run_meta.json"
            if meta_p.exists():
                try:
                    m = json.loads(meta_p.read_text(encoding="utf-8"))
                    if m.get("config", {}).get("reportable") is False or m.get("config", {}).get("quick_test"):
                        continue
                except Exception:
                    pass
            found.append(run_p)
    return found


def _load_model_ckpt(ckpt_p: Path, expected_pre_sha: str, device: torch.device) -> Tuple[SARConditionedUNet, Dict[str, Any]]:
    ckpt = torch.load(ckpt_p, map_location=device, weights_only=False)
    if ckpt.get("preprocess_config_sha256") != expected_pre_sha:
        raise ValueError(
            f"Preprocess SHA mismatch in {ckpt_p}: {ckpt.get('preprocess_config_sha256')} != {expected_pre_sha}"
        )
    model = SARConditionedUNet(
        in_channels=int(ckpt["in_channels"]),
        out_channels=int(ckpt.get("out_channels", 3)),
        base_channels=int(ckpt.get("base_channels", 64)),
        depth=int(ckpt.get("depth", 4)),
        dropout=float(ckpt.get("dropout", 0.2)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


def _hallucination_reduction_ci(
    model_rates: List[Optional[float]],
    base_rates: List[Optional[float]],
    *,
    n_resamples: int = 2000,
    seed: int = 42,
) -> Dict[str, Optional[float]]:
    """Compute percentage reduction 100 * (1 - mean(model) / mean(base)) with paired bootstrap 95% CI."""
    pairs = [
        (float(m), float(b))
        for m, b in zip(model_rates, base_rates)
        if m is not None and b is not None and math.isfinite(float(m)) and math.isfinite(float(b))
    ]
    n = len(pairs)
    if n == 0:
        return {"pct_reduction": None, "ci95_low": None, "ci95_high": None, "n_pairs": 0}
    m_arr = np.array([p[0] for p in pairs], dtype=np.float64)
    b_arr = np.array([p[1] for p in pairs], dtype=np.float64)
    b_mean = float(np.mean(b_arr))
    if b_mean <= 1e-12:
        return {"pct_reduction": None, "ci95_low": None, "ci95_high": None, "n_pairs": n}
    red = 100.0 * (1.0 - float(np.mean(m_arr)) / b_mean)
    if n == 1:
        return {"pct_reduction": red, "ci95_low": red, "ci95_high": red, "n_pairs": 1}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    bm = m_arr[idx].mean(axis=1)
    bb = b_arr[idx].mean(axis=1)
    ok = bb > 1e-12
    if not np.any(ok):
        return {"pct_reduction": red, "ci95_low": None, "ci95_high": None, "n_pairs": n}
    boot_red = 100.0 * (1.0 - bm[ok] / bb[ok])
    return {
        "pct_reduction": float(red),
        "ci95_low": float(np.quantile(boot_red, 0.025)),
        "ci95_high": float(np.quantile(boot_red, 0.975)),
        "n_pairs": n,
    }


def evaluate_paper_suite(
    *,
    split_name: str = "val",
    final_test: bool = False,
    pack_dir: Optional[Path | str] = "data/processed/colab_pack",
    manifest_path: Path | str = "data/manifest.csv",
    splits_path: Path | str = "data/splits.json",
    preprocess_config_path: Path | str = DEFAULT_PREPROCESS_CONFIG_PATH,
    run_meta_path: Path | str = "results/run_meta.json",
    run_dirs: Optional[List[Path]] = None,
    out_dir: Path | str = "results",
    bootstrap_resamples: int = 2000,
    bootstrap_workers: int = 1,
    max_tiles: Optional[int] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run full A4 paper-grade evaluation on VAL (or TEST with --final-test)."""
    if split_name == "test" and not final_test:
        raise PermissionError("Refusing to run paper evaluation on TEST Scene 112 without --final-test.")

    out_p = resolve_path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    man_p = resolve_path(manifest_path)
    sp_p = resolve_path(splits_path)
    pre_p = resolve_path(preprocess_config_path)
    pack_p = resolve_path(pack_dir) if pack_dir is not None and resolve_path(pack_dir).exists() else None

    split_check = verify_splits(splits_json=sp_p, manifest_csv=man_p, data_root=resolve_path("."))
    if not split_check["ok"]:
        raise RuntimeError(f"Split verification failed: {split_check['errors']}")

    pre_cfg = load_preprocess_config(pre_p)
    splits = json.loads(sp_p.read_text(encoding="utf-8"))
    pair_ids = splits[split_name][:max_tiles] if max_tiles else splits[split_name]

    ds = SatelliteFusionDataset(
        manifest_csv=man_p,
        split_pair_ids=pair_ids,
        data_root=resolve_path("."),
        pack_dir=pack_p,
        preprocess_config=pre_cfg,
        augment=False,
        crop_size=None,
    )

    train_mean, ridge_w, ridge_b = _load_fitted_baselines(resolve_path(run_meta_path))

    # Step 1: Calibrate hallucination threshold tau strictly on VAL clear pixels (or load saved VAL tau for TEST)
    tau_json_p = out_p / "hallucination_tau_val.json"
    if split_name == "val":
        clear_err_samples: List[np.ndarray] = []
        shadow_val_rows: List[Dict[str, Any]] = []
        cached_samples: List[Dict[str, Any]] = []

        for i in range(len(ds)):
            s = ds[i]
            cloudy = s["cloudy_optical"].numpy().astype(np.float32)  # (3, H, W)
            clear = s["clear_optical"].numpy().astype(np.float32)    # (3, H, W)
            mask = s["mask"].numpy().astype(np.float32)              # (1, H, W)
            sar = s["x"][4:6].numpy().astype(np.float32)             # (2, H, W)
            valid = ((np.any(clear > 1e-4, axis=0)) & (np.any(cloudy > 1e-4, axis=0))).astype(np.float32)
            clear_valid = (mask[0] <= 0.5) & (valid > 0.5)
            if np.any(clear_valid):
                px_mae = np.mean(np.abs(cloudy - clear), axis=0)
                clear_err_samples.append(px_mae[clear_valid].astype(np.float32))

            sh_mask, sh_info = detect_heuristic_cloud_shadow(cloudy, mask, valid_mask=valid)
            sh_val = validate_shadow_mask_against_clear(cloudy, clear, sh_mask, mask)
            sh_val["pair_id"] = str(s["pair_id"])
            sh_val["shadow_pct_valid"] = sh_info["shadow_pct_valid"]
            shadow_val_rows.append(sh_val)

            cloud_pct = 100.0 * float(np.sum((mask[0] > 0.5) & (valid > 0.5))) / max(1.0, float(np.sum(valid > 0.5)))
            cached_samples.append({
                "pair_id": str(s["pair_id"]),
                "x": s["x"],
                "cloudy": cloudy,
                "clear": clear,
                "mask": mask,
                "sar": sar,
                "valid": valid,
                "shadow_mask": sh_mask,
                "cloud_pct": cloud_pct,
            })

        all_clear_err = np.concatenate(clear_err_samples).astype(np.float64)
        tau = float(np.quantile(all_clear_err, 0.95))
        tau_info = {
            "tau": round(tau, 6),
            "calibration_split": "val",
            "calibration_scene": "108",
            "n_tiles": len(ds),
            "n_clear_pixels": int(all_clear_err.size),
            "quantile": 0.95,
            "clear_pixel_mae_median": round(float(np.median(all_clear_err)), 6),
            "clear_pixel_mae_mean": round(float(np.mean(all_clear_err)), 6),
            "method": (
                "95th percentile of cross-band mean absolute reflectance difference mean_c(|cloudy - clear|) "
                "over valid clear (non-cloud) pixels on VAL Scene 108. Any cloud-region pixel whose reconstruction "
                "MAE exceeds tau lies above 95% of natural cross-date radiometric variation on clear surfaces."
            ),
        }
        tau_json_p.write_text(json.dumps(tau_info, indent=2), encoding="utf-8")

        # Aggregate shadow validation honestly
        precs = [r["true_darkening_precision_nir"] for r in shadow_val_rows if r["true_darkening_precision_nir"] is not None]
        sh_shifts = [r["mean_nir_shift_shadow"] for r in shadow_val_rows if r["mean_nir_shift_shadow"] is not None]
        cl_shifts = [r["mean_nir_shift_clear"] for r in shadow_val_rows if r["mean_nir_shift_clear"] is not None]
        tiles_with_shadow = sum(1 for r in shadow_val_rows if r["n_shadow_px"] > 0)
        mean_prec = float(np.mean(precs)) if precs else 0.0
        mean_sh_shift = float(np.mean(sh_shifts)) if sh_shifts else 0.0
        mean_cl_shift = float(np.mean(cl_shifts)) if cl_shifts else 0.0
        validated = bool(mean_prec >= 0.60 and mean_sh_shift <= -0.03)
        shadow_report = {
            "split": "val",
            "scene": "108",
            "n_tiles": len(ds),
            "tiles_with_detected_shadow": tiles_with_shadow,
            "mean_shadow_pct_valid": round(float(np.mean([r["shadow_pct_valid"] for r in shadow_val_rows])), 4),
            "darkening_delta_nir": 0.03,
            "mean_true_darkening_precision_nir": round(mean_prec, 4),
            "mean_nir_shift_detected_shadow": round(mean_sh_shift, 5),
            "mean_nir_shift_nonshadow_clear": round(mean_cl_shift, 5),
            "validation_criterion": "mean_true_darkening_precision_nir >= 0.60 AND mean_nir_shift_detected_shadow <= -0.03",
            "shadow_mask_validated": validated,
            "recommendation": (
                "Heuristic shadow mask passed darkening validation on VAL Scene 108."
                if validated
                else "Heuristic shadow mask COULD NOT BE VALIDATED on SEN12MS-CR winter tiles "
                     "(no solar azimuth/zenith metadata and winter dark surfaces/water cause false positives). "
                     "Recommend DROPPING 'Cloud-Shadow' from the paper title and reporting shadow-region analysis as an unvalidated limitation."
            ),
        }
        (out_p / "shadow_validation_val.json").write_text(json.dumps(shadow_report, indent=2), encoding="utf-8")
    else:
        if not tau_json_p.exists():
            raise RuntimeError("Run eval_paper_metrics.py on --split val first to calibrate hallucination tau on VAL.")
        tau_info = json.loads(tau_json_p.read_text(encoding="utf-8"))
        tau = float(tau_info["tau"])
        shadow_report = json.loads((out_p / "shadow_validation_val.json").read_text(encoding="utf-8")) if (out_p / "shadow_validation_val.json").exists() else {}
        cached_samples = []
        for i in range(len(ds)):
            s = ds[i]
            cloudy = s["cloudy_optical"].numpy().astype(np.float32)
            clear = s["clear_optical"].numpy().astype(np.float32)
            mask = s["mask"].numpy().astype(np.float32)
            sar = s["x"][4:6].numpy().astype(np.float32)
            valid = ((np.any(clear > 1e-4, axis=0)) & (np.any(cloudy > 1e-4, axis=0))).astype(np.float32)
            sh_mask, _ = detect_heuristic_cloud_shadow(cloudy, mask, valid_mask=valid)
            cloud_pct = 100.0 * float(np.sum((mask[0] > 0.5) & (valid > 0.5))) / max(1.0, float(np.sum(valid > 0.5)))
            cached_samples.append({
                "pair_id": str(s["pair_id"]),
                "x": s["x"],
                "cloudy": cloudy,
                "clear": clear,
                "mask": mask,
                "sar": sar,
                "valid": valid,
                "shadow_mask": sh_mask,
                "cloud_pct": cloud_pct,
            })

    # Step 2: Evaluate 3 deterministic baselines + any reportable trained runs
    per_model_tiles: Dict[str, List[Dict[str, Any]]] = {
        "cloudy_input_as_is": [],
        "train_mean_constant": [],
        "sar_ridge_regression": [],
    }
    model_meta: Dict[str, Dict[str, Any]] = {
        "cloudy_input_as_is": {"group": "cloudy_input_as_is", "kind": "baseline", "seed": None},
        "train_mean_constant": {"group": "train_mean_constant", "kind": "baseline", "seed": None},
        "sar_ridge_regression": {"group": "sar_ridge_regression", "kind": "baseline", "seed": None},
    }

    for cs in cached_samples:
        cloudy = cs["cloudy"]
        clear = cs["clear"]
        mask = cs["mask"]
        sar = cs["sar"]
        valid = cs["valid"]
        sh_mask = cs["shadow_mask"]
        pid = cs["pair_id"]
        cpct = cs["cloud_pct"]

        # 1. Cloudy input as-is
        per_model_tiles["cloudy_input_as_is"].append(
            _compute_tile_record(cloudy, clear, mask, sh_mask, valid, tau=tau, pair_id=pid, cloud_pct=cpct)
        )
        # 2. Train-mean constant (composited cleanly on cloud mask for fair comparison)
        tm_pred = np.broadcast_to(train_mean[:, None, None], cloudy.shape).copy()
        tm_comp = np.where(mask > 0.5, tm_pred, cloudy).astype(np.float32)
        per_model_tiles["train_mean_constant"].append(
            _compute_tile_record(tm_comp, clear, mask, sh_mask, valid, tau=tau, pair_id=pid, cloud_pct=cpct)
        )
        # 3. SAR-ridge regression (composited on cloud mask)
        # sar: (2, H, W), ridge_w: (2, 3), ridge_b: (3,)
        ridge_pred = np.tensordot(ridge_w, sar, axes=([0], [0])) + ridge_b[:, None, None]
        ridge_pred = np.clip(ridge_pred, 0.0, 1.0).astype(np.float32)
        ridge_comp = np.where(mask > 0.5, ridge_pred, cloudy).astype(np.float32)
        per_model_tiles["sar_ridge_regression"].append(
            _compute_tile_record(ridge_comp, clear, mask, sh_mask, valid, tau=tau, pair_id=pid, cloud_pct=cpct)
        )

    # Evaluate reportable trained models if present
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    discovered_runs = _discover_reportable_runs(run_dirs)
    for run_p in discovered_runs:
        ckpt_p = run_p / "checkpoints" / "best.pth"
        model, ckpt = _load_model_ckpt(ckpt_p, pre_cfg.config_sha256, device)
        run_id = str(ckpt.get("run_id", run_p.name))
        exp_group = str(ckpt.get("experiment_name", run_id))
        use_sar = bool(ckpt.get("use_sar", True))
        per_model_tiles[run_id] = []
        model_meta[run_id] = {
            "group": exp_group,
            "kind": "model",
            "seed": ckpt.get("seed"),
            "architecture": ckpt.get("architecture"),
            "training_status": ckpt.get("training_status", ""),
            "checkpoint_path": str(ckpt_p),
        }
        with torch.no_grad():
            for cs in cached_samples:
                x_full = cs["x"]
                x_in = (x_full if use_sar else x_full[0:4]).unsqueeze(0).to(device)
                pred = model(x_in).squeeze(0).detach().cpu().clamp(0.0, 1.0).numpy().astype(np.float32)
                comp = np.where(cs["mask"] > 0.5, pred, cs["cloudy"]).astype(np.float32)
                per_model_tiles[run_id].append(
                    _compute_tile_record(
                        comp, cs["clear"], cs["mask"], cs["shadow_mask"], cs["valid"],
                        tau=tau, pair_id=cs["pair_id"], cloud_pct=cs["cloud_pct"],
                    )
                )

    # Step 3: Aggregate per-model overall & per-paper-bin (<20, 20-50, >50) with bootstrap 95% CIs
    summary_rows: List[Dict[str, Any]] = []
    cloudy_hall = [r["hallucination_rate"] for r in per_model_tiles["cloudy_input_as_is"]]
    mean_hall = [r["hallucination_rate"] for r in per_model_tiles["train_mean_constant"]]

    for m_name, tile_recs in per_model_tiles.items():
        for bin_label in ("all", *PAPER_CLOUD_BINS):
            sub = tile_recs if bin_label == "all" else [r for r in tile_recs if r["paper_bin"] == bin_label]
            row: Dict[str, Any] = {
                "model": m_name,
                "group": model_meta[m_name]["group"],
                "kind": model_meta[m_name]["kind"],
                "seed": model_meta[m_name].get("seed"),
                "split": split_name,
                "cloud_bin": bin_label,
                "n_tiles": len(sub),
                "tau": tau,
            }
            for mk in PAPER_METRIC_KEYS:
                st = bootstrap_ci(
                    [r[mk] for r in sub],
                    n_resamples=bootstrap_resamples,
                    ci=0.95,
                    seed=seed,
                    n_workers=bootstrap_workers,
                )
                row[f"{mk}_mean"] = st["mean"]
                row[f"{mk}_ci95_low"] = st["ci_low"]
                row[f"{mk}_ci95_high"] = st["ci_high"]
                row[f"{mk}_std"] = st["std"]
                row[f"{mk}_n_valid"] = st["n_valid"]

            if bin_label == "all":
                m_hall = [r["hallucination_rate"] for r in tile_recs]
                red_vs_cloudy = _hallucination_reduction_ci(m_hall, cloudy_hall, n_resamples=bootstrap_resamples, seed=seed)
                red_vs_mean = _hallucination_reduction_ci(m_hall, mean_hall, n_resamples=bootstrap_resamples, seed=seed)
                row["hallucination_reduction_vs_cloudy_pct"] = red_vs_cloudy["pct_reduction"]
                row["hallucination_reduction_vs_cloudy_ci95_low"] = red_vs_cloudy["ci95_low"]
                row["hallucination_reduction_vs_cloudy_ci95_high"] = red_vs_cloudy["ci95_high"]
                row["hallucination_reduction_vs_train_mean_pct"] = red_vs_mean["pct_reduction"]
                row["hallucination_reduction_vs_train_mean_ci95_low"] = red_vs_mean["ci95_low"]
                row["hallucination_reduction_vs_train_mean_ci95_high"] = red_vs_mean["ci95_high"]
            summary_rows.append(row)

    # Step 4: Multi-seed aggregation (mean +/- std over seeds) per experiment group
    group_summaries: Dict[str, Any] = {}
    groups = sorted(set(model_meta[m]["group"] for m in per_model_tiles))
    for grp in groups:
        grp_all_rows = [r for r in summary_rows if r["group"] == grp and r["cloud_bin"] == "all"]
        g_entry: Dict[str, Any] = {"n_seeds": len(grp_all_rows), "runs": [r["model"] for r in grp_all_rows]}
        for mk in ("psnr_cloud", "ssim_cloud", "rmse_cloud", "mae_cloud", "sam_cloud", "ergas_cloud", "ndvi_err_cloud", "hallucination_rate"):
            vals = [float(r[f"{mk}_mean"]) for r in grp_all_rows if r.get(f"{mk}_mean") is not None]
            g_entry[f"{mk}_seed_mean"] = float(np.mean(vals)) if vals else None
            g_entry[f"{mk}_seed_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else (0.0 if len(vals) == 1 else None)
        group_summaries[grp] = g_entry

    # Step 5: Paired significance tests across tiles (Wilcoxon signed-rank + paired bootstrap)
    paired_tests: List[Dict[str, Any]] = []
    # Build group-level per-tile averages across seeds for clean paired comparisons
    group_per_tile: Dict[str, Dict[str, List[float]]] = {}
    for grp in groups:
        members = [m for m in per_model_tiles if model_meta[m]["group"] == grp]
        if not members:
            continue
        group_per_tile[grp] = {}
        for mk in ("psnr_cloud", "ssim_cloud", "sam_cloud", "rmse_cloud", "ndvi_err_cloud", "hallucination_rate"):
            n_t = len(per_model_tiles[members[0]])
            avg_vals = []
            for ti in range(n_t):
                vs = [per_model_tiles[m][ti][mk] for m in members if per_model_tiles[m][ti][mk] is not None]
                avg_vals.append(float(np.mean(vs)) if vs else float("nan"))
            group_per_tile[grp][mk] = avg_vals

    comparison_pairs = [
        ("sar_ridge_regression", "train_mean_constant"),
        ("unet_sar_opt_mask", "unet_opt_mask"),
        ("cgan_sar_opt_mask", "unet_sar_opt_mask"),
        ("unet_sar_opt_mask", "train_mean_constant"),
        ("cgan_sar_opt_mask", "train_mean_constant"),
    ]
    for grp_a, grp_b in comparison_pairs:
        if grp_a not in group_per_tile or grp_b not in group_per_tile:
            continue
        for mk in ("psnr_cloud", "ssim_cloud", "sam_cloud", "rmse_cloud", "ndvi_err_cloud", "hallucination_rate"):
            sig = paired_significance_tests(
                group_per_tile[grp_a][mk],
                group_per_tile[grp_b][mk],
                n_resamples=bootstrap_resamples,
                seed=seed,
                n_workers=bootstrap_workers,
            )
            paired_tests.append({
                "comparison": f"{grp_a} minus {grp_b}",
                "group_a": grp_a,
                "group_b": grp_b,
                "metric": mk,
                **sig,
            })

    payload = {
        "split": split_name,
        "scenes": split_check["per_split_scenes"][split_name],
        "n_tiles": len(ds),
        "hallucination_tau": tau_info,
        "shadow_validation": shadow_report,
        "models_evaluated": list(per_model_tiles.keys()),
        "summary_rows": summary_rows,
        "group_summaries": group_summaries,
        "paired_significance_tests": paired_tests,
    }

    json_out = out_p / f"paper_metrics_{split_name}.json"
    csv_out = out_p / f"paper_metrics_{split_name}.csv"
    json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Flatten summary_rows into CSV
    all_fields: List[str] = []
    for r in summary_rows:
        for k in r.keys():
            if k not in all_fields:
                all_fields.append(k)
    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=all_fields)
        w.writeheader()
        w.writerows(summary_rows)

    print(f"[A4] Saved {json_out} and {csv_out} ({len(per_model_tiles)} models/baselines, {len(ds)} tiles)")
    print(f"[A4] Hallucination tau (VAL 95th pct clear-px MAE): {tau:.6f}")
    if split_name == "val":
        print(
            f"[A4] Shadow validation (VAL Scene 108): validated={shadow_report['shadow_mask_validated']} | "
            f"darkening_precision={shadow_report['mean_true_darkening_precision_nir']:.4f} | "
            f"mean_nir_shift_shadow={shadow_report['mean_nir_shift_detected_shadow']:.5f} vs "
            f"clear={shadow_report['mean_nir_shift_nonshadow_clear']:.5f}"
        )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run paper-grade evaluation suite (A4).")
    parser.add_argument("--split", type=str, default="val", choices=["val", "test"])
    parser.add_argument("--final-test", action="store_true", default=False)
    parser.add_argument("--pack-dir", type=Path, default=Path("data/processed/colab_pack"))
    parser.add_argument("--run-dirs", type=Path, nargs="*", default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    parser.add_argument("--bootstrap-workers", type=int, default=1)
    parser.add_argument("--max-tiles", type=int, default=None)
    args = parser.parse_args()
    try:
        evaluate_paper_suite(
            split_name=args.split,
            final_test=args.final_test,
            pack_dir=args.pack_dir,
            run_dirs=args.run_dirs,
            out_dir=args.out_dir,
            bootstrap_resamples=args.bootstrap_resamples,
            bootstrap_workers=args.bootstrap_workers,
            max_tiles=args.max_tiles,
        )
    except PermissionError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
