#!/usr/bin/env python
"""Local CPU evaluation script for imported Phase 4 SAR-Conditioned U-Net checkpoints.

Guarantees:
  - Evaluates on VAL split by default; strictly REFUSES test split unless --final-test is passed.
  - Verifies checkpoint preprocess_config_sha256 matches local configs/preprocess.yaml.
  - Reports BOTH raw model output and composited output (clear pixels copied from cloudy input,
    model output only in cloud pixels).
  - Computes exact Phase 3 metrics (PSNR, SSIM, MAE, RMSE, SAM, MSE), cloud-coverage bins
    (10-30, 30-60, 60-95, plus all), and skill score vs train-mean baseline with bootstrap 95% CIs.
  - Writes:
      * results/unet_<run_id>.csv
      * results/unet_<run_id>_per_tile.csv
      * results/unet_<run_id>_paired_vs_baselines.csv
      * results/unet_<run_id>_run_meta.json
      * results/visuals/unet_<run_id>/{best_6_cloud_err.png, worst_6_cloud_err.png} (real tiles only)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from cthru.data.dataset import SatelliteFusionDataset
from cthru.data.preprocess import DEFAULT_PREPROCESS_CONFIG_PATH, load_preprocess_config
from cthru.data.splits import verify_splits
from cthru.models.unet import SARConditionedUNet
from cthru.paths import resolve_path
from cthru.utils.metrics import (
    CLOUD_COVERAGE_BINS,
    DATA_RANGE,
    SAM_BANDS,
    assign_cloud_bin,
    bootstrap_ci,
    compute_all_metrics_safe,
    compute_skill_score_bootstrap,
    paired_diff_bootstrap_ci,
)
from cthru.utils.run_meta import compute_sha256, write_run_metadata

METRIC_KEYS = [
    "psnr_full", "ssim_full", "mae_full", "rmse_full", "sam_full", "mse_full",
    "psnr_cloud", "ssim_cloud", "mae_cloud", "rmse_cloud", "sam_cloud", "mse_cloud",
]

SINGLE_SCENE_CI_NOTE = (
    "Tiles in this split originate from a single geographic scene and are spatially correlated; "
    "tile-level bootstrap 95% CIs capture within-scene variability only and understate true "
    "cross-scene generalization uncertainty."
)


def load_phase4_unet_checkpoint(
    checkpoint_path: Path,
    *,
    expected_preprocess_sha256: Optional[str] = None,
    device: torch.device = torch.device("cpu"),
) -> Tuple[SARConditionedUNet, Dict[str, Any]]:
    """Load SARConditionedUNet (Phase 4 U-Net or Phase 5 cGAN generator-only) and verify provenance metadata."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if not isinstance(ckpt, dict) or ckpt.get("architecture") not in ("SARConditionedUNet", "SARConditionedCGAN"):
        raise ValueError(
            f"Checkpoint {checkpoint_path} is not a Phase 4/5 SARConditionedUNet or SARConditionedCGAN checkpoint."
        )

    if expected_preprocess_sha256 is not None:
        ck_sha = ckpt.get("preprocess_config_sha256")
        if ck_sha != expected_preprocess_sha256:
            raise ValueError(
                f"Checkpoint preprocess_config_sha256 ({ck_sha}) does not match local "
                f"configs/preprocess.yaml ({expected_preprocess_sha256}). Refusing to evaluate."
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


def _save_visual_grid(
    entries: List[Dict[str, Any]],
    out_png: Path,
    title: str,
) -> None:
    """Save 3-column false-colour (NIR/R/G) comparison grid for real tiles."""
    if not entries:
        return
    out_png.parent.mkdir(parents=True, exist_ok=True)
    n = len(entries)
    fig, axes = plt.subplots(n, 3, figsize=(12, 3.6 * n), dpi=130)
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    for idx, item in enumerate(entries):
        cloudy = item["cloudy"]       # (3, H, W): [G, R, NIR]
        comp = item["composited"]     # (3, H, W): [G, R, NIR]
        clear = item["clear"]         # (3, H, W): [G, R, NIR]

        def _fcc(arr: np.ndarray) -> np.ndarray:
            rgb = np.stack([arr[2], arr[1], arr[0]], axis=-1)
            return np.clip(rgb * 2.5, 0.0, 1.0)

        axes[idx, 0].imshow(_fcc(cloudy))
        axes[idx, 0].set_title(
            f"{item['pair_id']} | Cloudy ({item['cloud_pct']:.1f}%)", fontsize=9
        )
        axes[idx, 0].axis("off")

        axes[idx, 1].imshow(_fcc(comp))
        axes[idx, 1].set_title(
            f"Model Composite | Cloud RMSE={item['rmse_cloud']:.4f}, PSNR={item['psnr_cloud']:.2f} dB",
            fontsize=9,
        )
        axes[idx, 1].axis("off")

        axes[idx, 2].imshow(_fcc(clear))
        axes[idx, 2].set_title("Clear Target (NIR/R/G)", fontsize=9)
        axes[idx, 2].axis("off")

    fig.suptitle(title, fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def evaluate_unet_checkpoint(
    checkpoint_path: Path | str,
    *,
    split_name: str = "val",
    final_test: bool = False,
    manifest_path: Path | str = "data/manifest.csv",
    splits_path: Path | str = "data/splits.json",
    preprocess_config_path: Path | str = DEFAULT_PREPROCESS_CONFIG_PATH,
    baselines_per_tile_csv: Path | str = "results/baselines_per_tile.csv",
    pack_dir: Optional[Path | str] = None,
    data_root: Path | str = ".",
    out_dir: Path | str = "results",
    bootstrap_resamples: int = 2000,
    bootstrap_seed: int = 42,
    bootstrap_workers: int = 1,
    save_visuals: bool = True,
    max_tiles: Optional[int] = None,
) -> Dict[str, Any]:
    """Evaluate a Phase 4 U-Net checkpoint on CPU for val (or test with --final-test)."""
    if split_name == "test" and not final_test:
        raise PermissionError(
            "Refusing to evaluate on the held-out 'test' split (Scene 112) without --final-test."
        )
    if split_name not in ("val", "test"):
        raise ValueError(f"split_name must be 'val' or 'test', got {split_name!r}")

    ckpt_p = resolve_path(checkpoint_path)
    man_p = resolve_path(manifest_path)
    sp_p = resolve_path(splits_path)
    pre_p = resolve_path(preprocess_config_path)
    base_tile_p = resolve_path(baselines_per_tile_csv)
    root_p = resolve_path(data_root)
    out_p = resolve_path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    split_check = verify_splits(splits_json=sp_p, manifest_csv=man_p, data_root=root_p)
    if not split_check["ok"]:
        raise RuntimeError(f"Split verification failed: {split_check['errors']}")

    pre_cfg = load_preprocess_config(pre_p)
    device = torch.device("cpu")
    model, ckpt_meta = load_phase4_unet_checkpoint(
        ckpt_p,
        expected_preprocess_sha256=pre_cfg.config_sha256,
        device=device,
    )

    run_id = str(ckpt_meta.get("run_id", ckpt_p.parent.parent.name))
    is_quick_test = (
        bool(ckpt_meta.get("quick_test", False))
        or (ckpt_meta.get("reportable") is False)
        or ("quicktest" in run_id.lower())
        or ("quicktest" in str(ckpt_p).lower())
    )
    # Also check sibling import_verification.json if present
    imp_ver_p = ckpt_p.parent.parent / "import_verification.json"
    if imp_ver_p.exists():
        try:
            imp_ver = json.loads(imp_ver_p.read_text(encoding="utf-8"))
            if imp_ver.get("quick_test") or (imp_ver.get("reportable") is False):
                is_quick_test = True
        except Exception:
            pass
    reportable = not is_quick_test
    architecture = str(ckpt_meta.get("architecture", "SARConditionedUNet"))
    stopped_by_time_cap = bool(ckpt_meta.get("stopped_by_time_cap", False))
    epochs_completed = ckpt_meta.get("epochs_completed", ckpt_meta.get("epoch"))
    training_status = str(
        ckpt_meta.get("training_status")
        or (
            f"time-capped training, {epochs_completed} epochs"
            if stopped_by_time_cap
            else f"completed training, {epochs_completed} epochs"
        )
    )
    # Also check sibling run_meta.json if checkpoint lacked time-cap metadata
    sib_meta_p = ckpt_p.parent.parent / "run_meta.json"
    if sib_meta_p.exists():
        try:
            sm = json.loads(sib_meta_p.read_text(encoding="utf-8"))
            if sm.get("stopped_by_time_cap") or sm.get("config", {}).get("stopped_by_time_cap"):
                stopped_by_time_cap = True
                epochs_completed = sm.get("epochs_completed", sm.get("config", {}).get("epochs_completed", epochs_completed))
                training_status = f"time-capped training, {epochs_completed} epochs"
        except Exception:
            pass

    quicktest_warning = (
        "WARNING: QUICKTEST RUN — NOT REPORTABLE (2-epoch sanity check only; do not cite in paper/UI/tables)."
        if is_quick_test
        else ""
    )
    if is_quick_test:
        print("=" * 88)
        print(quicktest_warning)
        print("=" * 88)
    if stopped_by_time_cap:
        print(f"TRAINING STATUS NOTE: {training_status} (never describe as converged).")

    use_sar = bool(ckpt_meta["use_sar"])
    splits = json.loads(sp_p.read_text(encoding="utf-8"))
    pair_ids = splits[split_name][:max_tiles] if max_tiles else splits[split_name]

    ds = SatelliteFusionDataset(
        manifest_csv=man_p,
        split_pair_ids=pair_ids,
        data_root=root_p,
        pack_dir=resolve_path(pack_dir) if pack_dir else None,
        preprocess_config=pre_cfg,
        augment=False,
        crop_size=None,
    )

    # Load baseline per-tile metrics on identical pair_ids for skill score & paired differences
    base_df = pd.read_csv(base_tile_p) if base_tile_p.exists() else pd.DataFrame()
    train_mean_by_pair: Dict[str, Dict[str, float]] = {}
    sar_ridge_by_pair: Dict[str, Dict[str, float]] = {}
    if not base_df.empty:
        sub_b = base_df[base_df["split"] == split_name]
        for _, r in sub_b[sub_b["baseline"] == "train_mean_constant"].iterrows():
            train_mean_by_pair[str(r["pair_id"])] = {
                mk: float(r[mk]) for mk in METRIC_KEYS if pd.notna(r[mk])
            }
        for _, r in sub_b[sub_b["baseline"] == "sar_ridge_regression"].iterrows():
            sar_ridge_by_pair[str(r["pair_id"])] = {
                mk: float(r[mk]) for mk in METRIC_KEYS if pd.notna(r[mk])
            }

    scenes_in_split = split_check["per_split_scenes"][split_name]
    ci_note = SINGLE_SCENE_CI_NOTE if len(scenes_in_split) == 1 else "Multi-scene tile-level bootstrap 95% CI."
    if stopped_by_time_cap:
        ci_note = f"[{training_status}] {ci_note}"
    if is_quick_test:
        ci_note = f"[QUICKTEST — NOT REPORTABLE] {ci_note}"

    per_tile_rows: List[Dict[str, Any]] = []
    grouped: Dict[str, List[Dict[str, Any]]] = {"raw": [], "composited": []}
    visual_records: List[Dict[str, Any]] = []

    with torch.no_grad():
        for i in range(len(ds)):
            sample = ds[i]
            x_full = sample["x"].unsqueeze(0)  # (1, 6, H, W)
            x_in = x_full if use_sar else x_full[:, 0:4, :, :]
            cloudy = sample["cloudy_optical"]
            clear = sample["clear_optical"]
            mask = sample["mask"]
            pair_id = sample["pair_id"]

            raw_pred = model(x_in.to(device)).squeeze(0).cpu().clamp(0.0, 1.0)
            comp_pred = (mask * raw_pred + (1.0 - mask) * cloudy).clamp(0.0, 1.0)

            valid_mask = (clear.sum(dim=0, keepdim=True) > 1e-4).float()
            valid_px = float(valid_mask.sum().item())
            cloud_valid_px = float(((mask > 0.5) & (valid_mask > 0.5)).sum().item())
            cloud_pct = (cloud_valid_px / valid_px * 100.0) if valid_px > 0 else 0.0
            cloud_bin = assign_cloud_bin(cloud_pct)

            ref_m = train_mean_by_pair.get(pair_id, {})
            ref_mse_f = ref_m.get("mse_full")
            ref_mse_c = ref_m.get("mse_cloud")

            for mode_name, pred_t in (("raw", raw_pred), ("composited", comp_pred)):
                m = compute_all_metrics_safe(
                    pred_t, clear, cloud_mask=mask, nodata_mask=valid_mask, data_range=DATA_RANGE
                )
                skill_f = (
                    (1.0 - m["mse_full"] / ref_mse_f)
                    if (m["mse_full"] is not None and ref_mse_f is not None and ref_mse_f > 1e-12)
                    else None
                )
                skill_c = (
                    (1.0 - m["mse_cloud"] / ref_mse_c)
                    if (m["mse_cloud"] is not None and ref_mse_c is not None and ref_mse_c > 1e-12)
                    else None
                )
                rec = dict(m)
                rec["pair_id"] = pair_id
                rec["cloud_bin"] = cloud_bin
                rec["ref_mse_full"] = ref_mse_f
                rec["ref_mse_cloud"] = ref_mse_c
                grouped[mode_name].append(rec)

                row = {
                    "run_id": run_id,
                    "reportable": reportable,
                    "split": split_name,
                    "scene_id": sample["scene_id"],
                    "patch_id": sample["patch_id"],
                    "pair_id": pair_id,
                    "model_mode": mode_name,
                    "cloud_pct": round(cloud_pct, 4),
                    "cloud_bin": cloud_bin,
                }
                for mk in METRIC_KEYS:
                    row[mk] = "" if m[mk] is None else f"{m[mk]:.6f}"
                row["skill_full"] = "" if skill_f is None else f"{skill_f:.6f}"
                row["skill_cloud"] = "" if skill_c is None else f"{skill_c:.6f}"
                per_tile_rows.append(row)

                if mode_name == "composited" and m["rmse_cloud"] is not None:
                    visual_records.append(
                        {
                            "pair_id": pair_id,
                            "cloud_pct": cloud_pct,
                            "rmse_cloud": m["rmse_cloud"],
                            "psnr_cloud": m["psnr_cloud"] if m["psnr_cloud"] is not None else float("nan"),
                            "cloudy": cloudy.numpy(),
                            "composited": comp_pred.numpy(),
                            "clear": clear.numpy(),
                        }
                    )

    # Aggregate summary rows (all + per cloud bin)
    summary_rows: List[Dict[str, Any]] = []
    for mode_name in ("raw", "composited"):
        recs = grouped[mode_name]
        bin_slices: List[Tuple[str, List[Dict[str, Any]]]] = [("all", recs)]
        for b_label in CLOUD_COVERAGE_BINS:
            bin_slices.append((b_label, [r for r in recs if r["cloud_bin"] == b_label]))

        for bin_label, sub in bin_slices:
            srow: Dict[str, Any] = {
                "run_id": run_id,
                "architecture": architecture,
                "reportable": reportable,
                "stopped_by_time_cap": stopped_by_time_cap,
                "epochs_completed": epochs_completed if epochs_completed is not None else "",
                "training_status": training_status,
                "split": split_name,
                "cloud_bin": bin_label,
                "scenes": ",".join(scenes_in_split),
                "n_tiles": len(sub),
                "model_mode": mode_name,
                "experiment_name": ckpt_meta.get("experiment_name", ""),
                "use_sar": use_sar,
                "seed": ckpt_meta.get("seed", ""),
                "data_range": DATA_RANGE,
                "sam_bands": "+".join(SAM_BANDS),
                "ci_note": ci_note,
            }
            for mk in METRIC_KEYS:
                st = bootstrap_ci(
                    [r[mk] for r in sub],
                    n_resamples=bootstrap_resamples,
                    ci=0.95,
                    seed=bootstrap_seed,
                    n_workers=bootstrap_workers,
                )
                srow[f"{mk}_mean"] = "" if st["mean"] is None else f"{st['mean']:.6f}"
                srow[f"{mk}_ci95_low"] = "" if st["ci_low"] is None else f"{st['ci_low']:.6f}"
                srow[f"{mk}_ci95_high"] = "" if st["ci_high"] is None else f"{st['ci_high']:.6f}"
                srow[f"{mk}_std"] = "" if st["std"] is None else f"{st['std']:.6f}"
                srow[f"{mk}_n_valid"] = st["n_valid"]

            sk_f = compute_skill_score_bootstrap(
                [r["mse_full"] for r in sub],
                [r["ref_mse_full"] for r in sub],
                n_resamples=bootstrap_resamples,
                ci=0.95,
                seed=bootstrap_seed,
            )
            sk_c = compute_skill_score_bootstrap(
                [r["mse_cloud"] for r in sub],
                [r["ref_mse_cloud"] for r in sub],
                n_resamples=bootstrap_resamples,
                ci=0.95,
                seed=bootstrap_seed,
            )
            for reg_label, sk in (("full", sk_f), ("cloud", sk_c)):
                srow[f"skill_{reg_label}"] = "" if sk["skill"] is None else f"{sk['skill']:.6f}"
                srow[f"skill_{reg_label}_ci95_low"] = "" if sk["ci_low"] is None else f"{sk['ci_low']:.6f}"
                srow[f"skill_{reg_label}_ci95_high"] = "" if sk["ci_high"] is None else f"{sk['ci_high']:.6f}"
            summary_rows.append(srow)

    # Paired per-tile comparison vs train_mean_constant and sar_ridge_regression on identical tiles
    paired_rows: List[Dict[str, Any]] = []
    for mode_name in ("raw", "composited"):
        recs = grouped[mode_name]
        for base_name, base_lookup in (
            ("train_mean_constant", train_mean_by_pair),
            ("sar_ridge_regression", sar_ridge_by_pair),
        ):
            matched_recs = [r for r in recs if r["pair_id"] in base_lookup]
            if not matched_recs:
                continue
            for mk in METRIC_KEYS:
                diff_stats = paired_diff_bootstrap_ci(
                    [r[mk] for r in matched_recs],
                    [base_lookup[r["pair_id"]].get(mk) for r in matched_recs],
                    n_resamples=bootstrap_resamples,
                    ci=0.95,
                    seed=bootstrap_seed,
                    n_workers=bootstrap_workers,
                )
                paired_rows.append(
                    {
                        "run_id": run_id,
                        "reportable": reportable,
                        "split": split_name,
                        "model_mode": mode_name,
                        "baseline": base_name,
                        "metric": mk,
                        "n_paired_tiles": diff_stats["n_valid"],
                        "mean_diff_model_minus_baseline": "" if diff_stats["mean"] is None else f"{diff_stats['mean']:.6f}",
                        "ci95_low": "" if diff_stats["ci_low"] is None else f"{diff_stats['ci_low']:.6f}",
                        "ci95_high": "" if diff_stats["ci_high"] is None else f"{diff_stats['ci_high']:.6f}",
                        "ci_note": ci_note,
                    }
                )

    file_prefix = "cgan" if architecture == "SARConditionedCGAN" else "unet"
    suffix = f"_{split_name}" if split_name == "test" else ""
    summary_csv = out_p / f"{file_prefix}_{run_id}{suffix}.csv"
    per_tile_csv = out_p / f"{file_prefix}_{run_id}{suffix}_per_tile.csv"
    paired_csv = out_p / f"{file_prefix}_{run_id}{suffix}_paired_vs_baselines.csv"
    meta_json = out_p / f"{file_prefix}_{run_id}{suffix}_run_meta.json"

    per_tile_fields = (
        ["run_id", "reportable", "split", "scene_id", "patch_id", "pair_id", "model_mode", "cloud_pct", "cloud_bin"]
        + METRIC_KEYS
        + ["skill_full", "skill_cloud"]
    )
    with open(per_tile_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=per_tile_fields)
        w.writeheader()
        w.writerows(per_tile_rows)

    summary_fields = [
        "run_id", "architecture", "reportable", "stopped_by_time_cap", "epochs_completed", "training_status",
        "split", "cloud_bin", "scenes", "n_tiles", "model_mode",
        "experiment_name", "use_sar", "seed", "data_range", "sam_bands", "ci_note",
    ]
    for mk in METRIC_KEYS:
        summary_fields.extend([f"{mk}_mean", f"{mk}_ci95_low", f"{mk}_ci95_high", f"{mk}_std", f"{mk}_n_valid"])
    for reg_label in ("full", "cloud"):
        summary_fields.extend([f"skill_{reg_label}", f"skill_{reg_label}_ci95_low", f"skill_{reg_label}_ci95_high"])
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=summary_fields)
        w.writeheader()
        w.writerows(summary_rows)

    paired_fields = [
        "run_id", "reportable", "split", "model_mode", "baseline", "metric",
        "n_paired_tiles", "mean_diff_model_minus_baseline", "ci95_low", "ci95_high", "ci_note",
    ]
    with open(paired_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=paired_fields)
        w.writeheader()
        w.writerows(paired_rows)

    vis_dir = out_p / "visuals" / f"{file_prefix}_{run_id}{suffix}"
    best_png = vis_dir / "best_6_cloud_err.png"
    worst_png = vis_dir / "worst_6_cloud_err.png"
    title_prefix = "[QUICKTEST — NOT REPORTABLE] " if is_quick_test else ""
    if stopped_by_time_cap:
        title_prefix += f"[{training_status}] "
    if save_visuals and visual_records:
        ordered = sorted(visual_records, key=lambda r: r["rmse_cloud"])
        _save_visual_grid(
            ordered[:6],
            best_png,
            f"{title_prefix}{run_id} ({split_name.upper()}) — Best 6 Real Tiles by Cloud-Region RMSE",
        )
        _save_visual_grid(
            list(reversed(ordered[-6:])),
            worst_png,
            f"{title_prefix}{run_id} ({split_name.upper()}) — Worst 6 Real Tiles by Cloud-Region RMSE",
        )

    run_meta = write_run_metadata(
        meta_json,
        run_id=run_id,
        config={
            "script": "scripts/eval_unet.py",
            "architecture": architecture,
            "split": split_name,
            "final_test_flag": final_test,
            "quick_test": is_quick_test,
            "reportable": reportable,
            "stopped_by_time_cap": stopped_by_time_cap,
            "epochs_completed": epochs_completed,
            "training_status": training_status,
            "checkpoint_path": str(ckpt_p),
            "checkpoint_sha256": compute_sha256(ckpt_p),
            "experiment_name": ckpt_meta.get("experiment_name"),
            "use_sar": use_sar,
            "seed": ckpt_meta.get("seed"),
            "best_epoch": ckpt_meta.get("best_epoch"),
            "data_range": DATA_RANGE,
            "sam_bands": list(SAM_BANDS),
            "bootstrap_resamples": bootstrap_resamples,
            "bootstrap_seed": bootstrap_seed,
            "ci_caveat": ci_note,
        },
        preprocess_config_path=pre_p,
        splits_path=sp_p,
        manifest_path=man_p,
    )

    if is_quick_test:
        print(quicktest_warning)
    if stopped_by_time_cap:
        print(f"TRAINING STATUS: {training_status}")
    print(f"Evaluated {run_id} ({architecture}) on {split_name.upper()} ({len(ds)} tiles) -> {summary_csv}")
    print(f"  Summary CSV:       {summary_csv}")
    print(f"  Per-tile CSV:      {per_tile_csv}")
    print(f"  Paired vs Base CSV:{paired_csv}")
    print(f"  Run metadata JSON: {meta_json}")
    if save_visuals and visual_records:
        print(f"  Best 6 visual PNG: {best_png}")
        print(f"  Worst 6 visual PNG:{worst_png}")
    return {
        "run_id": run_id,
        "architecture": architecture,
        "quick_test": is_quick_test,
        "reportable": reportable,
        "stopped_by_time_cap": stopped_by_time_cap,
        "epochs_completed": epochs_completed,
        "training_status": training_status,
        "summary_csv": str(summary_csv),
        "per_tile_csv": str(per_tile_csv),
        "paired_csv": str(paired_csv),
        "run_meta_json": str(meta_json),
        "best_visual": str(best_png) if save_visuals else None,
        "worst_visual": str(worst_png) if save_visuals else None,
        "summary_rows": summary_rows,
        "paired_rows": paired_rows,
        "run_meta": run_meta,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate an imported Phase 4 U-Net checkpoint on CPU.")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Path to best.pth checkpoint")
    parser.add_argument("--run-dir", type=Path, default=None, help="Path to imported run directory (loads checkpoints/best.pth)")
    parser.add_argument("--split", type=str, default="val", choices=["val", "test"], help="Split to evaluate (default: val)")
    parser.add_argument("--final-test", action="store_true", default=False, help="Explicitly unlock held-out test split (Scene 112)")
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument("--splits", type=Path, default=Path("data/splits.json"))
    parser.add_argument("--preprocess-config", type=Path, default=Path(DEFAULT_PREPROCESS_CONFIG_PATH))
    parser.add_argument("--baselines-per-tile", type=Path, default=Path("results/baselines_per_tile.csv"))
    parser.add_argument("--pack-dir", type=Path, default=None)
    parser.add_argument("--data-root", type=Path, default=Path("."))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    parser.add_argument("--bootstrap-workers", type=int, default=1, help="Multiprocessing workers for bootstrap CIs")
    parser.add_argument("--no-visuals", action="store_true", default=False)
    args = parser.parse_args()

    if args.checkpoint is None and args.run_dir is None:
        parser.error("Provide either --checkpoint or --run-dir.")
    ckpt = args.checkpoint if args.checkpoint is not None else (args.run_dir / "checkpoints" / "best.pth")

    try:
        evaluate_unet_checkpoint(
            ckpt,
            split_name=args.split,
            final_test=args.final_test,
            manifest_path=args.manifest,
            splits_path=args.splits,
            preprocess_config_path=args.preprocess_config,
            baselines_per_tile_csv=args.baselines_per_tile,
            pack_dir=args.pack_dir,
            data_root=args.data_root,
            out_dir=args.out_dir,
            bootstrap_resamples=args.bootstrap_resamples,
            bootstrap_seed=args.bootstrap_seed,
            bootstrap_workers=args.bootstrap_workers,
            save_visuals=not args.no_visuals,
        )
    except PermissionError as exc:
        print(f"EVALUATION REFUSED: {exc}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
