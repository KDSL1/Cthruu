#!/usr/bin/env python
"""Phase 6 MC Dropout uncertainty evaluation & VAL-only threshold calibration.

Features:
  - Evaluates on the VAL split (Scene 108) by default; refuses TEST without --final-test.
  - Checks whether the loaded checkpoint actually has active Dropout/Dropout2d layers (p > 0).
    If NOT, prints "uncertainty unavailable" and records that status cleanly without faking numbers.
  - Computes pixel-wise Pearson & Spearman correlation between MC Dropout uncertainty and actual
    cloud-region absolute error (|pred - clear|), plus decile-binned uncertainty vs error.
  - Selects the insufficient-evidence threshold on VAL ONLY and optionally saves it to
    configs/uncertainty.yaml (--save-config).
  - Produces a real uncertainty-vs-error calibration plot under results/visuals/.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr, spearmanr
import torch

from cthru.data.dataset import SatelliteFusionDataset
from cthru.data.preprocess import DEFAULT_PREPROCESS_CONFIG_PATH, load_preprocess_config
from cthru.data.splits import verify_splits
from cthru.models.unet import SARConditionedUNet
from cthru.paths import resolve_path
from cthru.teaf.fusion import (
    DEFAULT_UNCERTAINTY_CONFIG_PATH,
    fuse_evidence_preserving,
    has_active_dropout,
    load_uncertainty_config,
    mc_dropout_predict,
    save_calibrated_threshold,
)
from cthru.utils.run_meta import compute_sha256, write_run_metadata


def _load_generator(ckpt_path: Path, expected_pre_sha: str, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    if not isinstance(ckpt, dict) or ckpt.get("architecture") not in ("SARConditionedUNet", "SARConditionedCGAN"):
        raise ValueError(f"Unsupported checkpoint architecture in {ckpt_path}: {ckpt.get('architecture')!r}")
    if ckpt.get("preprocess_config_sha256") != expected_pre_sha:
        raise ValueError(
            f"Checkpoint preprocess_config_sha256 ({ckpt.get('preprocess_config_sha256')}) != "
            f"local configs/preprocess.yaml ({expected_pre_sha})."
        )
    model = SARConditionedUNet(
        in_channels=int(ckpt["in_channels"]),
        out_channels=int(ckpt.get("out_channels", 3)),
        base_channels=int(ckpt.get("base_channels", 64)),
        depth=int(ckpt.get("depth", 4)),
        dropout=float(ckpt.get("dropout", 0.0)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


def _eval_uncertainty_shard(task: Dict[str, Any]) -> Tuple[List[np.ndarray], List[np.ndarray], List[Dict[str, Any]]]:
    """Worker process evaluating MC Dropout on a shard of tile indices (assigned to a GPU or CPU)."""
    device_str = task["device_str"]
    device = torch.device(device_str)
    pre_cfg = load_preprocess_config(Path(task["pre_p"]))
    model, ckpt_meta = _load_generator(Path(task["ckpt_p"]), pre_cfg.config_sha256, device)
    use_sar = bool(ckpt_meta["use_sar"])
    ds = SatelliteFusionDataset(
        manifest_csv=Path(task["man_p"]),
        split_pair_ids=task["pair_ids"],
        data_root=Path(task["data_root"]),
        pack_dir=Path(task["pack_dir"]) if task["pack_dir"] else None,
        preprocess_config=pre_cfg,
        augment=False,
        crop_size=None,
    )
    unc_chunks: List[np.ndarray] = []
    err_chunks: List[np.ndarray] = []
    tile_summaries: List[Dict[str, Any]] = []
    for local_i, global_idx in enumerate(task["global_indices"]):
        sample = ds[local_i]
        x_full = sample["x"]
        x_in = x_full if use_sar else x_full[0:4, :, :]
        clear_np = sample["clear_optical"].numpy()
        mask_np = sample["mask"][0].numpy() > 0.5
        valid_np = (clear_np.sum(axis=0) > 1e-4)
        cloud_valid = mask_np & valid_np

        mc = mc_dropout_predict(
            model,
            x_in,
            n_passes=int(task["passes"]),
            seed=int(task["seed"]) + int(global_idx),
            device=device,
            mc_batch_size=task["mc_batch_size"],
        )
        mean_pred = mc["mean_pred"]
        unc_map = mc["uncertainty_map"]
        abs_err_map = np.mean(np.abs(mean_pred - clear_np), axis=0).astype(np.float32)
        if np.any(cloud_valid):
            u_vals = unc_map[cloud_valid]
            e_vals = abs_err_map[cloud_valid]
            unc_chunks.append(u_vals)
            err_chunks.append(e_vals)
            tile_summaries.append({
                "pair_id": sample["pair_id"],
                "n_cloud_px": int(u_vals.size),
                "mean_unc": float(np.mean(u_vals)),
                "mean_abs_err": float(np.mean(e_vals)),
            })
    return unc_chunks, err_chunks, tile_summaries


def evaluate_uncertainty(
    checkpoint_path: Path | str,
    *,
    split_name: str = "val",
    final_test: bool = False,
    uncertainty_config_path: Path | str = DEFAULT_UNCERTAINTY_CONFIG_PATH,
    n_passes: Optional[int] = None,
    target_quantile: Optional[float] = None,
    save_config: bool = False,
    manifest_path: Path | str = "data/manifest.csv",
    splits_path: Path | str = "data/splits.json",
    preprocess_config_path: Path | str = DEFAULT_PREPROCESS_CONFIG_PATH,
    pack_dir: Optional[Path | str] = None,
    data_root: Path | str = ".",
    out_dir: Path | str = "results",
    max_tiles: Optional[int] = None,
    seed: int = 42,
    device_str: str = "auto",
    mc_batch_size: Optional[int] = None,
    workers: int = 1,
) -> Dict[str, Any]:
    """Evaluate MC Dropout uncertainty vs actual cloud-region error on VAL (or TEST with --final-test)."""
    if split_name == "test" and not final_test:
        raise PermissionError("Refusing to evaluate uncertainty on TEST split without --final-test.")
    if save_config and split_name != "val":
        raise PermissionError("Threshold calibration (--save-config) is strictly allowed on VAL split only.")

    ckpt_p = resolve_path(checkpoint_path)
    man_p = resolve_path(manifest_path)
    sp_p = resolve_path(splits_path)
    pre_p = resolve_path(preprocess_config_path)
    out_p = resolve_path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    split_check = verify_splits(splits_json=sp_p, manifest_csv=man_p, data_root=resolve_path(data_root))
    if not split_check["ok"]:
        raise RuntimeError(f"Split verification failed: {split_check['errors']}")

    pre_cfg = load_preprocess_config(pre_p)
    u_cfg = load_uncertainty_config(uncertainty_config_path)
    passes = int(n_passes if n_passes is not None else u_cfg.get("mc_dropout", {}).get("n_passes", 10))
    quantile = float(
        target_quantile
        if target_quantile is not None
        else u_cfg.get("calibration", {}).get("target_insufficient_quantile", 0.90)
    )

    use_cuda = (device_str == "cuda") or (device_str == "auto" and torch.cuda.is_available())
    device = torch.device("cuda" if use_cuda else "cpu")
    model, ckpt_meta = _load_generator(ckpt_p, pre_cfg.config_sha256, device)
    run_id = str(ckpt_meta.get("run_id", ckpt_p.parent.parent.name))
    is_quick_test = bool(ckpt_meta.get("quick_test", False)) or ("quicktest" in run_id.lower())
    reportable = not is_quick_test
    ckpt_sha = compute_sha256(ckpt_p) or ""

    json_path = out_p / f"uncertainty_{run_id}_{split_name}.json"
    bins_csv = out_p / f"uncertainty_{run_id}_{split_name}_bins.csv"
    plot_png = out_p / "visuals" / f"uncertainty_{run_id}_{split_name}.png"
    meta_json = out_p / f"uncertainty_{run_id}_{split_name}_run_meta.json"

    # Honest guard: if checkpoint has no active dropout, do NOT fake uncertainty
    if not has_active_dropout(model):
        summary = {
            "run_id": run_id,
            "architecture": ckpt_meta.get("architecture"),
            "split": split_name,
            "reportable": reportable,
            "quick_test": is_quick_test,
            "available": False,
            "status": "uncertainty unavailable",
            "reason": "Loaded checkpoint has no active Dropout/Dropout2d layers (dropout <= 0).",
            "checkpoint_path": str(ckpt_p),
            "checkpoint_sha256": ckpt_sha,
        }
        json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[{run_id}] uncertainty unavailable (checkpoint has no active dropout layers).")
        return summary

    use_sar = bool(ckpt_meta["use_sar"])
    splits = json.loads(sp_p.read_text(encoding="utf-8"))
    pair_ids = splits[split_name][:max_tiles] if max_tiles else splits[split_name]

    ds = SatelliteFusionDataset(
        manifest_csv=man_p,
        split_pair_ids=pair_ids,
        data_root=resolve_path(data_root),
        pack_dir=resolve_path(pack_dir) if pack_dir else None,
        preprocess_config=pre_cfg,
        augment=False,
        crop_size=None,
    )

    unc_chunks: List[np.ndarray] = []
    err_chunks: List[np.ndarray] = []
    tile_summaries: List[Dict[str, Any]] = []

    n_workers = max(1, int(workers))
    if n_workers > 1 and len(pair_ids) > 1:
        n_shards = min(n_workers, len(pair_ids))
        n_gpus = torch.cuda.device_count() if use_cuda else 0
        shard_tasks = []
        for s_idx in range(n_shards):
            g_indices = list(range(s_idx, len(pair_ids), n_shards))
            s_pairs = [pair_ids[i] for i in g_indices]
            s_dev = f"cuda:{s_idx % n_gpus}" if n_gpus > 0 else "cpu"
            shard_tasks.append({
                "ckpt_p": str(ckpt_p),
                "pre_p": str(pre_p),
                "man_p": str(man_p),
                "pack_dir": str(resolve_path(pack_dir)) if pack_dir else None,
                "data_root": str(resolve_path(data_root)),
                "pair_ids": s_pairs,
                "global_indices": g_indices,
                "passes": passes,
                "seed": seed,
                "device_str": s_dev,
                "mc_batch_size": mc_batch_size,
            })
        with ProcessPoolExecutor(max_workers=n_shards) as ex:
            for u_list, e_list, t_list in ex.map(_eval_uncertainty_shard, shard_tasks):
                unc_chunks.extend(u_list)
                err_chunks.extend(e_list)
                tile_summaries.extend(t_list)
    else:
        for idx in range(len(ds)):
            sample = ds[idx]
            x_full = sample["x"]
            x_in = x_full if use_sar else x_full[0:4, :, :]
            clear_np = sample["clear_optical"].numpy()
            mask_np = sample["mask"][0].numpy() > 0.5
            valid_np = (clear_np.sum(axis=0) > 1e-4)
            cloud_valid = mask_np & valid_np

            mc = mc_dropout_predict(
                model,
                x_in,
                n_passes=passes,
                seed=seed + idx,
                device=device,
                mc_batch_size=mc_batch_size,
            )
            mean_pred = mc["mean_pred"]
            unc_map = mc["uncertainty_map"]
            abs_err_map = np.mean(np.abs(mean_pred - clear_np), axis=0).astype(np.float32)

            if np.any(cloud_valid):
                u_vals = unc_map[cloud_valid]
                e_vals = abs_err_map[cloud_valid]
                unc_chunks.append(u_vals)
                err_chunks.append(e_vals)
                tile_summaries.append({
                    "pair_id": sample["pair_id"],
                    "n_cloud_px": int(u_vals.size),
                    "mean_unc": float(np.mean(u_vals)),
                    "mean_abs_err": float(np.mean(e_vals)),
                })

    if not unc_chunks:
        raise RuntimeError("No valid cloudy pixels found in evaluation split.")

    all_unc = np.concatenate(unc_chunks).astype(np.float64)
    all_err = np.concatenate(err_chunks).astype(np.float64)

    if np.std(all_unc) > 1e-12 and np.std(all_err) > 1e-12:
        pr, pp = pearsonr(all_unc, all_err)
        sr, sp = spearmanr(all_unc, all_err)
        pearson_r, pearson_p = float(pr), float(pp)
        spearman_rho, spearman_p = float(sr), float(sp)
    else:
        pearson_r = pearson_p = spearman_rho = spearman_p = float("nan")

    # Select threshold on VAL split only
    if split_name == "val":
        threshold = float(np.quantile(all_unc, quantile))
    else:
        cal_thresh = u_cfg.get("calibration", {}).get("insufficient_evidence_threshold")
        threshold = float(cal_thresh) if cal_thresh is not None else float(np.quantile(all_unc, quantile))

    # Measure mean error on accepted (<= threshold) vs rejected (> threshold) cloudy pixels
    accepted = all_unc <= threshold
    rejected = ~accepted
    err_accepted = float(np.mean(all_err[accepted])) if np.any(accepted) else float("nan")
    err_rejected = float(np.mean(all_err[rejected])) if np.any(rejected) else float("nan")
    insufficient_frac = float(np.mean(rejected))

    # Decile bins for uncertainty-vs-error curve
    edges = np.quantile(all_unc, np.linspace(0.0, 1.0, 11))
    bin_rows: List[Dict[str, Any]] = []
    for b in range(10):
        lo, hi = float(edges[b]), float(edges[b + 1])
        sel = (all_unc >= lo) & (all_unc <= hi if b == 9 else all_unc < hi)
        if not np.any(sel):
            continue
        bin_rows.append({
            "bin": b + 1,
            "unc_min": round(lo, 6),
            "unc_max": round(hi, 6),
            "unc_mean": round(float(np.mean(all_unc[sel])), 6),
            "abs_err_mean": round(float(np.mean(all_err[sel])), 6),
            "abs_err_std": round(float(np.std(all_err[sel])), 6),
            "n_pixels": int(np.sum(sel)),
        })

    with open(bins_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["bin", "unc_min", "unc_max", "unc_mean", "abs_err_mean", "abs_err_std", "n_pixels"],
        )
        w.writeheader()
        w.writerows(bin_rows)

    # Save uncertainty-vs-error plot
    plot_png.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=140)
    xs = [r["unc_mean"] for r in bin_rows]
    ys = [r["abs_err_mean"] for r in bin_rows]
    ax.plot(xs, ys, marker="o", linewidth=2.0, color="#1f77b4", label="Mean |error| per uncertainty decile")
    ax.axvline(threshold, color="#d62728", linestyle="--", linewidth=1.6, label=f"Insufficient threshold = {threshold:.4f}")
    prefix = "[QUICKTEST — NOT REPORTABLE] " if is_quick_test else ""
    ax.set_title(
        f"{prefix}{run_id} ({split_name.upper()}) — MC Dropout Uncertainty vs Cloud-Region Error\n"
        f"Pearson r={pearson_r:.3f}, Spearman rho={spearman_rho:.3f} (N={passes} passes, {len(ds)} real tiles)",
        fontsize=10,
    )
    ax.set_xlabel("MC Dropout Uncertainty (mean per-band std across passes)")
    ax.set_ylabel("Actual Cloud-Region MAE (|pred - clear|, reflectance [0, 1])")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    fig.savefig(plot_png, bbox_inches="tight")
    plt.close(fig)

    if save_config and split_name == "val":
        save_calibrated_threshold(
            threshold=threshold,
            run_id=run_id,
            checkpoint_sha256=ckpt_sha,
            split_name="val",
            n_passes=passes,
            target_quantile=quantile,
            config_path=uncertainty_config_path,
        )

    summary = {
        "run_id": run_id,
        "architecture": ckpt_meta.get("architecture"),
        "split": split_name,
        "scenes": split_check["per_split_scenes"][split_name],
        "n_tiles": len(ds),
        "n_cloud_pixels": int(all_unc.size),
        "n_passes": passes,
        "available": True,
        "status": "ok",
        "quick_test": is_quick_test,
        "reportable": reportable,
        "stopped_by_time_cap": bool(ckpt_meta.get("stopped_by_time_cap", False)),
        "epochs_completed": ckpt_meta.get("epochs_completed", ckpt_meta.get("epoch")),
        "training_status": ckpt_meta.get("training_status", ""),
        "pearson_r": pearson_r,
        "pearson_p": pearson_p,
        "spearman_rho": spearman_rho,
        "spearman_p": spearman_p,
        "target_insufficient_quantile": quantile,
        "insufficient_evidence_threshold": threshold,
        "insufficient_fraction_cloud_pixels": insufficient_frac,
        "mean_abs_err_accepted_cloud_px": err_accepted,
        "mean_abs_err_rejected_cloud_px": err_rejected,
        "saved_to_config": bool(save_config and split_name == "val"),
        "bins_csv": str(bins_csv),
        "plot_png": str(plot_png),
        "checkpoint_path": str(ckpt_p),
        "checkpoint_sha256": ckpt_sha,
    }
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    write_run_metadata(
        meta_json,
        run_id=f"uncertainty_{run_id}_{split_name}",
        config=summary,
        preprocess_config_path=pre_p,
        splits_path=sp_p,
        manifest_path=man_p,
    )

    if is_quick_test:
        print("WARNING: QUICKTEST RUN — NOT REPORTABLE.")
    print(
        f"[{run_id}] MC Dropout uncertainty ({split_name.upper()}, {passes} passes, {len(ds)} tiles): "
        f"Pearson r={pearson_r:.4f}, Spearman rho={spearman_rho:.4f}, "
        f"threshold(q={quantile:.2f})={threshold:.5f} | MAE(accepted)={err_accepted:.5f} vs MAE(rejected)={err_rejected:.5f}"
    )
    print(f"  JSON : {json_path}")
    print(f"  Bins : {bins_csv}")
    print(f"  Plot : {plot_png}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate MC Dropout uncertainty vs actual error on VAL split.")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--split", type=str, default="val", choices=["val", "test"])
    parser.add_argument("--final-test", action="store_true", default=False)
    parser.add_argument("--uncertainty-config", type=Path, default=Path(DEFAULT_UNCERTAINTY_CONFIG_PATH))
    parser.add_argument("--n-passes", type=int, default=None)
    parser.add_argument("--target-quantile", type=float, default=None)
    parser.add_argument("--save-config", action="store_true", default=False, help="Save VAL-calibrated threshold to configs/uncertainty.yaml")
    parser.add_argument("--pack-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--max-tiles", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--mc-batch-size", type=int, default=None, help="MC Dropout batch size per forward pass (defaults to n_passes on CUDA, 1 on CPU)")
    parser.add_argument("--workers", type=int, default=1, help="Number of worker processes/GPUs to shard tiles across")
    args = parser.parse_args()

    ckpt = args.checkpoint
    if ckpt is None and args.run_dir is not None:
        ckpt = Path(args.run_dir) / "checkpoints" / "best.pth"
    if ckpt is None:
        print("ERROR: Provide --checkpoint or --run-dir", file=sys.stderr)
        sys.exit(2)

    try:
        evaluate_uncertainty(
            ckpt,
            split_name=args.split,
            final_test=args.final_test,
            uncertainty_config_path=args.uncertainty_config,
            n_passes=args.n_passes,
            target_quantile=args.target_quantile,
            save_config=args.save_config,
            pack_dir=args.pack_dir,
            out_dir=args.out_dir,
            max_tiles=args.max_tiles,
            device_str=args.device,
            mc_batch_size=args.mc_batch_size,
            workers=args.workers,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
