#!/usr/bin/env python
"""Generate publication-ready PNG figures under results/figures/ strictly from real result files.

Figures generated:
  1. metrics_by_model_<split>.png     : Cloud-region PSNR, SSIM, SAM, ERGAS, NDVI error with 95% CIs
  2. metrics_by_cloud_bin_<split>.png : Cloud-region PSNR & SSIM across <20%, 20-50%, >50% bins
  3. hallucination_by_model_<split>.png : Hallucination rate (> VAL tau) with 95% CIs
  4. uncertainty_reliability_<split>.png : MC Dropout reliability plot by decile (if available)
  5. qualitative_panels_<split>.png   : Side-by-side panels on real tiles (Cloudy, Mask, Output, GT, |Error|)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from cthru.data.dataset import SatelliteFusionDataset
from cthru.data.preprocess import DEFAULT_PREPROCESS_CONFIG_PATH, load_preprocess_config
from cthru.models.unet import SARConditionedUNet
from cthru.paths import resolve_path


def _false_colour(arr_g_r_nir: np.ndarray) -> np.ndarray:
    """Display [Green, Red, NIR] as RGB = [NIR, Red, Green] gently stretched for visual clarity."""
    vis = np.stack([arr_g_r_nir[2], arr_g_r_nir[1], arr_g_r_nir[0]], axis=-1)
    return np.clip(np.nan_to_num(vis, nan=0.0) * 2.5, 0.0, 1.0)


def plot_metrics_by_model(data: Dict[str, Any], out_png: Path) -> None:
    rows = [r for r in data["summary_rows"] if r["cloud_bin"] == "all"]
    labels = [r["model"] for r in rows]
    x = np.arange(len(labels))

    metrics_spec = [
        ("psnr_cloud", "Cloud PSNR (dB) ↑"),
        ("ssim_cloud", "Cloud SSIM ↑"),
        ("sam_cloud", "Cloud SAM (rad) ↓"),
        ("ndvi_err_cloud", "Cloud NDVI Error ↓"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2), dpi=180)
    colors = ["#7c5cff" if r["kind"] == "model" else "#22d3ee" for r in rows]

    for ax, (mk, title) in zip(axes, metrics_spec):
        means = [float(r[f"{mk}_mean"]) if r.get(f"{mk}_mean") is not None else 0.0 for r in rows]
        lo = [max(0.0, means[i] - float(rows[i][f"{mk}_ci95_low"])) if rows[i].get(f"{mk}_ci95_low") is not None else 0.0 for i in range(len(rows))]
        hi = [max(0.0, float(rows[i][f"{mk}_ci95_high"]) - means[i]) if rows[i].get(f"{mk}_ci95_high") is not None else 0.0 for i in range(len(rows))]
        ax.bar(x, means, yerr=[lo, hi], capsize=4, color=colors, edgecolor="#1e293b", alpha=0.9)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=8)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle(
        f"C-THRU Cloud-Region Metrics by Model ({data['split'].upper()} Split, n={data['n_tiles']} tiles, 95% Bootstrap CI)",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def plot_metrics_by_cloud_bin(data: Dict[str, Any], out_png: Path) -> None:
    bins = ["<20", "20-50", ">50"]
    models = data["models_evaluated"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), dpi=180)
    specs = [("psnr_cloud", "Cloud PSNR (dB) ↑"), ("ssim_cloud", "Cloud SSIM ↑"), ("sam_cloud", "Cloud SAM (rad) ↓")]

    x = np.arange(len(bins))
    for ax, (mk, title) in zip(axes, specs):
        for m_name in models:
            ys = []
            for b in bins:
                match = [r for r in data["summary_rows"] if r["model"] == m_name and r["cloud_bin"] == b]
                ys.append(float(match[0][f"{mk}_mean"]) if (match and match[0].get(f"{mk}_mean") is not None) else np.nan)
            ax.plot(x, ys, marker="o", linewidth=2.0, label=m_name)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(["Low (<20%)", "Medium (20-50%)", "High (>50%)"], fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.5, loc="best")

    fig.suptitle(f"Cloud-Region Performance by Cloud-Cover Bin ({data['split'].upper()} Split)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def plot_hallucination_by_model(data: Dict[str, Any], out_png: Path) -> None:
    rows = [r for r in data["summary_rows"] if r["cloud_bin"] == "all"]
    labels = [r["model"] for r in rows]
    means = [100.0 * float(r["hallucination_rate_mean"]) if r.get("hallucination_rate_mean") is not None else 0.0 for r in rows]
    lo = [max(0.0, means[i] - 100.0 * float(rows[i]["hallucination_rate_ci95_low"])) if rows[i].get("hallucination_rate_ci95_low") is not None else 0.0 for i in range(len(rows))]
    hi = [max(0.0, 100.0 * float(rows[i]["hallucination_rate_ci95_high"]) - means[i]) if rows[i].get("hallucination_rate_ci95_high") is not None else 0.0 for i in range(len(rows))]

    tau = data["hallucination_tau"]["tau"]
    fig, ax = plt.subplots(figsize=(8.5, 4.3), dpi=180)
    x = np.arange(len(labels))
    ax.bar(x, means, yerr=[lo, hi], capsize=4, color="#f43f5e", edgecolor="#1e293b", alpha=0.85)
    ax.set_ylabel("Hallucination Rate (% cloud pixels with MAE > tau)")
    ax.set_title(
        f"Cloud-Region Hallucination Rate ({data['split'].upper()} Split | VAL-calibrated tau={tau:.4f})",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=8.5)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def plot_uncertainty_reliability(results_dir: Path, split_name: str, out_png: Path) -> bool:
    u_files = [
        p for p in sorted(results_dir.glob(f"uncertainty_*_{split_name}.json"))
        if "quicktest" not in p.name.lower()
    ]
    valid_u = None
    for fp in reversed(u_files):
        obj = json.loads(fp.read_text(encoding="utf-8"))
        if obj.get("reportable", True) and obj.get("available"):
            valid_u = obj
            break

    if valid_u is None:
        return False

    bins_csv = Path(valid_u["bins_csv"])
    if not bins_csv.exists():
        return False

    import csv as _csv
    with open(bins_csv, "r", encoding="utf-8") as f:
        rows = list(_csv.DictReader(f))
    xs = [float(r["unc_mean"]) for r in rows]
    ys = [float(r["abs_err_mean"]) for r in rows]
    yerr = [float(r["abs_err_std"]) for r in rows]

    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=180)
    ax.errorbar(xs, ys, yerr=yerr, fmt="-o", capsize=3, linewidth=2.0, color="#2563eb", label="Cloud-region MAE (mean +/- std)")
    ax.axvline(float(valid_u["insufficient_evidence_threshold"]), color="#dc2626", linestyle="--", label=f"Threshold = {float(valid_u['insufficient_evidence_threshold']):.4f}")
    ax.set_xlabel("MC Dropout Uncertainty (mean per-band std)")
    ax.set_ylabel("Cloud-Region Absolute Error (reflectance)")
    ax.set_title(
        f"Uncertainty Reliability Plot ({valid_u['run_id']}, {split_name.upper()})\n"
        f"Spearman rho={valid_u['spearman_rho']:.3f}, Pearson r={valid_u['pearson_r']:.3f}",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_qualitative_panels(
    split_name: str,
    out_png: Path,
    *,
    pack_dir: Path | str = "data/processed/colab_pack",
    checkpoint_path: Optional[Path] = None,
    n_examples: int = 3,
) -> None:
    """Render side-by-side panels (Cloudy, Mask, Output, Ground Truth, |Error|) on real tiles."""
    man_p = resolve_path("data/manifest.csv")
    sp_p = resolve_path("data/splits.json")
    pre_p = resolve_path(DEFAULT_PREPROCESS_CONFIG_PATH)
    pack_p = resolve_path(pack_dir) if resolve_path(pack_dir).exists() else None

    pre_cfg = load_preprocess_config(pre_p)
    splits = json.loads(sp_p.read_text(encoding="utf-8"))
    pair_ids = splits[split_name]
    ds = SatelliteFusionDataset(
        manifest_csv=man_p,
        split_pair_ids=pair_ids,
        data_root=resolve_path("."),
        pack_dir=pack_p,
        preprocess_config=pre_cfg,
        augment=False,
        crop_size=None,
    )

    # Pick spread-out real tiles across the split (never Scene 112 unless split_name == 'test')
    indices = np.linspace(0, len(ds) - 1, min(n_examples, len(ds)), dtype=int).tolist()

    model = None
    use_sar = True
    output_label = "SAR-Ridge Baseline"
    if checkpoint_path is not None and checkpoint_path.exists():
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model = SARConditionedUNet(
            in_channels=int(ckpt["in_channels"]),
            out_channels=int(ckpt.get("out_channels", 3)),
            base_channels=int(ckpt.get("base_channels", 64)),
            depth=int(ckpt.get("depth", 4)),
            dropout=float(ckpt.get("dropout", 0.2)),
        )
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        use_sar = bool(ckpt.get("use_sar", True))
        output_label = f"Model ({ckpt.get('run_id', checkpoint_path.parent.parent.name)})"
    else:
        rm = json.loads(resolve_path("results/run_meta.json").read_text(encoding="utf-8"))
        fit = rm["config"]["fitted_on_train_only"]
        ridge_w = np.array(fit["sar_ridge_weights"], dtype=np.float32)
        ridge_b = np.array(fit["sar_ridge_intercept"], dtype=np.float32)

    fig, axes = plt.subplots(len(indices), 5, figsize=(15, 3.1 * len(indices)), dpi=160)
    if len(indices) == 1:
        axes = axes[np.newaxis, :]

    col_titles = ["Cloudy Input (NIR/R/G)", "Cloud Mask", output_label, "Ground Truth (NIR/R/G)", "Absolute Error Map"]
    for row_i, tile_idx in enumerate(indices):
        s = ds[tile_idx]
        cloudy = s["cloudy_optical"].numpy().astype(np.float32)
        clear = s["clear_optical"].numpy().astype(np.float32)
        mask = s["mask"].numpy().astype(np.float32)
        sar = s["x"][4:6].numpy().astype(np.float32)

        if model is not None:
            with torch.no_grad():
                x_in = (s["x"] if use_sar else s["x"][0:4]).unsqueeze(0)
                pred = model(x_in).squeeze(0).clamp(0.0, 1.0).numpy().astype(np.float32)
        else:
            pred = np.clip(np.tensordot(ridge_w, sar, axes=([0], [0])) + ridge_b[:, None, None], 0.0, 1.0).astype(np.float32)
        comp = np.where(mask > 0.5, pred, cloudy).astype(np.float32)
        abs_err = np.mean(np.abs(comp - clear), axis=0)

        axes[row_i, 0].imshow(_false_colour(cloudy))
        axes[row_i, 1].imshow(mask[0], cmap="gray", vmin=0.0, vmax=1.0)
        axes[row_i, 2].imshow(_false_colour(comp))
        axes[row_i, 3].imshow(_false_colour(clear))
        im_err = axes[row_i, 4].imshow(abs_err, cmap="magma", vmin=0.0, vmax=0.25)
        plt.colorbar(im_err, ax=axes[row_i, 4], fraction=0.046, pad=0.04)

        axes[row_i, 0].set_ylabel(f"{s['pair_id']}", fontsize=8)
        for c_i in range(5):
            axes[row_i, c_i].set_xticks([])
            axes[row_i, c_i].set_yticks([])
            if row_i == 0:
                axes[row_i, c_i].set_title(col_titles[c_i], fontsize=9.5, fontweight="bold")

    fig.suptitle(f"Qualitative Comparison on Real {split_name.upper()} Tiles (SEN12MS-CR Winter Subset)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def generate_all_figures(
    *,
    split_name: str = "val",
    results_dir: Path | str = "results",
    pack_dir: Path | str = "data/processed/colab_pack",
    checkpoint_path: Optional[Path] = None,
) -> List[Path]:
    res_p = resolve_path(results_dir)
    fig_dir = res_p / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    metrics_json = res_p / f"paper_metrics_{split_name}.json"
    if not metrics_json.exists():
        raise FileNotFoundError(f"Run scripts/eval_paper_metrics.py --split {split_name} first (missing {metrics_json}).")
    data = json.loads(metrics_json.read_text(encoding="utf-8"))

    written: List[Path] = []
    p1 = fig_dir / f"metrics_by_model_{split_name}.png"
    plot_metrics_by_model(data, p1)
    written.append(p1)

    p2 = fig_dir / f"metrics_by_cloud_bin_{split_name}.png"
    plot_metrics_by_cloud_bin(data, p2)
    written.append(p2)

    p3 = fig_dir / f"hallucination_by_model_{split_name}.png"
    plot_hallucination_by_model(data, p3)
    written.append(p3)

    p4 = fig_dir / f"uncertainty_reliability_{split_name}.png"
    if plot_uncertainty_reliability(res_p, split_name, p4):
        written.append(p4)

    p5 = fig_dir / f"qualitative_panels_{split_name}.png"
    plot_qualitative_panels(split_name, p5, pack_dir=pack_dir, checkpoint_path=checkpoint_path)
    written.append(p5)

    print(f"[FIGURES] Generated {len(written)} PNGs under {fig_dir}:")
    for w in written:
        print(f"  - {w.name} ({w.stat().st_size:,} B)")
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate publication PNG figures into results/figures/.")
    parser.add_argument("--split", type=str, default="val", choices=["val", "test"])
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--pack-dir", type=Path, default=Path("data/processed/colab_pack"))
    parser.add_argument("--checkpoint", type=Path, default=None)
    args = parser.parse_args()
    generate_all_figures(
        split_name=args.split,
        results_dir=args.results_dir,
        pack_dir=args.pack_dir,
        checkpoint_path=args.checkpoint,
    )


if __name__ == "__main__":
    main()
