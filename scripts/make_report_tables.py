#!/usr/bin/env python
"""Build C-THRU experiment comparison tables strictly from verified result files.

Rules enforced:
  1. Reads ONLY verified, reportable files in results/ (never legacy results/metrics.json
     and never quicktest runs where reportable == False).
  2. For any expected experiment whose result file is missing, prints and records
     'NOT COMPLETED' — NEVER fills in placeholder, synthetic, or example numbers.
  3. Any run stopped by --max-minutes is labeled 'time-capped training, N epochs',
     never 'converged'.
  4. Writes CSV, Markdown, and JSON tables under results/ for the paper, README, and UI.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

import pandas as pd

from cthru.paths import resolve_path

EXPECTED_EXPERIMENTS = [
    ("cloudy_input_as_is", "Baseline: Cloudy Input As-Is", "baseline"),
    ("train_mean_constant", "Baseline: Train-Mean Constant", "baseline"),
    ("sar_ridge_regression", "Baseline: SAR-Only Ridge Regression", "baseline"),
    ("unet_opt_mask", "Phase 4: U-Net (Optical + Mask, No SAR)", "unet"),
    ("unet_sar_opt_mask", "Phase 4: SAR-Conditioned U-Net (Optical + Mask + SAR)", "unet"),
    ("cgan_sar_opt_mask", "Phase 5: SAR-Conditioned cGAN (U-Net G + PatchGAN D)", "cgan"),
    ("teaf_fusion_uncertainty", "Phase 6: Evidence-Preserving Fusion + MC Dropout Uncertainty", "uncertainty"),
]


def _fmt_ci(row: pd.Series, metric: str, decimals: int = 4) -> str:
    m = row.get(f"{metric}_mean")
    lo = row.get(f"{metric}_ci95_low")
    hi = row.get(f"{metric}_ci95_high")
    if pd.isna(m) or str(m) == "":
        return "NOT COMPLETED"
    mf = float(m)
    if pd.isna(lo) or pd.isna(hi) or str(lo) == "" or str(hi) == "":
        return f"{mf:.{decimals}f}"
    return f"{mf:.{decimals}f} [{float(lo):.{decimals}f}, {float(hi):.{decimals}f}]"


def _fmt_skill(row: pd.Series, region: str) -> str:
    m = row.get(f"skill_{region}")
    lo = row.get(f"skill_{region}_ci95_low")
    hi = row.get(f"skill_{region}_ci95_high")
    if pd.isna(m) or str(m) == "":
        return "NOT COMPLETED"
    mf = float(m)
    if pd.isna(lo) or pd.isna(hi) or str(lo) == "" or str(hi) == "":
        return f"{mf:.4f}"
    return f"{mf:.4f} [{float(lo):.4f}, {float(hi):.4f}]"


def _find_model_summary_files(results_dir: Path, prefix: str, experiment_key: str, split: str) -> List[Path]:
    """Find reportable summary CSV files matching prefix + experiment_key + split."""
    matches: List[Path] = []
    for p in sorted(results_dir.glob(f"{prefix}_*.csv")):
        name = p.name
        if name.endswith("_per_tile.csv") or name.endswith("_paired_vs_baselines.csv"):
            continue
        if "quicktest" in name.lower():
            continue
        if split == "test" and not name.endswith("_test.csv"):
            continue
        if split == "val" and name.endswith("_test.csv"):
            continue
        if experiment_key in name:
            matches.append(p)
    return matches


def build_report_tables(
    *,
    results_dir: Path | str = "results",
    split: str = "val",
    model_mode: str = "composited",
) -> Dict[str, Any]:
    """Build experiment comparison table strictly from real files in results_dir."""
    res_dir = resolve_path(results_dir)
    rows: List[Dict[str, Any]] = []
    missing_keys: List[str] = []

    # Load baselines.csv if present
    baselines_csv = res_dir / "baselines.csv"
    base_df = pd.read_csv(baselines_csv) if baselines_csv.exists() else pd.DataFrame()

    for exp_key, label, kind in EXPECTED_EXPERIMENTS:
        if kind == "baseline":
            found = pd.DataFrame()
            if not base_df.empty:
                cond = (base_df["split"] == split) & (base_df["baseline"] == exp_key)
                if "cloud_bin" in base_df.columns:
                    cond = cond & (base_df["cloud_bin"] == "all")
                found = base_df[cond]
            if found.empty:
                missing_keys.append(exp_key)
                rows.append(_not_completed_row(exp_key, label, split))
            else:
                r = found.iloc[0]
                rows.append({
                    "experiment": exp_key,
                    "label": label,
                    "split": split,
                    "status": "COMPLETED",
                    "training_status": "deterministic baseline",
                    "n_seeds": 1,
                    "n_tiles": int(r["n_tiles"]),
                    "psnr_cloud": _fmt_ci(r, "psnr_cloud", 2),
                    "ssim_cloud": _fmt_ci(r, "ssim_cloud", 4),
                    "mae_cloud": _fmt_ci(r, "mae_cloud", 4),
                    "rmse_cloud": _fmt_ci(r, "rmse_cloud", 4),
                    "sam_cloud": _fmt_ci(r, "sam_cloud", 4),
                    "skill_cloud": _fmt_skill(r, "cloud"),
                    "psnr_full": _fmt_ci(r, "psnr_full", 2),
                    "ssim_full": _fmt_ci(r, "ssim_full", 4),
                    "source_file": str(baselines_csv.name),
                })

        elif kind in ("unet", "cgan"):
            files = _find_model_summary_files(res_dir, kind, exp_key, split)
            valid_rows = []
            used_files = []
            statuses = []
            for fp in files:
                df = pd.read_csv(fp)
                if df.empty:
                    continue
                if "reportable" in df.columns:
                    df = df[df["reportable"].astype(str).str.lower() == "true"]
                if df.empty:
                    continue
                sub = df[(df["split"] == split) & (df["cloud_bin"] == "all") & (df["model_mode"] == model_mode)]
                if sub.empty:
                    continue
                r = sub.iloc[0]
                valid_rows.append(r)
                used_files.append(fp.name)
                t_stat = str(r.get("training_status", "")).strip()
                if str(r.get("stopped_by_time_cap", "")).lower() == "true":
                    ep = r.get("epochs_completed", "?")
                    t_stat = f"time-capped training, {ep} epochs"
                elif not t_stat:
                    t_stat = "completed training"
                statuses.append(t_stat)

            if not valid_rows:
                missing_keys.append(exp_key)
                rows.append(_not_completed_row(exp_key, label, split))
            elif len(valid_rows) == 1:
                r = valid_rows[0]
                rows.append({
                    "experiment": exp_key,
                    "label": label,
                    "split": split,
                    "status": "COMPLETED",
                    "training_status": statuses[0],
                    "n_seeds": 1,
                    "n_tiles": int(r["n_tiles"]),
                    "psnr_cloud": _fmt_ci(r, "psnr_cloud", 2),
                    "ssim_cloud": _fmt_ci(r, "ssim_cloud", 4),
                    "mae_cloud": _fmt_ci(r, "mae_cloud", 4),
                    "rmse_cloud": _fmt_ci(r, "rmse_cloud", 4),
                    "sam_cloud": _fmt_ci(r, "sam_cloud", 4),
                    "skill_cloud": _fmt_skill(r, "cloud"),
                    "psnr_full": _fmt_ci(r, "psnr_full", 2),
                    "ssim_full": _fmt_ci(r, "ssim_full", 4),
                    "source_file": "; ".join(used_files),
                })
            else:
                # Multi-seed aggregation: report mean ± std across seeds
                def _agg(col: str, dec: int = 4) -> str:
                    vals = [float(rr[col]) for rr in valid_rows if pd.notna(rr.get(col)) and str(rr.get(col)) != ""]
                    if not vals:
                        return "NOT COMPLETED"
                    import numpy as np
                    return f"{np.mean(vals):.{dec}f} +/- {np.std(vals, ddof=1):.{dec}f} ({len(vals)} seeds)"

                rows.append({
                    "experiment": exp_key,
                    "label": label,
                    "split": split,
                    "status": "COMPLETED",
                    "training_status": "; ".join(sorted(set(statuses))),
                    "n_seeds": len(valid_rows),
                    "n_tiles": int(valid_rows[0]["n_tiles"]),
                    "psnr_cloud": _agg("psnr_cloud_mean", 2),
                    "ssim_cloud": _agg("ssim_cloud_mean", 4),
                    "mae_cloud": _agg("mae_cloud_mean", 4),
                    "rmse_cloud": _agg("rmse_cloud_mean", 4),
                    "sam_cloud": _agg("sam_cloud_mean", 4),
                    "skill_cloud": _agg("skill_cloud", 4),
                    "psnr_full": _agg("psnr_full_mean", 2),
                    "ssim_full": _agg("ssim_full_mean", 4),
                    "source_file": "; ".join(used_files),
                })

        elif kind == "uncertainty":
            u_files = [
                p for p in sorted(res_dir.glob(f"uncertainty_*_{split}.json"))
                if "quicktest" not in p.name.lower()
            ]
            valid_u = []
            for fp in u_files:
                try:
                    obj = json.loads(fp.read_text(encoding="utf-8"))
                except Exception:
                    continue
                if obj.get("reportable", True) is False or obj.get("quick_test", False):
                    continue
                valid_u.append((fp.name, obj))
            if not valid_u:
                missing_keys.append(exp_key)
                rows.append(_not_completed_row(exp_key, label, split))
            else:
                fname, obj = valid_u[-1]
                if not obj.get("available", False):
                    t_stat = "uncertainty unavailable"
                    mae_note = "uncertainty unavailable"
                else:
                    t_stat = obj.get("training_status") or f"MC Dropout (N={obj.get('n_passes')}, r={obj.get('pearson_r', 0):.3f})"
                    mae_note = f"MAE acc={obj.get('mean_abs_err_accepted_cloud_px', float('nan')):.4f} vs rej={obj.get('mean_abs_err_rejected_cloud_px', float('nan')):.4f}"
                rows.append({
                    "experiment": exp_key,
                    "label": label,
                    "split": split,
                    "status": "COMPLETED" if obj.get("available", False) else "UNCERTAINTY UNAVAILABLE",
                    "training_status": t_stat,
                    "n_seeds": 1,
                    "n_tiles": int(obj.get("n_tiles", 0)),
                    "psnr_cloud": "see base model",
                    "ssim_cloud": "see base model",
                    "mae_cloud": mae_note,
                    "rmse_cloud": f"r={obj.get('pearson_r', float('nan')):.3f}" if obj.get("available") else "uncertainty unavailable",
                    "sam_cloud": f"rho={obj.get('spearman_rho', float('nan')):.3f}" if obj.get("available") else "uncertainty unavailable",
                    "skill_cloud": f"thresh={obj.get('insufficient_evidence_threshold', float('nan')):.4f}" if obj.get("available") else "uncertainty unavailable",
                    "psnr_full": "—",
                    "ssim_full": "—",
                    "source_file": fname,
                })

    csv_out = res_dir / f"report_table_{split}.csv"
    md_out = res_dir / f"report_table_{split}.md"
    json_out = res_dir / f"report_table_{split}.json"

    fieldnames = [
        "experiment", "label", "split", "status", "training_status", "n_seeds", "n_tiles",
        "psnr_cloud", "ssim_cloud", "mae_cloud", "rmse_cloud", "sam_cloud", "skill_cloud",
        "psnr_full", "ssim_full", "source_file",
    ]
    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    md_lines = [
        f"# C-THRU Experiment Table ({split.upper()} Split — SEN12MS-CR ROIs2017_winter)",
        "",
        "> Built strictly from verified, reportable files in `results/`. Legacy and quicktest runs are excluded.",
        "> Missing runs are explicitly marked `NOT COMPLETED` — no placeholder or synthetic numbers are ever filled in.",
        "",
        "| Experiment | Status | Training Status | Tiles | Cloud PSNR (dB) | Cloud SSIM | Cloud MAE | Cloud RMSE | Cloud Skill | Source |",
        "|---|---|---|---:|---|---|---|---|---|---|",
    ]
    for r in rows:
        md_lines.append(
            f"| {r['label']} | {r['status']} | {r['training_status']} | {r['n_tiles']} | "
            f"{r['psnr_cloud']} | {r['ssim_cloud']} | {r['mae_cloud']} | {r['rmse_cloud']} | "
            f"{r['skill_cloud']} | `{r['source_file']}` |"
        )
    md_text = "\n".join(md_lines) + "\n"
    md_out.write_text(md_text, encoding="utf-8")

    payload = {
        "split": split,
        "model_mode": model_mode,
        "all_completed": len(missing_keys) == 0,
        "missing_experiments": missing_keys,
        "rows": rows,
        "csv_path": str(csv_out),
        "md_path": str(md_out),
    }
    json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _not_completed_row(exp_key: str, label: str, split: str) -> Dict[str, Any]:
    return {
        "experiment": exp_key,
        "label": label,
        "split": split,
        "status": "NOT COMPLETED",
        "training_status": "NOT COMPLETED",
        "n_seeds": 0,
        "n_tiles": 0,
        "psnr_cloud": "NOT COMPLETED",
        "ssim_cloud": "NOT COMPLETED",
        "mae_cloud": "NOT COMPLETED",
        "rmse_cloud": "NOT COMPLETED",
        "sam_cloud": "NOT COMPLETED",
        "skill_cloud": "NOT COMPLETED",
        "psnr_full": "NOT COMPLETED",
        "ssim_full": "NOT COMPLETED",
        "source_file": "NOT COMPLETED",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build C-THRU experiment tables strictly from verified result files.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--split", type=str, default="val", choices=["val", "test"])
    parser.add_argument("--model-mode", type=str, default="composited", choices=["composited", "raw"])
    parser.add_argument("--strict", action="store_true", default=False, help="Exit with code 1 if any experiment is NOT COMPLETED")
    args = parser.parse_args()

    res = build_report_tables(results_dir=args.results_dir, split=args.split, model_mode=args.model_mode)
    print(Path(res["md_path"]).read_text(encoding="utf-8"))
    if res["missing_experiments"]:
        print(f"NOT COMPLETED runs ({len(res['missing_experiments'])}): {', '.join(res['missing_experiments'])}")
        if args.strict:
            sys.exit(1)


if __name__ == "__main__":
    main()
