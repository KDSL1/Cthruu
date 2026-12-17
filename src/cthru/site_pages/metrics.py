"""Metrics Page for C-THRU.

Reads STRICTLY from verified Phase 3/4/5/6 result files under results/:
  - results/baselines.csv (Phase 3 baselines on real val/test splits)
  - results/unet_*.csv and results/cgan_*.csv (only reportable == True, never quicktest)
  - NEVER reads legacy results/metrics.json or quicktest runs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import streamlit as st

from cthru.app_theme import render_breadcrumb, render_footer, render_instrument_card
from cthru.paths import resolve_path


def load_verified_baselines(split: str = "val") -> pd.DataFrame:
    p = resolve_path("results/baselines.csv")
    if not p.exists():
        return pd.DataFrame()
    try:
        df = pd.read_csv(p)
        sub = df[df["split"] == split]
        if "cloud_bin" in sub.columns:
            sub = sub[sub["cloud_bin"] == "all"]
        return sub.reset_index(drop=True)
    except Exception:
        return pd.DataFrame()


def load_reportable_model_results(split: str = "val", model_mode: str = "composited") -> List[Dict[str, Any]]:
    """Load only verified, reportable Phase 4/5 model summary rows (excludes legacy & quicktest)."""
    res_dir = resolve_path("results")
    if not res_dir.exists():
        return []
    rows: List[Dict[str, Any]] = []
    for prefix in ("unet", "cgan"):
        for fp in sorted(res_dir.glob(f"{prefix}_*.csv")):
            name = fp.name
            if name.endswith("_per_tile.csv") or name.endswith("_paired_vs_baselines.csv"):
                continue
            if "quicktest" in name.lower():
                continue
            if split == "test" and not name.endswith("_test.csv"):
                continue
            if split == "val" and name.endswith("_test.csv"):
                continue
            try:
                df = pd.read_csv(fp)
            except Exception:
                continue
            if df.empty:
                continue
            if "reportable" in df.columns:
                df = df[df["reportable"].astype(str).str.lower() == "true"]
            sub = df[(df["split"] == split) & (df["cloud_bin"] == "all") & (df["model_mode"] == model_mode)]
            if sub.empty:
                continue
            r = sub.iloc[0].to_dict()
            r["_source_file"] = fp.name
            if str(r.get("stopped_by_time_cap", "")).lower() == "true":
                ep = r.get("epochs_completed", "?")
                r["_display_status"] = f"time-capped training, {ep} epochs"
            else:
                r["_display_status"] = str(r.get("training_status") or "completed training")
            rows.append(r)
    return rows


def show_metrics():
    st.markdown(render_breadcrumb("Metrics"), unsafe_allow_html=True)
    st.markdown("## 📐 Quantitative Validation Metrics")
    st.caption(
        "Verified results on SEN12MS-CR ROIs2017_winter (winter scenes only, false-colour Green/Red/NIR bands, "
        "10 m Sentinel-2 — not ISRO LISS-IV). Legacy and quicktest runs are excluded."
    )

    split_choice = st.radio("Evaluation Split", ["val", "test"], horizontal=True, index=0)
    base_df = load_verified_baselines(split=split_choice)
    model_rows = load_reportable_model_results(split=split_choice, model_mode="composited")

    with st.container(border=True):
        st.markdown("### 🔍 Evaluation Protocol")
        st.markdown(
            "- **Valid Pixels Only**: Metrics are computed strictly over valid target pixels (excluding sensor nodata).\n"
            "- **Data Range & Bands**: `DATA_RANGE = 1.0` (Sentinel-2 surface reflectance scaled by `/10000`). "
            "All metrics — including **SAM** — are computed on the 3 **false-colour bands (Green B3, Red B4, NIR B8)**.\n"
            "- **Dual Regions**: Evaluated on both the **Full Image** and **Cloud-Region-Only** pixels (heuristic brightness/cirrus cloud mask).\n"
            "- **Single-Scene Caveat (Winter Scenes Only)**: `val` is Scene 108 (294 tiles) and `test` is Scene 112 (159 tiles), both from `ROIs2017_winter`. "
            "Tiles from a single geographic scene are spatially correlated, so tile-level bootstrap 95% CIs understate cross-scene uncertainty."
        )

    # 1. Verified Baselines Table (from results/baselines.csv)
    with st.container(border=True):
        st.markdown(f"### 📊 Measured Baselines (`{split_choice.upper()}` Split — from `results/baselines.csv`)")
        if base_df.empty:
            st.info("Pending: `results/baselines.csv` not found. Run `python scripts/eval_baselines.py`.")
        else:
            disp_rows = []
            for _, r in base_df.iterrows():
                disp_rows.append({
                    "Baseline": r["baseline"],
                    "Tiles": int(r["n_tiles"]),
                    "Cloud PSNR (dB)": f"{float(r['psnr_cloud_mean']):.2f} [{float(r['psnr_cloud_ci95_low']):.2f}, {float(r['psnr_cloud_ci95_high']):.2f}]",
                    "Cloud SSIM": f"{float(r['ssim_cloud_mean']):.4f} [{float(r['ssim_cloud_ci95_low']):.4f}, {float(r['ssim_cloud_ci95_high']):.4f}]",
                    "Cloud MAE": f"{float(r['mae_cloud_mean']):.4f}",
                    "Cloud RMSE": f"{float(r['rmse_cloud_mean']):.4f}",
                    "Cloud SAM (rad)": f"{float(r['sam_cloud_mean']):.4f}",
                    "Cloud Skill vs TrainMean": f"{float(r['skill_cloud']):.4f}" if "skill_cloud" in r and pd.notna(r["skill_cloud"]) else "N/A",
                })
            st.dataframe(pd.DataFrame(disp_rows), width="stretch", hide_index=True)

    # 2. Reportable Deep Learning Models (Phase 4 U-Net / Phase 5 cGAN)
    with st.container(border=True):
        st.markdown(f"### 🧠 Reportable Trained Models (`{split_choice.upper()}` Split, Composited Output)")
        if not model_rows:
            st.info(
                "Pending: no reportable Phase 4 U-Net or Phase 5 cGAN runs have been evaluated on this split yet. "
                "Legacy runs (`results/metrics.json`) and quicktest runs are intentionally excluded."
            )
        else:
            m_cloudy = base_df[base_df["baseline"] == "cloudy_input_as_is"].iloc[0] if not base_df.empty else None
            m_mean = base_df[base_df["baseline"] == "train_mean_constant"].iloc[0] if not base_df.empty else None
            for mr in model_rows:
                st.markdown(f"#### `{mr['run_id']}` ({mr.get('architecture', 'Model')}) — *{mr['_display_status']}*")
                st.caption(f"Source: `results/{mr['_source_file']}` | Tiles: `{mr['n_tiles']}` | Seed: `{mr.get('seed', 'N/A')}`")
                if m_cloudy is not None and m_mean is not None:
                    c1, c2, c3, c4 = st.columns(4)
                    with c1:
                        st.markdown(
                            render_instrument_card(
                                "Cloud PSNR", "dB",
                                float(mr["psnr_cloud_mean"]), float(m_cloudy["psnr_cloud_mean"]), float(m_mean["psnr_cloud_mean"]),
                                higher_is_better=True,
                            ),
                            unsafe_allow_html=True,
                        )
                    with c2:
                        st.markdown(
                            render_instrument_card(
                                "Cloud SSIM", "Index [0-1]",
                                float(mr["ssim_cloud_mean"]), float(m_cloudy["ssim_cloud_mean"]), float(m_mean["ssim_cloud_mean"]),
                                higher_is_better=True,
                            ),
                            unsafe_allow_html=True,
                        )
                    with c3:
                        st.markdown(
                            render_instrument_card(
                                "Cloud SAM (3-band)", "rad",
                                float(mr["sam_cloud_mean"]), float(m_cloudy["sam_cloud_mean"]), float(m_mean["sam_cloud_mean"]),
                                higher_is_better=False,
                            ),
                            unsafe_allow_html=True,
                        )
                    with c4:
                        st.markdown(
                            render_instrument_card(
                                "Cloud RMSE", "Reflectance",
                                float(mr["rmse_cloud_mean"]), float(m_cloudy["rmse_cloud_mean"]), float(m_mean["rmse_cloud_mean"]),
                                higher_is_better=False,
                            ),
                            unsafe_allow_html=True,
                        )

    # 3. Metric definitions (reference)
    with st.container(border=True):
        st.markdown("### 📖 Metric Definitions")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**1. PSNR (Higher is better ↑)** — `MAX = 1.0`")
            st.latex(r"\text{PSNR} = 10 \cdot \log_{10}\left( \frac{\text{MAX}^2}{\text{MSE}} \right)")
            st.markdown("**2. SSIM (Higher is better ↑)** — `11x11` Gaussian window")
            st.latex(r"\text{SSIM}(x, y) = \frac{(2\mu_x\mu_y + c_1)(2\sigma_{xy} + c_2)}{(\mu_x^2 + \mu_y^2 + c_1)(\sigma_x^2 + \sigma_y^2 + c_2)}")
        with c2:
            st.markdown("**3. SAM on 3 bands: Green/Red/NIR (Lower is better ↓, rad)**")
            st.latex(r"\text{SAM}(\mathbf{x}, \mathbf{y}) = \arccos\left( \frac{\mathbf{x} \cdot \mathbf{y}}{\|\mathbf{x}\|_2 \|\mathbf{y}\|_2} \right)")
            st.markdown("**4. Skill Score vs Train-Mean Baseline (Higher is better ↑; 0 = train mean)**")
            st.latex(r"\text{Skill} = 1 - \frac{\text{MSE}_{\text{model}}}{\text{MSE}_{\text{train\_mean}}}")

    st.markdown(render_footer(), unsafe_allow_html=True)


if __name__ == "__main__":
    show_metrics()
