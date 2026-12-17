"""Home Page for C-THRU.

Features:
- Hero with project name and tagline
- Procedural 3D planet hero (illustration) mounted via st.components.v1.html
- Real before/after strip dynamically loaded from data/splits.json (val split) and data/manifest.csv
- Plain-language explanation of SAR + Optical fusion (no unsourced statistics)
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from cthru.app_theme import render_footer, render_hero_header
from cthru.data.geospatial import read_geotiff
from cthru.data.splits import _resolve_manifest_path
from cthru.paths import resolve_path
from cthru.web.three_scenes import render_planet_hero_3d


def _load_first_val_triplet():
    """Dynamically load the first real validation tile from data/splits.json + data/manifest.csv."""
    splits_p = resolve_path("data/splits.json")
    manifest_p = resolve_path("data/manifest.csv")
    if not splits_p.exists() or not manifest_p.exists():
        return None
    try:
        splits = json.loads(splits_p.read_text(encoding="utf-8"))
        val_ids = splits.get("val", [])
        if not val_ids:
            return None
        df = pd.read_csv(manifest_p, dtype={"pair_id": str, "scene_id": str, "patch_id": str})
        sub = df[df["pair_id"] == str(val_ids[0])]
        if sub.empty:
            return None
        row = sub.iloc[0]
        root = resolve_path(".")
        cloudy_p = _resolve_manifest_path(str(row["cloudy_optical_path"]), root)
        clear_p = _resolve_manifest_path(str(row["clear_optical_path"]), root)
        sar_p = _resolve_manifest_path(str(row["sar_vv_path"]), root)
        if not (cloudy_p.exists() and clear_p.exists() and sar_p.exists()):
            return None
        return {
            "scene_id": str(row["scene_id"]),
            "patch_id": str(row["patch_id"]),
            "pair_id": str(row["pair_id"]),
            "cloudy_p": cloudy_p,
            "clear_p": clear_p,
            "sar_p": sar_p,
        }
    except Exception:
        return None


def show_home():
    st.markdown(render_hero_header(), unsafe_allow_html=True)

    # Interactive 3D planet illustration mounted via iframe component so scripts execute cleanly
    components.html(render_planet_hero_3d(height_px=420), height=424, scrolling=False)
    st.caption("Illustration, not satellite data. Drag to rotate • Move your cursor to see through the clouds.")

    # 1. Plain language problem statement & concept (no unsourced percentages)
    with st.container(border=True):
        st.markdown("### 🌍 The Cloud Contamination Challenge")
        st.markdown(
            "Cloud cover and thin cirrus haze frequently degrade optical Earth observation imagery. "
            "While optical sensors (such as Sentinel-2) measure visible and near-infrared reflectance of land surfaces, "
            "opaque clouds block these wavelengths.\n\n"
            "**Multimodal Fusion: Sentinel-1 SAR + Sentinel-2 Optical (Winter Scenes Only)**\n\n"
            "Synthetic Aperture Radar (SAR) signals at C-band microwave frequencies (~5.4 GHz) penetrate clouds and haze, "
            "capturing surface roughness, moisture, and structure. "
            "C-THRU trains SAR-conditioned deep learning models (U-Net and pix2pix-style cGAN) on the SEN12MS-CR "
            "`ROIs2017_winter` subset (**winter scenes only**; not ISRO LISS-IV) to estimate **false-colour (Green / Red / NIR)** "
            "surface reflectance inside cloud-masked regions while keeping clear pixels byte-identical unchanged.\n\n"
            "> **Academic project, not for sale.** Cloud-filled pixels are **model-estimated**, never optical observations."
        )

    # 2. Real before/after strip loaded dynamically from data/splits.json (val split)
    with st.container(border=True):
        st.markdown("### 🛰️ Real Validation Imagery (SEN12MS-CR — Winter Scenes Only)")
        st.caption("Dynamically loaded from `data/splits.json` (`val` split) and `data/manifest.csv`. False colour (Green / Red / NIR). No simulated data.")

        sample = _load_first_val_triplet()
        if sample is not None:
            s2_cloudy, _ = read_geotiff(sample["cloudy_p"])
            s2_clear, _ = read_geotiff(sample["clear_p"])
            s1_arr, _ = read_geotiff(sample["sar_p"])

            sc = sample["scene_id"]
            pt = sample["patch_id"]
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown("**Cloudy Optical — False Colour (Green/Red/NIR)**")
                s2_c_norm = (s2_cloudy.astype(np.float32) / 10000.0).clip(0.0, 1.0)
                disp_cloudy = np.stack([s2_c_norm[7], s2_c_norm[3], s2_c_norm[2]], axis=-1)
                st.image(np.clip(disp_cloudy * 2.5, 0.0, 1.0), caption=f"Scene {sc}, Patch {pt} (Cloudy Input, NIR/R/G)", width="stretch")

            with c2:
                st.markdown("**Sentinel-1 SAR VV (dB)**")
                sar_vv = np.clip((s1_arr[0] - (-25.0)) / (0.0 - (-25.0)), 0.0, 1.0)
                st.image(sar_vv, caption=f"Scene {sc}, Patch {pt} (SAR VV Backscatter)", width="stretch")

            with c3:
                st.markdown("**Cloud-Free Target — False Colour (Green/Red/NIR)**")
                s2_t_norm = (s2_clear.astype(np.float32) / 10000.0).clip(0.0, 1.0)
                disp_clear = np.stack([s2_t_norm[7], s2_t_norm[3], s2_t_norm[2]], axis=-1)
                st.image(np.clip(disp_clear * 2.5, 0.0, 1.0), caption=f"Scene {sc}, Patch {pt} (Target Surface, NIR/R/G)", width="stretch")
        else:
            st.info("Real validation imagery not found locally (check `data/splits.json` and `data/manifest.csv`).")

    st.markdown(render_footer(), unsafe_allow_html=True)


if __name__ == "__main__":
    show_home()
