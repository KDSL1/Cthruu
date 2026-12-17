"""Live Demo & Try the Model page for C-THRU.

Pipeline:
  Upload / Stage Real GeoTIFF
    -> Data Licence Acknowledgement (required before upload)
    -> Configurable Geospatial Compliance Guard (configs/restricted_zones.geojson;
       fail-closed; if BLOCKED / NEEDS_REVIEW shows "Legal permission required" screen
       with letter template + contact route and generates NO output image)
    -> Cloud Coverage Calculation (heuristic brightness/cirrus mask)
    -> Model Inference (Phase 4/5 SARConditionedUNet / SARConditionedCGAN generator,
       or clearly flagged local smoke checkpoint if no trained Colab checkpoint exists yet)
    -> Evidence-Preserving Fusion (clear pixels copied byte-identical; estimated only inside
       cloud mask; optional real MC Dropout uncertainty & insufficient-evidence marking)
    -> Composited Result + Provenance Overlay (0 observed, 1 estimated, 2 insufficient)
    -> Real MC Dropout Uncertainty Map (shown ONLY when real MC Dropout output exists)
    -> GeoTIFF & PNG Download (strictly after login)

Hard rules:
  - False-colour bands clearly labelled (Green / Red / NIR).
  - Winter scenes only (SEN12MS-CR ROIs2017_winter; not ISRO LISS-IV).
  - Never displays legacy/quicktest metrics as reportable results; never fakes uncertainty.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import streamlit as st
import streamlit.components.v1 as components
import torch

from cthru.app_theme import (
    render_breadcrumb,
    render_data_integrity_card,
    render_empty_state,
    render_footer,
    render_hero_header,
    render_instrument_card,
    render_mission_stepper,
)
from cthru.auth import (
    create_user_download_bytes,
    get_daily_usage,
    get_plan_limits,
    record_reconstruction_usage,
)
from cthru.compliance.guard import (
    ComplianceGuard,
    DATA_LICENCE_NOTICE,
    FOREIGN_OPERATOR_NOTICE,
    LEGAL_PERMISSION_REQUIRED_TITLE,
)
from cthru.data.geospatial import align_and_resample, export_geotiff, read_geotiff, tile, untile
from cthru.data.preprocess import DEFAULT_PREPROCESS_CONFIG_PATH, load_preprocess_config, normalize_sar_vv_vh
from cthru.data.raster import VALID_MASK_MODES, extract_s2_bands_and_mask
from cthru.models.inference import (
    load_generator,
    predict_tile,
    read_checkpoint_metadata,
    validate_checkpoint_config,
)
from cthru.models.unet import SARConditionedUNet
from cthru.paths import resolve_path
from cthru.teaf.fusion import (
    DEFAULT_UNCERTAINTY_CONFIG_PATH,
    PROVENANCE_ESTIMATED,
    PROVENANCE_INSUFFICIENT,
    PROVENANCE_OBSERVED,
    fuse_evidence_preserving,
    has_active_dropout,
    load_uncertainty_config,
    mc_dropout_predict,
    write_fused_geotiff,
)
from cthru.utils.metrics import compute_all_metrics
from cthru.web.three_scenes import render_relief_3d_component


@st.cache_data
def load_train_target_mean() -> Optional[np.ndarray]:
    """Load real train-split per-band mean from results/run_meta.json (falling back to results/baselines_run_meta.json)."""
    for rel_path in ("results/run_meta.json", "results/baselines_run_meta.json"):
        meta_p = resolve_path(rel_path)
        if not meta_p.exists():
            continue
        try:
            obj = json.loads(meta_p.read_text(encoding="utf-8"))
            cfg = obj.get("config", {})
            tm = cfg.get("fitted_on_train_only", {}).get("train_mean_per_band")
            if not (isinstance(tm, list) and len(tm) == 3):
                tm = cfg.get("train_mean_per_band")
            if isinstance(tm, list) and len(tm) == 3:
                return np.array([float(v) for v in tm], dtype=np.float32)
        except Exception:
            continue
    return None


@st.cache_resource
def get_cached_model(checkpoint_path_str: str) -> Tuple[Any, str, Dict[str, Any]]:
    """Load Phase 4/5 SARConditionedUNet/CGAN generator OR legacy Pix2PixGenerator on CPU."""
    p = Path(checkpoint_path_str)
    ckpt = torch.load(p, map_location="cpu", weights_only=False)
    arch = ckpt.get("architecture") if isinstance(ckpt, dict) else None
    if arch in ("SARConditionedUNet", "SARConditionedCGAN"):
        model = SARConditionedUNet(
            in_channels=int(ckpt["in_channels"]),
            out_channels=int(ckpt.get("out_channels", 3)),
            base_channels=int(ckpt.get("base_channels", 64)),
            depth=int(ckpt.get("depth", 4)),
            dropout=float(ckpt.get("dropout", 0.2)),
        )
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        return model, str(arch), ckpt
    gen = load_generator(p, device=torch.device("cpu"))
    return gen, "LegacyPix2PixGenerator", (ckpt if isinstance(ckpt, dict) else {})


@st.cache_data
def get_train_val_manifest(manifest_path_str: str, splits_path_str: str) -> pd.DataFrame:
    """Load manifest filtered strictly to train and val splits (excluding test scene 112)."""
    manifest_p = Path(manifest_path_str)
    splits_p = Path(splits_path_str)
    if not manifest_p.exists() or not splits_p.exists():
        return pd.DataFrame()

    df = pd.read_csv(manifest_p)
    with open(splits_p, "r", encoding="utf-8") as f:
        splits = json.load(f)

    allowed_ids = set(splits.get("train", [])) | set(splits.get("val", []))
    df_filtered = df[df["pair_id"].isin(allowed_ids)].copy()
    df_filtered = df_filtered[df_filtered["scene_id"].astype(str) != "112"]
    return df_filtered.reset_index(drop=True)


def discover_checkpoints(ckpt_folder_input: str = "checkpoints") -> List[Path]:
    """Discover Phase 4/5 verified checkpoints first (excluding quicktest), falling back to local smoke checkpoints."""
    verified: List[Path] = []
    for sub in ("experiments/phase4_unet", "experiments/phase5_cgan"):
        base = resolve_path(sub)
        if base.exists():
            for p in sorted(base.glob("**/checkpoints/best.pth")):
                if "quicktest" in str(p).lower():
                    continue
                verified.append(p)
    if verified:
        return verified

    # Local fallback ONLY when no Phase 4/5 checkpoint has been imported yet
    fallback: List[Path] = []
    ckpt_folder = resolve_path(ckpt_folder_input)
    if ckpt_folder.exists() and ckpt_folder.is_dir():
        fallback.extend(sorted(ckpt_folder.glob("gen_only*.pth")))
    for p in sorted(resolve_path("experiments").glob("**/checkpoints/gen_only*.pth")):
        if p not in fallback:
            fallback.append(p)
    return fallback


def validate_geotiff_upload(
    file_bytes: bytes,
    filename: str,
    expected_type: str,
    mask_mode: str = "brightness_cirrus",
) -> Tuple[Optional[np.ndarray], Optional[Dict[str, Any]], Optional[str]]:
    """Validate uploaded GeoTIFF file."""
    lower_name = filename.lower()
    if lower_name.endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
        return (
            None,
            None,
            f"Uploaded file '{filename}' is a standard compressed image (JPG/PNG). "
            "Standard images cannot be processed because they lack calibrated multispectral bands, "
            "SAR channels, and spatial georeferencing (CRS & affine transform). Please upload calibrated GeoTIFF files.",
        )

    try:
        with rasterio.io.MemoryFile(file_bytes) as memfile:
            with memfile.open() as src:
                if src.driver not in ("GTiff", "VRT"):
                    return None, None, f"Unsupported raster format: {src.driver}. Please upload a GeoTIFF (.tif / .tiff)."
                if src.crs is None:
                    return None, None, f"GeoTIFF '{filename}' has no CRS defined. Georeferenced rasters require a valid CRS."

                count = src.count
                if expected_type == "s2_cloudy":
                    if mask_mode == "brightness_only":
                        if count not in (3, 13):
                            return (
                                None,
                                None,
                                f"Cloudy optical GeoTIFF in brightness_only mode must have 3 bands [Green, Red, NIR] or 13 bands (SEN12MS-CR order), got {count}.",
                            )
                    elif count != 13:
                        return (
                            None,
                            None,
                            f"Cloudy Sentinel-2 GeoTIFF in brightness_cirrus mode must have 13 bands (SEN12MS-CR order), got {count}. "
                            "Switch Mask Mode to 'brightness_only' to upload a 3-band [Green, Red, NIR] GeoTIFF.",
                        )
                if expected_type == "s1_sar" and count != 2:
                    return None, None, f"Sentinel-1 SAR GeoTIFF must have 2 bands (VV, VH in dB), got {count}."
                if expected_type == "s2_target" and count not in (3, 13):
                    return None, None, f"Sentinel-2 Target GeoTIFF must have 13 or 3 bands (Green, Red, NIR), got {count}."

                arr = src.read()
                meta = {
                    "driver": src.driver,
                    "dtype": str(src.dtypes[0]),
                    "nodata": src.nodata,
                    "width": src.width,
                    "height": src.height,
                    "count": count,
                    "crs": src.crs,
                    "transform": src.transform,
                    "bounds": src.bounds,
                    "filename": filename,
                }
                if expected_type == "s1_sar":
                    min_val, max_val = float(np.nanmin(arr)), float(np.nanmax(arr))
                    if min_val >= 0.0 and max_val > 50.0:
                        return (
                            None,
                            None,
                            f"Sentinel-1 SAR values do not look like dB scale (min={min_val:.2f}, max={max_val:.2f}).",
                        )
                return arr, meta, None
    except Exception as exc:
        return None, None, f"Failed to open GeoTIFF file '{filename}': {exc}"


def align_arrays_if_needed(
    cloudy_arr: np.ndarray,
    cloudy_meta: Dict[str, Any],
    sar_arr: np.ndarray,
    sar_meta: Dict[str, Any],
) -> Tuple[np.ndarray, Optional[str]]:
    c_h, c_w = cloudy_arr.shape[1], cloudy_arr.shape[2]
    s_h, s_w = sar_arr.shape[1], sar_arr.shape[2]
    if (c_h, c_w) == (s_h, s_w) and cloudy_meta["crs"] == sar_meta["crs"] and cloudy_meta["transform"] == sar_meta["transform"]:
        return sar_arr, None
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_opt = Path(tmp_dir) / "opt.tif"
        tmp_sar = Path(tmp_dir) / "sar.tif"
        export_geotiff(tmp_opt, cloudy_arr, cloudy_meta)
        export_geotiff(tmp_sar, sar_arr, sar_meta)
        try:
            resampled_sar, _ = align_and_resample(tmp_opt, tmp_sar)
            return resampled_sar, None
        except Exception as exc:
            return sar_arr, f"Grid alignment error: {exc}"


def compute_ndvi(g_r_nir: np.ndarray) -> np.ndarray:
    red = g_r_nir[1].astype(np.float32)
    nir = g_r_nir[2].astype(np.float32)
    denom = nir + red
    with np.errstate(divide="ignore", invalid="ignore"):
        ndvi = np.where(denom == 0, 0.0, (nir - red) / denom)
    return np.clip(ndvi, -1.0, 1.0)


def arr_to_png_bytes(arr_rgb: np.ndarray) -> bytes:
    uint8_img = np.clip(np.nan_to_num(arr_rgb, nan=0.0) * 255.0, 0, 255).astype(np.uint8)
    fig, ax = plt.subplots(figsize=(4, 4), dpi=150)
    ax.imshow(uint8_img)
    ax.axis("off")
    fig.patch.set_facecolor("#05060F")
    buf = io.BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight", pad_inches=0, facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def _render_provenance_overlay(base_rgb: np.ndarray, provenance: np.ndarray) -> np.ndarray:
    """Blend provenance codes over false-colour image (0=observed, 1=cyan tint estimated, 2=magenta insufficient)."""
    vis = np.clip(np.nan_to_num(base_rgb, nan=0.0) * 2.5, 0.0, 1.0).copy()
    est_mask = provenance == PROVENANCE_ESTIMATED
    ins_mask = provenance == PROVENANCE_INSUFFICIENT
    if np.any(est_mask):
        vis[est_mask] = 0.65 * vis[est_mask] + 0.35 * np.array([0.13, 0.83, 0.93], dtype=np.float32)
    if np.any(ins_mask):
        vis[ins_mask] = np.array([0.95, 0.25, 0.55], dtype=np.float32)
    return np.clip(vis, 0.0, 1.0)


def _predict_tile_unified(
    model: Any,
    arch: str,
    ckpt_meta: Dict[str, Any],
    t_s2: np.ndarray,
    t_s1: np.ndarray,
    *,
    cirrus_thresh: float,
    mask_mode: str,
    sar_off: bool,
    run_mc: bool,
    mc_passes: int,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], bool]:
    """Run deterministic or MC Dropout prediction for either Phase 4/5 U-Net/cGAN or Legacy Pix2Pix."""
    pre_cfg = load_preprocess_config(DEFAULT_PREPROCESS_CONFIG_PATH)
    rgb_nir, mask_t, _, _ = extract_s2_bands_and_mask(
        t_s2,
        scale_factor=pre_cfg.s2_scale_factor,
        brightness_thresh=pre_cfg.cloud_brightness_thresh,
        cirrus_thresh=cirrus_thresh,
        mask_mode=mask_mode,
        is_scaled=(not np.issubdtype(t_s2.dtype, np.integer)),
    )

    if arch in ("SARConditionedUNet", "SARConditionedCGAN"):
        sar_norm = normalize_sar_vv_vh(t_s1, cfg=pre_cfg)
        if sar_off:
            sar_norm = np.zeros_like(sar_norm)
        use_sar = bool(ckpt_meta.get("use_sar", True))
        if use_sar:
            x_np = np.concatenate([rgb_nir, mask_t, sar_norm], axis=0)  # (6, H, W)
        else:
            x_np = np.concatenate([rgb_nir, mask_t], axis=0)  # (4, H, W)
        x_t = torch.from_numpy(x_np).float()

        if run_mc and has_active_dropout(model):
            mc = mc_dropout_predict(model, x_t, n_passes=mc_passes, seed=42, device=torch.device("cpu"))
            return mc["mean_pred"], mask_t[0], mc["uncertainty_map"], bool(mc["available"])

        with torch.no_grad():
            model.eval()
            pred = model(x_t.unsqueeze(0)).squeeze(0).cpu().clamp(0.0, 1.0).numpy().astype(np.float32)
        return pred, mask_t[0], None, False

    # Legacy Pix2PixGenerator path
    raw_pred, _, mask_out = predict_tile(
        generator=model,
        cloudy_s2_data=t_s2,
        sar_s1_data=t_s1,
        device=torch.device("cpu"),
        cirrus_thresh=cirrus_thresh,
        mask_mode=mask_mode,
        sar_off=sar_off,
    )
    return raw_pred.astype(np.float32), mask_out[0], None, False


def _render_blocked_screen(decision) -> None:
    """Render fail-closed 'Legal permission required' screen and generate NO output."""
    st.error(f"⛔ **{LEGAL_PERMISSION_REQUIRED_TITLE}** ({decision.decision})")
    st.markdown(decision.reason)
    st.warning(FOREIGN_OPERATOR_NOTICE)
    if decision.contact_route:
        st.markdown("#### Contact Route")
        st.code(decision.contact_route, language="text")
    if decision.permission_letter:
        st.markdown("#### Permission-Request Letter Template")
        st.code(decision.permission_letter, language="text")
    st.caption(f"Logged to `{decision.zones_file}` audit trail at `{decision.timestamp_utc}`.")


def show_demo(enforce_login: bool = False):
    st.markdown(render_hero_header(), unsafe_allow_html=True)

    user = st.session_state.get("authenticated_user")
    is_authenticated = user is not None

    if enforce_login and not is_authenticated:
        st.warning("🔒 **Access Restricted**: 'Try the Model' requires an active operator account.")
        st.info("Visitors may inspect real results in read-only mode under **Live Demo**, or sign in to unlock custom uploads and GeoTIFF downloads.")
        st.markdown(render_footer(), unsafe_allow_html=True)
        return

    user_plan = user["plan"] if is_authenticated else "Free"
    plan_limits = get_plan_limits(user_plan)
    today_usage = get_daily_usage(user["id"]) if is_authenticated else {"reconstruction_count": 0, "tiles_processed": 0}

    # Initialize session state
    if "s2_cloudy_arr" not in st.session_state:
        for k in (
            "s2_cloudy_arr", "s2_cloudy_meta", "s1_sar_arr", "s1_sar_meta",
            "s2_target_arr", "s2_target_meta", "sample_info", "reconstruction",
            "reconstructed_surface_path", "reconstructed_provenance_path", "cloud_mask_path",
            "compliance_decision",
        ):
            st.session_state[k] = None

        if not enforce_login:
            try:
                manifest_df = get_train_val_manifest(str(resolve_path("data/manifest.csv")), str(resolve_path("data/splits.json")))
                if not manifest_df.empty:
                    sample_row = manifest_df.iloc[0]
                    s2_arr, s2_meta = read_geotiff(Path(sample_row["cloudy_optical_path"]))
                    s1_arr, s1_meta = read_geotiff(Path(sample_row["sar_vv_path"]))
                    tgt_arr, tgt_meta = read_geotiff(Path(sample_row["clear_optical_path"]))
                    st.session_state["s2_cloudy_arr"] = s2_arr
                    st.session_state["s2_cloudy_meta"] = s2_meta
                    st.session_state["s1_sar_arr"] = s1_arr
                    st.session_state["s1_sar_meta"] = s1_meta
                    st.session_state["s2_target_arr"] = tgt_arr
                    st.session_state["s2_target_meta"] = tgt_meta
                    st.session_state["sample_info"] = {
                        "scene_id": str(sample_row["scene_id"]),
                        "patch_id": str(sample_row["patch_id"]),
                        "pair_id": str(sample_row["pair_id"]),
                        "source": "SEN12MS-CR ROIs2017_winter (train/val)",
                    }
            except Exception:
                pass

    if st.session_state["s2_cloudy_arr"] is None or st.session_state["s1_sar_arr"] is None:
        current_step = 1
    elif st.session_state["reconstruction"] is None:
        current_step = 2
    else:
        current_step = 4

    st.markdown(render_breadcrumb("Try the Model" if enforce_login else "Live Demo"), unsafe_allow_html=True)
    st.markdown(render_mission_stepper(current_step), unsafe_allow_html=True)
    st.info(
        "🛰️ **Scope:** Evaluated on **SEN12MS-CR winter scenes only** (`ROIs2017_winter`, 10 m Sentinel-2 "
        "**false-colour Green/Red/NIR** + Sentinel-1 SAR; not ISRO LISS-IV). Cloud-filled pixels are **model estimates**, not observations."
    )

    # -----------------------------------------------------------------------
    # Sidebar - Control Panel
    # -----------------------------------------------------------------------
    st.sidebar.markdown("### 🎛️ Control Panel")
    if is_authenticated:
        st.sidebar.caption(f"Operator: `{user['display_name']}` | Access: `{user['plan']}` ({today_usage['reconstruction_count']}/{plan_limits['max_runs_per_day']} runs today)")
    else:
        st.sidebar.caption("Mode: Read-Only Visitor (Sign in to download outputs)")

    ckpt_folder_input = st.sidebar.text_input("Checkpoints Directory", value="checkpoints")
    candidate_ckpts = discover_checkpoints(ckpt_folder_input)

    if not candidate_ckpts:
        st.sidebar.error("No checkpoints discovered under `experiments/phase4_unet`, `experiments/phase5_cgan`, or `checkpoints/`.")
        st.stop()

    ckpt_options = [str(p) for p in candidate_ckpts]
    selected_ckpt_path_str = st.sidebar.selectbox("Active Checkpoint", options=ckpt_options)
    selected_ckpt_path = Path(selected_ckpt_path_str)

    model_obj, model_arch, raw_ckpt_dict = get_cached_model(selected_ckpt_path_str)
    ckpt_meta = read_checkpoint_metadata(selected_ckpt_path)
    epochs_trained = int(raw_ckpt_dict.get("epochs_completed") or ckpt_meta["epochs"])
    default_cirrus = float(ckpt_meta["cirrus_threshold"])
    default_mask_mode = str(ckpt_meta["mask_mode"])
    default_sar_off = bool(ckpt_meta["sar_off"])
    is_legacy_arch = model_arch == "LegacyPix2PixGenerator"
    is_smoke = bool(epochs_trained < 10) or is_legacy_arch
    stopped_by_time_cap = bool(raw_ckpt_dict.get("stopped_by_time_cap", False))
    training_status = str(
        raw_ckpt_dict.get("training_status")
        or (f"time-capped training, {epochs_trained} epochs" if stopped_by_time_cap else f"{epochs_trained} epochs")
    )

    if is_smoke:
        pill_html = '<div class="status-pill pill-red">● Smoke / Legacy Checkpoint</div>'
    elif stopped_by_time_cap:
        pill_html = '<div class="status-pill pill-amber">● Time-Capped Model</div>'
    else:
        pill_html = '<div class="status-pill pill-green">● Verified Model</div>'

    st.sidebar.markdown(pill_html, unsafe_allow_html=True)
    st.sidebar.markdown(f"**Architecture:** `{model_arch}`")
    st.sidebar.markdown(f"**Filename:** `{selected_ckpt_path.name}`")
    st.sidebar.markdown(f"**Training Status:** `{training_status}`")
    st.sidebar.markdown(f"**MC Dropout Available:** `{'Yes' if has_active_dropout(model_obj) else 'No (uncertainty unavailable)'}`")

    if is_smoke:
        st.sidebar.error("🚨 **This checkpoint is a smoke test. Output is not meaningful.**")
        st.error("🚨 **This checkpoint is a smoke test. Output is not meaningful.**")

    selected_mask_mode = st.sidebar.selectbox(
        "Mask Mode",
        options=list(VALID_MASK_MODES),
        index=list(VALID_MASK_MODES).index(default_mask_mode) if default_mask_mode in VALID_MASK_MODES else 0,
    )
    selected_sar_off = st.sidebar.checkbox("SAR Off (Optical-Only Ablation)", value=default_sar_off)
    cirrus_threshold = st.sidebar.number_input(
        "Cirrus Threshold", min_value=0.001, max_value=0.100, value=default_cirrus, step=0.001, format="%.4f"
    )
    force_mismatch = st.sidebar.checkbox("Force override checkpoint metadata mismatch", value=False)

    u_cfg = load_uncertainty_config(DEFAULT_UNCERTAINTY_CONFIG_PATH)
    enable_mc_dropout = st.sidebar.checkbox(
        f"Run MC Dropout Uncertainty ({u_cfg.get('mc_dropout', {}).get('n_passes', 10)} passes)",
        value=False,
        disabled=(not has_active_dropout(model_obj)),
        help="Enabled only when the loaded checkpoint contains active Dropout2d layers.",
    )

    metadata_mismatch_err: Optional[str] = None
    try:
        validate_checkpoint_config(
            ckpt_meta,
            mask_mode=selected_mask_mode,
            sar_off=selected_sar_off,
            cirrus_threshold=cirrus_threshold,
            force=force_mismatch,
        )
    except ValueError as exc:
        metadata_mismatch_err = str(exc)
        st.sidebar.error(f"⛔ {metadata_mismatch_err}")

    st.markdown(
        render_data_integrity_card(
            ckpt_name=f"{selected_ckpt_path.name} ({training_status})",
            epochs=epochs_trained,
            cirrus_thresh=default_cirrus,
            is_smoke=is_smoke,
        ),
        unsafe_allow_html=True,
    )

    # -----------------------------------------------------------------------
    # Section 1: Data Licence Acknowledgement & Stage Input Data
    # -----------------------------------------------------------------------
    st.markdown("### 📡 1. Licence Acknowledgement & Stage Calibrated Input Data")

    col_ex1, col_ex2 = st.columns([1, 3])
    with col_ex1:
        if st.button("🎲 Load a real example"):
            manifest_df = get_train_val_manifest(str(resolve_path("data/manifest.csv")), str(resolve_path("data/splits.json")))
            if manifest_df.empty:
                st.error("Could not load real samples from manifest.")
            else:
                sample_row = manifest_df.sample(n=1, random_state=np.random.randint(0, 100000)).iloc[0]
                s2_arr, s2_meta = read_geotiff(Path(sample_row["cloudy_optical_path"]))
                s1_arr, s1_meta = read_geotiff(Path(sample_row["sar_vv_path"]))
                tgt_arr, tgt_meta = read_geotiff(Path(sample_row["clear_optical_path"]))
                st.session_state["s2_cloudy_arr"] = s2_arr
                st.session_state["s2_cloudy_meta"] = s2_meta
                st.session_state["s1_sar_arr"] = s1_arr
                st.session_state["s1_sar_meta"] = s1_meta
                st.session_state["s2_target_arr"] = tgt_arr
                st.session_state["s2_target_meta"] = tgt_meta
                st.session_state["sample_info"] = {
                    "scene_id": str(sample_row["scene_id"]),
                    "patch_id": str(sample_row["patch_id"]),
                    "pair_id": str(sample_row["pair_id"]),
                    "source": "SEN12MS-CR ROIs2017_winter (train/val)",
                }
                st.session_state["reconstruction"] = None
                st.session_state["reconstructed_surface_path"] = None
                st.session_state["reconstructed_provenance_path"] = None
                st.session_state["cloud_mask_path"] = None
                st.rerun()

    with col_ex2:
        if st.session_state["sample_info"]:
            info = st.session_state["sample_info"]
            st.success(
                f"✅ Real Example Loaded (Winter Scene Only) — **Scene**: `{info['scene_id']}` | "
                f"**Patch**: `{info['patch_id']}` | **Pair**: `{info['pair_id']}`"
            )

    with st.expander("Or Upload Real Calibrated GeoTIFFs (Licence Acknowledgement Required)", expanded=(st.session_state["s2_cloudy_arr"] is None)):
        st.caption(DATA_LICENCE_NOTICE)
        st.caption(FOREIGN_OPERATOR_NOTICE)
        licence_ack = st.checkbox(
            "I acknowledge the SEN12MS-CR (CC-BY 4.0) / Copernicus Sentinel terms and confirm I have rights to process uploaded GeoTIFFs.",
            value=False,
            key="upload_licence_ack",
        )
        if not licence_ack:
            st.info("Please tick the data-licence acknowledgement above before uploading custom GeoTIFFs.")
        elif enforce_login and not is_authenticated:
            st.warning("Please sign in to upload custom GeoTIFFs.")
        else:
            up_col1, up_col2, up_col3 = st.columns(3)
            with up_col1:
                cloudy_label = (
                    "Cloudy Optical GeoTIFF (13 bands or 3 bands Green/Red/NIR)"
                    if selected_mask_mode == "brightness_only"
                    else "Cloudy Sentinel-2 GeoTIFF (13 bands)"
                )
                cloudy_file = st.file_uploader(cloudy_label, type=["tif", "tiff", "png", "jpg"])
            with up_col2:
                sar_file = st.file_uploader("Sentinel-1 SAR GeoTIFF (2 bands VV/VH in dB)", type=["tif", "tiff", "png", "jpg"])
            with up_col3:
                target_file = st.file_uploader("Optional Cloud-Free Target GeoTIFF", type=["tif", "tiff", "png", "jpg"])

            if cloudy_file is not None:
                c_arr, c_meta, c_err = validate_geotiff_upload(
                    cloudy_file.getvalue(), cloudy_file.name, "s2_cloudy", mask_mode=selected_mask_mode
                )
                if c_err:
                    st.error(c_err)
                else:
                    st.session_state["s2_cloudy_arr"] = c_arr
                    st.session_state["s2_cloudy_meta"] = c_meta
                    st.session_state["sample_info"] = None
                    st.session_state["reconstruction"] = None
                    st.session_state["reconstructed_surface_path"] = None

            if sar_file is not None:
                s_arr, s_meta, s_err = validate_geotiff_upload(sar_file.getvalue(), sar_file.name, "s1_sar")
                if s_err:
                    st.error(s_err)
                else:
                    st.session_state["s1_sar_arr"] = s_arr
                    st.session_state["s1_sar_meta"] = s_meta
                    st.session_state["reconstruction"] = None
                    st.session_state["reconstructed_surface_path"] = None

            if target_file is not None:
                t_arr, t_meta, t_err = validate_geotiff_upload(target_file.getvalue(), target_file.name, "s2_target")
                if t_err:
                    st.error(t_err)
                else:
                    st.session_state["s2_target_arr"] = t_arr
                    st.session_state["s2_target_meta"] = t_meta
                    st.session_state["reconstruction"] = None

    st.divider()

    s2_data = st.session_state["s2_cloudy_arr"]
    s1_data = st.session_state["s1_sar_arr"]
    s2_meta = st.session_state["s2_cloudy_meta"]
    s1_meta = st.session_state["s1_sar_meta"]
    target_data = st.session_state["s2_target_arr"]

    if s2_data is None or s1_data is None:
        st.markdown(render_empty_state(), unsafe_allow_html=True)
        st.markdown(render_footer(), unsafe_allow_html=True)
        return

    # -----------------------------------------------------------------------
    # Mandatory Fail-Closed Geospatial Compliance Guard (BEFORE any processing)
    # -----------------------------------------------------------------------
    guard = ComplianceGuard(
        zones_path=resolve_path("configs/restricted_zones.geojson"),
        log_path=resolve_path("data/processed/compliance_log.csv"),
    )
    b = s2_meta.get("bounds")
    bounds_tuple = (b.left, b.bottom, b.right, b.top) if hasattr(b, "left") else b
    s_info_cur = st.session_state.get("sample_info") or {}
    input_label = s_info_cur.get("pair_id") or s2_meta.get("filename") or "uploaded_geotiff"
    is_custom_upload = st.session_state.get("sample_info") is None
    eff_licence_ack = bool(st.session_state.get("upload_licence_ack", False)) if is_custom_upload else True

    compliance_decision = guard.check_bounds(
        bounds=bounds_tuple,
        crs=s2_meta.get("crs"),
        input_id=str(input_label),
        licence_acknowledged=eff_licence_ack,
        require_licence_acknowledgement=True,
    )
    st.session_state["compliance_decision"] = compliance_decision

    if not compliance_decision.allowed:
        st.session_state["reconstruction"] = None
        st.session_state["reconstructed_surface_path"] = None
        _render_blocked_screen(compliance_decision)
        st.markdown(render_footer(), unsafe_allow_html=True)
        return

    with st.expander("🛡️ Geospatial Compliance Guard Check (Logged)", expanded=False):
        st.success(f"Decision: `{compliance_decision.decision}` | Input: `{compliance_decision.input_id}`")
        st.caption(compliance_decision.reason)
        if compliance_decision.disclaimer:
            st.info(compliance_decision.disclaimer)

    aligned_s1, align_err = align_arrays_if_needed(s2_data, s2_meta, s1_data, s1_meta)
    if align_err:
        st.error(align_err)
        st.markdown(render_footer(), unsafe_allow_html=True)
        return
    s1_data = aligned_s1

    rgb_nir, mask, _, _ = extract_s2_bands_and_mask(
        s2_data,
        scale_factor=10000.0,
        brightness_thresh=0.20,
        cirrus_thresh=cirrus_threshold,
        mask_mode=selected_mask_mode,
        is_scaled=(not np.issubdtype(s2_data.dtype, np.integer)),
    )
    cloud_pct = float(np.mean(mask)) * 100.0

    # -----------------------------------------------------------------------
    # Section 2: Telemetry & Sensor Preview
    # -----------------------------------------------------------------------
    st.markdown("### 🔭 2. Telemetry & Sensor Preview (False Colour: Green / Red / NIR)")
    prev_col1, prev_col2, prev_col3 = st.columns(3)

    with prev_col1:
        st.markdown("**Cloudy Optical**")
        color_mode = st.radio("Display Mode", ["False Colour (Green/Red/NIR)", "True Colour (RGB)"], horizontal=True)
        s2_norm = (s2_data.astype(np.float32) / 10000.0).clip(0.0, 1.0)
        if color_mode.startswith("False Colour"):
            disp_img = np.stack([s2_norm[7], s2_norm[3], s2_norm[2]], axis=-1)
        else:
            disp_img = np.stack([s2_norm[3], s2_norm[2], s2_norm[1]], axis=-1)
        st.image(np.clip(disp_img * 2.5, 0.0, 1.0), caption=f"Optical Input Preview ({color_mode})", width="stretch")

    with prev_col2:
        st.markdown(f"**Detected Cloud Mask ({cloud_pct:.1f}% Cloud)**")
        st.image(mask[0], caption=f"Heuristic Cloud Mask (cirrus_thresh={cirrus_threshold:.4f})", width="stretch")

    with prev_col3:
        st.markdown("**Sentinel-1 SAR**")
        sar_channel = st.radio("SAR Polarisation", ["VV (dB)", "VH (dB)"], horizontal=True)
        sar_idx = 0 if sar_channel.startswith("VV") else 1
        sar_lo = -25.0 if sar_idx == 0 else -32.5
        sar_vis = np.clip((s1_data[sar_idx] - sar_lo) / (0.0 - sar_lo), 0.0, 1.0)
        st.image(sar_vis, caption=f"Sentinel-1 {sar_channel}", width="stretch")

    # 3D Relief View (never hard-codes scene 108 / p13 when custom uploaded)
    st.markdown("#### 🌐 Real-Data 3D Surface Relief Visualization")
    sar_vv_norm = np.clip((s1_data[0] - (-25.0)) / 25.0, 0.0, 1.0)
    cloud_vis = np.stack([rgb_nir[2], rgb_nir[1], rgb_nir[0]], axis=-1)
    target_vis = None
    if target_data is not None:
        if target_data.shape[0] == 13:
            t_scaled = (target_data.astype(np.float32) / 10000.0).clip(0.0, 1.0)
            target_vis = np.stack([t_scaled[7], t_scaled[3], t_scaled[2]], axis=-1)
        else:
            t_scaled = (target_data.astype(np.float32) / 10000.0).clip(0.0, 1.0) if np.issubdtype(target_data.dtype, np.integer) else target_data.astype(np.float32)
            target_vis = np.stack([t_scaled[2], t_scaled[1], t_scaled[0]], axis=-1)

    sc_id = str(s_info_cur.get("scene_id", "Uploaded"))
    pt_id = str(s_info_cur.get("patch_id", "N/A"))

    components.html(
        render_relief_3d_component(
            sar_vv_norm=sar_vv_norm,
            optical_rgb=cloud_vis,
            cloudy_rgb=cloud_vis,
            target_rgb=target_vis,
            downsample_factor=2,
            scene_id=sc_id,
            patch_id=pt_id,
            checkpoint_name=selected_ckpt_path.name,
            epochs=epochs_trained,
            height_px=480,
        ),
        height=484,
        scrolling=False,
    )
    st.caption(
        f"SAR backscatter is used as relief for visualization only; it is not elevation. "
        f"(Scene {sc_id}, Patch {pt_id}, Checkpoint {selected_ckpt_path.name}, {training_status}, false-colour Green/Red/NIR)"
    )

    st.divider()

    # -----------------------------------------------------------------------
    # Section 3: Inference & Evidence-Preserving Fusion
    # -----------------------------------------------------------------------
    st.markdown("### ⚡ 3. Surface Reconstruction & Evidence-Preserving Fusion")
    reconstruct_clicked = st.button("🚀 Reconstruct Surface", type="primary")

    if reconstruct_clicked:
        if metadata_mismatch_err is not None:
            st.error(f"⛔ Reconstruction refused: {metadata_mismatch_err}")
            return
        if enforce_login and not is_authenticated:
            st.error("🔒 Reconstruction requires an authenticated operator session. Please sign in.")
            return
        if is_authenticated and today_usage["reconstruction_count"] >= plan_limits["max_runs_per_day"]:
            st.error(f"⛔ Daily run limit reached ({today_usage['reconstruction_count']}/{plan_limits['max_runs_per_day']}).")
            return

        tiles_s2, positions = tile(s2_data, size=256, overlap=32)
        tiles_s1, _ = tile(s1_data, size=256, overlap=32)
        total_tiles = len(tiles_s2)

        if total_tiles > plan_limits["max_tiles_per_run"]:
            st.error(f"⛔ Tile limit exceeded: active access level supports up to {plan_limits['max_tiles_per_run']} tiles, got {total_tiles}.")
            return

        progress_bar = st.progress(0, text=f"Processing tile 0 / {total_tiles}...")
        mc_passes = int(u_cfg.get("mc_dropout", {}).get("n_passes", 10))
        cal_thresh = u_cfg.get("calibration", {}).get("insufficient_evidence_threshold")

        raw_pred_tiles: List[np.ndarray] = []
        mask_tiles: List[np.ndarray] = []
        unc_tiles: List[np.ndarray] = []
        mc_available_all = bool(enable_mc_dropout and has_active_dropout(model_obj))

        for idx, (t_s2, t_s1) in enumerate(zip(tiles_s2, tiles_s1)):
            pred_t, mask_t, unc_t, mc_ok = _predict_tile_unified(
                model_obj,
                model_arch,
                raw_ckpt_dict,
                t_s2,
                t_s1,
                cirrus_thresh=cirrus_threshold,
                mask_mode=selected_mask_mode,
                sar_off=selected_sar_off,
                run_mc=mc_available_all,
                mc_passes=mc_passes,
            )
            raw_pred_tiles.append(pred_t)
            mask_tiles.append(mask_t)
            if mc_ok and unc_t is not None:
                unc_tiles.append(unc_t)
            else:
                mc_available_all = False
            progress_bar.progress((idx + 1) / total_tiles, text=f"Processing tile {idx + 1} / {total_tiles}...")

        h_full, w_full = s2_data.shape[1], s2_data.shape[2]
        full_raw_pred = untile(raw_pred_tiles, positions, out_shape=(3, h_full, w_full)).astype(np.float32)
        full_mask_soft = untile(mask_tiles, positions, out_shape=(h_full, w_full))
        binary_full_mask = (full_mask_soft > 0.5).astype(np.float32)
        full_unc_map = (
            untile(unc_tiles, positions, out_shape=(h_full, w_full)).astype(np.float32)
            if (mc_available_all and len(unc_tiles) == total_tiles)
            else None
        )

        # Evidence-preserving fusion: clear pixels copied BYTE-IDENTICAL unchanged from rgb_nir
        fused_res = fuse_evidence_preserving(
            cloudy_optical=rgb_nir.astype(np.float32),
            estimated_optical=full_raw_pred,
            cloud_mask=binary_full_mask,
            uncertainty_map=full_unc_map,
            insufficient_threshold=cal_thresh if full_unc_map is not None else None,
        )
        fused_arr = fused_res["fused"]
        provenance_arr = fused_res["provenance"]

        export_dir = (
            resolve_path("data/user_data") / f"user_{user['id']}"
            if is_authenticated
            else Path(tempfile.gettempdir()) / "cthru_app_exports"
        )
        export_dir.mkdir(parents=True, exist_ok=True)

        surface_path = export_dir / "reconstructed_surface.tif"
        provenance_tif_path = export_dir / "reconstructed_fused_provenance.tif"
        mask_path = export_dir / "cloud_mask.tif"

        # 3-band GeoTIFF (preserves CRS/transform & backward compatibility) + full provenance GeoTIFF
        export_geotiff(surface_path, np.nan_to_num(fused_arr, nan=0.0), reference_meta=s2_meta, dtype=np.float32)
        write_fused_geotiff(
            provenance_tif_path,
            fused_arr,
            provenance_arr,
            crs=s2_meta["crs"],
            transform=s2_meta["transform"],
            uncertainty_map=full_unc_map,
            extra_tags={"CHECKPOINT": selected_ckpt_path.name, "TRAINING_STATUS": training_status},
        )
        export_geotiff(mask_path, binary_full_mask.astype(np.uint8), reference_meta=s2_meta, dtype=np.uint8)

        st.session_state["reconstruction"] = {
            "composite": fused_arr,
            "mask": binary_full_mask[np.newaxis, :, :],
            "provenance": provenance_arr,
            "provenance_counts": fused_res["counts"],
            "provenance_fractions": fused_res["fractions"],
            "uncertainty_available": full_unc_map is not None,
            "uncertainty_map": full_unc_map,
            "insufficient_threshold": cal_thresh,
        }
        st.session_state["reconstructed_surface_path"] = str(surface_path)
        st.session_state["reconstructed_provenance_path"] = str(provenance_tif_path)
        st.session_state["cloud_mask_path"] = str(mask_path)

        if is_authenticated:
            record_reconstruction_usage(user["id"], tile_count=total_tiles)

        st.success("✨ Evidence-preserving reconstruction completed!")

    st.divider()

    recon_res = st.session_state.get("reconstruction")
    if recon_res is None:
        st.markdown(render_footer(), unsafe_allow_html=True)
        return

    comp_arr = recon_res["composite"]
    comp_arr_disp = np.nan_to_num(comp_arr, nan=0.0)
    comp_mask = recon_res["mask"]
    prov_arr = recon_res["provenance"]
    prov_frac = recon_res["provenance_fractions"]

    # -----------------------------------------------------------------------
    # Section 4: Composited Result & Provenance Overlay
    # -----------------------------------------------------------------------
    st.markdown("### 🖼️ 4. Reconstruction Analysis & Provenance Overlay (False Colour: Green/Red/NIR)")

    p1, p2, p3 = st.columns(3)
    with p1:
        st.metric("Observed (Byte-Identical Clear)", f"{prov_frac['observed'] * 100:.1f}%")
    with p2:
        st.metric("Model-Estimated (Cloud Region)", f"{prov_frac['estimated'] * 100:.1f}%")
    with p3:
        st.metric("Insufficient Evidence (Unfilled)", f"{prov_frac['insufficient'] * 100:.1f}%")

    st.markdown("#### Before / After Wipe Slider")
    split_pos = st.slider("Wipe Split Position (%)", min_value=0, max_value=100, value=50, step=1)
    before_vis = np.stack([rgb_nir[2], rgb_nir[1], rgb_nir[0]], axis=-1)
    after_vis = np.stack([comp_arr_disp[2], comp_arr_disp[1], comp_arr_disp[0]], axis=-1)
    prov_overlay_vis = _render_provenance_overlay(after_vis, prov_arr)

    h_img, w_img, _ = before_vis.shape
    split_x = int((split_pos / 100.0) * w_img)
    wiped_img = np.zeros_like(before_vis)
    if split_x > 0:
        wiped_img[:, :split_x, :] = before_vis[:, :split_x, :]
    if split_x < w_img:
        wiped_img[:, split_x:, :] = after_vis[:, split_x:, :]
    if 0 < split_x < w_img:
        wiped_img[:, max(0, split_x - 1): min(w_img, split_x + 1), :] = [0.13, 0.83, 0.93]

    st.image(
        np.clip(wiped_img * 2.5, 0.0, 1.0),
        caption=f"◀ Cloudy Optical ({split_pos}%) | Composited Surface ({100 - split_pos}%) ▶ — False Colour (Green/Red/NIR)",
        width="stretch",
    )

    res_col1, res_col2, res_col3 = st.columns(3)
    with res_col1:
        st.markdown("**Cloudy Optical (Before)**")
        st.image(np.clip(before_vis * 2.5, 0.0, 1.0), caption="Observed Input (False Colour Green/Red/NIR)", width="stretch")
    with res_col2:
        st.markdown("**Composited Output (After)**")
        st.image(np.clip(after_vis * 2.5, 0.0, 1.0), caption="Clear=Observed, Cloud=Estimated (Green/Red/NIR)", width="stretch")
    with res_col3:
        st.markdown("**Provenance Overlay**")
        st.image(prov_overlay_vis, caption="Unshaded=Observed (0), Cyan=Estimated (1), Magenta=Insufficient (2)", width="stretch")

    # Real MC Dropout uncertainty map ONLY when real MC Dropout output exists (never heuristic!)
    if recon_res.get("uncertainty_available") and recon_res.get("uncertainty_map") is not None:
        st.markdown("#### 🎯 MC Dropout Epistemic Uncertainty Map (Real Multi-Pass Std)")
        unc_map = recon_res["uncertainty_map"]
        fig_unc, ax_unc = plt.subplots(figsize=(6, 3.2), dpi=140)
        fig_unc.patch.set_facecolor("#05060F")
        ax_unc.set_facecolor("#05060F")
        im_u = ax_unc.imshow(unc_map * comp_mask[0], cmap="magma")
        cbar_u = plt.colorbar(im_u, ax=ax_unc, label="MC Dropout Std (Reflectance)")
        cbar_u.ax.yaxis.label.set_color("#E8ECF8")
        cbar_u.ax.tick_params(colors="#9AA4C7")
        ax_unc.axis("off")
        st.pyplot(fig_unc)
        plt.close(fig_unc)
    else:
        st.caption(
            "Uncertainty map: unavailable for this run (enable MC Dropout with a checkpoint containing active `Dropout2d` layers; "
            "heuristic proxies are never shown)."
        )

    # 3D Relief View
    st.markdown("#### 🌐 3D Surface Relief Visualization")
    components.html(
        render_relief_3d_component(
            sar_vv_norm=sar_vv_norm,
            optical_rgb=after_vis,
            cloudy_rgb=cloud_vis,
            target_rgb=target_vis,
            downsample_factor=2,
            scene_id=sc_id,
            patch_id=pt_id,
            checkpoint_name=selected_ckpt_path.name,
            epochs=epochs_trained,
            height_px=480,
        ),
        height=484,
        scrolling=False,
    )
    st.caption(f"SAR backscatter is used as relief for visualization only; it is not elevation. (Scene {sc_id}, Patch {pt_id}, {training_status})")

    st.divider()

    # -----------------------------------------------------------------------
    # Section 5: Run-Specific Quantitative Verification
    # -----------------------------------------------------------------------
    st.markdown("### 📊 5. Run Metrics (Current Tile Only)")
    if target_data is not None:
        if target_data.shape[0] == 13:
            tgt_scaled = (target_data.astype(np.float32) / 10000.0).clip(0.0, 1.0)
            tgt_g_r_nir = tgt_scaled[[2, 3, 7]]
        else:
            tgt_scaled = (target_data.astype(np.float32) / 10000.0).clip(0.0, 1.0) if np.issubdtype(target_data.dtype, np.integer) else target_data.astype(np.float32)
            tgt_g_r_nir = tgt_scaled[:3]

        comp_t = torch.from_numpy(comp_arr_disp).float()
        tgt_t = torch.from_numpy(tgt_g_r_nir).float()
        mask_t = torch.from_numpy(comp_mask).float()
        cloudy_t = torch.from_numpy(rgb_nir).float()

        train_mean_vec = load_train_target_mean()
        m_model = compute_all_metrics(comp_t, tgt_t, cloud_mask=mask_t)
        m_cloudy = compute_all_metrics(cloudy_t, tgt_t, cloud_mask=mask_t)
        if train_mean_vec is not None:
            mean_spatial = torch.from_numpy(train_mean_vec).float().view(3, 1, 1).expand_as(tgt_t)
            m_mean = compute_all_metrics(mean_spatial, tgt_t, cloud_mask=mask_t)
        else:
            m_mean = m_cloudy

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(render_instrument_card("Cloud PSNR", "dB", m_model["psnr_cloud"], m_cloudy["psnr_cloud"], m_mean["psnr_cloud"], True), unsafe_allow_html=True)
        with c2:
            st.markdown(render_instrument_card("Cloud SSIM", "Index [0-1]", m_model["ssim_cloud"], m_cloudy["ssim_cloud"], m_mean["ssim_cloud"], True), unsafe_allow_html=True)
        with c3:
            st.markdown(render_instrument_card("Cloud SAM (3-band)", "rad", m_model["sam_cloud"], m_cloudy["sam_cloud"], m_mean["sam_cloud"], False), unsafe_allow_html=True)
        with c4:
            st.markdown(render_instrument_card("Cloud MSE", "Loss", m_model["mse_cloud"], m_cloudy["mse_cloud"], m_mean["mse_cloud"], False), unsafe_allow_html=True)
    else:
        st.info("📊 **Metrics**: N/A: no ground truth supplied (upload a cloud-free target GeoTIFF or click 'Load a real example' to view metrics).")

    st.divider()

    # -----------------------------------------------------------------------
    # Section 6: Protected Exports & Downloads (Strictly After Login)
    # -----------------------------------------------------------------------
    st.markdown("### 💾 6. Exports & Downloads (Login Required)")
    surface_path = Path(st.session_state["reconstructed_surface_path"])
    prov_path = Path(st.session_state["reconstructed_provenance_path"])
    mask_path = Path(st.session_state["cloud_mask_path"])

    if not is_authenticated:
        st.warning("🔒 Artifact downloads require signing in on the **Account** page.")
    else:
        surface_bytes = create_user_download_bytes(user, surface_path)
        prov_bytes = create_user_download_bytes(user, prov_path)
        mask_bytes = create_user_download_bytes(user, mask_path)
        png_bytes = arr_to_png_bytes(after_vis)

        dl1, dl2, dl3, dl4 = st.columns(4)
        with dl1:
            st.download_button("💾 Fused + Provenance GeoTIFF", data=prov_bytes, file_name="reconstructed_fused_provenance.tif", mime="image/tiff", help="Bands: Green, Red, NIR, Provenance (0/1/2) [+ Uncertainty]. Preserves CRS & transform.")
        with dl2:
            st.download_button("💾 3-Band Surface GeoTIFF", data=surface_bytes, file_name="reconstructed_surface.tif", mime="image/tiff", help="3 bands (Green, Red, NIR), preserving CRS & transform.")
        with dl3:
            st.download_button("💾 Cloud Mask GeoTIFF", data=mask_bytes, file_name="cloud_mask.tif", mime="image/tiff")
        with dl4:
            st.download_button("🖼️ False-Colour PNG", data=png_bytes, file_name="reconstructed_false_colour.png", mime="image/png")

    st.markdown(render_footer(), unsafe_allow_html=True)


if __name__ == "__main__":
    show_demo()
