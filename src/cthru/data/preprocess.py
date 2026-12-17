"""Centralized, config-driven preprocessing for C-THRU SEN12MS-CR (Phase 3+).

Reads ``configs/preprocess.yaml`` as the single source of truth for:
- Per-channel Sentinel-1 SAR dB clipping: VV in [-25.0, 0.0] dB, VH in [-32.5, 0.0] dB
- Sentinel-2 reflectance scaling based on integer dtype or explicit ``is_scaled`` flag
- NaN / Inf sanitization prior to clipping
- Checkpoint metadata serialization and SHA-256 hashing
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

from cthru.paths import resolve_path

DEFAULT_PREPROCESS_CONFIG_PATH = "configs/preprocess.yaml"


@dataclass(frozen=True)
class PreprocessConfig:
    preprocess_version: str = "2.0"
    dataset: str = "SEN12MS-CR"
    sar_bands: Tuple[str, ...] = ("VV", "VH")
    sar_vv_db_min: float = -25.0
    sar_vv_db_max: float = 0.0
    sar_vh_db_min: float = -32.5
    sar_vh_db_max: float = 0.0
    optical_bands: Tuple[str, ...] = ("B3_Green", "B4_Red", "B8_NIR")
    optical_band_indices_0based: Tuple[int, ...] = (2, 3, 7)
    cirrus_band: str = "B10_Cirrus"
    cirrus_band_index_0based: int = 10
    s2_scale_factor: float = 10000.0
    s2_clip_min: float = 0.0
    s2_clip_max: float = 1.0
    cloud_brightness_thresh: float = 0.20
    cloud_cirrus_thresh: float = 0.015
    dilation_radius_px: int = 3
    default_mask_mode: str = "brightness_cirrus"
    config_path: str = DEFAULT_PREPROCESS_CONFIG_PATH
    config_sha256: str = ""

    def to_checkpoint_metadata(self) -> Dict[str, Any]:
        """Return a JSON/torch-serializable metadata dict to embed in every checkpoint."""
        d = asdict(self)
        d["sar_bands"] = list(self.sar_bands)
        d["optical_bands"] = list(self.optical_bands)
        d["optical_band_indices_0based"] = list(self.optical_band_indices_0based)
        return d


def compute_preprocess_config_sha256(
    config_path: Path | str = DEFAULT_PREPROCESS_CONFIG_PATH,
) -> str:
    """Compute SHA-256 hex digest of configs/preprocess.yaml."""
    p = resolve_path(config_path)
    if not p.exists():
        raise FileNotFoundError(f"Preprocess config not found: {p}")
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_preprocess_config(
    config_path: Path | str = DEFAULT_PREPROCESS_CONFIG_PATH,
) -> PreprocessConfig:
    """Load and validate preprocessing specification from YAML."""
    p = resolve_path(config_path)
    if not p.exists():
        raise FileNotFoundError(f"Preprocess config not found: {p}")

    raw_bytes = p.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    raw = yaml.safe_load(raw_bytes.decode("utf-8")) or {}

    sar = raw.get("sar", {})
    opt = raw.get("optical", {})
    cm = raw.get("cloud_mask", {})

    vv_min = float(sar["vv_db_min"])
    vv_max = float(sar["vv_db_max"])
    vh_min = float(sar["vh_db_min"])
    vh_max = float(sar["vh_db_max"])
    if vv_min >= vv_max:
        raise ValueError(f"Invalid SAR VV bounds: [{vv_min}, {vv_max}]")
    if vh_min >= vh_max:
        raise ValueError(f"Invalid SAR VH bounds: [{vh_min}, {vh_max}]")

    scale_factor = float(opt["scale_factor"])
    if scale_factor <= 0:
        raise ValueError(f"Invalid S2 scale_factor: {scale_factor}")

    return PreprocessConfig(
        preprocess_version=str(raw.get("preprocess_version", "2.0")),
        dataset=str(raw.get("dataset", "SEN12MS-CR")),
        sar_bands=tuple(sar.get("bands", ["VV", "VH"])),
        sar_vv_db_min=vv_min,
        sar_vv_db_max=vv_max,
        sar_vh_db_min=vh_min,
        sar_vh_db_max=vh_max,
        optical_bands=tuple(opt.get("bands", ["B3_Green", "B4_Red", "B8_NIR"])),
        optical_band_indices_0based=tuple(int(i) for i in opt.get("band_indices_0based", [2, 3, 7])),
        cirrus_band=str(opt.get("cirrus_band", "B10_Cirrus")),
        cirrus_band_index_0based=int(opt.get("cirrus_band_index_0based", 10)),
        s2_scale_factor=scale_factor,
        s2_clip_min=float(opt.get("clip_min", 0.0)),
        s2_clip_max=float(opt.get("clip_max", 1.0)),
        cloud_brightness_thresh=float(cm.get("brightness_thresh", 0.20)),
        cloud_cirrus_thresh=float(cm.get("cirrus_thresh", 0.015)),
        dilation_radius_px=int(cm.get("dilation_radius_px", 3)),
        default_mask_mode=str(cm.get("default_mask_mode", "brightness_cirrus")),
        config_path=str(p),
        config_sha256=sha256,
    )


def normalize_sar_vv_vh(
    sar_arr: np.ndarray,
    cfg: Optional[PreprocessConfig] = None,
) -> np.ndarray:
    """Sanitize NaN/Inf and apply per-channel SAR dB clipping and [0, 1] scaling.

    Channel 0 (VV): clipped to [cfg.sar_vv_db_min, cfg.sar_vv_db_max] (default [-25.0, 0.0] dB).
    Channel 1 (VH): clipped to [cfg.sar_vh_db_min, cfg.sar_vh_db_max] (default [-32.5, 0.0] dB).

    Returns float32 array of shape (2, H, W) strictly in [0.0, 1.0] with zero NaNs/Infs.
    """
    if cfg is None:
        cfg = load_preprocess_config()

    arr = np.asarray(sar_arr, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D SAR array (C, H, W), got shape {arr.shape}")
    if arr.shape[0] < 2:
        raise ValueError(
            f"Expected at least 2 SAR channels (VV, VH), got {arr.shape[0]} channel(s)."
        )

    vv_raw = np.nan_to_num(
        arr[0],
        nan=cfg.sar_vv_db_min,
        neginf=cfg.sar_vv_db_min,
        posinf=cfg.sar_vv_db_max,
    )
    vh_raw = np.nan_to_num(
        arr[1],
        nan=cfg.sar_vh_db_min,
        neginf=cfg.sar_vh_db_min,
        posinf=cfg.sar_vh_db_max,
    )

    vv_norm = (np.clip(vv_raw, cfg.sar_vv_db_min, cfg.sar_vv_db_max) - cfg.sar_vv_db_min) / (
        cfg.sar_vv_db_max - cfg.sar_vv_db_min
    )
    vh_norm = (np.clip(vh_raw, cfg.sar_vh_db_min, cfg.sar_vh_db_max) - cfg.sar_vh_db_min) / (
        cfg.sar_vh_db_max - cfg.sar_vh_db_min
    )

    return np.stack([vv_norm, vh_norm], axis=0).astype(np.float32)


def scale_s2_optical(
    s2_data: np.ndarray,
    scale_factor: float = 10000.0,
    is_scaled: Optional[bool] = None,
    clip_min: float = 0.0,
    clip_max: float = 1.0,
) -> np.ndarray:
    """Scale Sentinel-2 optical imagery to reflectance [clip_min, clip_max] with NaN sanitization.

    Scaling rule (no heuristic max-value guessing):
    - If ``is_scaled is True``: treat input as already-scaled reflectance, sanitize NaN/Inf, clip.
    - If ``is_scaled is False``: sanitize NaN/Inf, divide by ``scale_factor``, clip.
    - If ``is_scaled is None``: divide integer dtypes (e.g. uint16 DN) by ``scale_factor``;
      treat floating dtypes as already-scaled reflectance.
    """
    arr = np.asarray(s2_data)
    if scale_factor <= 0:
        raise ValueError(f"scale_factor must be > 0, got {scale_factor}")

    if is_scaled is None:
        should_divide = bool(np.issubdtype(arr.dtype, np.integer))
    else:
        should_divide = not bool(is_scaled)

    arr_f = arr.astype(np.float32, copy=False)
    if should_divide:
        arr_clean = np.nan_to_num(
            arr_f,
            nan=0.0,
            neginf=0.0,
            posinf=scale_factor * clip_max,
        )
        scaled = arr_clean / float(scale_factor)
    else:
        arr_clean = np.nan_to_num(
            arr_f,
            nan=0.0,
            neginf=clip_min,
            posinf=clip_max,
        )
        scaled = arr_clean

    return np.clip(scaled, clip_min, clip_max).astype(np.float32)
