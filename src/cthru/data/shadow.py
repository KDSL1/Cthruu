"""Documented heuristic cloud-shadow detector and empirical validation helper.

Method (Heuristic Shadow Mask without Solar-Geometry Metadata):
  SEN12MS-CR GeoTIFF patches do NOT include per-patch acquisition timestamps or
  solar azimuth/zenith angles, nor do 3-band inputs include SWIR/thermal bands.
  Therefore, this detector implements a documented heuristic:
    1. Search candidate geometric offsets around the detected cloud mask along
       8 compass directions (steps of 4..20 pixels) and select the offset direction
       with the lowest mean NIR reflectance outside the cloud mask (proxy for
       likely shadow projection direction when solar azimuth is absent).
    2. Mark valid non-cloud pixels inside that shifted shadow search zone whose
       NIR reflectance is low (``nir < nir_abs_thresh`` and
       ``nir < nir_rel_factor * clear_nir_median``) and whose mean reflectance
       across [Green, Red, NIR] is dark (``mean_refl < mean_abs_thresh``).
    3. Apply morphological opening/closing to remove isolated single-pixel noise,
       strictly excluding the cloud mask itself.

Validation:
  ``validate_shadow_mask_against_clear`` empirically checks detected shadow pixels
  against paired cloud-free target reflectance: a true cloud shadow must be darker
  in the cloudy acquisition than in the clear target (``cloudy_nir - clear_nir <= -delta``).
  If precision is low (e.g., dark winter forests/water/terrain shadows dominate),
  the shadow mask MUST be reported as NOT reliably validated.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
from scipy.ndimage import binary_closing, binary_dilation, binary_opening


_OFFSET_DIRS = [
    (1, 0), (-1, 0), (0, 1), (0, -1),
    (1, 1), (1, -1), (-1, 1), (-1, -1),
]


def _shift_mask(mask_bool: np.ndarray, dy: int, dx: int) -> np.ndarray:
    h, w = mask_bool.shape
    out = np.zeros((h, w), dtype=bool)
    src_y0 = max(0, -dy)
    src_y1 = min(h, h - dy)
    src_x0 = max(0, -dx)
    src_x1 = min(w, w - dx)
    dst_y0 = max(0, dy)
    dst_y1 = min(h, h + dy)
    dst_x0 = max(0, dx)
    dst_x1 = min(w, w + dx)
    if src_y1 > src_y0 and src_x1 > src_x0:
        out[dst_y0:dst_y1, dst_x0:dst_x1] = mask_bool[src_y0:src_y1, src_x0:src_x1]
    return out


def detect_heuristic_cloud_shadow(
    rgb_nir: np.ndarray,
    cloud_mask: np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
    min_offset_px: int = 4,
    max_offset_px: int = 20,
    step_px: int = 4,
    nir_abs_thresh: float = 0.10,
    nir_rel_factor: float = 0.65,
    mean_abs_thresh: float = 0.08,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Compute a binary heuristic cloud-shadow mask (1, H, W) disjoint from cloud_mask.

    Args:
        rgb_nir: (3, H, W) calibrated reflectance in [0, 1], band order [Green, Red, NIR].
        cloud_mask: (1, H, W) or (H, W) binary cloud mask (> 0.5 = cloud).
        valid_mask: Optional (H, W) valid-pixel boolean mask.

    Returns:
        shadow_mask: (1, H, W) float32 binary mask (1.0 = candidate shadow, 0.0 = non-shadow).
        info: Dictionary describing selected offset direction and coverage stats.
    """
    arr = np.asarray(rgb_nir, dtype=np.float32)
    c_mask = (cloud_mask[0] > 0.5) if cloud_mask.ndim == 3 else (cloud_mask > 0.5)
    h, w = c_mask.shape

    if valid_mask is None:
        v_mask = np.any(arr > 1e-4, axis=0)
    else:
        v_mask = (valid_mask[0] > 0.5) if valid_mask.ndim == 3 else (valid_mask > 0.5)

    non_cloud_valid = (~c_mask) & v_mask
    if not np.any(c_mask) or not np.any(non_cloud_valid):
        return np.zeros((1, h, w), dtype=np.float32), {
            "best_direction": None,
            "shadow_pct_valid": 0.0,
            "n_shadow_px": 0,
            "solar_metadata_available": False,
        }

    nir = arr[2]
    mean_refl = np.mean(arr, axis=0)
    clear_nir_med = float(np.median(nir[non_cloud_valid]))
    eff_nir_thresh = min(float(nir_abs_thresh), float(nir_rel_factor) * clear_nir_med)

    # Pick likely shadow offset direction with lowest mean NIR outside cloud
    best_dir = (1, 1)
    best_score = float("inf")
    best_zone = np.zeros((h, w), dtype=bool)

    for dy_u, dx_u in _OFFSET_DIRS:
        zone = np.zeros((h, w), dtype=bool)
        for dist in range(min_offset_px, max_offset_px + 1, step_px):
            zone |= _shift_mask(c_mask, dy_u * dist, dx_u * dist)
        zone &= non_cloud_valid
        if int(np.sum(zone)) < 16:
            continue
        score = float(np.mean(nir[zone]))
        if score < best_score:
            best_score = score
            best_dir = (dy_u, dx_u)
            best_zone = zone

    if not np.any(best_zone):
        # Fallback to narrow proximity ring around clouds
        best_zone = binary_dilation(c_mask, iterations=min_offset_px) & non_cloud_valid

    raw_shadow = best_zone & (nir < eff_nir_thresh) & (mean_refl < float(mean_abs_thresh))
    if np.any(raw_shadow):
        cleaned = binary_opening(raw_shadow, structure=np.ones((3, 3), dtype=bool))
        cleaned = binary_closing(cleaned, structure=np.ones((3, 3), dtype=bool))
        cleaned &= non_cloud_valid
    else:
        cleaned = raw_shadow

    n_valid = max(1, int(np.sum(v_mask)))
    n_sh = int(np.sum(cleaned))
    return cleaned.astype(np.float32)[np.newaxis, :, :], {
        "best_direction": list(best_dir),
        "shadow_pct_valid": round(100.0 * n_sh / n_valid, 4),
        "n_shadow_px": n_sh,
        "eff_nir_thresh": round(eff_nir_thresh, 6),
        "solar_metadata_available": False,
    }


def validate_shadow_mask_against_clear(
    cloudy_rgb_nir: np.ndarray,
    clear_rgb_nir: np.ndarray,
    shadow_mask: np.ndarray,
    cloud_mask: np.ndarray,
    *,
    darkening_delta: float = 0.03,
) -> Dict[str, Any]:
    """Check whether heuristic shadow pixels are genuinely darkened vs. clear ground truth."""
    s_mask = (shadow_mask[0] > 0.5) if shadow_mask.ndim == 3 else (shadow_mask > 0.5)
    c_mask = (cloud_mask[0] > 0.5) if cloud_mask.ndim == 3 else (cloud_mask > 0.5)
    valid = (np.any(cloudy_rgb_nir > 1e-4, axis=0)) & (np.any(clear_rgb_nir > 1e-4, axis=0))
    non_cloud = (~c_mask) & valid
    non_shadow_clear = non_cloud & (~s_mask)

    nir_diff = cloudy_rgb_nir[2].astype(np.float64) - clear_rgb_nir[2].astype(np.float64)
    mean_diff = np.mean(cloudy_rgb_nir.astype(np.float64) - clear_rgb_nir.astype(np.float64), axis=0)

    n_sh = int(np.sum(s_mask & valid))
    if n_sh == 0:
        return {
            "n_shadow_px": 0,
            "true_darkening_precision_nir": None,
            "mean_nir_shift_shadow": None,
            "mean_nir_shift_clear": float(np.mean(nir_diff[non_shadow_clear])) if np.any(non_shadow_clear) else None,
            "mean_refl_shift_shadow": None,
        }

    sh_nir_diff = nir_diff[s_mask & valid]
    sh_mean_diff = mean_diff[s_mask & valid]
    # True shadow should be darker in cloudy image than in clear target: (cloudy - clear) <= -delta
    precision_dark = float(np.mean(sh_nir_diff <= -float(darkening_delta)))
    return {
        "n_shadow_px": n_sh,
        "true_darkening_precision_nir": precision_dark,
        "mean_nir_shift_shadow": float(np.mean(sh_nir_diff)),
        "mean_nir_shift_clear": float(np.mean(nir_diff[non_shadow_clear])) if np.any(non_shadow_clear) else None,
        "mean_refl_shift_shadow": float(np.mean(sh_mean_diff)),
    }
