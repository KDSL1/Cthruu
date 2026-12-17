"""Metadata extraction, cloud mask detection, and raster utilities for the SEN12MS-CR winter 2017 subset (Sentinel-2 B3/B4/B8 + Sentinel-1 VV/VH)."""

from datetime import datetime
from pathlib import Path
import re
from typing import Any, Dict, Optional, Tuple

import numpy as np
import rasterio
from rasterio.crs import CRS
import scipy.ndimage

from cthru.data.preprocess import scale_s2_optical


def parse_date_from_name(name_or_path: Path | str) -> Optional[datetime]:
    """Extract YYYYMMDD or YYYY-MM-DD from file path or stem."""
    stem = Path(name_or_path).stem
    m = re.search(r"(\d{4})(\d{2})(\d{2})", stem)
    if m:
        try:
            return datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            pass
    m2 = re.search(r"(\d{4})-(\d{2})-(\d{2})", stem)
    if m2:
        try:
            return datetime(int(m2.group(1)), int(m2.group(2)), int(m2.group(3)))
        except ValueError:
            pass
    return None


def extract_raster_metadata(path: Path) -> Dict[str, Any]:
    """Extract real geospatial metadata from a GeoTIFF using rasterio."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Raster file not found: {path}")

    with rasterio.open(path) as src:
        bounds = src.bounds
        meta = {
            "path": str(path),
            "width": src.width,
            "height": src.height,
            "count": src.count,
            "dtypes": src.dtypes,
            "crs": str(src.crs),
            "transform": tuple(src.transform),
            "bounds": {
                "left": bounds.left,
                "bottom": bounds.bottom,
                "right": bounds.right,
                "top": bounds.top,
            },
            "nodata": src.nodata,
        }

        tags = src.tags()
        date_val = None
        for key in ["ACQUISITION_DATE", "DATETIME", "TIFFTAG_DATETIME", "acquisition_date"]:
            if key in tags:
                try:
                    date_val = datetime.fromisoformat(tags[key].replace("Z", ""))
                    break
                except Exception:
                    pass
        if date_val is None:
            date_val = parse_date_from_name(path)

        meta["acquisition_date"] = date_val
    return meta


def calculate_overlap_percentage(
    bounds1: Dict[str, float], bounds2: Dict[str, float]
) -> float:
    """Calculate geographic intersection over minimum footprint area percentage."""
    x_left = max(bounds1["left"], bounds2["left"])
    y_bottom = max(bounds1["bottom"], bounds2["bottom"])
    x_right = min(bounds1["right"], bounds2["right"])
    y_top = min(bounds1["top"], bounds2["top"])

    if x_right <= x_left or y_top <= y_bottom:
        return 0.0

    intersection_area = (x_right - x_left) * (y_top - y_bottom)
    area1 = (bounds1["right"] - bounds1["left"]) * (bounds1["top"] - bounds1["bottom"])
    area2 = (bounds2["right"] - bounds2["left"]) * (bounds2["top"] - bounds2["bottom"])

    min_area = min(area1, area2)
    if min_area <= 0:
        return 0.0

    return (intersection_area / min_area) * 100.0


def validate_sar_db(
    path_or_array: Path | np.ndarray,
    min_valid_db: float = -50.0,
    max_valid_db: float = 10.0,
    nodata: Optional[float] = None,
) -> Tuple[bool, Dict[str, float], str]:
    """Validate that Sentinel-1 SAR values represent calibrated backscatter in dB.

    Returns (is_valid, stats_dict, error_msg).
    Rejects raw DN values (e.g. positive hundreds/thousands) or uncalibrated arrays.
    """
    if isinstance(path_or_array, (Path, str)):
        path = Path(path_or_array)
        with rasterio.open(path) as src:
            arr = src.read()
            nodata = src.nodata
    else:
        arr = path_or_array
        path = Path("array")

    if nodata is not None:
        valid = arr != nodata
        data = arr[valid]
    else:
        valid = np.isfinite(arr)
        data = arr[valid]

    if data.size == 0:
        return False, {}, f"{path.name}: Raster contains no valid non-nodata pixels."

    min_val = float(np.min(data))
    max_val = float(np.max(data))
    mean_val = float(np.mean(data))

    stats = {"min": min_val, "max": max_val, "mean": mean_val}

    if min_val < min_valid_db or max_val > max_valid_db:
        msg = (
            f"{path.name} values [min: {min_val:.2f}, max: {max_val:.2f}, mean: {mean_val:.2f}] "
            f"fall outside calibrated dB range [{min_valid_db}, {max_valid_db}]. "
            "Looks like raw DN or uncalibrated data."
        )
        return False, stats, msg

    return True, stats, ""


VALID_MASK_MODES = ("brightness_cirrus", "brightness_only")


def extract_s2_bands_and_mask(
    s2_data: np.ndarray,
    scale_factor: float = 10000.0,
    brightness_thresh: float = 0.20,
    cirrus_thresh: float = 0.015,
    dilation_radius_px: int = 3,
    mask_mode: str = "brightness_cirrus",
    is_scaled: Optional[bool] = None,
) -> Tuple[np.ndarray, np.ndarray, float, Dict[str, Any]]:
    """Extract Green (B3), Red (B4), NIR (B8) in [0, 1] and compute cloud mask from real pixels.

    Supports both 13-band Sentinel-2 inputs and 3-band [Green, Red, NIR] optical inputs.
    When mask_mode == "brightness_only", ignores B10 cirrus completely and uses only the
    Green/Red/NIR brightness rule plus morphological dilation.

    Reflectance scaling uses ``scale_s2_optical`` (integer dtype -> divide by scale_factor;
    floating dtype -> already scaled unless ``is_scaled=False`` is explicitly passed),
    with NaN/Inf sanitization prior to clipping.

    In SEN12MS-CR 13-band Sentinel-2 products:
      Band 1: B1 (Coastal aerosol)
      Band 2: B2 (Blue)
      Band 3: B3 (Green)  -> 0-indexed: 2
      Band 4: B4 (Red)    -> 0-indexed: 3
      Band 5: B5 (VRE 1)
      Band 6: B6 (VRE 2)
      Band 7: B7 (VRE 3)
      Band 8: B8 (NIR)    -> 0-indexed: 7
      Band 9: B8A (Narrow NIR)
      Band 10: B9 (Water vapour)
      Band 11: B10 (Cirrus) -> 0-indexed: 10
      Band 12: B11 (SWIR 1)
      Band 13: B12 (SWIR 2)

    Returns:
        rgb_nir: (3, H, W) float32 array [Green, Red, NIR] clipped to [0, 1].
        cloud_mask: (1, H, W) float32 binary mask (1.0 = cloud, 0.0 = clear).
        cloud_pct: float percentage of cloud cover over valid pixels.
        meta_info: dict with detection stats.
    """
    if mask_mode not in VALID_MASK_MODES:
        raise ValueError(f"Invalid mask_mode {mask_mode!r}; expected one of {VALID_MASK_MODES}")

    c, h, w = s2_data.shape

    # Reflectance scaling (dtype-based or explicit is_scaled flag, with NaN sanitization)
    s2_float = scale_s2_optical(
        s2_data,
        scale_factor=scale_factor,
        is_scaled=is_scaled,
        clip_min=0.0,
        clip_max=1.0,
    )

    used_cirrus = False
    if c >= 13:
        green = s2_float[2]    # Band 3: Green
        red = s2_float[3]      # Band 4: Red
        nir = s2_float[7]      # Band 8: NIR
        if mask_mode == "brightness_cirrus":
            cirrus = s2_float[10]  # Band 11: B10 Cirrus
            used_cirrus = True
        else:
            cirrus = None
    elif c == 4:
        # Compact Colab pack layout: [B3_Green, B4_Red, B8_NIR, B10_Cirrus]
        green = s2_float[0]
        red = s2_float[1]
        nir = s2_float[2]
        if mask_mode == "brightness_cirrus":
            cirrus = s2_float[3]
            used_cirrus = True
        else:
            cirrus = None
    elif c >= 3:
        green = s2_float[0]
        red = s2_float[1]
        nir = s2_float[2]
        cirrus = None
    else:
        green = s2_float[0]
        red = s2_float[0]
        nir = s2_float[0]
        cirrus = None

    rgb_nir = np.stack([green, red, nir], axis=0)  # (3, H, W)

    # Valid pixel mask
    valid_mask = np.any(rgb_nir > 0.0001, axis=0)
    valid_pixels = np.count_nonzero(valid_mask)
    if valid_pixels == 0:
        return rgb_nir, np.zeros((1, h, w), dtype=np.float32), 0.0, {"valid_pixels": 0, "mask_mode": mask_mode}

    # Brightness threshold across VIS + NIR
    bright = (green > brightness_thresh) & (red > brightness_thresh) & (nir > (brightness_thresh * 0.8))

    # Add cirrus band detection only in brightness_cirrus mode when B10 is present
    if mask_mode == "brightness_cirrus" and used_cirrus and cirrus is not None:
        cirrus_cloud = cirrus > cirrus_thresh
        raw_cloud = (bright | cirrus_cloud) & valid_mask
    else:
        raw_cloud = bright & valid_mask

    # Morphological dilation for cloud edges & shadows
    if dilation_radius_px > 0 and np.any(raw_cloud):
        struct = scipy.ndimage.generate_binary_structure(2, 1)
        dilated = scipy.ndimage.binary_dilation(
            raw_cloud, structure=struct, iterations=dilation_radius_px
        )
        final_cloud = dilated & valid_mask
    else:
        final_cloud = raw_cloud

    cloud_pixels = np.count_nonzero(final_cloud)
    cloud_pct = float((cloud_pixels / valid_pixels) * 100.0)
    cloud_mask = final_cloud.astype(np.float32)[np.newaxis, :, :]

    meta_info = {
        "valid_pixels": int(valid_pixels),
        "cloud_pixels": int(cloud_pixels),
        "cloud_pct": round(cloud_pct, 2),
        "mask_mode": mask_mode,
        "used_cirrus": used_cirrus,
        "brightness_thresh": brightness_thresh,
        "cirrus_thresh": cirrus_thresh if used_cirrus else None,
        "dilation_radius": dilation_radius_px,
    }
    return rgb_nir, cloud_mask, cloud_pct, meta_info


def compute_cloud_percentage(
    optical_path: Path, cloud_mask_path: Optional[Path] = None
) -> Tuple[float, Dict[str, Any]]:
    """Compute cloud cover percentage on real optical pixels or companion mask."""
    if cloud_mask_path and Path(cloud_mask_path).exists():
        with rasterio.open(cloud_mask_path) as src:
            data = src.read(1)
            nodata = src.nodata
            if nodata is not None:
                valid_mask = data != nodata
            else:
                valid_mask = np.ones_like(data, dtype=bool)

            valid_pixels = np.count_nonzero(valid_mask)
            if valid_pixels == 0:
                return 0.0, {"method": "mask_product", "valid_pixels": 0}
            cloud_pixels = np.count_nonzero((data > 0) & valid_mask)
            pct = float((cloud_pixels / valid_pixels) * 100.0)
            return pct, {
                "method": "mask_product",
                "mask_file": str(cloud_mask_path),
                "valid_pixels": int(valid_pixels),
                "cloud_pixels": int(cloud_pixels),
            }

    with rasterio.open(optical_path) as src:
        bands = src.read()

    _, _, cloud_pct, meta_info = extract_s2_bands_and_mask(bands)
    meta_info["method"] = "s2_optical_detection"
    return cloud_pct, meta_info
