"""Geospatial raster operations for C-THRU: reading, aligning, exporting, tiling, and untiling."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.transform import Affine
from rasterio.warp import Resampling, reproject, transform_bounds


def read_geotiff(path: Path | str) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Read a georeferenced GeoTIFF raster preserving dtype, nodata, CRS, and transform.

    Returns:
        array: np.ndarray of shape (bands, height, width).
        meta: dictionary containing raster metadata ('crs', 'transform', 'nodata', 'dtype', 'count', 'width', 'height').
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"GeoTIFF file not found: {path}")

    with rasterio.open(path) as src:
        array = src.read()  # (C, H, W)
        meta = {
            "driver": src.driver,
            "dtype": str(src.dtypes[0]),
            "nodata": src.nodata,
            "width": src.width,
            "height": src.height,
            "count": src.count,
            "crs": src.crs,
            "transform": src.transform,
            "bounds": src.bounds,
            "descriptions": tuple(src.descriptions) if src.descriptions else (),
        }
    return array, meta


def align_and_resample(
    optical_path: Path | str,
    sar_path: Path | str,
    resampling: Resampling = Resampling.bilinear,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Reproject and resample SAR raster onto the optical reference raster grid.

    The aligned SAR raster matches the optical reference grid's CRS, transform,
    spatial resolution, width, and height.

    Raises clear ValueError for missing CRS, non-overlapping extents, or wrong band counts.
    Never silently rescales values.
    """
    optical_path = Path(optical_path)
    sar_path = Path(sar_path)

    if not optical_path.exists():
        raise FileNotFoundError(f"Optical reference file not found: {optical_path}")
    if not sar_path.exists():
        raise FileNotFoundError(f"SAR source file not found: {sar_path}")

    with rasterio.open(optical_path) as opt_src:
        opt_crs = opt_src.crs
        opt_transform = opt_src.transform
        opt_width = opt_src.width
        opt_height = opt_src.height
        opt_bounds = opt_src.bounds

        if opt_crs is None:
            raise ValueError(
                f"Optical reference raster {optical_path.name} is missing CRS information."
            )

    with rasterio.open(sar_path) as sar_src:
        sar_crs = sar_src.crs
        sar_bounds = sar_src.bounds
        sar_count = sar_src.count
        sar_nodata = sar_src.nodata

        if sar_crs is None:
            raise ValueError(
                f"SAR source raster {sar_path.name} is missing CRS information."
            )
        if sar_count == 0:
            raise ValueError(
                f"SAR source raster {sar_path.name} has invalid band count: {sar_count}"
            )

        # Geographic extent overlap check
        try:
            sar_bounds_in_opt = transform_bounds(sar_crs, opt_crs, *sar_bounds)
        except Exception as e:
            raise ValueError(
                f"Failed to transform SAR bounds from {sar_crs} to {opt_crs}: {e}"
            )

        # Check for intersection
        x_left = max(opt_bounds.left, sar_bounds_in_opt[0])
        y_bottom = max(opt_bounds.bottom, sar_bounds_in_opt[1])
        x_right = min(opt_bounds.right, sar_bounds_in_opt[2])
        y_top = min(opt_bounds.top, sar_bounds_in_opt[3])

        if x_right <= x_left or y_top <= y_bottom:
            raise ValueError(
                f"Non-overlapping geographic extents between optical ({optical_path.name}) "
                f"and SAR ({sar_path.name}). Overlap area is 0."
            )

        # Read SAR source array
        sar_array = sar_src.read()
        sar_dtype = sar_src.dtypes[0]

    # Destination array matching optical dimensions
    aligned_sar = np.zeros((sar_count, opt_height, opt_width), dtype=sar_dtype)

    for b in range(sar_count):
        reproject(
            source=sar_array[b],
            destination=aligned_sar[b],
            src_transform=sar_src.transform,
            src_crs=sar_crs,
            dst_transform=opt_transform,
            dst_crs=opt_crs,
            resampling=resampling,
            src_nodata=sar_nodata,
            dst_nodata=sar_nodata,
        )

    aligned_meta = {
        "driver": "GTiff",
        "dtype": str(sar_dtype),
        "nodata": sar_nodata,
        "width": opt_width,
        "height": opt_height,
        "count": sar_count,
        "crs": opt_crs,
        "transform": opt_transform,
    }

    return aligned_sar, aligned_meta


def export_geotiff(
    path: Path | str,
    array: np.ndarray,
    reference_meta: Dict[str, Any],
    dtype: Optional[str] = None,
    compress: str = "lzw",
    band_descriptions: Optional[Tuple[Optional[str], ...] | List[Optional[str]]] = None,
) -> Path:
    """Write an array to a georeferenced GeoTIFF preserving CRS, transform, nodata, and band descriptions.

    Args:
        path: Destination file path.
        array: Numpy array of shape (bands, height, width) or (height, width).
        reference_meta: Dictionary containing 'crs', 'transform', 'nodata', and optional 'descriptions'.
        dtype: Output data type (e.g. 'float32', 'uint8'). Defaults to array.dtype or reference_meta['dtype'].
        compress: Compression algorithm (default 'lzw').
        band_descriptions: Optional per-band descriptions. Falls back to reference_meta['descriptions']
            if lengths match the output band count.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if array.ndim == 2:
        array = np.expand_dims(array, axis=0)
    elif array.ndim != 3:
        raise ValueError(
            f"Expected array of 2 or 3 dimensions (C, H, W) or (H, W), got shape: {array.shape}"
        )

    count, height, width = array.shape
    out_dtype = np.dtype(dtype) if dtype else array.dtype

    if array.dtype != out_dtype:
        out_array = array.astype(out_dtype)
    else:
        out_array = array

    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": count,
        "dtype": str(out_dtype),
        "crs": reference_meta["crs"],
        "transform": reference_meta["transform"],
        "nodata": reference_meta.get("nodata"),
        "compress": compress,
    }

    descs = band_descriptions
    if descs is None:
        ref_descs = reference_meta.get("descriptions")
        if ref_descs and len(ref_descs) == count:
            descs = ref_descs

    with rasterio.open(path, "w", **profile) as dst:
        dst.write(out_array)
        if descs:
            for b_idx, desc in enumerate(descs[:count], start=1):
                if desc is not None and str(desc).strip():
                    dst.set_band_description(b_idx, str(desc))

    return path


def _create_cosine_window(size: int) -> np.ndarray:
    """Create a 2D cosine-bell weighting window for smooth overlap blending."""
    # 1D Hann/cosine taper
    t = np.sin(np.pi * (np.arange(size) + 0.5) / size) ** 2
    window = np.outer(t, t).astype(np.float32)
    # Avoid zero weights at borders
    return np.clip(window, 1e-4, 1.0)


def tile(
    array: np.ndarray, size: int = 256, overlap: int = 32
) -> Tuple[List[np.ndarray], List[Tuple[int, int, int, int]]]:
    """Slice an array into regular overlapping tiles with recorded positions.

    Args:
        array: Array of shape (C, H, W) or (H, W).
        size: Tile spatial dimension (default 256).
        overlap: Overlap between adjacent tiles in pixels (default 32).

    Returns:
        tiles: List of array crops of shape (C, size, size) or (size, size).
        positions: List of bounding box tuples (y0, y1, x0, x1) in array pixel coordinates.
    """
    is_2d = array.ndim == 2
    if is_2d:
        h, w = array.shape
    elif array.ndim == 3:
        _, h, w = array.shape
    else:
        raise ValueError(f"Array must be 2D or 3D, got shape {array.shape}")

    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError(f"Invalid tile parameters: size={size}, overlap={overlap}")

    step = size - overlap

    # Compute step positions with edge handling
    y_starts = list(range(0, max(1, h - size + 1), step))
    if not y_starts or (y_starts[-1] + size < h):
        if h >= size:
            y_starts.append(h - size)
        else:
            y_starts = [0]

    x_starts = list(range(0, max(1, w - size + 1), step))
    if not x_starts or (x_starts[-1] + size < w):
        if w >= size:
            x_starts.append(w - size)
        else:
            x_starts = [0]

    # Deduplicate while preserving order
    y_starts = sorted(list(set(y_starts)))
    x_starts = sorted(list(set(x_starts)))

    tiles: List[np.ndarray] = []
    positions: List[Tuple[int, int, int, int]] = []

    for y in y_starts:
        y1 = min(y + size, h)
        y0 = max(0, y1 - size) if h >= size else 0
        for x in x_starts:
            x1 = min(x + size, w)
            x0 = max(0, x1 - size) if w >= size else 0

            if is_2d:
                tile_crop = array[y0:y1, x0:x1]
            else:
                tile_crop = array[:, y0:y1, x0:x1]

            tiles.append(tile_crop)
            positions.append((y0, y1, x0, x1))

    return tiles, positions


def untile(
    tiles: List[np.ndarray],
    positions: List[Tuple[int, int, int, int]],
    out_shape: Tuple[int, ...],
) -> np.ndarray:
    """Reconstruct an array from overlapping tiles using cosine-weighted blending.

    Args:
        tiles: List of tile arrays.
        positions: List of (y0, y1, x0, x1) pixel positions.
        out_shape: Full shape of output array (C, H, W) or (H, W).

    Returns:
        reconstructed: Blended array of shape out_shape.
    """
    if not tiles or not positions or len(tiles) != len(positions):
        raise ValueError("Tiles and positions must be non-empty and of matching length.")

    is_2d = len(out_shape) == 2
    if is_2d:
        h, w = out_shape
        out_accum = np.zeros((h, w), dtype=np.float64)
        weight_accum = np.zeros((h, w), dtype=np.float64)
    else:
        c, h, w = out_shape
        out_accum = np.zeros((c, h, w), dtype=np.float64)
        weight_accum = np.zeros((h, w), dtype=np.float64)

    for tile_arr, (y0, y1, x0, x1) in zip(tiles, positions):
        th = y1 - y0
        tw = x1 - x0

        # Create cosine window matching exact tile dimensions
        wy = np.sin(np.pi * (np.arange(th) + 0.5) / th) ** 2
        wx = np.sin(np.pi * (np.arange(tw) + 0.5) / tw) ** 2
        window = np.clip(np.outer(wy, wx), 1e-4, 1.0)

        weight_accum[y0:y1, x0:x1] += window

        if is_2d:
            out_accum[y0:y1, x0:x1] += tile_arr.astype(np.float64) * window
        else:
            # Broadcast window across channels
            out_accum[:, y0:y1, x0:x1] += tile_arr.astype(np.float64) * window[np.newaxis, :, :]

    # Normalize by accumulated weights
    nonzero_mask = weight_accum > 0
    if is_2d:
        out_accum[nonzero_mask] /= weight_accum[nonzero_mask]
    else:
        out_accum[:, nonzero_mask] /= weight_accum[nonzero_mask]

    orig_dtype = tiles[0].dtype
    if np.issubdtype(orig_dtype, np.floating):
        return out_accum.astype(orig_dtype)
    else:
        return np.rint(out_accum).astype(orig_dtype)
