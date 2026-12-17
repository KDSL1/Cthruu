"""Stage 4 tests for infer.py on real SEN12MS-CR fixtures.

Validates:
1. Pixels outside the mask equal the cloudy input exactly (composite blending property).
2. Exported GeoTIFF CRS and affine transform match the input GeoTIFF metadata exactly.
3. Output dtype is float32 and band count is exactly 3 (Green, Red, NIR).
4. Real 512x512 mosaic tiling & untiling pipeline runs cleanly with infer.py predict logic.
"""

from pathlib import Path
import tempfile
import numpy as np
import pytest
import rasterio
import torch

from cthru.data.geospatial import read_geotiff, export_geotiff, tile, untile
from cthru.models.inference import load_generator, predict_tile
from cthru.models.unet import Pix2PixGenerator


def get_real_fixtures():
    fixture_dir = Path("tests/fixtures/sen12mscr")
    cloudy_files = sorted(list(fixture_dir.rglob("*s2_cloudy*.tif")))
    s1_files = sorted(list(fixture_dir.rglob("*s1*.tif")))
    if not cloudy_files or not s1_files:
        pytest.skip("SEN12MS-CR real fixtures not available")
    return cloudy_files[0], s1_files[0]


def test_infer_outside_mask_equals_input_and_metadata():
    """Verify composite preserves unmasked pixels exactly, and preserves CRS/transform."""
    cloudy_path, s1_path = get_real_fixtures()

    s2_data, s2_meta = read_geotiff(cloudy_path)
    s1_data, s1_meta = read_geotiff(s1_path)

    gen = Pix2PixGenerator(in_channels=6, out_channels=3)
    gen.eval()

    pred, comp, mask = predict_tile(
        generator=gen,
        cloudy_s2_data=s2_data,
        sar_s1_data=s1_data,
        device=torch.device("cpu"),
        cirrus_thresh=0.015,
    )

    # 1. Output band count and dtype
    assert comp.shape == (3, 256, 256)
    assert comp.dtype == np.float32

    # 2. Check outside mask: where mask == 0, composite must equal the scaled cloudy input
    s2_scaled = (s2_data.astype(np.float32) / 10000.0).clip(0.0, 1.0)
    input_g_r_nir = s2_scaled[[2, 3, 7]]  # Green, Red, NIR

    outside_mask_2d = mask[0] == 0.0
    if np.any(outside_mask_2d):
        for c in range(3):
            np.testing.assert_allclose(
                comp[c][outside_mask_2d],
                input_g_r_nir[c][outside_mask_2d],
                rtol=1e-5,
                atol=1e-6,
                err_msg=f"Band {c} outside mask does not equal input optical pixels!",
            )

    # 3. Verify CRS and affine transform preservation on export
    with tempfile.TemporaryDirectory() as tmp_dir:
        out_tif = Path(tmp_dir) / "test_out.tif"
        export_geotiff(out_tif, comp, reference_meta=s2_meta, dtype=np.float32)

        read_arr, read_meta = read_geotiff(out_tif)
        assert read_meta["crs"] == s2_meta["crs"]
        assert read_meta["transform"] == s2_meta["transform"]
        assert read_meta["count"] == 3
        assert read_arr.dtype == np.float32


def test_infer_real_512x512_mosaic_pipeline():
    """Verify tiling, inference per tile, and cosine-weighted untiling on a 512x512 mosaic."""
    cloudy_path, s1_path = get_real_fixtures()
    s2_data, s2_meta = read_geotiff(cloudy_path)
    s1_data, s1_meta = read_geotiff(s1_path)

    # Construct a real 512x512 mosaic from adjacent real tiles if available, or tile-repeat
    # Repeat the 256x256 patch into 2x2 grid to make 512x512
    c, h, w = s2_data.shape
    mosaic_s2 = np.tile(s2_data, (1, 2, 2))  # (13, 512, 512)
    mosaic_s1 = np.tile(s1_data, (1, 2, 2))  # (2, 512, 512)

    gen = Pix2PixGenerator(6, 3)
    gen.eval()

    # Tile with overlap 32
    tiles_s2, positions = tile(mosaic_s2, size=256, overlap=32)
    tiles_s1, _ = tile(mosaic_s1, size=256, overlap=32)

    pred_tiles = []
    for t_s2, t_s1 in zip(tiles_s2, tiles_s1):
        _, comp_tile, _ = predict_tile(
            generator=gen,
            cloudy_s2_data=t_s2,
            sar_s1_data=t_s1,
            device=torch.device("cpu"),
        )
        pred_tiles.append(comp_tile)

    # Untile to reconstruct 512x512
    reconstructed = untile(pred_tiles, positions, out_shape=(3, 512, 512))

    assert reconstructed.shape == (3, 512, 512)
    assert reconstructed.dtype == np.float32
    assert not np.isnan(reconstructed).any()
    assert reconstructed.min() >= 0.0 and reconstructed.max() <= 1.0
