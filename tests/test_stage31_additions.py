"""Tests for Stage 3.1: generator-only export, infer.py, and --val_max_tiles."""

from pathlib import Path
import tempfile
import numpy as np
import pytest
import torch

from cthru.models.unet import Pix2PixGenerator
from cthru.models.inference import load_generator, predict_tile


def test_generator_only_export_and_load():
    """Verify gen_only.pth format saves properly and loads cleanly."""
    gen = Pix2PixGenerator(in_channels=6, out_channels=3, ngf=64)

    with tempfile.TemporaryDirectory() as tmp_dir:
        gen_path = Path(tmp_dir) / "gen_only.pth"
        export_data = {
            "model_type": "gan",
            "in_channels": 6,
            "out_channels": 3,
            "ngf": 64,
            "state_dict": gen.state_dict(),
            "best_val_psnr_cloud": 12.34,
        }
        torch.save(export_data, gen_path)

        loaded_gen = load_generator(gen_path, device=torch.device("cpu"))
        assert isinstance(loaded_gen, Pix2PixGenerator)

        dummy_x = torch.randn(1, 6, 256, 256)
        with torch.no_grad():
            out = loaded_gen(dummy_x)
        assert out.shape == (1, 3, 256, 256)
        assert out.min() >= 0.0 and out.max() <= 1.0


def test_infer_predict_tile_on_real_fixture():
    """Verify predict_tile runs on real 256x256 SEN12MS-CR fixture."""
    fixture_dir = Path("tests/fixtures/sen12mscr")
    cloudy_files = sorted(list(fixture_dir.rglob("*s2_cloudy*.tif")))
    s1_files = sorted(list(fixture_dir.rglob("*s1*.tif")))

    if not cloudy_files or not s1_files:
        pytest.skip("SEN12MS-CR fixtures missing")

    import rasterio
    with rasterio.open(cloudy_files[0]) as src:
        cloudy_arr = src.read()
    with rasterio.open(s1_files[0]) as src:
        s1_arr = src.read()

    gen = Pix2PixGenerator(6, 3)
    gen.eval()

    pred, comp, mask = predict_tile(
        generator=gen,
        cloudy_s2_data=cloudy_arr,
        sar_s1_data=s1_arr,
        device=torch.device("cpu"),
    )

    assert pred.shape == (3, 256, 256)
    assert comp.shape == (3, 256, 256)
    assert mask.shape == (1, 256, 256)
    assert np.all(pred >= 0.0) and np.all(pred <= 1.0)
    assert np.all(comp >= 0.0) and np.all(comp <= 1.0)
