"""Tests for Stage 9.0: --mask_mode, --sar_off, checkpoint metadata round-trip, and mismatch refusal.

Real data only (uses Scene 102 fixtures; never touches test Scene 112).
"""

from pathlib import Path
import runpy
import numpy as np
import pytest
import torch

from cthru.data.dataset import SatelliteFusionDataset
from cthru.data.geospatial import read_geotiff
from cthru.data.raster import extract_s2_bands_and_mask
from cthru.models.inference import (
    predict_tile,
    read_checkpoint_metadata,
    validate_checkpoint_config,
)
from cthru.models.unet import Pix2PixGenerator


FIXTURE_DIR = Path("tests/fixtures/sen12mscr")
FIXTURE_MANIFEST = FIXTURE_DIR / "fixture_manifest.csv"
REAL_CLOUDY_TIF = FIXTURE_DIR / "ROIs2017_winter_s2_cloudy/s2_cloudy_102/ROIs2017_winter_s2_cloudy_102_p101.tif"
REAL_SAR_TIF = FIXTURE_DIR / "ROIs2017_winter_s1/s1_102/ROIs2017_winter_s1_102_p101.tif"


def test_mask_modes_on_real_13band_and_3band_tile():
    """Both mask modes return masks in [0,1] with shape (1,H,W), and brightness_only works on 3-band optical."""
    assert REAL_CLOUDY_TIF.exists(), f"Real fixture missing: {REAL_CLOUDY_TIF}"
    s2_13, _ = read_geotiff(REAL_CLOUDY_TIF)
    assert s2_13.shape == (13, 256, 256)

    opt_bc, mask_bc, _, meta_bc = extract_s2_bands_and_mask(s2_13, mask_mode="brightness_cirrus")
    opt_bo, mask_bo, _, meta_bo = extract_s2_bands_and_mask(s2_13, mask_mode="brightness_only")

    for opt, mask in [(opt_bc, mask_bc), (opt_bo, mask_bo)]:
        assert opt.shape == (3, 256, 256)
        assert mask.shape == (1, 256, 256)
        assert float(mask.min()) >= 0.0 and float(mask.max()) <= 1.0
        assert set(np.unique(mask).tolist()).issubset({0.0, 1.0})

    assert meta_bc["mask_mode"] == "brightness_cirrus" and meta_bc["used_cirrus"] is True
    assert meta_bo["mask_mode"] == "brightness_only" and meta_bo["used_cirrus"] is False

    # Verify brightness_only ignores B10 completely
    s2_mod_b10 = s2_13.copy()
    s2_mod_b10[10] = 9000  # High artificial cirrus in B10 only
    _, mask_bo_mod, _, _ = extract_s2_bands_and_mask(s2_mod_b10, mask_mode="brightness_only")
    np.testing.assert_array_equal(mask_bo, mask_bo_mod)

    # Verify brightness_only works identically on a 3-band [Green, Red, NIR] optical input
    s2_3band = s2_13[[2, 3, 7]].copy()
    assert s2_3band.shape == (3, 256, 256)
    opt_3, mask_3, _, meta_3 = extract_s2_bands_and_mask(s2_3band, mask_mode="brightness_only")
    assert opt_3.shape == (3, 256, 256)
    assert mask_3.shape == (1, 256, 256)
    assert meta_3["used_cirrus"] is False
    np.testing.assert_allclose(opt_3, opt_bo, atol=1e-6)
    np.testing.assert_array_equal(mask_3, mask_bo)


def test_dataset_mask_modes_and_sar_off_zeros_channels_4_and_5():
    """Verify SatelliteFusionDataset supports both mask modes and sar_off zeros exactly channels 4 & 5."""
    assert FIXTURE_MANIFEST.exists(), f"Fixture manifest missing: {FIXTURE_MANIFEST}"

    ds_on = SatelliteFusionDataset(
        manifest_csv=FIXTURE_MANIFEST,
        data_root=Path("."),
        mask_mode="brightness_cirrus",
        sar_off=False,
        augment=False,
    )
    ds_off = SatelliteFusionDataset(
        manifest_csv=FIXTURE_MANIFEST,
        data_root=Path("."),
        mask_mode="brightness_only",
        sar_off=True,
        augment=False,
    )

    sample_on = ds_on[0]
    sample_off = ds_off[0]

    x_on = sample_on["x"]
    x_off = sample_off["x"]
    assert x_on.shape == (6, 256, 256)
    assert x_off.shape == (6, 256, 256)

    # Masks strictly in [0, 1]
    assert float(x_on[3].min()) >= 0.0 and float(x_on[3].max()) <= 1.0
    assert float(x_off[3].min()) >= 0.0 and float(x_off[3].max()) <= 1.0

    # With sar_off=False, real SAR channels 4 and 5 are non-zero
    assert float(x_on[4].abs().sum()) > 0.0
    assert float(x_on[5].abs().sum()) > 0.0

    # With sar_off=True, channels 4 and 5 are identically 0.0, while optical channels 0..2 match exactly
    assert torch.all(x_off[4] == 0.0), "Channel 4 (SAR VV) must be identically 0 when sar_off=True"
    assert torch.all(x_off[5] == 0.0), "Channel 5 (SAR VH) must be identically 0 when sar_off=True"
    assert float(x_off[0:3].abs().sum()) > 0.0, "Optical channels must remain non-zero when sar_off=True"
    torch.testing.assert_close(x_off[0:3], x_on[0:3])


def test_checkpoint_metadata_roundtrip_and_mismatch_refusal(tmp_path):
    """Checkpoint metadata (mask_mode, sar_off, cirrus_threshold) round-trips and refuses mismatches unless forced."""
    gen = Pix2PixGenerator(in_channels=6, out_channels=3, ngf=64)

    gen_ckpt = tmp_path / "gen_only.pth"
    torch.save(
        {
            "model_type": "gan",
            "in_channels": 6,
            "out_channels": 3,
            "ngf": 64,
            "cirrus_threshold": 0.030,
            "mask_mode": "brightness_only",
            "sar_off": True,
            "best_epoch": 12,
            "state_dict": gen.state_dict(),
        },
        gen_ckpt,
    )

    last_ckpt = tmp_path / "last.pth"
    torch.save(
        {
            "epoch": 12,
            "cirrus_threshold": 0.030,
            "mask_mode": "brightness_only",
            "sar_off": True,
            "net_g": gen.state_dict(),
        },
        last_ckpt,
    )

    for p in (gen_ckpt, last_ckpt):
        meta = read_checkpoint_metadata(p)
        assert meta["mask_mode"] == "brightness_only"
        assert meta["sar_off"] is True
        assert abs(meta["cirrus_threshold"] - 0.030) < 1e-6
        assert meta["epochs"] == 12

        # Default (None) inherits exact checkpoint config
        mm, so, ct = validate_checkpoint_config(meta)
        assert (mm, so, ct) == ("brightness_only", True, 0.030)

        # Mismatched mask_mode refused unless forced
        with pytest.raises(ValueError, match="Checkpoint metadata mismatch"):
            validate_checkpoint_config(meta, mask_mode="brightness_cirrus")

        # Mismatched sar_off refused unless forced
        with pytest.raises(ValueError, match="Checkpoint metadata mismatch"):
            validate_checkpoint_config(meta, sar_off=False)

        # Forced override allowed
        mm_f, so_f, _ = validate_checkpoint_config(meta, mask_mode="brightness_cirrus", sar_off=False, force=True)
        assert (mm_f, so_f) == ("brightness_cirrus", False)

    # eval_ckpt.evaluate_checkpoint refuses mismatch before evaluating
    eval_mod = runpy.run_path("scripts/eval_ckpt.py")
    evaluate_checkpoint = eval_mod["evaluate_checkpoint"]
    with pytest.raises(ValueError, match="Checkpoint metadata mismatch"):
        evaluate_checkpoint(
            checkpoint_path=gen_ckpt,
            manifest_path=Path("data/manifest.csv"),
            splits_path=Path("data/splits.json"),
            split_name="val",
            mask_mode="brightness_cirrus",
        )


def test_predict_tile_3band_and_sar_off_on_real_fixture():
    """predict_tile works on 3-band optical with brightness_only and sar_off=True, preserving clear pixels."""
    s2_13, _ = read_geotiff(REAL_CLOUDY_TIF)
    s2_3 = s2_13[[2, 3, 7]].copy()

    gen = Pix2PixGenerator(in_channels=6, out_channels=3, ngf=64)
    gen.eval()

    pred, comp, mask = predict_tile(
        generator=gen,
        cloudy_s2_data=s2_3,
        sar_s1_data=None,
        device=torch.device("cpu"),
        mask_mode="brightness_only",
        sar_off=True,
    )
    assert pred.shape == (3, 256, 256)
    assert comp.shape == (3, 256, 256)
    assert mask.shape == (1, 256, 256)
    assert float(mask.min()) >= 0.0 and float(mask.max()) <= 1.0

    # Clear pixels preserved verbatim
    opt_expected, _, _, _ = extract_s2_bands_and_mask(s2_3, mask_mode="brightness_only")
    outside = mask[0] == 0.0
    if np.any(outside):
        for c in range(3):
            np.testing.assert_allclose(comp[c][outside], opt_expected[c][outside], atol=1e-6)


def test_colab_run_sh_defines_runs_a_b_c_40_epochs_resumable():
    """Verify scripts/colab_run.sh contains Runs A, B, C at 40 epochs with resume support."""
    sh = Path("scripts/colab_run.sh").read_text(encoding="utf-8")
    assert "EPOCHS=40" in sh
    assert "runA_brightness_cirrus_0.015_seed42" in sh
    assert "runB_brightness_only_seed42" in sh
    assert "runC_brightness_cirrus_0.015_sar_off_seed42" in sh
    assert "--mask_mode" in sh
    assert "--sar_off" in sh
    assert "--resume" in sh


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_app_refuses_checkpoint_metadata_mismatch_unless_forced():
    """Verify Live Demo app refuses reconstruction when sidebar mask_mode mismatches checkpoint metadata."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file("src/cthru/site_pages/demo.py", default_timeout=60)
    at.run(timeout=60)
    assert len(at.exception) == 0

    # Switch Mask Mode selectbox to brightness_only (checkpoint is brightness_cirrus) without checking Force
    mask_boxes = [sb for sb in at.sidebar.selectbox if sb.label == "Mask Mode"]
    assert len(mask_boxes) == 1
    mask_boxes[0].select("brightness_only").run(timeout=60)

    recon_buttons = [b for b in at.button if "Reconstruct" in b.label]
    assert len(recon_buttons) == 1
    recon_buttons[0].click().run(timeout=60)

    all_errors = [e.value for e in at.error] + [e.value for e in at.sidebar.error]
    assert any("Checkpoint metadata mismatch" in err for err in all_errors), (
        f"Expected metadata mismatch refusal error, got: {all_errors}"
    )
    assert at.session_state["reconstruction"] is None
