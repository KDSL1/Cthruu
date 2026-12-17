"""Stage 7 & Stage 7.2 tests for Streamlit application (app.py) using streamlit.testing.v1.AppTest.

Validates:
1. AppTest loads the app without exceptions.
2. Clicking 'Load a real example' with the smoke checkpoint shows the red smoke-test banner.
3. Clicking 'Reconstruct' runs inference without exceptions.
4. Output shape equals input (3, H, W).
5. Output GeoTIFF CRS and affine transform match input GeoTIFF exactly.
6. Pixels outside the mask equal the scaled cloudy input exactly.
7. 'N/A' is shown in metrics when no ground truth target exists.
8. Test scene 112 is never touched / never loaded.
9. Metric card colour logic correctly evaluates whether model beats baseline from real numbers.
"""

from pathlib import Path
import numpy as np
import pytest
import rasterio
import torch
from streamlit.testing.v1 import AppTest

from cthru.app_theme import evaluate_metric_beating, render_instrument_card
from cthru.data.geospatial import read_geotiff
from cthru.data.raster import extract_s2_bands_and_mask
from cthru.models.inference import load_generator, predict_tile
from cthru.utils.metrics import compute_all_metrics


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_apptest_smoke_checkpoint_workflow():
    """Test full Streamlit workflow using real fixtures and smoke checkpoint."""
    # Verify default app.py (Home at '/') boots without exception
    at_home = AppTest.from_file("app.py", default_timeout=60)
    at_home.run(timeout=60)
    assert len(at_home.exception) == 0, f"App startup encountered exceptions: {at_home.exception}"

    # Run Live Demo workflow
    at = AppTest.from_file("src/cthru/site_pages/demo.py", default_timeout=60)
    at.run(timeout=60)

    # 1. Assert no exceptions upon startup
    assert len(at.exception) == 0, f"App startup encountered exceptions: {at.exception}"

    # Verify smoke-test banner is visible for the selected smoke checkpoint (< 10 epochs)
    error_texts = [e.value for e in at.error]
    assert any("This checkpoint is a smoke test. Output is not meaningful." in err for err in error_texts), (
        f"Smoke test banner missing! Found errors: {error_texts}"
    )

    # 2. Click 'Load a real example'
    load_buttons = [b for b in at.button if "Load a real example" in b.label]
    assert len(load_buttons) == 1, "Button 'Load a real example' not found"
    load_buttons[0].click().run(timeout=60)

    assert len(at.exception) == 0, f"Error after clicking 'Load a real example': {at.exception}"
    assert at.session_state["s2_cloudy_arr"] is not None
    assert at.session_state["s1_sar_arr"] is not None
    assert at.session_state["sample_info"] is not None

    # Assert test scene 112 is never loaded
    scene_id = at.session_state["sample_info"]["scene_id"]
    assert str(scene_id) != "112", f"Violation: Test scene 112 was loaded! Loaded scene: {scene_id}"

    # 3. Click 'Reconstruct'
    recon_buttons = [b for b in at.button if "Reconstruct" in b.label]
    assert len(recon_buttons) == 1, "Button 'Reconstruct Surface' not found"
    recon_buttons[0].click().run(timeout=60)

    assert len(at.exception) == 0, f"Error after clicking 'Reconstruct': {at.exception}"
    assert "reconstruction" in at.session_state
    assert "reconstructed_surface_path" in at.session_state

    # 4. Assert output shape equals input
    s2_input = at.session_state["s2_cloudy_arr"]  # (13, H, W)
    s2_meta = at.session_state["s2_cloudy_meta"]
    in_h, in_w = s2_input.shape[1], s2_input.shape[2]

    surface_path = Path(at.session_state["reconstructed_surface_path"])
    assert surface_path.exists(), f"Reconstructed GeoTIFF does not exist at {surface_path}"

    with rasterio.open(surface_path) as src:
        recon_arr = src.read()  # (3, H, W)
        recon_crs = src.crs
        recon_transform = src.transform

    assert recon_arr.shape == (3, in_h, in_w), (
        f"Output shape {recon_arr.shape} does not match expected (3, {in_h}, {in_w})"
    )

    # 5. Assert output GeoTIFF CRS and transform equal the input
    assert recon_crs == s2_meta["crs"], (
        f"Output CRS {recon_crs} does not match input CRS {s2_meta['crs']}"
    )
    assert recon_transform == s2_meta["transform"], (
        f"Output transform {recon_transform} does not match input transform {s2_meta['transform']}"
    )

    # 6. Assert pixels outside the mask equal the cloudy optical input
    mask_arr = at.session_state["reconstruction"]["mask"][0]  # (H, W)
    outside_mask = mask_arr == 0.0

    # Optical bands: Green (index 2), Red (index 3), NIR (index 7)
    s2_scaled = (s2_input.astype(np.float32) / 10000.0).clip(0.0, 1.0)
    input_g_r_nir = s2_scaled[[2, 3, 7]]

    if np.any(outside_mask):
        for c in range(3):
            np.testing.assert_allclose(
                recon_arr[c][outside_mask],
                input_g_r_nir[c][outside_mask],
                rtol=1e-5,
                atol=1e-6,
                err_msg=f"Pixel discrepancy outside mask for band {c}!",
            )


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_apptest_no_target_shows_na():
    """Verify that when no ground truth target is present, 'N/A' is displayed."""
    at = AppTest.from_file("src/cthru/site_pages/demo.py", default_timeout=60)
    at.run(timeout=60)

    # Click load example
    at.button[0].click().run(timeout=60)

    # Clear target in session state to test absence of ground truth
    at.session_state["s2_target_arr"] = None
    at.session_state["s2_target_meta"] = None

    # Reconstruct without target
    recon_buttons = [b for b in at.button if "Reconstruct" in b.label]
    recon_buttons[0].click().run(timeout=60)

    assert len(at.exception) == 0, f"Exception occurred: {at.exception}"

    # Verify 'N/A' message is displayed
    info_texts = [inf.value for inf in at.info]
    assert any("N/A: no ground truth" in text for text in info_texts), (
        f"Expected 'N/A: no ground truth' in info elements, got: {info_texts}"
    )


def test_metric_card_colour_logic_on_real_tile():
    """Verify that the metric card colour logic correctly evaluates whether model beats baseline.
    
    Computes real metrics from real train tile fixture and smoke checkpoint.
    """
    cloudy_path = Path("A:/CTHRU/data/raw/sen12mscr/ROIs2017_winter_s2_cloudy/s2_cloudy_102/ROIs2017_winter_s2_cloudy_102_p101.tif")
    sar_path = Path("A:/CTHRU/data/raw/sen12mscr/ROIs2017_winter_s1/s1_102/ROIs2017_winter_s1_102_p101.tif")
    target_path = Path("A:/CTHRU/data/raw/sen12mscr/ROIs2017_winter_s2/s2_102/ROIs2017_winter_s2_102_p101.tif")
    ckpt_path = Path("experiments/portable_smoke/checkpoints/gen_only.pth")

    if not cloudy_path.exists() or not sar_path.exists() or not target_path.exists() or not ckpt_path.exists():
        pytest.skip("Required real data or checkpoint not found")

    s2_data, _ = read_geotiff(cloudy_path)
    s1_data, _ = read_geotiff(sar_path)
    tgt_data, _ = read_geotiff(target_path)

    gen = load_generator(ckpt_path, device=torch.device("cpu"))
    _, comp_arr, mask_arr = predict_tile(gen, s2_data, s1_data, device=torch.device("cpu"))

    rgb_nir, _, _, _ = extract_s2_bands_and_mask(s2_data)
    tgt_g_r_nir = (tgt_data.astype(np.float32) / 10000.0).clip(0.0, 1.0)[[2, 3, 7]]

    comp_t = torch.from_numpy(comp_arr).float()
    tgt_t = torch.from_numpy(tgt_g_r_nir).float()
    mask_t = torch.from_numpy(mask_arr).float()
    cloudy_t = torch.from_numpy(rgb_nir).float()

    train_mean = np.array([0.09938729, 0.08854995, 0.15499045], dtype=np.float32)
    mean_t = torch.from_numpy(train_mean).float().view(3, 1, 1).expand_as(tgt_t)

    m_model = compute_all_metrics(comp_t, tgt_t, cloud_mask=mask_t)
    m_cloudy = compute_all_metrics(cloudy_t, tgt_t, cloud_mask=mask_t)
    m_mean = compute_all_metrics(mean_t, tgt_t, cloud_mask=mask_t)

    # 1. PSNR / SSIM: higher is better
    beats_psnr_cloudy = evaluate_metric_beating("psnr_cloud", m_model["psnr_cloud"], m_cloudy["psnr_cloud"])
    expected_psnr_cloudy = m_model["psnr_cloud"] > m_cloudy["psnr_cloud"]
    assert beats_psnr_cloudy == expected_psnr_cloudy

    # 2. SAM / MSE: lower is better
    beats_sam_mean = evaluate_metric_beating("sam_cloud", m_model["sam_cloud"], m_mean["sam_cloud"])
    expected_sam_mean = m_model["sam_cloud"] < m_mean["sam_cloud"]
    assert beats_sam_mean == expected_sam_mean

    # 3. Check card rendering class assignment
    card_html = render_instrument_card(
        "Cloud PSNR", "dB",
        m_model["psnr_cloud"], m_cloudy["psnr_cloud"], m_mean["psnr_cloud"],
        higher_is_better=True,
    )
    if (m_model["psnr_cloud"] > m_cloudy["psnr_cloud"]) and (m_model["psnr_cloud"] > m_mean["psnr_cloud"]):
        assert 'class="model-val beats"' in card_html
        assert "🟢" in card_html
    else:
        assert 'class="model-val trails"' in card_html
        assert "🟡" in card_html
