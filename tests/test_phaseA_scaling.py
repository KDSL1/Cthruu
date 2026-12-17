"""Phase A3 supercomputing & scaling tests:
1. AMP (--amp/--no-amp) and DDP (--ddp) CLI flags exist in train_unet.py & train_cgan.py.
2. SLURM array script scripts/hpc/train_array.sbatch (0-8: 3 models x 3 seeds) & docs/HPC.md exist.
3. Batched MC Dropout inference returns valid mean & uncertainty maps with active Dropout2d.
4. Parallel tiled scene-scale inference with cosine-weighted seam-free blending preserves
   CRS, transform, nodata, band descriptions, and keeps clear pixels BYTE-IDENTICAL.
5. Parallel bootstrap CIs (multiprocessing) and paired significance tests (Wilcoxon + bootstrap).
6. Speed benchmark parameter & FLOPs counters work accurately.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import rasterio
import torch

from cthru.data.geospatial import export_geotiff, read_geotiff
from cthru.data.preprocess import DEFAULT_PREPROCESS_CONFIG_PATH, load_preprocess_config
from cthru.data.raster import extract_s2_bands_and_mask
from cthru.models.inference import predict_scene_parallel
from cthru.models.unet import SARConditionedUNet
from cthru.paths import resolve_path
from cthru.teaf.fusion import mc_dropout_predict
from cthru.utils.metrics import bootstrap_ci
from cthru.utils.stats import paired_significance_tests


def test_amp_ddp_flags_and_slurm_hpc_files():
    """Verify AMP/DDP flags in training scripts and SLURM array + HPC docs."""
    tu = resolve_path("scripts/train_unet.py").read_text(encoding="utf-8")
    tc = resolve_path("scripts/train_cgan.py").read_text(encoding="utf-8")
    td = resolve_path("scripts/train_diffusion.py").read_text(encoding="utf-8")
    for src in (tu, tc, td):
        assert '"--amp"' in src
        assert '"--ddp"' in src
        assert "DistributedDataParallel" in src
        assert "DistributedSampler" in src

    sbatch = resolve_path("scripts/hpc/train_array.sbatch")
    assert sbatch.exists()
    sbatch_txt = sbatch.read_text(encoding="utf-8")
    assert "#SBATCH --array=0-9" in sbatch_txt
    assert "unet_opt_mask" in sbatch_txt
    assert "unet_sar_opt_mask" in sbatch_txt
    assert "cgan_sar_opt_mask" in sbatch_txt
    assert "diffusion_sar_opt_mask" in sbatch_txt
    assert "--final-test" not in sbatch_txt or "NEVER passes --final-test" in sbatch_txt

    hpc_doc = resolve_path("docs/HPC.md")
    assert hpc_doc.exists()
    assert "torchrun" in hpc_doc.read_text(encoding="utf-8")


def test_batched_mc_dropout_and_eval_uncertainty_workers_flag():
    """Verify batched MC Dropout produces valid non-zero uncertainty with active dropout."""
    model = SARConditionedUNet(in_channels=6, out_channels=3, base_channels=8, depth=2, dropout=0.2)
    x = torch.rand(6, 64, 64)
    res_seq = mc_dropout_predict(model, x, n_passes=6, seed=42, device=torch.device("cpu"), mc_batch_size=1)
    res_bat = mc_dropout_predict(model, x, n_passes=6, seed=42, device=torch.device("cpu"), mc_batch_size=3)

    assert res_seq["available"] is True
    assert res_bat["available"] is True
    assert res_bat["mean_pred"].shape == (3, 64, 64)
    assert res_bat["uncertainty_map"].shape == (64, 64)
    assert float(np.mean(res_bat["uncertainty_map"])) > 0.0

    eu_src = resolve_path("scripts/eval_uncertainty.py").read_text(encoding="utf-8")
    assert '"--workers"' in eu_src
    assert '"--mc-batch-size"' in eu_src


def test_parallel_scene_inference_blending_metadata_and_byte_identical_clear_pixels(tmp_path):
    """A3.4: Scene-scale 512x512 tiled inference preserves CRS, transform, nodata, band descriptions,
    blends overlaps smoothly, and leaves clear pixels BYTE-IDENTICAL to the optical input.
    """
    # Build a real 512x512 mosaic by tiling a real train/val fixture 2x2 (no Scene 112)
    fixture_dir = resolve_path("tests/fixtures")
    cloudy_fix = next(fixture_dir.rglob("*s2_cloudy*.tif"))
    sar_fix = next(fixture_dir.rglob("*s1*.tif"))
    s2_tile, s2_meta = read_geotiff(cloudy_fix)
    s1_tile, _ = read_geotiff(sar_fix)

    # Create 512x512 real-tile mosaic
    s2_mosaic = np.concatenate(
        [np.concatenate([s2_tile, s2_tile], axis=2), np.concatenate([s2_tile, s2_tile], axis=2)],
        axis=1,
    )
    s1_mosaic = np.concatenate(
        [np.concatenate([s1_tile, s1_tile], axis=2), np.concatenate([s1_tile, s1_tile], axis=2)],
        axis=1,
    )
    mosaic_meta = dict(s2_meta)
    mosaic_meta["height"] = 512
    mosaic_meta["width"] = 512
    mosaic_meta["nodata"] = -9999.0
    band_descs = ("B3_Green", "B4_Red", "B8_NIR")

    # Small UNet saved as checkpoint to also exercise CPU multiprocessing path (workers=2)
    model = SARConditionedUNet(in_channels=6, out_channels=3, base_channels=8, depth=2, dropout=0.0)
    ckpt_p = tmp_path / "mini_unet.pth"
    torch.save(
        {
            "architecture": "SARConditionedUNet",
            "in_channels": 6,
            "out_channels": 3,
            "base_channels": 8,
            "depth": 2,
            "dropout": 0.0,
            "use_sar": True,
            "model_state_dict": model.state_dict(),
        },
        ckpt_p,
    )

    pred_batched, comp_batched, mask = predict_scene_parallel(
        model,
        s2_mosaic,
        s1_mosaic,
        torch.device("cpu"),
        checkpoint_path=ckpt_p,
        tile_size=256,
        overlap=32,
        batch_size=2,
        workers=1,
        use_sar_model=True,
    )
    pred_mp, comp_mp, mask_mp = predict_scene_parallel(
        None,
        s2_mosaic,
        s1_mosaic,
        torch.device("cpu"),
        checkpoint_path=ckpt_p,
        tile_size=256,
        overlap=32,
        batch_size=2,
        workers=2,
        use_sar_model=True,
    )

    assert pred_batched.shape == (3, 512, 512)
    assert np.allclose(pred_batched, pred_mp, atol=1e-5)
    assert np.array_equal(mask, mask_mp)

    # Verify BYTE-IDENTICAL clear pixels against calibrated optical input
    cfg = load_preprocess_config(DEFAULT_PREPROCESS_CONFIG_PATH)
    rgb_nir_in, mask_ref, _, _ = extract_s2_bands_and_mask(
        s2_mosaic,
        scale_factor=cfg.s2_scale_factor,
        brightness_thresh=cfg.cloud_brightness_thresh,
        cirrus_thresh=cfg.cloud_cirrus_thresh,
        mask_mode=cfg.default_mask_mode,
    )
    clear_px = mask_ref[0] <= 0.5
    assert np.any(clear_px), "Real fixture mosaic must contain clear pixels"
    for b in range(3):
        assert np.array_equal(comp_batched[b][clear_px], rgb_nir_in[b][clear_px]), (
            f"Clear pixels in band {b} were modified by scene-scale compositing!"
        )
        assert np.array_equal(comp_mp[b][clear_px], rgb_nir_in[b][clear_px])

    # Verify exported GeoTIFF preserves CRS, transform, nodata, and band descriptions
    out_tif = tmp_path / "scene_out.tif"
    export_geotiff(out_tif, comp_mp, reference_meta=mosaic_meta, dtype="float32", band_descriptions=band_descs)
    with rasterio.open(out_tif) as src:
        assert src.crs == mosaic_meta["crs"]
        assert src.transform == mosaic_meta["transform"]
        assert src.nodata == mosaic_meta["nodata"]
        assert tuple(src.descriptions) == band_descs
        written = src.read()
        for b in range(3):
            assert np.array_equal(written[b][clear_px], rgb_nir_in[b][clear_px])


def test_parallel_bootstrap_ci_and_paired_significance():
    """A3.5: Multiprocessing bootstrap CI and Wilcoxon + paired bootstrap tests run cleanly."""
    rng = np.random.default_rng(123)
    a = rng.normal(loc=0.82, scale=0.05, size=80)
    b = a - rng.normal(loc=0.04, scale=0.01, size=80)

    ci_serial = bootstrap_ci(a, n_resamples=1000, ci=0.95, seed=42, n_workers=1)
    ci_par = bootstrap_ci(a, n_resamples=1000, ci=0.95, seed=42, n_workers=2)
    assert ci_serial["n_valid"] == 80
    assert ci_par["n_valid"] == 80
    assert abs(ci_serial["mean"] - ci_par["mean"]) < 1e-12
    assert abs(ci_serial["ci_low"] - ci_par["ci_low"]) < 0.01
    assert abs(ci_serial["ci_high"] - ci_par["ci_high"]) < 0.01

    sig = paired_significance_tests(a, b, n_resamples=1000, seed=42, n_workers=2)
    assert sig["n_pairs"] == 80
    assert sig["mean_diff"] > 0.03
    assert sig["wilcoxon_p_value"] < 0.001
    assert sig["bootstrap_p_value"] < 0.01
