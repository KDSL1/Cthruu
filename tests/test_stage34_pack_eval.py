"""Tests for Stage 3.4: eval_ckpt raw vs composite, and pack_for_colab excluding scene 112."""

import json
from pathlib import Path
import runpy
import zipfile
import pytest
import torch


@pytest.mark.slow
def test_eval_ckpt_reports_raw_and_composite():
    """Verify eval_ckpt.py returns both model_composite and model_raw metrics."""
    ckpt_path = Path("experiments/smoke_test/checkpoints/gen_only.pth")
    if not ckpt_path.exists():
        pytest.skip("Smoke test checkpoint not present")

    eval_module = runpy.run_path("scripts/eval_ckpt.py")
    evaluate_checkpoint = eval_module["evaluate_checkpoint"]

    results = evaluate_checkpoint(
        checkpoint_path=ckpt_path,
        manifest_path=Path("data/manifest.csv"),
        splits_path=Path("data/splits.json"),
        split_name="val",
        fixed_eval_cirrus_thresh=0.015,
        device_str="cpu",
    )

    assert "model_composite" in results
    assert "model_raw" in results
    assert "baseline_cloudy" in results
    assert "baseline_mean" in results

    # Verify metrics dictionary has keys
    comp_m = results["model_composite"]
    raw_m = results["model_raw"]
    for k in ["psnr_full", "ssim_full", "psnr_cloud", "ssim_cloud", "sam_cloud"]:
        assert k in comp_m and not torch.isnan(torch.tensor(comp_m[k]))
        assert k in raw_m and not torch.isnan(torch.tensor(raw_m[k]))


def test_pack_bundle_excludes_scene_112():
    """Verify the packed zip bundle contains only train/val tiles and zero scene 112 tiles."""
    bundle_zip = Path("cthru_colab_bundle.zip")
    if not bundle_zip.exists():
        pytest.skip("Bundle zip not yet created")

    with zipfile.ZipFile(bundle_zip, "r") as zf:
        namelist = zf.namelist()
        assert "CHECKSUMS.sha256" in namelist
        assert "PACK_MANIFEST.txt" in namelist
        assert "data/manifest.csv" in namelist
        assert "data/splits.json" in namelist

        # Verify no scene 112 rasters are present
        scene_112_files = [f for f in namelist if "_112_" in f or "_112\\" in f or "_112/" in f]
        assert len(scene_112_files) == 0, f"Found leaked scene 112 files: {scene_112_files}"

        # Verify scenes 102, 104, 107, 108, 116 are present
        found_scenes = set()
        for f in namelist:
            for s in ["102", "104", "107", "108", "116"]:
                if f"_{s}_" in f or f"_{s}\\" in f or f"_{s}/" in f:
                    found_scenes.add(s)
        assert found_scenes == {"102", "104", "107", "108", "116"}
