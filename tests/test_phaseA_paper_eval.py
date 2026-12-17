"""Phase A4 paper-grade evaluation & A2 PDF parsing tests:
1. ERGAS, per-band MAE, NDVI error, paper cloud bins (<20, 20-50, >50), and hallucination rate.
2. Heuristic cloud-shadow detector returns valid disjoint shadow mask and validator computes darkening stats.
3. DSen2-CR compatibility check and context-only table exist with honest labelling.
4. parse_pdf_file() extracts real metadata (DOI, datasets, metrics) from PDFs in references/.
5. eval_paper_metrics refuses TEST split without --final-test.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from cthru.data.geospatial import read_geotiff
from cthru.data.preprocess import DEFAULT_PREPROCESS_CONFIG_PATH, load_preprocess_config
from cthru.data.raster import extract_s2_bands_and_mask
from cthru.data.shadow import detect_heuristic_cloud_shadow, validate_shadow_mask_against_clear
from cthru.paths import resolve_path
from cthru.utils.metrics import (
    assign_paper_cloud_bin,
    compute_ergas,
    compute_hallucination_rate,
    compute_ndvi_error,
    compute_per_band_mae,
)


def test_paper_metrics_ergas_ndvi_per_band_and_hallucination():
    """Verify ERGAS, per-band MAE, NDVI error, hallucination rate, and <20/20-50/>50 bins."""
    assert assign_paper_cloud_bin(5.0) == "<20"
    assert assign_paper_cloud_bin(19.9) == "<20"
    assert assign_paper_cloud_bin(20.0) == "20-50"
    assert assign_paper_cloud_bin(50.0) == "20-50"
    assert assign_paper_cloud_bin(50.1) == ">50"

    target = np.full((3, 32, 32), 0.2, dtype=np.float32)
    target[2] = 0.4  # NIR > Red
    pred_exact = target.copy()
    mask = np.zeros((1, 32, 32), dtype=np.float32)
    mask[:, 8:24, 8:24] = 1.0

    assert compute_ergas(pred_exact, target, mask) == pytest.approx(0.0, abs=1e-6)
    assert compute_ndvi_error(pred_exact, target, mask) == pytest.approx(0.0, abs=1e-6)
    assert compute_per_band_mae(pred_exact, target, mask) == (0.0, 0.0, 0.0)
    assert compute_hallucination_rate(pred_exact, target, mask, tau=0.05) == 0.0

    pred_noisy = target.copy()
    pred_noisy[:, 8:16, 8:24] += 0.10  # Half of cloud region has MAE=0.10 > tau=0.05
    assert compute_ergas(pred_noisy, target, mask) > 0.0
    assert compute_hallucination_rate(pred_noisy, target, mask, tau=0.05) == pytest.approx(0.5, abs=1e-6)
    mg, mr, mn = compute_per_band_mae(pred_noisy, target, mask)
    assert mg == pytest.approx(0.05, abs=1e-6)
    assert mr == pytest.approx(0.05, abs=1e-6)
    assert mn == pytest.approx(0.05, abs=1e-6)


def test_heuristic_shadow_mask_disjoint_from_cloud_on_real_fixture():
    """Verify heuristic shadow mask runs on real tile, is disjoint from cloud mask, and returns validation dict."""
    fixture_dir = resolve_path("tests/fixtures")
    cloudy_p = next(fixture_dir.rglob("*s2_cloudy*.tif"))
    clear_p = next(p for p in fixture_dir.rglob("*s2*.tif") if "cloudy" not in p.name)
    s2_c, _ = read_geotiff(cloudy_p)
    s2_t, _ = read_geotiff(clear_p)

    cfg = load_preprocess_config(DEFAULT_PREPROCESS_CONFIG_PATH)
    rgb_c, mask_c, _, _ = extract_s2_bands_and_mask(s2_c, scale_factor=cfg.s2_scale_factor)
    rgb_t, _, _, _ = extract_s2_bands_and_mask(s2_t, scale_factor=cfg.s2_scale_factor)

    sh_mask, sh_info = detect_heuristic_cloud_shadow(rgb_c, mask_c)
    assert sh_mask.shape == (1, rgb_c.shape[1], rgb_c.shape[2])
    assert set(np.unique(sh_mask)).issubset({0.0, 1.0})
    # Disjoint from cloud mask
    assert not np.any((sh_mask[0] > 0.5) & (mask_c[0] > 0.5))
    assert sh_info["solar_metadata_available"] is False

    val_info = validate_shadow_mask_against_clear(rgb_c, rgb_t, sh_mask, mask_c)
    assert "n_shadow_px" in val_info
    assert "true_darkening_precision_nir" in val_info


def test_dsen2cr_context_and_real_pdf_parser():
    """Verify DSen2-CR context table exists and parse_pdf_file() extracts real fields from a PDF."""
    ctx_p = resolve_path("results/dsen2cr_context.json")
    assert ctx_p.exists()
    ctx = json.loads(ctx_p.read_text(encoding="utf-8"))
    assert "different band set and split, context only" in ctx["label"].lower()
    assert ctx["compatibility_check"]["can_run_pretrained_on_cthru_data"] is False
    assert len(ctx["rows"]) >= 3

    import importlib.util

    spec = importlib.util.spec_from_file_location("build_papers_table", str(resolve_path("scripts/build_papers_table.py")))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    pdf_p = resolve_path("references/ma2025physicsdiffusion.pdf")
    assert pdf_p.exists()
    parsed = mod.parse_pdf_file(pdf_p)
    assert parsed["doi"] == "10.1109/CISAT66811.2025.11181898"
    assert "PSNR" in parsed["reported_metrics"]
    assert parsed["method"] != "not stated"


def test_eval_paper_metrics_refuses_test_without_final_test():
    """Verify paper evaluation suite refuses TEST Scene 112 without --final-test."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("eval_paper_metrics", str(resolve_path("scripts/eval_paper_metrics.py")))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    with pytest.raises(PermissionError, match="--final-test"):
        mod.evaluate_paper_suite(split_name="test", final_test=False)
