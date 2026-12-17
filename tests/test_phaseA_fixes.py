"""Phase A1 regression tests:
- load_train_target_mean() reads results/run_meta.json (config.fitted_on_train_only.train_mean_per_band)
  and falls back cleanly to results/baselines_run_meta.json.
- Zero use_container_width occurrences remain in src/cthru/site_pages/.
- validate_geotiff_upload allows 3-band [Green, Red, NIR] GeoTIFF in brightness_only mode
  and rejects it in brightness_cirrus mode.
- save_contact_message() persists rows into a temporary SQLite DB without touching data/messages.db.
- Diffusion entitlement removed from site_config.toml/auth.py/account.py; pyproject.toml updated.
"""

from __future__ import annotations

import io
import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from cthru.auth import get_plan_limits
from cthru.paths import resolve_path
from cthru.site_pages.contact import save_contact_message
from cthru.site_pages.demo import load_train_target_mean, validate_geotiff_upload


def _make_geotiff_bytes(count: int, height: int = 32, width: int = 32) -> bytes:
    arr = np.full((count, height, width), 1500, dtype=np.uint16)
    with rasterio.io.MemoryFile() as memfile:
        with memfile.open(
            driver="GTiff",
            height=height,
            width=width,
            count=count,
            dtype="uint16",
            crs="EPSG:32632",
            transform=from_origin(500000.0, 5200000.0, 10.0, 10.0),
        ) as dst:
            dst.write(arr)
        return memfile.read()


def test_load_train_target_mean_reads_run_meta_and_fallback(tmp_path, monkeypatch):
    """A1.1: load_train_target_mean reads results/run_meta.json and falls back to baselines_run_meta.json."""
    load_train_target_mean.clear()
    real_mean = load_train_target_mean()
    assert real_mean is not None
    assert real_mean.shape == (3,)
    # Must match results/run_meta.json fitted_on_train_only.train_mean_per_band
    rm = json.loads(resolve_path("results/run_meta.json").read_text(encoding="utf-8"))
    expected = np.array(rm["config"]["fitted_on_train_only"]["train_mean_per_band"], dtype=np.float32)
    assert np.allclose(real_mean, expected, atol=1e-6)

    # Test fallback when run_meta.json is absent and only baselines_run_meta.json exists
    fallback_file = tmp_path / "baselines_run_meta.json"
    fallback_file.write_text(
        json.dumps({"config": {"train_mean_per_band": [0.11, 0.22, 0.33]}}),
        encoding="utf-8",
    )
    missing_file = tmp_path / "missing_run_meta.json"

    import cthru.site_pages.demo as demo_mod

    orig_resolve = demo_mod.resolve_path

    def _patched_resolve(rel):
        s = str(rel).replace("\\", "/")
        if s == "results/run_meta.json":
            return missing_file
        if s == "results/baselines_run_meta.json":
            return fallback_file
        return orig_resolve(rel)

    monkeypatch.setattr(demo_mod, "resolve_path", _patched_resolve)
    load_train_target_mean.clear()
    fb = load_train_target_mean()
    assert fb is not None
    assert np.allclose(fb, np.array([0.11, 0.22, 0.33], dtype=np.float32), atol=1e-6)
    load_train_target_mean.clear()


def test_no_use_container_width_remaining():
    """A1.3: No deprecated use_container_width calls remain in site_pages or app.py."""
    for p in list(resolve_path("src/cthru/site_pages").glob("*.py")) + [resolve_path("app.py")]:
        txt = p.read_text(encoding="utf-8")
        assert "use_container_width" not in txt, f"Found deprecated use_container_width in {p}"


def test_3band_geotiff_upload_allowed_only_in_brightness_only():
    """A1.4: 3-band [Green, Red, NIR] GeoTIFF accepted in brightness_only, rejected in brightness_cirrus."""
    tif_3band = _make_geotiff_bytes(count=3)
    tif_13band = _make_geotiff_bytes(count=13)

    arr_ok, meta_ok, err_ok = validate_geotiff_upload(
        tif_3band, "tile_3band.tif", "s2_cloudy", mask_mode="brightness_only"
    )
    assert err_ok is None
    assert arr_ok is not None and arr_ok.shape == (3, 32, 32)
    assert meta_ok is not None and meta_ok["count"] == 3

    arr_bad, _, err_bad = validate_geotiff_upload(
        tif_3band, "tile_3band.tif", "s2_cloudy", mask_mode="brightness_cirrus"
    )
    assert arr_bad is None
    assert err_bad is not None and "brightness_only" in err_bad

    arr_13, _, err_13 = validate_geotiff_upload(
        tif_13band, "tile_13band.tif", "s2_cloudy", mask_mode="brightness_cirrus"
    )
    assert err_13 is None
    assert arr_13 is not None and arr_13.shape == (13, 32, 32)


def test_contact_message_saved_to_temp_sqlite(tmp_path):
    """A1.5: save_contact_message writes real records to SQLite (using tmp_path so data/messages.db stays untouched)."""
    temp_db = tmp_path / "messages.db"
    row_id = save_contact_message(
        name="Test Reviewer",
        email="reviewer@example.edu",
        subject="Dataset & Benchmark",
        message="Checking SQLite persistence.",
        db_path=temp_db,
    )
    assert row_id == 1
    conn = sqlite3.connect(str(temp_db))
    try:
        rows = conn.execute("SELECT id, name, email, subject, message, created_at FROM messages").fetchall()
    finally:
        conn.close()
    assert len(rows) == 1
    assert rows[0][1] == "Test Reviewer"
    assert rows[0][2] == "reviewer@example.edu"
    assert rows[0][3] == "Dataset & Benchmark"
    assert rows[0][4] == "Checking SQLite persistence."
    assert rows[0][5]


def test_decisions_pyproject_and_no_diffusion_entitlement():
    """Verify pyproject.toml describes Sentinel-2 + Sentinel-1 SEN12MS-CR subset and diffusion entitlement is removed."""
    pyproj = resolve_path("pyproject.toml").read_text(encoding="utf-8")
    assert "Sentinel-2" in pyproj and "Sentinel-1" in pyproj and "SEN12MS-CR" in pyproj
    assert "ISRO LISS-IV" not in pyproj

    site_cfg = resolve_path("site_config.toml").read_text(encoding="utf-8")
    assert "diffusion_access" not in site_cfg

    assert "diffusion_access" not in get_plan_limits("Free")
    assert "diffusion_access" not in get_plan_limits("Pro")

    acc_src = resolve_path("src/cthru/site_pages/account.py").read_text(encoding="utf-8")
    assert "Diffusion Model Access" not in acc_src
