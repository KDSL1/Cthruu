"""Part E UI cleanup verification tests.

Verifies:
  1. Unsourced "60%" claim, "LISS-IV benchmark protocol", fake "$49" pricing, and hard-coded
     "p13" fallback are removed from all UI pages and site_config.toml.
  2. Research page displays "No verified papers loaded" when data/papers_table.json is empty.
  3. Metrics and Achievements pages never read/display legacy results/metrics.json or quicktest runs.
  4. Demo page enforces the compliance guard: intersecting restricted zones blocks processing,
     shows "Legal permission required", and generates NO output image.
  5. Demo page labels bands as false colour (Green/Red/NIR), states "winter scenes only",
     never renders heuristic uncertainty proxies, and locks downloads behind login.
"""

from __future__ import annotations

import json
from pathlib import Path
import pytest
from streamlit.testing.v1 import AppTest

from cthru.compliance.guard import ComplianceGuard
from cthru.paths import resolve_path


UI_FILES_TO_AUDIT = [
    "site_config.toml",
    "src/cthru/app_theme.py",
    "src/cthru/site_pages/home.py",
    "src/cthru/site_pages/achievements.py",
    "src/cthru/site_pages/metrics.py",
    "src/cthru/site_pages/research.py",
    "src/cthru/site_pages/account.py",
    "src/cthru/site_pages/demo.py",
    "src/cthru/site_pages/privacy.py",
]


def test_no_forbidden_hardcoded_claims_or_fake_pricing_in_ui():
    """Audit all UI source files for removed unsourced claims, fake pricing, LISS-IV wording, and fallbacks."""
    for rel in UI_FILES_TO_AUDIT:
        text = resolve_path(rel).read_text(encoding="utf-8")
        assert "Over 60%" not in text, f"Unsourced 60% claim still present in {rel}"
        assert "LISS-IV benchmark protocol" not in text, f"LISS-IV benchmark protocol wording still in {rel}"
        assert "$49" not in text, f"Fake $49 pricing still present in {rel}"
        assert "s2_cloudy_108_p13.tif" not in text, f"Hard-coded scene 108/p13 path still in {rel}"
        assert 'get("patch_id", "p13")' not in text, f"Hard-coded p13 fallback still in {rel}"

    # Heuristic uncertainty proxy must not exist in demo.py
    demo_src = resolve_path("src/cthru/site_pages/demo.py").read_text(encoding="utf-8")
    assert "np.abs(comp_arr[0] - sar_norm_vv)" not in demo_src
    assert "Academic project, not for sale" in resolve_path("site_config.toml").read_text(encoding="utf-8")
    assert "Academic project, not for sale" in resolve_path("src/cthru/site_pages/account.py").read_text(encoding="utf-8")


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_research_page_shows_no_verified_papers_loaded(tmp_path, monkeypatch):
    """Research page shows 'No verified papers loaded' when data/papers_table.json is empty."""
    import cthru.paths as paths_mod

    empty_json = tmp_path / "empty_papers.json"
    empty_json.write_text("[]", encoding="utf-8")
    orig_resolve = paths_mod.resolve_path

    def _patched_resolve(rel):
        if str(rel).replace("\\", "/") == "data/papers_table.json":
            return empty_json
        return orig_resolve(rel)

    monkeypatch.setattr(paths_mod, "resolve_path", _patched_resolve)
    at = AppTest.from_file("src/cthru/site_pages/research.py", default_timeout=30)
    at.run(timeout=30)
    assert len(at.exception) == 0
    warnings = [w.value for w in at.warning]
    assert any("No verified papers loaded" in w for w in warnings), f"Got warnings: {warnings}"


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_metrics_and_achievements_exclude_legacy_and_quicktest():
    """Metrics and Achievements never load results/metrics.json and report winter-only scope."""
    metrics_src = resolve_path("src/cthru/site_pages/metrics.py").read_text(encoding="utf-8")
    ach_src = resolve_path("src/cthru/site_pages/achievements.py").read_text(encoding="utf-8")
    assert 'resolve_path("results/metrics.json")' not in metrics_src
    assert 'resolve_path("results/metrics.json")' not in ach_src

    at_m = AppTest.from_file("src/cthru/site_pages/metrics.py", default_timeout=30)
    at_m.run(timeout=30)
    assert len(at_m.exception) == 0
    all_text_m = " ".join([m.value for m in at_m.markdown] + [c.value for c in at_m.caption] + [i.value for i in at_m.info])
    assert "winter scenes only" in all_text_m.lower()

    at_a = AppTest.from_file("src/cthru/site_pages/achievements.py", default_timeout=30)
    at_a.run(timeout=30)
    assert len(at_a.exception) == 0
    all_text_a = " ".join([m.value for m in at_a.markdown] + [c.value for c in at_a.caption] + [i.value for i in at_a.info])
    assert "winter scenes only" in all_text_a.lower()


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_demo_blocks_processing_when_compliance_zone_intersects(tmp_path, monkeypatch):
    """When restricted_zones.geojson intersects the image bounds, Demo blocks processing and generates NO output."""
    # Clearly labelled TEST-ONLY polygon covering the entire globe [-180, -90, 180, 90]
    test_zones = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"id": "TEST_ONLY_ZONE", "name": "TEST_ONLY_GLOBAL_BLOCK"},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[-180.0, -85.0], [180.0, -85.0], [180.0, 85.0], [-180.0, 85.0], [-180.0, -85.0]]],
                },
            }
        ],
    }
    zones_p = tmp_path / "test_restricted_zones.geojson"
    zones_p.write_text(json.dumps(test_zones), encoding="utf-8")
    log_p = tmp_path / "test_compliance_log.csv"

    orig_init = ComplianceGuard.__init__

    def _patched_init(self, zones_path="configs/restricted_zones.geojson", log_path="data/processed/compliance_log.csv", buffer_meters=0.0):
        orig_init(self, zones_path=zones_p, log_path=log_p, buffer_meters=buffer_meters)

    monkeypatch.setattr(ComplianceGuard, "__init__", _patched_init)

    at = AppTest.from_file("src/cthru/site_pages/demo.py", default_timeout=60)
    at.run(timeout=60)
    assert len(at.exception) == 0
    err_texts = [e.value for e in at.error]
    assert any("Legal permission required" in e for e in err_texts), f"Expected blocked screen, got errors: {err_texts}"
    # Reconstruct button must NOT be rendered and no output generated
    recon_buttons = [b for b in at.button if "Reconstruct" in b.label]
    assert len(recon_buttons) == 0
    assert at.session_state["reconstruction"] is None
    assert log_p.exists()


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_demo_labels_false_colour_winter_only_and_locks_downloads():
    """Demo page labels false colour (Green/Red/NIR), says winter scenes only, and locks downloads without login."""
    at = AppTest.from_file("src/cthru/site_pages/demo.py", default_timeout=60)
    at.run(timeout=60)
    assert len(at.exception) == 0

    all_text = " ".join(
        [m.value for m in at.markdown] + [i.value for i in at.info] + [c.value for c in at.caption]
    ).lower()
    assert "winter scenes only" in all_text
    assert "green/red/nir" in all_text or "green / red / nir" in all_text

    # Reconstruct as guest -> downloads must be locked behind login warning
    recon_buttons = [b for b in at.button if "Reconstruct" in b.label]
    assert len(recon_buttons) == 1
    recon_buttons[0].click().run(timeout=60)
    assert len(at.exception) == 0
    warnings = [w.value for w in at.warning]
    assert any("downloads require signing in" in w.lower() for w in warnings), f"Expected download login gate, got: {warnings}"
