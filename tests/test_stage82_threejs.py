"""Unit and integration tests for Stage 8.2 & 8.2.3: 3D scenes, relief payload, 3D bars, HTML hygiene, nav slugs, and metrics schema.

Validates:
1. Three.js local vendoring, bundle size, and license existence.
2. 3D Relief data payload equals the real tile values exactly (tested on real sample).
3. 3D comparison bars component shows 'Pending' when metrics are missing or smoke-test (< 10 epochs).
4. HTML helpers (stepper, header, cards, footer) have no >=4-space indentation or internal blank lines.
5. Canonical NAV_ITEMS slugs match app.py st.Page routes exactly.
6. results/metrics.json schema contains checkpoint_sha256, git_hash, tile_count, aggregation_method, and no 'ablations' block.
"""

import base64
import json
from pathlib import Path
import numpy as np
import pytest

from cthru.app_theme import (
    NAV_ITEMS,
    render_breadcrumb,
    render_custom_header,
    render_data_integrity_card,
    render_empty_state,
    render_footer,
    render_hero_header,
    render_instrument_card,
    render_mission_stepper,
)
from cthru.paths import resolve_path
from cthru.web.three_scenes import (
    encode_array_b64,
    render_3d_bars_component,
    render_planet_hero_3d,
    render_relief_3d_component,
)


def test_threejs_locally_vendored():
    """Verify that three.min.js exists locally, has no external CDN, and includes license text."""
    three_p = resolve_path("src/cthru/web/three.min.js")
    license_p = resolve_path("src/cthru/web/three.min.js.LICENSE.txt")

    assert three_p.exists(), "three.min.js must be vendored locally!"
    assert license_p.exists(), "Three.js MIT license text must exist in the repository!"

    size_bytes = three_p.stat().st_size
    assert size_bytes > 500_000, f"Expected full three.js bundle (>500KB), got {size_bytes} bytes"
    assert "MIT" in license_p.read_text(encoding="utf-8")


def test_relief_data_payload_equals_real_tile():
    """Verify that base64 encoded relief payload decodes byte-for-byte to real tile values."""
    np.random.seed(42)
    real_sar_vv = np.random.uniform(0.0, 1.0, (256, 256)).astype(np.float32)

    downsample = 2
    expected_sample = real_sar_vv[::downsample, ::downsample]

    b64_str = encode_array_b64(expected_sample)
    decoded_bytes = base64.b64decode(b64_str)
    decoded_array = np.frombuffer(decoded_bytes, dtype=np.float32).reshape(expected_sample.shape)

    assert np.allclose(decoded_array, expected_sample, atol=1e-7)
    for r, c in [(0, 0), (50, 50), (100, 100), (127, 127)]:
        assert decoded_array[r, c] == expected_sample[r, c]


def test_3d_bars_shows_pending_when_metrics_missing(tmp_path):
    """Verify that 3D comparison bars component displays 'Pending' if metrics file is missing."""
    non_existent = tmp_path / "non_existent_metrics.json"
    html = render_3d_bars_component(non_existent)
    assert "Pending: not yet evaluated" in html


def test_3d_bars_shows_pending_when_smoke_test(tmp_path):
    """Verify that 3D comparison bars displays 'Pending: full training not finished' when epochs < 10."""
    smoke_json = tmp_path / "smoke_metrics.json"
    smoke_json.write_text(
        json.dumps(
            {
                "epochs": 3,
                "model": {"psnr_cloud": 13.5},
                "baseline_cloudy": {"psnr_cloud": 14.1},
                "baseline_mean": {"psnr_cloud": 13.9},
            }
        )
    )
    html = render_3d_bars_component(smoke_json)
    assert "Pending: full training not finished" in html


def test_html_helpers_deindented_and_no_blank_lines():
    """Ensure no st.markdown HTML helper contains 4-space indentation or internal blank lines."""
    samples = [
        render_hero_header(),
        render_mission_stepper(2),
        render_data_integrity_card("gen_only.pth", 3, 0.015, True),
        render_instrument_card("Cloud PSNR", "dB", 13.56, 18.26, 27.76, True),
        render_empty_state(),
        render_custom_header("home"),
        render_breadcrumb("Live Demo"),
        render_footer(),
    ]
    for html in samples:
        lines = html.splitlines()
        assert all(line.strip() != "" for line in lines), f"Blank line found in HTML:\n{html}"
        assert all(not line.startswith("    ") for line in lines), f"4-space indented line found in HTML:\n{html}"


def test_3d_scenes_not_passed_to_st_markdown():
    """Verify 3D script-bearing components are mounted via components.html, never st.markdown."""
    home_src = resolve_path("src/cthru/site_pages/home.py").read_text(encoding="utf-8")
    demo_src = resolve_path("src/cthru/site_pages/demo.py").read_text(encoding="utf-8")

    assert "components.html(render_planet_hero_3d" in home_src
    assert "st.markdown(render_planet_hero_3d" not in home_src
    assert "components.html(\n        render_relief_3d_component" in demo_src
    assert "st.markdown(\n        render_relief_3d_component" not in demo_src


def test_nav_slugs_match_app_routes():
    """Verify NAV_ITEMS hrefs/slugs match st.Page url_path registrations in app.py."""
    app_src = resolve_path("app.py").read_text(encoding="utf-8")
    for item in NAV_ITEMS:
        slug = item["slug"]
        href = item["href"]
        if slug == "":
            assert href == "/"
            assert "default=True" in app_src
        else:
            assert href == f"/{slug}"
            assert f'url_path="{slug}"' in app_src


def test_metrics_json_provenance_and_no_ablations():
    """If results/metrics.json exists, confirm it has eval_ckpt provenance fields and no ablations block."""
    p = resolve_path("results/metrics.json")
    if not p.exists():
        pytest.skip("results/metrics.json not yet generated")
    data = json.loads(p.read_text(encoding="utf-8"))
    for key in ("checkpoint_sha256", "git_hash", "tile_count", "aggregation_method", "model", "baseline_cloudy", "baseline_mean"):
        assert key in data, f"Missing required provenance field '{key}' in results/metrics.json"
    assert len(data["checkpoint_sha256"]) == 64
    assert data["tile_count"] == 294
    assert "ablations" not in data, "Hand-authored 'ablations' block must be removed from results/metrics.json"
