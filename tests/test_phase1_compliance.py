"""Phase 1 unit tests for the fail-closed geospatial compliance guard.

NOTE: Any restricted-zone polygon used below is a clearly labelled
TEST_ONLY_DO_NOT_USE_IN_PRODUCTION fixture created exclusively inside pytest's
temporary directory (tmp_path). The repository config file
``configs/restricted_zones.geojson`` is NEVER populated by tests and is asserted
to remain strictly empty.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import re

import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.warp import transform_bounds

from cthru.compliance.guard import (
    DECISION_ALLOW,
    DECISION_BLOCKED,
    DECISION_NEEDS_REVIEW,
    FOREIGN_OPERATOR_NOTICE,
    LEGAL_PERMISSION_REQUIRED_TITLE,
    ComplianceGuard,
)
from cthru.paths import resolve_path

REAL_FIXTURE_S1 = resolve_path(
    "tests/fixtures/sen12mscr/ROIs2017_winter_s1/s1_102/ROIs2017_winter_s1_102_p100.tif"
)


def _write_test_zones(path: Path, features: list) -> Path:
    payload = {
        "type": "FeatureCollection",
        "features": features,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def _make_test_polygon_feature(zone_id: str, rings: list) -> dict:
    return {
        "type": "Feature",
        "id": zone_id,
        "properties": {
            "name": f"TEST_ONLY_DO_NOT_USE_IN_PRODUCTION_{zone_id}",
            "test_only": True,
        },
        "geometry": {
            "type": "Polygon",
            "coordinates": rings,
        },
    }


def _read_log_rows(log_path: Path) -> list[dict]:
    assert log_path.exists(), f"Expected compliance log at {log_path}"
    with open(log_path, "r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_repo_restricted_zones_config_is_strictly_empty():
    """Verify configs/restricted_zones.geojson starts empty with zero hard-coded zones."""
    cfg_path = resolve_path("configs/restricted_zones.geojson")
    assert cfg_path.exists(), "configs/restricted_zones.geojson must exist"
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert data["type"] == "FeatureCollection"
    assert data["features"] == []


def test_empty_zones_allows_real_geotiff_with_not_legally_cleared_disclaimer(tmp_path: Path):
    """Empty zones file returns ALLOW with explicit 'no verified zones configured' disclaimer."""
    log_path = tmp_path / "compliance_log.csv"
    guard = ComplianceGuard(
        zones_path=resolve_path("configs/restricted_zones.geojson"),
        log_path=log_path,
    )

    result = guard.check_geotiff(REAL_FIXTURE_S1, licence_acknowledged=True)
    assert result.decision == DECISION_ALLOW
    assert result.allowed is True
    assert result.zones_count == 0
    assert result.zones_status == "no_verified_zones_configured"
    assert "does NOT mean" in result.disclaimer
    assert "legally cleared" in result.disclaimer.lower()
    assert result.foreign_operator_notice == FOREIGN_OPERATOR_NOTICE
    assert result.wgs84_bounds is not None

    rows = _read_log_rows(log_path)
    assert len(rows) == 1
    assert rows[0]["decision"] == DECISION_ALLOW
    assert rows[0]["zones_count"] == "0"
    assert rows[0]["timestamp_utc"]


def test_geometry_containment_partial_edge_crossing_holes_and_multipolygon(tmp_path: Path):
    """Verify exact intersection for containment, partial overlap, edge crossing, holes, MultiPolygon."""
    # Square TEST_ONLY polygon [10, 20] x [10, 20] with interior hole [13, 17] x [13, 17]
    holed_square = _make_test_polygon_feature(
        "TEST_HOLED_SQUARE",
        rings=[
            [[10.0, 10.0], [20.0, 10.0], [20.0, 20.0], [10.0, 20.0], [10.0, 10.0]],
            [[13.0, 13.0], [17.0, 13.0], [17.0, 17.0], [13.0, 17.0], [13.0, 13.0]],
        ],
    )
    # Thin vertical TEST_ONLY strip [30, 31] x [0, 10] for pure edge-crossing test
    vertical_strip = _make_test_polygon_feature(
        "TEST_VERTICAL_STRIP",
        rings=[[[30.0, 0.0], [31.0, 0.0], [31.0, 10.0], [30.0, 10.0], [30.0, 0.0]]],
    )
    # MultiPolygon TEST_ONLY feature
    multi_poly = {
        "type": "Feature",
        "id": "TEST_MULTI",
        "properties": {"name": "TEST_ONLY_DO_NOT_USE_IN_PRODUCTION_MULTI"},
        "geometry": {
            "type": "MultiPolygon",
            "coordinates": [
                [[[50.0, 50.0], [51.0, 50.0], [51.0, 51.0], [50.0, 51.0], [50.0, 50.0]]],
                [[[60.0, 60.0], [62.0, 60.0], [62.0, 62.0], [60.0, 62.0], [60.0, 60.0]]],
            ],
        },
    }

    zones_file = _write_test_zones(
        tmp_path / "test_zones.geojson", [holed_square, vertical_strip, multi_poly]
    )
    log_path = tmp_path / "compliance_log.csv"
    guard = ComplianceGuard(zones_path=zones_file, log_path=log_path)

    # 1. Box contained inside solid ring of holed square -> BLOCKED
    r_contained = guard.check_bounds((10.5, 10.5, 12.0, 12.0), "EPSG:4326", input_id="contained")
    assert r_contained.decision == DECISION_BLOCKED
    assert r_contained.allowed is False

    # 2. Box strictly inside the interior hole -> ALLOW
    r_in_hole = guard.check_bounds((14.0, 14.0, 16.0, 16.0), "EPSG:4326", input_id="in_hole")
    assert r_in_hole.decision == DECISION_ALLOW
    assert r_in_hole.allowed is True

    # 3. Box crossing hole boundary into solid polygon -> BLOCKED
    r_cross_hole = guard.check_bounds((14.0, 14.0, 18.0, 16.0), "EPSG:4326", input_id="cross_hole")
    assert r_cross_hole.decision == DECISION_BLOCKED

    # 4. Polygon completely contained inside large box -> BLOCKED
    r_poly_in_box = guard.check_bounds((5.0, 5.0, 25.0, 25.0), "EPSG:4326", input_id="poly_in_box")
    assert r_poly_in_box.decision == DECISION_BLOCKED

    # 5. Partial overlap -> BLOCKED
    r_partial = guard.check_bounds((19.0, 19.0, 22.0, 22.0), "EPSG:4326", input_id="partial")
    assert r_partial.decision == DECISION_BLOCKED

    # 6. Pure edge crossing (horizontal box [28, 33] x [4, 6] crosses vertical strip [30, 31] x [0, 10];
    #    no box corner inside polygon and no polygon vertex inside box) -> BLOCKED
    r_cross = guard.check_bounds((28.0, 4.0, 33.0, 6.0), "EPSG:4326", input_id="edge_crossing")
    assert r_cross.decision == DECISION_BLOCKED
    assert any("TEST_VERTICAL_STRIP" in z for z in r_cross.matched_zones)

    # 7. Second member of MultiPolygon -> BLOCKED
    r_multi = guard.check_bounds((60.5, 60.5, 61.5, 61.5), "EPSG:4326", input_id="multipoly_hit")
    assert r_multi.decision == DECISION_BLOCKED
    assert any("TEST_MULTI" in z for z in r_multi.matched_zones)

    # 8. Completely disjoint bounds -> ALLOW
    r_clear = guard.check_bounds((-5.0, -5.0, -4.0, -4.0), "EPSG:4326", input_id="disjoint")
    assert r_clear.decision == DECISION_ALLOW

    rows = _read_log_rows(log_path)
    assert len(rows) == 8


def test_buffer_meters_catches_nearby_zone(tmp_path: Path):
    """Configurable buffer_meters expands bounds conservatively around a nearby TEST_ONLY zone."""
    # TEST_ONLY polygon starting at lat=0.0010 (~111 m north of equator)
    zone = _make_test_polygon_feature(
        "TEST_NEARBY_ZONE",
        rings=[[[0.0, 0.0010], [0.01, 0.0010], [0.01, 0.01], [0.0, 0.01], [0.0, 0.0010]]],
    )
    zones_file = _write_test_zones(tmp_path / "zones.geojson", [zone])
    log_path = tmp_path / "compliance_log.csv"

    # Bounds end at lat=0.0 (approx 111 m south of the zone)
    bounds = (0.002, -0.005, 0.008, 0.0)

    guard_no_buf = ComplianceGuard(zones_path=zones_file, log_path=log_path, buffer_meters=0.0)
    res0 = guard_no_buf.check_bounds(bounds, "EPSG:4326", input_id="buf_0")
    assert res0.decision == DECISION_ALLOW

    guard_buf = ComplianceGuard(zones_path=zones_file, log_path=log_path, buffer_meters=250.0)
    res250 = guard_buf.check_bounds(bounds, "EPSG:4326", input_id="buf_250")
    assert res250.decision == DECISION_BLOCKED
    assert res250.allowed is False
    assert res250.buffer_meters == pytest.approx(250.0)


def test_real_projected_geotiff_blocked_with_placeholder_permission_letter(tmp_path: Path):
    """Real projected UTM GeoTIFF intersecting a TEST_ONLY zone is BLOCKED with placeholder template."""
    with rasterio.open(REAL_FIXTURE_S1) as src:
        assert src.crs is not None
        assert src.crs != CRS.from_epsg(4326)
        w, s, e, n = transform_bounds(src.crs, CRS.from_epsg(4326), *src.bounds)

    # Create TEST_ONLY polygon overlapping center of this real projected tile
    cx, cy = (w + e) / 2.0, (s + n) / 2.0
    dx, dy = (e - w) * 0.25, (n - s) * 0.25
    test_zone = _make_test_polygon_feature(
        "TEST_REAL_TILE_OVERLAP",
        rings=[[[cx - dx, cy - dy], [cx + dx, cy - dy], [cx + dx, cy + dy], [cx - dx, cy + dy], [cx - dx, cy - dy]]],
    )
    zones_file = _write_test_zones(tmp_path / "zones.geojson", [test_zone])
    log_path = tmp_path / "compliance_log.csv"
    guard = ComplianceGuard(zones_path=zones_file, log_path=log_path)

    result = guard.check_geotiff(REAL_FIXTURE_S1, licence_acknowledged=True)
    assert result.decision == DECISION_BLOCKED
    assert result.allowed is False
    assert result.status_label == LEGAL_PERMISSION_REQUIRED_TITLE
    assert result.permission_letter is not None
    assert result.contact_route is not None
    assert "[TO BE FILLED BY USER" in result.permission_letter
    assert "[TO BE FILLED BY USER]" in result.contact_route

    # Ensure zero invented emails, URLs, or phone numbers appear in template/contact route
    combined = result.permission_letter + "\n" + result.contact_route
    assert "http://" not in combined.lower() and "https://" not in combined.lower()
    assert "@" not in combined
    assert re.search(r"\+?\d[\d\-\s]{7,}\d", combined) is None

    rows = _read_log_rows(log_path)
    assert len(rows) == 1
    assert rows[0]["decision"] == DECISION_BLOCKED
    assert "TEST_REAL_TILE_OVERLAP" in rows[0]["matched_zones"]


def test_fail_closed_on_missing_or_malformed_zones_file(tmp_path: Path):
    """Missing, invalid JSON, or malformed GeoJSON zones files MUST fail closed (never ALLOW)."""
    log_path = tmp_path / "compliance_log.csv"

    # 1. Missing zones file
    g_missing = ComplianceGuard(zones_path=tmp_path / "does_not_exist.geojson", log_path=log_path)
    r1 = g_missing.check_bounds((0.0, 0.0, 1.0, 1.0), "EPSG:4326", input_id="missing_zones")
    assert r1.decision == DECISION_NEEDS_REVIEW
    assert r1.allowed is False

    # 2. Invalid JSON
    bad_json = tmp_path / "bad.geojson"
    bad_json.write_text("{not valid json", encoding="utf-8")
    r2 = ComplianceGuard(zones_path=bad_json, log_path=log_path).check_bounds((0.0, 0.0, 1.0, 1.0), "EPSG:4326")
    assert r2.decision == DECISION_NEEDS_REVIEW
    assert r2.allowed is False

    # 3. Wrong top-level GeoJSON type
    wrong_type = tmp_path / "wrong_type.geojson"
    wrong_type.write_text(json.dumps({"type": "Feature", "geometry": None}), encoding="utf-8")
    r3 = ComplianceGuard(zones_path=wrong_type, log_path=log_path).check_bounds((0.0, 0.0, 1.0, 1.0), "EPSG:4326")
    assert r3.decision == DECISION_NEEDS_REVIEW
    assert r3.allowed is False

    # 4. Unclosed polygon ring
    unclosed = tmp_path / "unclosed.geojson"
    _write_test_zones(
        unclosed,
        [_make_test_polygon_feature("BAD_RING", rings=[[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]])],
    )
    r4 = ComplianceGuard(zones_path=unclosed, log_path=log_path).check_bounds((0.0, 0.0, 1.0, 1.0), "EPSG:4326")
    assert r4.decision == DECISION_NEEDS_REVIEW
    assert r4.allowed is False

    # 5. Unsupported geometry type (Point)
    point_geom = tmp_path / "point.geojson"
    _write_test_zones(
        point_geom,
        [{"type": "Feature", "properties": {}, "geometry": {"type": "Point", "coordinates": [10.0, 10.0]}}],
    )
    r5 = ComplianceGuard(zones_path=point_geom, log_path=log_path).check_bounds((0.0, 0.0, 1.0, 1.0), "EPSG:4326")
    assert r5.decision == DECISION_NEEDS_REVIEW
    assert r5.allowed is False

    assert len(_read_log_rows(log_path)) == 5


def test_fail_closed_on_missing_crs_invalid_bounds_and_bad_buffer(tmp_path: Path):
    """Missing CRS, missing/degenerate bounds, missing file, or invalid buffer MUST fail closed."""
    log_path = tmp_path / "compliance_log.csv"
    guard = ComplianceGuard(
        zones_path=resolve_path("configs/restricted_zones.geojson"),
        log_path=log_path,
    )

    # 1. Missing CRS on bounds
    r_no_crs = guard.check_bounds((0.0, 0.0, 1.0, 1.0), crs=None, input_id="no_crs")
    assert r_no_crs.decision == DECISION_NEEDS_REVIEW
    assert r_no_crs.allowed is False

    # 2. Missing bounds
    r_no_bounds = guard.check_bounds(None, crs="EPSG:4326", input_id="no_bounds")
    assert r_no_bounds.decision == DECISION_NEEDS_REVIEW
    assert r_no_bounds.allowed is False

    # 3. Degenerate / NaN bounds
    r_degen = guard.check_bounds((1.0, 0.0, 1.0, 1.0), crs="EPSG:4326", input_id="degenerate")
    assert r_degen.decision == DECISION_NEEDS_REVIEW
    assert r_degen.allowed is False

    r_nan = guard.check_bounds((0.0, math.nan, 1.0, 1.0), crs="EPSG:4326", input_id="nan_bounds")
    assert r_nan.decision == DECISION_NEEDS_REVIEW
    assert r_nan.allowed is False

    # 4. Negative buffer
    r_neg_buf = guard.check_bounds((0.0, 0.0, 1.0, 1.0), crs="EPSG:4326", buffer_meters=-10.0)
    assert r_neg_buf.decision == DECISION_NEEDS_REVIEW
    assert r_neg_buf.allowed is False

    # 5. GeoTIFF copy with CRS stripped (copied from real fixture into tmp_path)
    no_crs_tif = tmp_path / "real_fixture_no_crs.tif"
    with rasterio.open(REAL_FIXTURE_S1) as src:
        arr = src.read()
        profile = src.profile.copy()
        profile["crs"] = None
    with rasterio.open(no_crs_tif, "w", **profile) as dst:
        dst.write(arr)

    r_tif_no_crs = guard.check_geotiff(no_crs_tif, licence_acknowledged=True)
    assert r_tif_no_crs.decision == DECISION_NEEDS_REVIEW
    assert r_tif_no_crs.allowed is False

    # 6. Non-existent GeoTIFF path
    r_missing_tif = guard.check_geotiff(tmp_path / "missing.tif", licence_acknowledged=True)
    assert r_missing_tif.decision == DECISION_NEEDS_REVIEW
    assert r_missing_tif.allowed is False

    assert len(_read_log_rows(log_path)) == 7


def test_licence_acknowledgement_gate(tmp_path: Path):
    """Processing is BLOCKED until data licence acknowledgement is explicitly True."""
    log_path = tmp_path / "compliance_log.csv"
    guard = ComplianceGuard(
        zones_path=resolve_path("configs/restricted_zones.geojson"),
        log_path=log_path,
    )

    r_unack = guard.check_geotiff(REAL_FIXTURE_S1, licence_acknowledged=False)
    assert r_unack.decision == DECISION_BLOCKED
    assert r_unack.allowed is False
    assert r_unack.licence_acknowledged is False
    assert "licence" in r_unack.reason.lower()

    r_ack = guard.check_geotiff(REAL_FIXTURE_S1, licence_acknowledged=True)
    assert r_ack.decision == DECISION_ALLOW
    assert r_ack.allowed is True
    assert r_ack.licence_acknowledged is True

    rows = _read_log_rows(log_path)
    assert len(rows) == 2
    assert rows[0]["decision"] == DECISION_BLOCKED
    assert rows[1]["decision"] == DECISION_ALLOW
