"""Unit tests for Stage 0 & 0.1: Real data intake and date parsing."""

from pathlib import Path
import pytest
import numpy as np
import rasterio

from cthru.data.raster import (
    calculate_overlap_percentage,
    extract_raster_metadata,
    parse_date_from_name,
)


def test_parse_date_from_name():
    d1 = parse_date_from_name("scene01_20230510_cloudy.tif")
    assert d1 is not None
    assert d1.year == 2023 and d1.month == 5 and d1.day == 10

    d2 = parse_date_from_name("scene_A_2022-11-20_s1_vv.tif")
    assert d2 is not None
    assert d2.year == 2022 and d2.month == 11 and d2.day == 20

    d3 = parse_date_from_name("invalid_filename.tif")
    assert d3 is None


def test_calculate_overlap_percentage():
    b1 = {"left": 0.0, "bottom": 0.0, "right": 100.0, "top": 100.0}
    b2 = {"left": 50.0, "bottom": 0.0, "right": 150.0, "top": 100.0}
    overlap = calculate_overlap_percentage(b1, b2)
    assert abs(overlap - 50.0) < 1e-3

    b3 = {"left": 200.0, "bottom": 200.0, "right": 300.0, "top": 300.0}
    assert calculate_overlap_percentage(b1, b3) == 0.0
