"""Configurable, fail-closed geospatial compliance guard for C-THRU.

Design principles:
- Reads a user-managed WGS84 GeoJSON FeatureCollection (default:
  ``configs/restricted_zones.geojson``), which starts EMPTY and must only be
  populated by the operator from verified official notifications, data-provider
  terms, or institutional legal advice. No restricted locations are hard-coded.
- Fails CLOSED: missing or malformed zones files, unreadable rasters, missing
  CRS or invalid bounds, CRS transform errors, or invalid buffer parameters
  return ``NEEDS_REVIEW`` (blocking), never ``ALLOW``.
- An empty zones file means "no verified zones configured", NOT "legally
  cleared".
- Every check is appended to a CSV audit log (default:
  ``data/processed/compliance_log.csv``) with a UTC timestamp and decision.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import rasterio
from rasterio.crs import CRS
from rasterio.warp import transform_bounds

from cthru.paths import resolve_path

DECISION_ALLOW = "ALLOW"
DECISION_BLOCKED = "BLOCKED"
DECISION_NEEDS_REVIEW = "NEEDS_REVIEW"

LEGAL_PERMISSION_REQUIRED_TITLE = "Legal permission required"

EMPTY_ZONES_DISCLAIMER = (
    "No verified restricted zones are configured in restricted_zones.geojson. "
    "An empty zones file means NO VERIFIED ZONES CONFIGURED — it does NOT mean "
    "the area is legally cleared. The operator remains responsible for confirming "
    "applicable restrictions, sensitive-attribute rules, and data-provider terms "
    "before processing or publishing imagery."
)

FOREIGN_OPERATOR_NOTICE = (
    "Foreign (non-Indian) operator notice: Under India's 2021 geospatial guidelines, "
    "foreign entities or non-Indian operators may be subject to spatial resolution, "
    "accuracy, or access limits on geospatial data. You must confirm applicability "
    "with qualified legal counsel before any public deployment."
)

DATA_LICENCE_NOTICE = (
    "Data-licence acknowledgement required: Before uploading or processing imagery, "
    "you must confirm that you have reviewed and will comply with the dataset's "
    "official licence, citation requirements, and provider terms."
)

# All contact details and recipient authorities are strictly user-filled placeholders.
CONTACT_ROUTE_PLACEHOLDER = (
    "Contact route (TO BE FILLED BY USER from verified official sources):\n"
    "- Approving authority / owning office: [TO BE FILLED BY USER]\n"
    "- Official contact email: [TO BE FILLED BY USER]\n"
    "- Official contact phone / postal address: [TO BE FILLED BY USER]\n"
    "- Official reference portal / notification URL: [TO BE FILLED BY USER]\n"
    "- Institution / legal review contact: [TO BE FILLED BY USER]"
)

PERMISSION_LETTER_TEMPLATE = """Subject: Request for Permission to Process Satellite Imagery Covering Configured Restricted Zone(s)

Date: [TO BE FILLED BY USER: YYYY-MM-DD]
To: [TO BE FILLED BY USER: Name / Title of Approving Authority]
Organization / Office: [TO BE FILLED BY USER]
Address / Official Email: [TO BE FILLED BY USER]

From: [TO BE FILLED BY USER: Full Name, Role / Student ID]
Institution / Affiliation: [TO BE FILLED BY USER]
Contact Email / Phone: [TO BE FILLED BY USER]

Dear [TO BE FILLED BY USER: Recipient Name or Salutation],

I am writing to request formal written permission regarding satellite imagery processing
that intersects a configured restricted zone in our geospatial compliance guard.

1. Imagery and Geographic Extent Details
   - Input Identifier / Filename: {input_id}
   - Coordinate Reference System (Source CRS): {source_crs}
   - Bounding Box (WGS84 / EPSG:4326): west={west}, south={south}, east={east}, north={north}
   - Buffer Applied (meters): {buffer_meters}
   - Matched Configured Zone(s): {matched_zones}
   - Imagery Source / Sensor / Licence: [TO BE FILLED BY USER]
   - Acquisition Date(s): [TO BE FILLED BY USER]

2. Purpose of Processing
   - Project / Research Purpose: [TO BE FILLED BY USER]
   - Intended Outputs and Distribution Scope: [TO BE FILLED BY USER]
   - Data Storage, Retention, and Access Controls: [TO BE FILLED BY USER]

3. Compliance Undertaking
   - No output imagery has been generated for this area pending written authorization.
   - All processing will adhere strictly to any conditions, resolution limits, or
     redaction requirements specified by the approving authority.

Please advise on the formal procedure, required documentation, and approval timeline.

Sincerely,
[TO BE FILLED BY USER: Signature / Full Name]
[TO BE FILLED BY USER: Title / Institution]
[TO BE FILLED BY USER: Contact Email / Phone]
"""

EARTH_MEAN_RADIUS_M = 6_371_000.0
WGS84_CRS = CRS.from_epsg(4326)
GEOM_EPS = 1e-12

LOG_FIELDNAMES = [
    "timestamp_utc",
    "input_id",
    "source_crs",
    "wgs84_west",
    "wgs84_south",
    "wgs84_east",
    "wgs84_north",
    "buffer_meters",
    "zones_file",
    "zones_count",
    "licence_acknowledged",
    "decision",
    "matched_zones",
    "reason",
]


@dataclass
class RestrictedZone:
    """Validated restricted zone parsed from a GeoJSON Feature."""

    zone_id: str
    name: str
    geometry_type: str
    polygons: List[List[List[Tuple[float, float]]]]
    properties: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ComplianceDecision:
    """Structured result of a geospatial compliance check."""

    decision: str
    allowed: bool
    input_id: str
    source_crs: Optional[str]
    wgs84_bounds: Optional[Tuple[float, float, float, float]]
    buffered_wgs84_bounds: Optional[Tuple[float, float, float, float]]
    buffer_meters: float
    zones_file: str
    zones_count: Optional[int]
    zones_status: str
    licence_acknowledged: bool
    matched_zones: List[str]
    reason: str
    timestamp_utc: str
    status_label: Optional[str] = None
    permission_letter: Optional[str] = None
    contact_route: Optional[str] = None
    disclaimer: str = ""
    foreign_operator_notice: str = FOREIGN_OPERATOR_NOTICE

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def render_permission_letter(
    input_id: str,
    source_crs: Optional[str],
    wgs84_bounds: Optional[Tuple[float, float, float, float]],
    buffer_meters: float,
    matched_zones: Sequence[str],
) -> str:
    """Populate the permission-request letter template with non-sensitive run metadata."""
    if wgs84_bounds is not None:
        west, south, east, north = (f"{v:.6f}" for v in wgs84_bounds)
    else:
        west = south = east = north = "[UNAVAILABLE]"

    zones_str = ", ".join(matched_zones) if matched_zones else "[TO BE FILLED BY USER]"
    return PERMISSION_LETTER_TEMPLATE.format(
        input_id=input_id,
        source_crs=source_crs or "[UNAVAILABLE]",
        west=west,
        south=south,
        east=east,
        north=north,
        buffer_meters=f"{buffer_meters:.2f}",
        matched_zones=zones_str,
    )


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def _validate_wgs84_bounds(bounds: Any) -> Tuple[float, float, float, float]:
    """Validate (west, south, east, north) tuple in WGS84 degrees."""
    if not isinstance(bounds, (tuple, list)) or len(bounds) != 4:
        raise ValueError(f"Bounds must be a 4-tuple (west, south, east, north), got: {bounds!r}")
    west, south, east, north = bounds
    if not all(_is_finite_number(v) for v in (west, south, east, north)):
        raise ValueError(f"Bounds contain non-finite or non-numeric values: {bounds!r}")
    west, south, east, north = float(west), float(south), float(east), float(north)
    if west < -180.0 - 1e-6 or east > 180.0 + 1e-6 or south < -90.0 - 1e-6 or north > 90.0 + 1e-6:
        raise ValueError(f"WGS84 bounds out of valid degree range: {bounds!r}")
    if west >= east or south >= north:
        raise ValueError(f"Degenerate or inverted bounds (require west < east and south < north): {bounds!r}")
    # Clamp tiny floating-point projection overshoot within [-180, 180] x [-90, 90]
    return (
        max(-180.0, min(180.0, west)),
        max(-90.0, min(90.0, south)),
        max(-180.0, min(180.0, east)),
        max(-90.0, min(90.0, north)),
    )


def expand_wgs84_bounds(
    bounds: Tuple[float, float, float, float],
    buffer_meters: float = 0.0,
) -> Tuple[float, float, float, float]:
    """Conservatively expand a WGS84 bounding box outward by ``buffer_meters``."""
    if not _is_finite_number(buffer_meters) or buffer_meters < 0.0:
        raise ValueError(f"buffer_meters must be a finite number >= 0, got: {buffer_meters!r}")
    west, south, east, north = _validate_wgs84_bounds(bounds)
    if buffer_meters == 0.0:
        return (west, south, east, north)

    dlat = math.degrees(buffer_meters / EARTH_MEAN_RADIUS_M)
    new_south = max(-90.0, south - dlat)
    new_north = min(90.0, north + dlat)

    max_abs_lat = max(abs(new_south), abs(new_north))
    if max_abs_lat >= 89.9:
        dlon = 180.0
    else:
        dlon = math.degrees(buffer_meters / (EARTH_MEAN_RADIUS_M * math.cos(math.radians(max_abs_lat))))

    new_west = max(-180.0, west - dlon)
    new_east = min(180.0, east + dlon)
    return (new_west, new_south, new_east, new_north)


def _parse_linear_ring(raw_ring: Any) -> List[Tuple[float, float]]:
    """Validate and parse a GeoJSON linear ring into a list of (lon, lat) tuples."""
    if not isinstance(raw_ring, list) or len(raw_ring) < 4:
        raise ValueError("GeoJSON linear ring must be a list of at least 4 coordinate positions.")

    ring: List[Tuple[float, float]] = []
    for coord in raw_ring:
        if not isinstance(coord, list) or len(coord) < 2:
            raise ValueError(f"Invalid GeoJSON coordinate position: {coord!r}")
        lon, lat = coord[0], coord[1]
        if not _is_finite_number(lon) or not _is_finite_number(lat):
            raise ValueError(f"Non-finite GeoJSON coordinate: {coord!r}")
        lon_f, lat_f = float(lon), float(lat)
        if not (-180.0 <= lon_f <= 180.0 and -90.0 <= lat_f <= 90.0):
            raise ValueError(f"GeoJSON coordinate out of WGS84 range: {(lon_f, lat_f)!r}")
        ring.append((lon_f, lat_f))

    if ring[0] != ring[-1]:
        raise ValueError("GeoJSON linear ring is not closed (first and last positions must match).")

    # Must have at least 3 distinct vertices
    if len(set(ring[:-1])) < 3:
        raise ValueError("GeoJSON linear ring must have at least 3 distinct vertices.")

    return ring


def _parse_polygon_coords(raw_rings: Any) -> List[List[Tuple[float, float]]]:
    if not isinstance(raw_rings, list) or len(raw_rings) == 0:
        raise ValueError("GeoJSON Polygon coordinates must contain at least an exterior ring.")
    return [_parse_linear_ring(r) for r in raw_rings]


def load_restricted_zones(zones_path: Path) -> List[RestrictedZone]:
    """Load and strictly validate a WGS84 GeoJSON FeatureCollection of restricted zones.

    Raises FileNotFoundError or ValueError on any missing or malformed structure so
    callers fail closed.
    """
    if not zones_path.exists():
        raise FileNotFoundError(f"Restricted zones file not found: {zones_path}")
    if not zones_path.is_file():
        raise ValueError(f"Restricted zones path is not a regular file: {zones_path}")

    raw_text = zones_path.read_text(encoding="utf-8")
    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed JSON in restricted zones file {zones_path}: {exc}") from exc

    if not isinstance(payload, dict) or payload.get("type") != "FeatureCollection":
        raise ValueError("Restricted zones GeoJSON must be a JSON object with type='FeatureCollection'.")

    features = payload.get("features")
    if not isinstance(features, list):
        raise ValueError("Restricted zones GeoJSON FeatureCollection must contain a 'features' list.")

    zones: List[RestrictedZone] = []
    for idx, feat in enumerate(features):
        if not isinstance(feat, dict) or feat.get("type") != "Feature":
            raise ValueError(f"Feature at index {idx} is not a valid GeoJSON Feature object.")
        props = feat.get("properties")
        if props is None:
            props = {}
        if not isinstance(props, dict):
            raise ValueError(f"Feature at index {idx} has non-object 'properties'.")

        geom = feat.get("geometry")
        if not isinstance(geom, dict):
            raise ValueError(f"Feature at index {idx} is missing a valid 'geometry' object.")

        geom_type = geom.get("type")
        coords = geom.get("coordinates")
        if geom_type == "Polygon":
            polygons = [_parse_polygon_coords(coords)]
        elif geom_type == "MultiPolygon":
            if not isinstance(coords, list) or len(coords) == 0:
                raise ValueError(f"MultiPolygon feature at index {idx} has empty coordinates.")
            polygons = [_parse_polygon_coords(poly) for poly in coords]
        else:
            raise ValueError(
                f"Unsupported geometry type {geom_type!r} at feature index {idx}; "
                "only 'Polygon' and 'MultiPolygon' are supported."
            )

        zone_id = str(feat.get("id") or props.get("id") or props.get("zone_id") or f"zone_{idx}")
        zone_name = str(props.get("name") or zone_id)
        zones.append(
            RestrictedZone(
                zone_id=zone_id,
                name=zone_name,
                geometry_type=geom_type,
                polygons=polygons,
                properties=props,
            )
        )

    return zones


# --- Exact 2D Polygon-vs-Bounding-Box Intersection (WGS84 lon/lat) ---


def _point_on_segment(
    px: float, py: float, ax: float, ay: float, bx: float, by: float, eps: float = GEOM_EPS
) -> bool:
    cross = (bx - ax) * (py - ay) - (by - ay) * (px - ax)
    if abs(cross) > eps:
        return False
    min_x, max_x = (ax, bx) if ax <= bx else (bx, ax)
    min_y, max_y = (ay, by) if ay <= by else (by, ay)
    return (min_x - eps <= px <= max_x + eps) and (min_y - eps <= py <= max_y + eps)


def _orientation(
    ax: float, ay: float, bx: float, by: float, cx: float, cy: float, eps: float = GEOM_EPS
) -> int:
    val = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
    if abs(val) <= eps:
        return 0
    return 1 if val > 0.0 else -1


def _segments_intersect(
    a: Tuple[float, float],
    b: Tuple[float, float],
    c: Tuple[float, float],
    d: Tuple[float, float],
    eps: float = GEOM_EPS,
) -> bool:
    """Return True if closed segments AB and CD intersect (cross, touch, or overlap)."""
    ax, ay = a
    bx, by = b
    cx, cy = c
    dx, dy = d

    # Fast bounding-box rejection
    if max(ax, bx) + eps < min(cx, dx) or max(cx, dx) + eps < min(ax, bx):
        return False
    if max(ay, by) + eps < min(cy, dy) or max(cy, dy) + eps < min(ay, by):
        return False

    o1 = _orientation(ax, ay, bx, by, cx, cy, eps)
    o2 = _orientation(ax, ay, bx, by, dx, dy, eps)
    o3 = _orientation(cx, cy, dx, dy, ax, ay, eps)
    o4 = _orientation(cx, cy, dx, dy, bx, by, eps)

    if o1 != o2 and o3 != o4:
        return True
    if o1 == 0 and _point_on_segment(cx, cy, ax, ay, bx, by, eps):
        return True
    if o2 == 0 and _point_on_segment(dx, dy, ax, ay, bx, by, eps):
        return True
    if o3 == 0 and _point_on_segment(ax, ay, cx, cy, dx, dy, eps):
        return True
    if o4 == 0 and _point_on_segment(bx, by, cx, cy, dx, dy, eps):
        return True
    return False


def _point_in_ring(px: float, py: float, ring: Sequence[Tuple[float, float]]) -> str:
    """Classify point relative to a closed ring: 'boundary', 'inside', or 'outside'."""
    inside = False
    n = len(ring)
    for i in range(n - 1):
        ax, ay = ring[i]
        bx, by = ring[i + 1]
        if _point_on_segment(px, py, ax, ay, bx, by):
            return "boundary"
        if (ay > py) != (by > py):
            x_intersect = ax + (py - ay) * (bx - ax) / (by - ay)
            if px < x_intersect:
                inside = not inside
    return "inside" if inside else "outside"


def _point_in_polygon(px: float, py: float, rings: Sequence[Sequence[Tuple[float, float]]]) -> bool:
    """Return True if point lies inside or on the boundary of polygon (respecting holes)."""
    ext_status = _point_in_ring(px, py, rings[0])
    if ext_status == "outside":
        return False
    if ext_status == "boundary":
        return True
    for hole in rings[1:]:
        hole_status = _point_in_ring(px, py, hole)
        if hole_status == "inside":
            return False
        if hole_status == "boundary":
            return True
    return True


def _bbox_intersects_polygon(
    bbox: Tuple[float, float, float, float],
    rings: Sequence[Sequence[Tuple[float, float]]],
) -> bool:
    """Return True if axis-aligned bbox (west, south, east, north) intersects polygon.

    Covers:
    - Box wholly or partially contained inside polygon (respecting interior holes)
    - Polygon wholly or partially contained inside box
    - Edge crossing with no mutually contained vertices (e.g. cross-shaped overlap)
    - Boundary touching (treated conservatively as intersecting)
    """
    west, south, east, north = bbox
    exterior = rings[0]

    # Fast AABB rejection against exterior ring
    xs = [pt[0] for pt in exterior]
    ys = [pt[1] for pt in exterior]
    if east + GEOM_EPS < min(xs) or west - GEOM_EPS > max(xs):
        return False
    if north + GEOM_EPS < min(ys) or south - GEOM_EPS > max(ys):
        return False

    box_corners = [
        (west, south),
        (east, south),
        (east, north),
        (west, north),
    ]
    box_edges = [
        (box_corners[0], box_corners[1]),
        (box_corners[1], box_corners[2]),
        (box_corners[2], box_corners[3]),
        (box_corners[3], box_corners[0]),
    ]

    # 1. Any box corner inside or on polygon (respecting holes)
    for cx, cy in box_corners:
        if _point_in_polygon(cx, cy, rings):
            return True

    # 2. Any ring vertex (exterior or hole boundary) inside or on the box
    for ring in rings:
        for vx, vy in ring[:-1]:
            if (west - GEOM_EPS <= vx <= east + GEOM_EPS) and (
                south - GEOM_EPS <= vy <= north + GEOM_EPS
            ):
                return True

    # 3. Any box edge crosses or touches any polygon ring edge (exterior or hole)
    for ring in rings:
        for i in range(len(ring) - 1):
            seg_a = ring[i]
            seg_b = ring[i + 1]
            for edge_a, edge_b in box_edges:
                if _segments_intersect(edge_a, edge_b, seg_a, seg_b):
                    return True

    return False


def bbox_intersects_geometry(
    bbox: Tuple[float, float, float, float],
    polygons: Sequence[Sequence[Sequence[Tuple[float, float]]]],
) -> bool:
    """Return True if WGS84 bbox intersects any polygon in a Polygon/MultiPolygon list."""
    return any(_bbox_intersects_polygon(bbox, rings) for rings in polygons)


class ComplianceGuard:
    """Fail-closed geospatial compliance guard backed by a GeoJSON zones file and CSV log."""

    def __init__(
        self,
        zones_path: Path | str = "configs/restricted_zones.geojson",
        log_path: Path | str = "data/processed/compliance_log.csv",
        buffer_meters: float = 0.0,
    ) -> None:
        self.zones_path = resolve_path(zones_path)
        self.log_path = resolve_path(log_path)
        self.buffer_meters = buffer_meters

    def _append_log(self, result: ComplianceDecision) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        write_header = (not self.log_path.exists()) or (self.log_path.stat().st_size == 0)
        bounds = result.wgs84_bounds
        row = {
            "timestamp_utc": result.timestamp_utc,
            "input_id": result.input_id,
            "source_crs": result.source_crs or "",
            "wgs84_west": f"{bounds[0]:.6f}" if bounds is not None else "",
            "wgs84_south": f"{bounds[1]:.6f}" if bounds is not None else "",
            "wgs84_east": f"{bounds[2]:.6f}" if bounds is not None else "",
            "wgs84_north": f"{bounds[3]:.6f}" if bounds is not None else "",
            "buffer_meters": f"{result.buffer_meters:.2f}" if _is_finite_number(result.buffer_meters) else str(result.buffer_meters),
            "zones_file": result.zones_file,
            "zones_count": "" if result.zones_count is None else str(result.zones_count),
            "licence_acknowledged": str(result.licence_acknowledged),
            "decision": result.decision,
            "matched_zones": ";".join(result.matched_zones),
            "reason": result.reason,
        }
        with open(self.log_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=LOG_FIELDNAMES)
            if write_header:
                writer.writeheader()
            writer.writerow(row)

    def _fail_closed(
        self,
        *,
        decision: str,
        input_id: str,
        source_crs: Optional[str],
        wgs84_bounds: Optional[Tuple[float, float, float, float]],
        buffered_wgs84_bounds: Optional[Tuple[float, float, float, float]],
        buffer_meters: float,
        zones_count: Optional[int],
        zones_status: str,
        licence_acknowledged: bool,
        matched_zones: List[str],
        reason: str,
        include_permission_template: bool = False,
    ) -> ComplianceDecision:
        now = datetime.now(timezone.utc).isoformat()
        letter = None
        contact = None
        status_label = None
        if include_permission_template:
            status_label = LEGAL_PERMISSION_REQUIRED_TITLE
            letter = render_permission_letter(
                input_id=input_id,
                source_crs=source_crs,
                wgs84_bounds=wgs84_bounds,
                buffer_meters=buffer_meters if _is_finite_number(buffer_meters) else 0.0,
                matched_zones=matched_zones,
            )
            contact = CONTACT_ROUTE_PLACEHOLDER

        result = ComplianceDecision(
            decision=decision,
            allowed=False,
            input_id=input_id,
            source_crs=source_crs,
            wgs84_bounds=wgs84_bounds,
            buffered_wgs84_bounds=buffered_wgs84_bounds,
            buffer_meters=buffer_meters if _is_finite_number(buffer_meters) else -1.0,
            zones_file=str(self.zones_path),
            zones_count=zones_count,
            zones_status=zones_status,
            licence_acknowledged=licence_acknowledged,
            matched_zones=matched_zones,
            reason=reason,
            timestamp_utc=now,
            status_label=status_label,
            permission_letter=letter,
            contact_route=contact,
            disclaimer=EMPTY_ZONES_DISCLAIMER if zones_status == "no_verified_zones_configured" else "",
        )
        self._append_log(result)
        return result

    def check_bounds(
        self,
        bounds: Optional[Tuple[float, float, float, float]],
        crs: Optional[CRS | str] = "EPSG:4326",
        *,
        input_id: str = "unspecified_input",
        buffer_meters: Optional[float] = None,
        licence_acknowledged: bool = True,
        require_licence_acknowledgement: bool = True,
    ) -> ComplianceDecision:
        """Check geographic bounds in any CRS against configured WGS84 restricted zones.

        Fails closed on any missing/malformed zones file, missing/invalid CRS or
        bounds, negative/non-finite buffer, or unacknowledged data licence.
        """
        eff_buffer = self.buffer_meters if buffer_meters is None else buffer_meters
        crs_str = str(crs) if crs is not None else None

        # 1. Data-licence acknowledgement gate
        if require_licence_acknowledgement and not licence_acknowledged:
            return self._fail_closed(
                decision=DECISION_BLOCKED,
                input_id=input_id,
                source_crs=crs_str,
                wgs84_bounds=None,
                buffered_wgs84_bounds=None,
                buffer_meters=eff_buffer,
                zones_count=None,
                zones_status="not_evaluated_licence_unacknowledged",
                licence_acknowledged=False,
                matched_zones=[],
                reason=DATA_LICENCE_NOTICE,
                include_permission_template=False,
            )

        # 2. Validate buffer parameter (fail closed)
        if not _is_finite_number(eff_buffer) or eff_buffer < 0.0:
            return self._fail_closed(
                decision=DECISION_NEEDS_REVIEW,
                input_id=input_id,
                source_crs=crs_str,
                wgs84_bounds=None,
                buffered_wgs84_bounds=None,
                buffer_meters=eff_buffer,
                zones_count=None,
                zones_status="invalid_buffer",
                licence_acknowledged=licence_acknowledged,
                matched_zones=[],
                reason=f"Invalid buffer_meters ({eff_buffer!r}); must be finite and >= 0.",
            )

        # 3. Load and validate zones GeoJSON (fail closed if missing or malformed)
        try:
            zones = load_restricted_zones(self.zones_path)
        except Exception as exc:
            return self._fail_closed(
                decision=DECISION_NEEDS_REVIEW,
                input_id=input_id,
                source_crs=crs_str,
                wgs84_bounds=None,
                buffered_wgs84_bounds=None,
                buffer_meters=float(eff_buffer),
                zones_count=None,
                zones_status="zones_file_error",
                licence_acknowledged=licence_acknowledged,
                matched_zones=[],
                reason=f"Failed closed: restricted zones file error ({exc}).",
            )

        zones_status = "no_verified_zones_configured" if len(zones) == 0 else "configured_zones_loaded"

        # 4. Validate CRS and transform bounds to WGS84 (fail closed)
        if crs is None or (isinstance(crs, str) and not crs.strip()):
            return self._fail_closed(
                decision=DECISION_NEEDS_REVIEW,
                input_id=input_id,
                source_crs=None,
                wgs84_bounds=None,
                buffered_wgs84_bounds=None,
                buffer_meters=float(eff_buffer),
                zones_count=len(zones),
                zones_status=zones_status,
                licence_acknowledged=licence_acknowledged,
                matched_zones=[],
                reason="Failed closed: input raster/bounds has no CRS; cannot verify WGS84 extent.",
            )

        if bounds is None:
            return self._fail_closed(
                decision=DECISION_NEEDS_REVIEW,
                input_id=input_id,
                source_crs=crs_str,
                wgs84_bounds=None,
                buffered_wgs84_bounds=None,
                buffer_meters=float(eff_buffer),
                zones_count=len(zones),
                zones_status=zones_status,
                licence_acknowledged=licence_acknowledged,
                matched_zones=[],
                reason="Failed closed: input has no geographic bounds.",
            )

        try:
            src_crs = crs if isinstance(crs, CRS) else CRS.from_user_input(crs)
            if not isinstance(bounds, (tuple, list)) or len(bounds) != 4:
                raise ValueError(f"Expected 4-tuple bounds, got {bounds!r}")
            if not all(_is_finite_number(v) for v in bounds):
                raise ValueError(f"Bounds contain non-finite values: {bounds!r}")
            raw_left, raw_bottom, raw_right, raw_top = (float(v) for v in bounds)
            if raw_left >= raw_right or raw_bottom >= raw_top:
                raise ValueError(f"Degenerate or inverted source bounds: {bounds!r}")

            if src_crs == WGS84_CRS:
                wgs84_bounds = _validate_wgs84_bounds((raw_left, raw_bottom, raw_right, raw_top))
            else:
                reproj = transform_bounds(
                    src_crs,
                    WGS84_CRS,
                    raw_left,
                    raw_bottom,
                    raw_right,
                    raw_top,
                    densify_pts=21,
                )
                wgs84_bounds = _validate_wgs84_bounds(reproj)

            buffered_bounds = expand_wgs84_bounds(wgs84_bounds, float(eff_buffer))
        except Exception as exc:
            return self._fail_closed(
                decision=DECISION_NEEDS_REVIEW,
                input_id=input_id,
                source_crs=crs_str,
                wgs84_bounds=None,
                buffered_wgs84_bounds=None,
                buffer_meters=float(eff_buffer),
                zones_count=len(zones),
                zones_status=zones_status,
                licence_acknowledged=licence_acknowledged,
                matched_zones=[],
                reason=f"Failed closed: invalid CRS or bounds ({exc}).",
            )

        # 5. Intersect buffered WGS84 bounds against all configured zones
        matched: List[str] = []
        for zone in zones:
            if bbox_intersects_geometry(buffered_bounds, zone.polygons):
                label = zone.name if zone.name == zone.zone_id else f"{zone.zone_id} ({zone.name})"
                matched.append(label)

        if matched:
            return self._fail_closed(
                decision=DECISION_BLOCKED,
                input_id=input_id,
                source_crs=str(src_crs),
                wgs84_bounds=wgs84_bounds,
                buffered_wgs84_bounds=buffered_bounds,
                buffer_meters=float(eff_buffer),
                zones_count=len(zones),
                zones_status=zones_status,
                licence_acknowledged=licence_acknowledged,
                matched_zones=matched,
                reason=(
                    f"{LEGAL_PERMISSION_REQUIRED_TITLE}: imagery bounds intersect "
                    f"{len(matched)} configured restricted zone(s): {', '.join(matched)}. "
                    "All processing is blocked and no output image will be generated."
                ),
                include_permission_template=True,
            )

        # 6. No intersection with configured zones
        now = datetime.now(timezone.utc).isoformat()
        if len(zones) == 0:
            reason = (
                "No verified zones configured (restricted_zones.geojson has 0 features). "
                "NOTE: This does NOT mean the area is legally cleared."
            )
            disclaimer = EMPTY_ZONES_DISCLAIMER
        else:
            reason = (
                f"No intersection with {len(zones)} configured restricted zone(s) "
                f"(buffer={float(eff_buffer):.2f} m)."
            )
            disclaimer = ""

        result = ComplianceDecision(
            decision=DECISION_ALLOW,
            allowed=True,
            input_id=input_id,
            source_crs=str(src_crs),
            wgs84_bounds=wgs84_bounds,
            buffered_wgs84_bounds=buffered_bounds,
            buffer_meters=float(eff_buffer),
            zones_file=str(self.zones_path),
            zones_count=len(zones),
            zones_status=zones_status,
            licence_acknowledged=licence_acknowledged,
            matched_zones=[],
            reason=reason,
            timestamp_utc=now,
            disclaimer=disclaimer,
        )
        self._append_log(result)
        return result

    def check_geotiff(
        self,
        geotiff_path: Path | str,
        *,
        buffer_meters: Optional[float] = None,
        licence_acknowledged: bool = True,
        require_licence_acknowledgement: bool = True,
    ) -> ComplianceDecision:
        """Inspect a GeoTIFF file's CRS and bounds and evaluate against restricted zones."""
        path = Path(geotiff_path)
        input_id = str(path)
        eff_buffer = self.buffer_meters if buffer_meters is None else buffer_meters

        if not path.exists() or not path.is_file():
            return self._fail_closed(
                decision=DECISION_NEEDS_REVIEW,
                input_id=input_id,
                source_crs=None,
                wgs84_bounds=None,
                buffered_wgs84_bounds=None,
                buffer_meters=eff_buffer,
                zones_count=None,
                zones_status="input_file_missing",
                licence_acknowledged=licence_acknowledged,
                matched_zones=[],
                reason=f"Failed closed: GeoTIFF file not found: {path}",
            )

        try:
            with rasterio.open(path) as src:
                crs = src.crs
                bounds = (
                    (src.bounds.left, src.bounds.bottom, src.bounds.right, src.bounds.top)
                    if src.bounds is not None
                    else None
                )
        except Exception as exc:
            return self._fail_closed(
                decision=DECISION_NEEDS_REVIEW,
                input_id=input_id,
                source_crs=None,
                wgs84_bounds=None,
                buffered_wgs84_bounds=None,
                buffer_meters=eff_buffer,
                zones_count=None,
                zones_status="input_read_error",
                licence_acknowledged=licence_acknowledged,
                matched_zones=[],
                reason=f"Failed closed: unable to read GeoTIFF metadata ({exc}).",
            )

        return self.check_bounds(
            bounds=bounds,
            crs=crs,
            input_id=input_id,
            buffer_meters=eff_buffer,
            licence_acknowledged=licence_acknowledged,
            require_licence_acknowledgement=require_licence_acknowledgement,
        )
