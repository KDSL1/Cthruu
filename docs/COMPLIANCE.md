# C-THRU Geospatial Legal & Data-Licence Compliance Notes

> **Disclaimer:** This document is a technical engineering note, not legal advice. Before any public, commercial, or cross-border deployment, confirm legal applicability with your institution's legal office or qualified counsel.

---

## 1. India's 2021 Geospatial Guidelines Posture

- Under India's 2021 Department of Science & Technology (DST) geospatial guidelines, there is **no negative list of prohibited geographic areas**; instead, the guidelines define a **negative list of sensitive attributes**, and specific premises or areas may separately be restricted by their owning Ministry or Department.
- Because the project authors are not lawyers and official restrictions can change, C-THRU **never hard-codes or invents a list of restricted places**.
- Instead, C-THRU enforces a configurable, fail-closed compliance guard (`src/cthru/compliance/guard.py`) that reads `configs/restricted_zones.geojson`.

### Important Meaning of an Empty Zones File

- `configs/restricted_zones.geojson` ships **strictly empty** (`{"type": "FeatureCollection", "features": []}`).
- **An empty zones file means `"no verified zones configured"` — it does NOT mean `"legally cleared"`.**
- Populate `configs/restricted_zones.geojson` **only** using polygons verified from official notifications, data-provider terms, or your institution's legal advice. Each feature must be a valid WGS84 (`EPSG:4326`) `Polygon` or `MultiPolygon` in a GeoJSON `FeatureCollection`.

### Foreign (Non-Indian) Operator Applicability Notice

- Under India's 2021 geospatial guidelines, **foreign (non-Indian) entities or operators may face spatial resolution, accuracy, or access restrictions on geospatial data**.
- You must confirm applicability before any public deployment or external hosting.

---

## 2. Fail-Closed Compliance Guard Behaviour

The compliance guard (`src/cthru/compliance/guard.py`) checks every uploaded or downloaded raster before processing:

1. **Data-Licence Acknowledgement Gate:** Blocks processing unless the operator has acknowledged the dataset's licence and citation terms.
2. **Fail-Closed Validation:** Returns `NEEDS_REVIEW` (blocking; never `ALLOW`) if:
   - `configs/restricted_zones.geojson` is missing, unreadable, invalid JSON, not a `FeatureCollection`, or contains malformed geometries / out-of-range coordinates.
   - The input GeoTIFF is missing/unreadable, lacks a CRS, has missing/degenerate/non-finite bounds, or cannot be transformed to `EPSG:4326` (WGS84).
   - The configured safety buffer (`buffer_meters`, default `0.0`) is negative or non-finite.
3. **Exact WGS84 Intersection:** Transforms raster bounds to WGS84, optionally expands them outward by `buffer_meters`, and tests exact intersection against every configured `Polygon` / `MultiPolygon` (covering containment, holes, partial overlap, edge crossing, and boundary contact).
4. **Blocking & Permission Request:** If bounds intersect any configured zone:
   - Decision is `BLOCKED` and **no output image is generated**.
   - Returns the **"Legal permission required"** payload with a permission-request letter template and contact route containing explicit `[TO BE FILLED BY USER]` placeholders (no invented agency names, emails, phone numbers, or URLs).
5. **Audit Trail:** Every check (whether `ALLOW`, `BLOCKED`, or `NEEDS_REVIEW`) is appended to `data/processed/compliance_log.csv` with UTC timestamp, input identifier, CRS, WGS84 bounds, buffer, zones file, licence acknowledgement flag, decision, matched zones, and reason. `data/processed/compliance_log.csv` is excluded from version control in `.gitignore`.

---

## 3. Dataset Licence & Citation (SEN12MS-CR)

The following licence and citation details are recorded verbatim from the official `SupportingDocument.txt` distributed with the SEN12MS-CR dataset (`data/raw/sen12mscr/SupportingDocument.txt`):

- **Dataset name:** `SEN12MS-CR`
- **Year of publication:** `2020`
- **Author:** `Ebel, Patrick; Meraner, Andrea; Schmitt, Michael; Zhu, Xiaoxiang`
- **License:**
  - `CC-BY`
  - `The dataset contains Copernicus data (2017). Terms and conditions apply: https://scihub.copernicus.eu/twiki/pub/SciHubWebPortal/TermsConditions/TC_Sentinel_Data_31072014.pdf`
- **Associated publication (required citation):**
  - `P. Ebel, A. Meraner, M. Schmitt and X. X. Zhu, "Multisensor Data Fusion for Cloud Removal in Global and All-Season Sentinel-2 Imagery," in IEEE Transactions on Geoscience and Remote Sensing, doi: 10.1109/TGRS.2020.3024744.`
- **Official links:**
  - Dataset: `https://mediatum.ub.tum.de/1554803`
  - Paper: `https://doi.org/10.1109/TGRS.2020.3024744`

> **Current data scope:** Until real ISRO LISS-IV files are present on disk, all C-THRU experiments, metrics, and UI outputs refer strictly to the partial winter subset (`ROIs2017_winter`) of **SEN12MS-CR (Sentinel-1 / Sentinel-2)**.
