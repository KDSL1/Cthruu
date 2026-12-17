# C-THRU: Real Satellite Data Intake & SEN12MS-CR Dataset Guide

## 1. Absolute Real-Data Rule
Only real satellite data is accepted. Synthetic data, procedural noise, or simulated rasters are strictly prohibited across the entire project.

---

## 2. Real-Data Source: SEN12MS-CR
For training and benchmarking, C-THRU utilizes the real multi-sensor **SEN12MS-CR** dataset:
- **Title:** SEN12MS-CR: A Multi-Modal and Multi-Temporal Dataset for Cloud Removal via Sensor Fusion
- **Authors:** Patrick Ebel, Andrea Meraner, Michael Schmitt, Xiao Xiang Zhu (Technical University of Munich / DLR)
- **Dataset DOI:** `10.14459/2020mp1554803`
- **Paper DOI:** `10.1109/TGRS.2020.3024744` (*IEEE Transactions on Geoscience and Remote Sensing*, 2020)
- **License & Terms:**
  - Open Access under Creative Commons Attribution (CC-BY 4.0).
  - Subject to official **Copernicus Sentinel data terms and conditions** (see dataset `SupportingDocument.txt`).
- **Data Subset Used:** Real Winter-only partial subset (`ROIs2017_winter`).

---

## 3. Sensors, Bands, & Scale Factors

### A. Sentinel-2 (Optical)
- **Native Spatial Resolution:** $10\text{ m}$ (B2, B3, B4, B8); $20\text{ m}$ (B5, B6, B7, B8A, B11, B12); $60\text{ m}$ (B1, B9, B10).
- **13-Band Layout (1-indexed in rasterio):**
  - Band 1: B1 (Coastal aerosol)
  - Band 2: B2 (Blue)
  - **Band 3: B3 (Green)** $\rightarrow$ 0-indexed: `2` (extracted for C-THRU)
  - **Band 4: B4 (Red)** $\rightarrow$ 0-indexed: `3` (extracted for C-THRU)
  - Band 5: B5 (Vegetation Red Edge 1)
  - Band 6: B6 (Vegetation Red Edge 2)
  - Band 7: B7 (Vegetation Red Edge 3)
  - **Band 8: B8 (NIR)** $\rightarrow$ 0-indexed: `7` (extracted for C-THRU)
  - Band 9: B8A (Narrow NIR)
  - Band 10: B9 (Water vapour)
  - **Band 11: B10 (Cirrus)** $\rightarrow$ 0-indexed: `10` (used for cirrus cloud detection)
  - Band 12: B11 (SWIR 1)
  - Band 13: B12 (SWIR 2)
- **Reflectance Scale Factor:** $10000.0$
  $$\text{Reflectance} = \text{clip}\left(\frac{\text{DN}}{10000.0}, 0.0, 1.0\right)$$
  Verified on real files: Raw DN values are `uint16` in $[0, \sim 4000]$, scaling by $/10000$ yields standard top-of-atmosphere reflectance $[0, 1]$.

### B. Sentinel-1 (Synthetic Aperture Radar - SAR)
- **Product:** Level-1 GRD, IW mode, dual-polarization ($\text{VV} + \text{VH}$).
- **Bands (1-indexed):**
  - Band 1: $\text{VV}$
  - Band 2: $\text{VH}$
- **Value Scale:** Calibrated radar backscatter in decibels ($\text{dB}$, `float32`).
- **Normalization (`configs/preprocess.yaml`, v2.0):**
  - **VV:** $\text{clip}(\text{dB}, -25.0, 0.0) \rightarrow [0, 1]$
  - **VH:** $\text{clip}(\text{dB}, -32.5, 0.0) \rightarrow [0, 1]$
  - **Justification:** Per-channel SAR clip bounds are **justified by measured percentiles on real tiles; original source not verified locally** (measured across 120 sampled real `ROIs2017_winter` tiles: VV `p01 = -22.23 dB`, `0.26% < -25.0 dB`; VH `p01 = -29.34 dB`, `0.17% < -32.5 dB` vs `6.15% < -25.0 dB`).

---

## 4. Deviations from Original LISS-IV Specification
- **Spatial Resolution:** Sentinel-2 optical bands are $10\text{ m}$ (vs. ISRO LISS-IV at $5.8\text{ m}$).
- **Pre-cut Tiles:** SEN12MS-CR provides co-registered $256 \times 256$ pixel patches.
- **Acquisition Dates:** Per-patch acquisition timestamps are not provided with this public dataset release; date and day-gap fields are explicitly tracked as `"not provided"`.

---

## 5. Verified Real Directory Structure under `data/raw/sen12mscr/`

```
data/raw/sen12mscr/
├── ROIs2017_winter_s1/
│   └── s1_<scene>/
│       └── ROIs2017_winter_s1_<scene>_p<patch>.tif          (2 bands: VV, VH in dB)
├── ROIs2017_winter_s2_cloudy/
│   └── s2_cloudy_<scene>/
│       └── ROIs2017_winter_s2_cloudy_<scene>_p<patch>.tif   (13 bands)
└── ROIs2017_winter_s2/
    └── s2_<scene>/
        └── ROIs2017_winter_s2_<scene>_p<patch>.tif          (13 bands, clear target)
```

### Scene Status:
- **Common Scenes (present in all three):** `102`, `104`, `107`, `108`, `112`, `116` (Scene `116` is partial).
- **Incomplete Scenes (skipped):** `130`, `135`, `146`, `21` (missing cloudy modality).
- **Scene-based Splits (Zero Leakage):**
  - **Train:** Scenes `102`, `104`, `107`, `116`
  - **Validation:** Scene `108`
  - **Test:** Scene `112`
