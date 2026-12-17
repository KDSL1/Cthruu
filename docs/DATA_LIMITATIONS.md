# C-THRU Dataset Scope, Selection Criteria & Statistical Limitations

This document records the exact empirical boundaries, filtering thresholds, cloud-mask caveats, band choices, and statistical limits of the real dataset on disk (`A:\CTHRU\data\raw\sen12mscr`) so that all experiments, charts, reports, and UI claims remain strictly calibrated and never overstate generalization.

---

## 1. Exact Real Dataset Inventory & Retention Table

From the Phase 1 read-only audit (`data/processed/data_manifest.json`) and Phase 2 split verification (`scripts/verify_splits.py`):

- **Dataset source:** Partial winter subset (`ROIs2017_winter`) of **SEN12MS-CR** (Sentinel-1 GRD IW dual-pol VV/VH + Sentinel-2 L1C 13-band cloudy and cloud-free optical, $256 \times 256$ px patches at $10\text{ m}$ GSD).
- **Raw files on disk:** 6,593 radar (`s1`), 4,144 cloudy optical (`s2_cloudy`), 4,943 cloud-free optical (`s2`) `.tif` patches across 10 extracted scenes.
  - **5 complete scenes** (all 3 modalities, equal patch counts): `102` (719), `104` (508), `107` (775), `108` (783), `112` (829).
  - **1 partial common scene:** `116` (`s1`=777, `s2`=777, `s2_cloudy`=530 → 530 matched triplets).
  - **4 incomplete scenes (excluded from pairing):** `21`, `130` (`s1`=780, `s2`=552, `s2_cloudy`=0), `135`, `146`.
  - **Total matched complete triplets:** 4,144.

### Per-Scene Retention Table (`data/manifest.csv` & `data/splits.json`)

| Split | Scene | Matched Triplets | Kept in `manifest.csv` | Dropped | Retention Rate |
|---|---|---:|---:|---:|---:|
| **Train** | `102` | 719 | 407 | 312 | 56.6% |
| **Train** | `104` | 508 | 208 | 300 | 40.9% |
| **Train** | `107` | 775 | 82 | 693 | 10.6% |
| **Train** | `116` *(partial)* | 530 | 122 | 408 | 23.0% |
| **Train Subtotal** | **4 scenes** | **2,532** | **819** | **1,713** | **32.3%** |
| **Val** | `108` *(single scene)* | 783 | 294 | 489 | 37.5% |
| **Test** | `112` *(single scene)* | 829 | 159 | 670 | 19.2% |
| **Total** | **6 scenes** | **4,144** | **1,272** | **2,872** | **30.7%** |

---

## 2. Selection Filter Thresholds & Heuristic Cloud Mask Caveats

### Selection Filter Thresholds (`configs/pairing.yaml`)
A matched `(scene_id, patch_id)` triplet is retained in `data/manifest.csv` only if all of the following hold:
1. **Non-identical optical check:** `mean(|s2_cloudy - s2_clear|) > 0.0` (guards against loader mismatch; measured range in kept manifest: `135.73`–`3690.96` DN).
2. **Cloudy optical coverage bounds:** `10.0% <= cloudy_cloud_pct <= 95.0%` (measured in kept manifest: `10.10%`–`94.98%`, mean `58.71%`).
3. **Clear-target cloud ceiling:** `clear_cloud_pct <= 5.0%` (measured in kept manifest: `0.00%`–`4.99%`, mean `1.00%`).
4. **Calibrated SAR dB range check:** Both VV and VH within `[-50.0, 10.0]` dB (`validate_sar_db`).
5. **No `max_tiles` cap:** All passing tiles in each split's assigned scenes are kept.

### Heuristic Nature of the Cloud Mask (`configs/preprocess.yaml`)
The binary cloud mask (`extract_s2_bands_and_mask` in `src/cthru/data/raster.py`) is a **rule-based heuristic detector**, **not** a learned cloud-probability model (such as `s2cloudless`) and **not** a human-annotated ground-truth cloud mask:
- **Rule:** A valid pixel is flagged as cloud if:
  - `(Green > 0.20 AND Red > 0.20 AND NIR > 0.16)` (brightness rule), **OR**
  - `(B10_Cirrus > 0.015)` (when `mask_mode="brightness_cirrus"` on 13-band Sentinel-2),
  - followed by 4-connected morphological binary dilation with `dilation_radius_px = 3` iterations to buffer cloud edges and adjacent shadows.
- **Known failure modes:**
  - Bright winter surfaces (snow, ice, bright concrete roofs, specular water) can be **falsely flagged as clouds**.
  - Optically thin low-altitude haze without strong B10 cirrus signature, and dark cloud shadows beyond the 3-pixel dilation buffer, can be **missed**.
  - Because `clear_cloud_pct` uses the same heuristic detector, retention varies sharply across scenes (`10.6%` in Scene `107` vs `56.6%` in Scene `102`) depending on snow/bright terrain prevalence.
  - Because all cloud-region metrics in Phases 3–7 are evaluated over this mask, metrics measure reconstruction over **heuristic-detected cloud pixels**, not ground-truth physical cloud footprints.

---

## 3. Spectral Band Choice & SAR Normalization Basis

- **Bands modelled:** Sentinel-2 **B3 (Green)**, **B4 (Red)**, and **B8 (NIR)** (0-indexed `[2, 3, 7]` in the 13-band SEN12MS-CR GeoTIFF).
- **False colour, not true colour:** This 3-band combination is standard vegetation false colour (matching the 3-band spectral layout of ISRO LISS-IV for future Phase 9 readiness). It **excludes** Sentinel-2 Blue (`B2`), Red-Edge (`B5`–`B7`, `B8A`), and SWIR (`B11`, `B12`).
- **Implication for Spectral Angle Mapper (SAM):** All reported SAM values are computed over **3 bands `[Green, Red, NIR]`** in radians, not over all 13 Sentinel-2 bands. They are therefore **not directly comparable** to 13-band SAM figures in the SEN12MS-CR literature.
- **Sentinel-1 SAR clipping bounds (`configs/preprocess.yaml`):** VV `[-25.0, 0.0]` dB and VH `[-32.5, 0.0]` dB are **justified by measured percentiles on real tiles; original source not verified locally** (measured on 120 sampled real `ROIs2017_winter` tiles: VV `p01 = -22.23 dB`, `0.26% < -25.0 dB`; VH `p01 = -29.34 dB`, `0.17% < -32.5 dB` vs `6.15% < -25.0 dB`).

---

## 4. Geographic & Seasonal Concentration (Measured from GeoTIFF Bounds)

All 6 usable scenes are **Northern Hemisphere mid-latitude winter acquisitions** spanning $37.3^\circ\text{N}$ to $52.4^\circ\text{N}$:

| Scene | Split | CRS | Measured WGS84 Bounds `(W, S, E, N)` | Approx. Center | Kept / Matched Tiles |
|---|---|---|---|---|---|
| `102` | Train | `EPSG:32630` | `(-0.1144, 52.0856, 0.4676, 52.4448)` | `52.265°N, 0.177°E` | 407 / 719 (56.6%) |
| `104` | Train | `EPSG:32615` | `(-90.4194, 38.7164, -89.9680, 38.9635)` | `38.840°N, 90.194°W` | 208 / 508 (40.9%) |
| `107` | Train | `EPSG:32649` | `(110.9600, 37.3102, 111.3952, 37.6455)` | `37.478°N, 111.178°E` | 82 / 775 (10.6%) |
| `116` | Train | `EPSG:32618` | `(-77.0638, 40.1044, -76.6209, 40.4300)` | `40.267°N, 76.842°W` | 122 / 530 (23.0%) |
| `108` | **Val** | `EPSG:32635` | `(28.8855, 40.9018, 29.3378, 41.2441)` | `41.073°N, 29.112°E` | 294 / 783 (37.5%) |
| `112` | **Test** | `EPSG:32631` | `(5.5157, 50.7222, 6.0812, 51.0811)` | `50.902°N, 5.798°E` | 159 / 829 (19.2%) |

Key coverage gaps:
- **Zero Indian scenes** and zero tropical, monsoon, arid-desert, equatorial-rainforest, or Southern Hemisphere regions.
- **Winter only (`ROIs2017_winter`):** No spring, summer, or autumn phenology, no high-sun-angle reflectance regimes, and no monsoon convective cloud systems.
- **No acquisition timestamps:** SEN12MS-CR does not distribute per-patch acquisition dates, so temporal gaps between cloudy optical, cloud-free optical, and SAR captures cannot be controlled for land-surface change.

---

## 5. Statistical Limits: What Test-Set Results CAN and CANNOT Support

### What Test-Set Numbers **CAN** Support
1. **Controlled, leak-free relative comparisons** between baselines and candidate models (cloudy-unchanged, train-mean, SAR regression, U-Net, U-Net+SAR, cGAN, evidence-preserving fusion) evaluated on the exact same held-out patches (`Scene 112`, 159 tiles) with identical preprocessing (`configs/preprocess.yaml`) and masks.
2. **Diagnostic ablation evidence** on this subset (for example, measuring whether adding SAR channels or uncertainty gating reduces cloud-region error on Scene `112`).
3. **Engineering & pipeline verification** (spatial georeferencing preservation, clear-pixel byte-identity in fusion, and uncertainty-vs-error calibration on held-out winter tiles).

### What Test-Set Numbers **CANNOT** Support
1. **Broad geographic or all-season generalization:** With **only 1 validation scene (`Scene 108`)** and **1 test scene (`Scene 112`)**, the effective scene-level sample size is $N_{\text{val\_scenes}} = 1$ and $N_{\text{test\_scenes}} = 1$. The 159 test patches lie inside a single $\sim 40 \times 40\text{ km}$ winter footprint and are spatially correlated (sharing land cover, solar geometry, and atmospheric conditions); they are **not** 159 independent global samples.
2. **Unbiased confidence intervals:** Any tile-level bootstrap 95% CI reported over `val` (294 tiles) or `test` (159 tiles) reflects within-scene tile variability only and **understates true cross-scene generalization uncertainty** because all tiles in the split belong to one correlated scene.
3. **Claims on extreme cloud regimes:** Filtering to `10%–95%` cloudy pixels and `<= 5%` clear-target cloud pixels excludes thin/sparse haze (`< 10%`) and fully overcast patches (`> 95%`).
4. **Claims on ISRO LISS-IV imagery:** All results are on **Sentinel-2 ($10\text{ m}$, Green/Red/NIR subset + B10 cirrus) paired with Sentinel-1 SAR**, not ISRO LISS-IV ($5.8\text{ m}$ GSD, different spectral response functions, no B10 cirrus band). No LISS-IV claims may be made until real LISS-IV imagery is obtained and evaluated.
5. **Absolute PSNR comparisons against multi-season papers:** Winter mid-latitude reflectance is dark (measured median clear DN $\approx 1105 / 10000 = 0.11$), which compresses squared error and inflates PSNR relative to brighter seasons; model scores must always be interpreted alongside baselines computed on the exact same pixels.
