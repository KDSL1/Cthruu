# C-THRU — SAR-Conditioned Deep Learning for Optical Satellite Cloud Removal

**Academic final-year B.Tech AI/ML project — not for sale.**

C-THRU removes clouds from optical satellite imagery by fusing Sentinel-1 Synthetic Aperture Radar (SAR: VV, VH) with cloudy Sentinel-2 optical imagery (false-colour bands **Green B3, Red B4, NIR B8**) using SAR-conditioned U-Net and pix2pix-style cGAN models, followed by an evidence-preserving fusion and MC Dropout uncertainty pipeline and a Streamlit web interface.

> **Important Scope Statement:**
> - **All current results are strictly on SEN12MS-CR (`ROIs2017_winter`, Sentinel-1 + 10 m Sentinel-2) — winter scenes only.**
> - **No real ISRO LISS-IV imagery is present in this repository, and no LISS-IV results are claimed.**
> - **Cloud-covered pixels filled by models are model-estimated, never optical observations.** Clear pixels outside the cloud mask are copied byte-identical unchanged.
> - **Any model stopped by `--max-minutes` must be reported as `"time-capped training, N epochs"`, never `"converged"`.**

---

## 1. Environment Setup (Windows, Local CPU + Google Colab GPU)

Local development runs on Windows (Python 3.13, CPU PyTorch); heavy GPU training runs on Google Colab with checkpoints saved directly to Google Drive.

```powershell
cd A:\CTHRU
python -m pip install -e .
```

Key verified local package versions: Python `3.13.12`, PyTorch `2.12.0+cpu`, `rasterio 1.5.0`, `pytest 9.1.1`, `streamlit`, `pandas 3.0.3`, `scipy 1.17.1`, `matplotlib 3.11.0`, `pyyaml 6.0.3`.

Run the Streamlit web application locally:
```powershell
streamlit run app.py
```

---

## 2. How to Reproduce Each Result

Every number reported in logs, tables, and the UI is traceable to an actual run and result file under `results/` (alongside `*_run_meta.json` recording UTC time, git commit, Python/PyTorch versions, and SHA-256 hashes of `configs/preprocess.yaml`, `data/splits.json`, and `data/manifest.csv`). `data/raw/` is strictly read-only.

### Phase 1: Dataset Audit & Geospatial Compliance Guard
```powershell
python src/cthru/data/audit.py
pytest tests/test_phase1_audit.py tests/test_phase1_compliance.py -v
```
- Audits `data/raw/sen12mscr` (15,680 `.tif` files; 4,144 matched triplets across 6 winter scenes `102, 104, 107, 108, 112, 116`; partial scene `116`; unpaired scenes `130, 135, 146, 21`) and writes `data/processed/data_manifest.json`.
- Verifies fail-closed compliance guard (`src/cthru/compliance/guard.py`) reading `configs/restricted_zones.geojson` (starts empty) and logging to `data/processed/compliance_log.csv`.

### Phase 2: Scene-Disjoint Splits & Preprocessing Verification
```powershell
python scripts/verify_splits.py
pytest tests/test_phase2_dataset_splits.py -v
```
- Proves zero scene leakage across splits in `data/splits.json`:
  - **Train:** 819 tiles across scenes `102, 104, 107, 116`
  - **Val:** 294 tiles on scene `108`
  - **Test (held-out):** 159 tiles on scene `112`
- Preprocessing config (`configs/preprocess.yaml`, v2.0): SAR clip `VV [-25.0, 0.0]` dB and `VH [-32.5, 0.0]` dB (justified by measured percentiles on real tiles; original source not verified locally), S2 reflectance `/10000.0` by integer dtype / explicit flag with NaN sanitization.

### Phase 3: Metrics & Baselines
```powershell
python scripts/build_colab_pack.py
python scripts/eval_baselines.py --pack-dir data/processed/colab_pack
```
- Writes `results/baselines.csv`, `results/baselines_per_tile.csv`, and `results/baselines_run_meta.json` with PSNR, SSIM (`DATA_RANGE = 1.0`), MAE, RMSE, 3-band SAM (Green/Red/NIR), cloud-coverage bins (`10-30`, `30-60`, `60-95` %), and skill score (`1 - MSE_model / MSE_train_mean`) with bootstrap 95% CIs.
- **Measured Baselines (real data from `results/baselines.csv`):**
  - **VAL (Scene 108, 294 tiles, cloud region):** Cloudy input `18.26 dB` PSNR / `0.5650` SSIM (`skill = -10.0624`); Train-mean constant `27.76 dB` PSNR / `0.7749` SSIM (`skill = 0.0000`); SAR-only ridge `27.72 dB` PSNR / `0.7681` SSIM (`skill = -0.0772`).
  - **TEST (Scene 112, 159 tiles, cloud region):** Cloudy input `19.15 dB` PSNR / `0.5670` SSIM (`skill = -13.2129`); Train-mean constant `27.87 dB` PSNR / `0.8226` SSIM (`skill = 0.0000`); SAR-only ridge `27.93 dB` PSNR / `0.8236` SSIM (`skill = +0.0135`).

### Phase 4 & Phase 5: SAR-Conditioned U-Net & cGAN (Google Colab or Cloud Academic Credits)
See step-by-step instructions in [docs/COLAB_STEPS.md](docs/COLAB_STEPS.md) (free Colab) or [docs/CLOUD_COMPUTE.md](docs/CLOUD_COMPUTE.md) (**Cloud Academic Credits — GCP / AWS / Azure / Kaggle 2×T4** with multi-GPU parallel matrix training, Spot-VM `SIGTERM` safety, no 40-minute time cap, and batch verification via `.\scripts\after_cloud.ps1`).

1. Run local preflight & build/verify upload archives:
   ```powershell
   python scripts/colab_preflight.py
   ```
2. Upload `data/processed/colab_pack.zip` and `data/processed/cthru_code.zip` to Google Drive `MyDrive/CTHRU/` and run [notebooks/colab_phase4.ipynb](notebooks/colab_phase4.ipynb) on a T4 GPU for:
   - `CONFIG = "unet_opt_mask"` (optical + mask, no SAR ablation)
   - `CONFIG = "unet_sar_opt_mask"` (full SAR + optical + mask U-Net)
   - `CONFIG = "cgan"` (`configs/cgan_sar_opt_mask.yaml`: U-Net generator + 70×70 PatchGAN discriminator)
   - Time cap `MAX_MINUTES = 40` (default) finishes the current epoch cleanly, validates, saves `best.pth`, and marks `stopped_by_time_cap: true` (`"time-capped training, N epochs"`).
3. Import & evaluate on **VAL only** after downloading each run folder:
   ```powershell
   .\scripts\after_colab.ps1 -RunDir "A:\CTHRU\scratch\colab_downloads\<run_id>"
   ```
4. Evaluate on **held-out TEST (Scene 112)** manually **once** after all model selection is complete:
   ```powershell
   python scripts/eval_unet.py --run-dir experiments/phase4_unet/<run_id> --split test --final-test --pack-dir data/processed/colab_pack
   ```

### Phase 6: Evidence-Preserving Fusion & MC Dropout Uncertainty
- Core module: `src/cthru/teaf/fusion.py` (clear pixels copied byte-identical; estimated pixels only inside cloud mask; high-uncertainty pixels marked `2 = insufficient_evidence` and left unfilled; GeoTIFF preserves CRS, transform, and provenance band).
- Calibrate threshold on **VAL only** and generate the uncertainty-vs-error calibration plot:
  ```powershell
  python scripts/eval_uncertainty.py --run-dir experiments/phase4_unet/<run_id> --pack-dir data/processed/colab_pack --save-config
  ```
- If a checkpoint has no active Dropout layers (`p == 0`), the tool honestly reports `"uncertainty unavailable"` instead of faking an uncertainty map.

### Phase 7: Report Tables (Strict File-Only Aggregation)
```powershell
python scripts/make_report_tables.py --split val
python scripts/make_report_tables.py --split test
```
- Reads ONLY verified, reportable files under `results/` (excludes legacy `results/metrics.json` and quicktest runs).
- Explicitly prints **`NOT COMPLETED`** for any missing run (`unet_opt_mask`, `unet_sar_opt_mask`, `cgan_sar_opt_mask`, `teaf_fusion_uncertainty`) — never fills in placeholder numbers.

---

## 3. Known Limitations

See [docs/DATA_LIMITATIONS.md](docs/DATA_LIMITATIONS.md) for the complete retention table and statistical analysis:
- **Winter scenes only (`ROIs2017_winter`):** All training, validation, and test tiles come from winter acquisitions. No claim is made about monsoon, summer, snow-free, or tropical generalization.
- **Small dataset & single-scene val/test splits:** Only 5 complete scenes plus 1 partial scene (1,272 filtered tiles retained out of 4,144 triplets, 30.7% retention). `val` is a single scene (Scene 108, 294 tiles) and `test` is a single scene (Scene 112, 159 tiles). Because tiles within a single scene are spatially correlated, tile-level bootstrap 95% CIs understate cross-scene uncertainty.
- **No LISS-IV data:** Evaluation is on 10 m Sentinel-2 false-colour bands (Green B3, Red B4, NIR B8) + Sentinel-1 SAR (VV/VH), not 5.8 m ISRO LISS-IV.
- **Heuristic cloud mask:** Cloud masks are derived from Sentinel-2 Band 10 cirrus + mean reflectance thresholds, not an operational pixel-level cloud classifier.
- **Legacy artifacts:** Pre-Phase-3 checkpoints and `results/metrics.json` are marked **LEGACY** (see `results/LEGACY_README.md`) and are excluded from all report tables and UI result pages.

---

## 4. Dataset Citation & Licence

C-THRU uses the real **SEN12MS-CR** dataset (`ROIs2017_winter` subset):
- **Citation:** P. Ebel, A. Meraner, M. Schmitt, and X. X. Zhu, *"Multisensor Data Fusion for Cloud Removal in Global and All-Season Sentinel-2 Imagery,"* IEEE Transactions on Geoscience and Remote Sensing (TGRS), 2020. DOI: [10.1109/TGRS.2020.3024744](https://doi.org/10.1109/TGRS.2020.3024744).
- **Dataset DOI:** `10.14459/2020mp1554803` (Technical University of Munich / DLR).
- **Licence:** Distributed under **Creative Commons Attribution 4.0 International (CC-BY 4.0)**; contains modified **Copernicus Sentinel-1 and Sentinel-2 data (2017)** subject to Copernicus Sentinel data terms and conditions (see `data/raw/sen12mscr/SupportingDocument.txt`).

---

## 5. Legal & Geospatial Compliance Notes

See [docs/COMPLIANCE.md](docs/COMPLIANCE.md) for full details:
- **India's 2021 DST Geospatial Guidelines:** There is no static negative list of prohibited areas; instead, sensitive attributes apply and specific premises may be restricted by their owning Ministry/Department. C-THRU therefore **never hard-codes restricted locations**.
- **Configurable Fail-Closed Guard:** `src/cthru/compliance/guard.py` compares every uploaded or staged image's WGS84 bounds against `configs/restricted_zones.geojson` (which starts **empty** and must only be populated by the operator from verified official sources/legal counsel).
  - An empty zones file means **"no verified zones configured"**, **NOT** "legally cleared".
  - Missing/malformed zones files or missing CRS/bounds fail **closed** (`NEEDS_REVIEW`).
  - Any intersection returns `BLOCKED`, blocks all processing, generates **no output image**, displays the **"Legal permission required"** screen with a user-fillable permission-request letter template and contact placeholders, and logs the check to `data/processed/compliance_log.csv`.
- **Data-Licence Acknowledgement:** Required before uploading custom GeoTIFFs in the UI.
- **Foreign (Non-Indian) Operator Notice:** Foreign entities or non-Indian operators may face resolution, accuracy, or access limits under India's 2021 DST geospatial guidelines; operators must confirm legal applicability with qualified counsel before any public deployment.
- **Secrets Hygiene:** API keys, `.env`, `.streamlit/secrets.toml`, local SQLite DBs (`*.db`), and `data/processed/compliance_log.csv` are excluded via `.gitignore` and never committed.

---

## 6. Running the Test Suite

```powershell
# Fast & integration suite (all non-slow tests)
pytest tests -m "not slow" -q

# Optional headless browser Playwright UI test (slow)
pytest tests/test_stage81_playwright.py -v
```
