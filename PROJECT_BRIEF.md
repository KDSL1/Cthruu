# C-THRU — Project Brief

> **Repository Root:** `A:\CTHRU`  
> **Project:** C-THRU — Cloud Removal for Optical Satellite Imagery Fused with Sentinel-1 SAR  
> **Document Basis:** Built strictly by inspecting repository source files, tests, `results/metrics.json`, `docs/DATA.md`, `configs/pairing.yaml`, `data/splits.json`, `site_config.toml`, and bundle manifests. Any item that could not be directly verified from the repository is explicitly marked **unverified**.

---

## 1. Hard Rules

1. **Real data only:** Never create, simulate, or invent satellite imagery, metrics, numbers, users, testimonials, telemetry, satellite names, coordinates, or results. Decorative 3D visuals (Home planet hero) must be explicitly captioned as illustrations (`"Illustration, not satellite data"`), and the 3D SAR relief view must be captioned `"SAR backscatter is used as relief for visualization only; it is not elevation."`.
2. **Test scene 112 isolation:** Never touch, load, train on, tune on, pack into the Colab bundle, or display test scene `112` (159 patches) in the web app, training, or validation scripts. Scene `112` may only be evaluated in an explicit final paper evaluation (`--final`, currently locked/disabled in `scripts/eval_ckpt.py` until explicitly authorized).
3. **No smoke-test numbers as accuracy:** Never present checkpoints trained for `< 10` epochs (e.g., `smoke_test`, `smoke2`, `portable_smoke`, `resume_test`) as final model accuracy. The UI displays explicit smoke-test warning banners and `"Pending: full training not finished"` notices when `epochs < 10`.
4. **Metrics provenance (no hand-typed metrics):** Every quantitative metric displayed on the site (`Achievements`, `Metrics`) must be read dynamically from `results/metrics.json`, which may only be written by `scripts/eval_ckpt.py --write-json` (including `checkpoint_sha256`, `git_hash`, `tile_count`, and `aggregation_method`). Never hand-edit `results/metrics.json` or hard-code metric values in app/page source.
5. **Database isolation in tests:** Automated tests must use temporary databases (`tmp_path`) and never modify `data/users.db` or `data/messages.db`. This is enforced automatically across every pytest session via the session-scoped SHA-256 fixture `assert_real_databases_untouched` in `tests/conftest.py`.
6. **Composite integrity guarantee:** Outside the cloud mask, reconstructed outputs must preserve calibrated optical input pixels verbatim (`composite = mask * pred + (1 - mask) * cloudy`) and preserve input GeoTIFF CRS and affine transforms.
7. **Sensor honesty:** All real data currently used is **10 m Sentinel-2** optical fused with **Sentinel-1 SAR** from SEN12MS-CR — not sub-5 m / 5.8 m ISRO LISS-IV.
8. **Hard rules ownership:** This brief's **HARD RULES** section may only be edited by the user.

---

## 1A. Model Selection Protocol

- **Selection metrics & split:** The winning model run is chosen strictly on the **validation split (Scene `108`, 294 tiles)** using **SSIM and SAM on the fixed cloud region (`0.015` cirrus mask)**, **averaged over random seeds**, and **never on PSNR alone** (winter scenes suffer from dark-surface PSNR inflation where constant train-mean predictions score high PSNR).
- **One-shot local final evaluation:** Test **Scene `112`** (159 patches) is evaluated **exactly once** with `--final` on the **local machine** after the winning model choice is locked in — never on Colab, because `cthru_colab_bundle.zip` excludes Scene `112`.

---

## 2. Data Specification

Verified from `docs/DATA.md`, `configs/pairing.yaml`, `data/splits.json`, `data/manifest.csv`, and `src/cthru/data/raster.py`:

- **Dataset:** A partial winter 2017 subset of **SEN12MS-CR** (`ROIs2017_winter`, not the official all-season benchmark split), CC-BY 4.0 license; contains modified Copernicus Sentinel-1 and Sentinel-2 data (2017). Dataset DOI: `10.14459/2020mp1554803`; Paper DOI: `10.1109/TGRS.2020.3024744`.
- **Important baseline note on Test Scene `112`:** Deterministic non-learned baselines (`cloudy_input_as_is`, `train_mean_constant`, `sar_ridge_regression`) were evaluated on both Val Scene `108` and Test Scene `112` in Phase 3 (`results/baselines.csv`). **Trained deep learning models have NEVER touched Test Scene `112`** and will touch it exactly once in Phase B via `--split test --final-test` after model selection on Val Scene `108`.
- **Patch dimensions:** Pre-cut co-registered `256 x 256` GeoTIFF tiles. Per-patch acquisition timestamps are not provided in the public release (tracked as `"not provided"`).
- **Scenes present across all 3 modalities (`s1`, `s2_cloudy`, `s2`):** `102`, `104`, `107`, `108`, `112`, `116` (Scene `116` is partial; incomplete scenes `21`, `130`, `135`, `146` missing cloudy modality are skipped).
- **Scene-level splits (zero geographic leakage):**

| Split | Scenes | Patch Count | Per-Scene Breakdown (`data/manifest.csv`) |
| :--- | :--- | ---: | :--- |
| **Train** | `102`, `104`, `107`, `116` | **819** | `102`: 407, `104`: 208, `107`: 82, `116`: 122 |
| **Val** | `108` | **294** | `108`: 294 |
| **Test (Held Out)** | `112` | **159** | `112`: 159 |
| **Total Kept** | 6 scenes | **1,272** | `data/manifest.csv` (1,272 rows) |

- **Sentinel-2 Optical (13-band GeoTIFF, 1-indexed in rasterio / 0-indexed in NumPy):**
  - Full 13-band layout: `B1` (0), `B2` (1), **`B3` Green (2)**, **`B4` Red (3)**, `B5` (4), `B6` (5), `B7` (6), **`B8` NIR (7)**, `B8A` (8), `B9` (9), **`B10` Cirrus (10)**, `B11` (11), `B12` (12).
  - Extracted model channels: `[Green (2), Red (3), NIR (7)]` (3 channels).
  - Scale factor: `s2_scale_factor = 10000.0` → `reflectance = clip(DN / 10000.0, 0.0, 1.0)` (applied when `nanmax > 5.0`).
- **Sentinel-1 SAR (2-band GeoTIFF, IW GRD, `float32` in dB):**
  - Band 1 (idx 0): `VV`; Band 2 (idx 1): `VH`.
  - Valid calibrated dB sanity range in `validate_sar_db`: `[-50.0, 10.0]` dB.
  - Normalization (`configs/pairing.yaml`): `sar_db_min = -25.0`, `sar_db_max = 0.0` → `(clip(dB, -25.0, 0.0) + 25.0) / 25.0` in `[0, 1]`.
- **6-channel Generator Input Tensor:** `[Green, Red, NIR, CloudMask, SAR_VV_norm, SAR_VH_norm]` (shape `(6, 256, 256)`).
- **Cloud Mask Rules (`src/cthru/data/raster.py` & `configs/pairing.yaml`):**
  - Valid pixels: `np.any(rgb_nir > 0.0001, axis=0)`.
  - Brightness criterion (`cloud_brightness_thresh = 0.20`): `(green > 0.20) & (red > 0.20) & (nir > 0.16)` (i.e. `brightness_thresh * 0.8` for NIR).
  - Cirrus criterion (`cloud_cirrus_thresh = 0.015` default; `0.030` also configured in `scripts/colab_run.sh`): `cirrus (B10) > cirrus_thresh` when 13 bands are present.
  - Combined raw mask: `(bright | cirrus_cloud) & valid_mask` (or `bright & valid_mask` if < 13 bands).
  - Edge/shadow buffer: 4-connected morphological dilation (`scipy.ndimage.binary_dilation`, `dilation_radius_px = 3` iterations), clipped back to `valid_mask`.
  - Pairing filters (`configs/pairing.yaml`): `min_cloud_pct = 10.0`, `max_cloud_pct = 95.0`, `target_max_cloud_pct = 5.0`.

---

## 3. State of Each Module

### A. Implemented & Tested Modules

| Module / Area | Key Files | Status | Verified Test Files |
| :--- | :--- | :--- | :--- |
| **Data Intake, Raster & Masking** | `src/cthru/data/raster.py`, `manifest.py`, `splits.py`, `dataset.py`, `scripts/build_manifest.py`, `inspect_masks.py`, `mask_quality.py`, `diagnostic.py` | Implemented | `tests/test_stage0_intake.py`, `tests/test_stage02_sen12mscr.py`, `tests/test_stage03_real_layout.py` |
| **Geospatial Alignment & Tiling** | `src/cthru/data/geospatial.py` (`read_geotiff`, `export_geotiff`, `align_and_resample`, `tile`, `untile` with Hann taper) | Implemented | `tests/test_stage1_geospatial.py` |
| **cGAN Model & Losses** | `src/cthru/models/unet.py`, `patchgan.py`, `perceptual.py`, `gan_model.py`, `scripts/train.py` | Implemented (smoke-tested up to 3 epochs; full 40-epoch runs not done) | `tests/test_stage3_cgan.py`, `tests/test_stage31_additions.py` |
| **Metrics & Evaluation** | `src/cthru/utils/metrics.py` (PSNR, SSIM, SAM, MSE on valid/cloud pixels), `scripts/eval_ckpt.py` (with `--write-json`), `scripts/eval_baselines.py` | Implemented; `results/metrics.json` generated for 3-epoch `smoke2/gen_only.pth` on 294 val tiles | `tests/test_stage3_cgan.py`, `tests/test_stage33_eval.py`, `tests/test_stage82_threejs.py` |
| **Inference Pipeline** | `src/cthru/models/inference.py`, `scripts/infer.py` | Implemented (single tile & 512x512 mosaic composite preserving CRS/transform & clear pixels) | `tests/test_stage31_additions.py`, `tests/test_stage4_infer.py` |
| **Colab Packing & Portability** | `scripts/pack_for_colab.py`, `scripts/colab_run.sh`, `scripts/portable_smoke_test.py`, `notebooks/colab_train.ipynb` | Implemented (bundle built 2026-11-24; excludes Scene 112) | `tests/test_stage34_pack_eval.py`, `tests/test_stage37_portability.py` *(slow)* |
| **Auth, Plans & SQLite DB** | `src/cthru/auth.py` (bcrypt, lockout after 5 failures, per-user temp storage, daily usage limits, demo plan switch) | Implemented | `tests/test_stage74_auth.py`, `tests/conftest.py` |
| **Multipage Streamlit UI** | `app.py`, `src/cthru/app_theme.py`, `paths.py`, `src/cthru/site_pages/{home,achievements,metrics,research,demo,try_model,contact,privacy,account}.py`, `src/cthru/web/{app_style.css,app_bundle.js}` | Implemented (note: partial Stage 8.2.4 routing/cursor edits exist in working tree and are not yet re-tested) | `tests/test_stage7_app.py`, `tests/test_stage73_multipage.py`, `tests/test_stage80_subprocess.py` |
| **Vendored Three.js 3D Scenes** | `src/cthru/web/three.min.js` (r160, MIT, 669,884 B, local only), `three.min.js.LICENSE.txt`, `src/cthru/web/three_scenes.py` (Planet Hero, SAR Relief, 3D Bars) | Implemented via `st.components.v1.html`; adaptive quality + Full/Lite/Off toggle | `tests/test_stage82_threejs.py`, `tests/test_stage81_playwright.py` *(slow)* |
| **Research Literature Table** | `scripts/build_papers_table.py`, `references/references.bib` (0 bytes), `data/papers_table.json` (`[]`) | Pipeline exists; 0 papers currently loaded (`Research` page shows `"Papers not loaded"`) | `tests/test_stage73_multipage.py` |

### B. Current Verified Smoke-Test Baseline (`results/metrics.json`, 2026-11-30)

Generated strictly by `scripts/eval_ckpt.py --write-json` on `experiments/smoke2/checkpoints/gen_only.pth` (SHA-256 `c64f0077b2b04ca776f7715b44ea6ac72e66656eeb7bfd24d9b5fa0f13776374`, 3 epochs, Val Scene `108`, `294` tiles, fixed `0.015` cirrus threshold, aggregation `mean_over_valid_tiles_ignoring_nan`):
- **Baseline Cloudy Unchanged:** Full PSNR `20.38 dB`, Full SSIM `0.6656`, Full MSE `0.01662` | Cloud PSNR `18.26 dB`, Cloud SSIM `0.5650`, Cloud SAM `0.2011`, Cloud MSE `0.02556`.
- **Baseline Train Target Mean:** Full PSNR `27.75 dB`, Full SSIM `0.7816`, Full MSE `0.00235` | Cloud PSNR `27.76 dB`, Cloud SSIM `0.7749`, Cloud SAM `0.2309`, Cloud MSE `0.00231`.
- **Smoke Model Composite (`gen_only.pth`, 3 epochs — NOT final accuracy):** Full PSNR `16.33 dB`, Full SSIM `0.3857`, Full MSE `0.02640` | Cloud PSNR `13.56 dB`, Cloud SSIM `0.1387`, Cloud SAM `0.3320`, Cloud MSE `0.04540`.

### C. Not Done Yet

- **Full GPU training on Colab / HPC** for the 3 Phase 4/5 runs (`unet_opt_mask`, `unet_sar_opt_mask`, `cgan_sar_opt_mask` across seeds `42, 137, 2026` with `--amp`).
- **Diffusion and physics-guided models** (explicitly deferred to **FUTURE WORK**; not built and removed from UI entitlements).
- **ISRO LISS-IV / North-East India evaluation** (explicitly deferred to **FUTURE WORK**; all current data is 10 m Sentinel-2 B3/B4/B8 + Sentinel-1 VV/VH from a winter 2017 subset of SEN12MS-CR).
- **Phase 6 MC Dropout uncertainty calibration (`--save-config`) & reliability report** on the winning trained Phase 4/5 checkpoint (VAL Scene `108` only).
- **GPU & AMP speed benchmark** (CPU speed & exact FLOPs/params are measured in `results/speed.csv`; GPU/AMP timings remain `"not measured"` until run on CUDA hardware in Phase B).
- **Final one-shot held-out test-scene (`112`) evaluation of trained models** (`--split test --final-test` — locked until Phase B after model selection on VAL Scene `108`).
- **Cloud-shadow validation:** Empirical darkening validation on VAL Scene `108` (`results/shadow_validation_val.json`) showed the heuristic shadow mask could **not** be validated (darkening precision `1.13%`, mean NIR shift `+0.02321`); drop `"Cloud-Shadow"` from the paper title unless solar geometry & SWIR/thermal data are added in future work.

---

## 4. How to Run

### Install (Local Environment)
```bash
pip install -r requirements.txt
pip install -e .
```
*(Python `>= 3.10` required per `pyproject.toml`; local environment pinned in `requirements.txt` and verified on Python 3.13.12 with `torch==2.12.0+cpu`, `streamlit==1.58.0`, `bcrypt==5.0.0`, `playwright==1.61.0`, `rasterio==1.5.0`, `pytest==9.1.1`.)*

> **Do not upgrade Streamlit:** Keep `streamlit==1.58.0` pinned. `st.components.v1.html` (used to execute the vendored Three.js 3D scenes and JS bundle) carries a deprecation notice with a removal date of `2026-06-01` — which has **already passed** relative to the current system date (`2026-12-03`). Upgrading Streamlit risks breaking `st.components.v1.html` and the multipage 3D/JS components.

### Tests
```bash
# Fast non-slow test suite (46 tests as of Stage 8.2.3)
python -m pytest -m "not slow" -v

# Slow Playwright browser end-to-end test
python -m pytest tests/test_stage81_playwright.py -v -s

# Slow portability smoke test
python -m pytest tests/test_stage37_portability.py -v
```

### Run the Web Application
```bash
streamlit run app.py --server.address localhost
```
Open `http://localhost:8501`.

### Training on Google Colab
- **Colab bundle state (`cthru_colab_bundle.zip`):** Built on `2026-11-24 10:32` (`2,654,170,510` bytes, `3,382` entries; excludes test Scene `112`).
  - Supports a **baseline training run (`0.015` cirrus threshold, seed `42`)** directly with its bundled code (`data/manifest.csv`, `data/splits.json`, `3,339` train+val GeoTIFFs for Scenes `102, 104, 107, 116, 108`, `src/cthru/{data,models,utils}`, `scripts/`, `configs/pairing.yaml`, `notebooks/colab_train.ipynb`, `pyproject.toml`, `requirements*.txt`, `README.md`, `CHECKSUMS.sha256`, `PACK_MANIFEST.txt`).
  - Runs that require **new CLI flags (`--mask_mode`, `--sar_off`)** or updated evaluation code (`eval_ckpt.py --write-json`) require a **code update zip** (or rebuilding the bundle) before launching on Colab.
- **Rebuild bundle (recommended after code updates):**
  ```bash
  python scripts/pack_for_colab.py
  ```
- **Colab commands (from `notebooks/colab_train.ipynb` and `scripts/colab_run.sh`):**
  ```bash
  unzip -q /content/drive/MyDrive/cthru_colab_bundle.zip -d /content/CTHRU
  cd /content/CTHRU
  pip install -q -e .
  chmod +x scripts/colab_run.sh

  # Optional 3-epoch timing verification
  bash scripts/colab_run.sh --timing

  # Full 40-epoch training across (0.015, 0.030) x seeds (42, 43) + val eval + Drive backup
  bash scripts/colab_run.sh
  ```
- **Single manual training run (`scripts/train.py`):**
  ```bash
  python scripts/train.py --model gan --cirrus_threshold 0.015 --epochs 40 --batch_size 16 --lr 0.0002 --seed 42 --out_dir experiments/cgan_cirrus_0.015_seed_42 --device cuda
  ```

### Evaluation & Inference
```bash
# Evaluate checkpoint on all 294 val tiles (Scene 108) and write verified results/metrics.json
python scripts/eval_ckpt.py --checkpoint experiments/smoke2/checkpoints/gen_only.pth --write-json

# Run single-tile GeoTIFF inference (composite preserves clear pixels & CRS/transform)
python scripts/infer.py --checkpoint experiments/smoke2/checkpoints/gen_only.pth \
    --cloudy_path <cloudy_s2.tif> --sar_path <sar_s1.tif> --out_path <output.tif> --composite
```

---

## 5. Known Issues & Decisions

1. **Colab bundle state (`cthru_colab_bundle.zip`):** Built on `2026-11-24 10:32` — supports a baseline run (`0.015` cirrus, seed `42`) with its bundled code, but predates later code updates (including `scripts/eval_ckpt.py --write-json`, the multipage Streamlit UI, auth, and Three.js components). Any runs requiring new flags (`mask_mode`, `sar_off`) require a code update zip before running on Colab.
2. **Removed fake accounts & `data/users_backup.db`:** 5 fake/test accounts were removed from `data/users.db` (emails intentionally not repeated here), leaving **1 remaining user** in `data/users.db`. `data/users_backup.db` still contains those 5 removed fake accounts (6 total rows); it **must stay git-ignored** (`.gitignore`) and **must be deleted before any submission**.
3. **Do not upgrade Streamlit (`streamlit==1.58.0` pinned):** `st.components.v1.html` has a deprecation removal date of `2026-06-01` (already passed as of `2026-12-03`), and Streamlit 1.58 also logs `use_container_width` deprecation notices in `demo.py`. Keep `streamlit==1.58.0` pinned alongside `bcrypt==5.0.0` and `playwright==1.61.0` in `requirements.txt`.
4. **Dark winter PSNR inflation:** Winter `ROIs2017_winter` tiles have low mean surface reflectance (`Train mean target ≈ [0.099, 0.089, 0.155]`), so the constant Train Target Mean baseline achieves `27.75 dB` PSNR and `0.7816` SSIM. All model comparisons must therefore follow the Model Selection Protocol (val SSIM & SAM on fixed cloud region, averaged over seeds, never PSNR alone).
5. **Smoke checkpoints only:** All four local experiment folders (`smoke_test`, `smoke2`, `resume_test`, `portable_smoke`) contain 1–3 epoch smoke checkpoints (`gen_only.pth` ~218 MB, `last.pth` ~686 MB); outputs are not meaningful for accuracy.
6. **Demo billing mode:** `site_config.toml` runs in simulated demo billing mode (`$0` / `$49 / month (Demo Simulated)`); no real payment collection or card storage exists.
7. **Software WebGL performance in headless Chromium:** Headless Chromium tests run on software SwiftShader (no hardware GPU), yielding ~8 FPS in Full mode and ~60 FPS in Off mode. Lite-mode optimization (targeting ≥2× Full FPS) is part of pending Stage 8.2.4.
8. **Git repository history & sandbox write restriction:** `.git` was initialized in `A:\CTHRU` on `2026-11-28` (`25c9956 Initial commit of CTHRU workspace`); granular per-stage git commit history prior to `2026-11-28` is **unverified** (absent from git log). Additionally, the terminal sandbox blocks writes to `.git/index.lock`, so post-`25c9956` changes remain uncommitted in the working tree.
9. **Stage 8.2.4 working-tree state:** Partial Stage 8.2.4 edits (default route `/` → Home, `/live-demo` → Live Demo, `.gitignore` additions, cursor/input CSS & JS updates) were applied to the working tree on `2026-12-03` immediately prior to Stage 8.3 and have not yet been finished or re-tested; Stages 8.3 and 8.3.1 made zero code/behaviour changes.
10. **Research references empty:** `references/references.bib` is empty (0 bytes) and `data/papers_table.json` is `[]`, so the Research page intentionally displays `"Papers not loaded"`.

---

## 6. Stage Log

*(Dates prior to `2026-11-28` are derived from file modification timestamps on disk because `.git` was initialized on `2026-11-28`; exact stage sign-off timestamps not backed by git commits are noted as **unverified** where applicable.)*

| Stage | Scope / Milestone | Date (Verified from Repo / Session) | Evidence in Repo |
| :--- | :--- | :--- | :--- |
| **Stage 0** | Real data intake & overlap/date validation | `2026-11-24` *(file mtime)* | `tests/test_stage0_intake.py`, `src/cthru/data/raster.py` |
| **Stage 0.2 / 0.3** | SEN12MS-CR winter layout, band indices, manifest & scene splits (`1,272` triplets, Scene 112 isolated) | `2026-11-24` *(file mtime)* | `docs/DATA.md`, `configs/pairing.yaml`, `tests/test_stage02_sen12mscr.py`, `tests/test_stage03_real_layout.py` |
| **Stage 1** | Geospatial read/export, SAR-to-optical alignment, Hann-tapered tile/untile | `2026-11-24` *(file mtime)* | `src/cthru/data/geospatial.py`, `tests/test_stage1_geospatial.py` |
| **Stage 3 / 3.1 / 3.2** | U-Net cGAN generator, PatchGAN discriminator, perceptual loss, generator-only export, mask/target analysis | `2026-11-24` *(file mtime)* | `src/cthru/models/*`, `scripts/train.py`, `scripts/stage32_analysis.py`, `tests/test_stage3_cgan.py`, `tests/test_stage31_additions.py` |
| **Stage 3.3 / 3.4 / 3.7** | Checkpoint evaluation (refuses test split), Colab bundle packer (excludes Scene 112), isolated portability test | `2026-11-24` *(file mtime)* | `scripts/eval_ckpt.py`, `scripts/pack_for_colab.py`, `cthru_colab_bundle.zip`, `tests/test_stage33_eval.py`, `tests/test_stage34_pack_eval.py`, `tests/test_stage37_portability.py` |
| **Stage 4** | End-to-end GeoTIFF inference & 512x512 mosaic composite preserving clear pixels & CRS | `2026-11-24` *(file mtime)* | `scripts/infer.py`, `src/cthru/models/inference.py`, `tests/test_stage4_infer.py` |
| **Stages 5–6** | *(No matching test/code artifacts found in repo)* | **unverified** | — |
| **Stage 7 / 7.2** | Initial Streamlit app, smoke-test banner, metric card color logic, `AppTest` workflow | `2026-11-26` *(file mtime)* | `tests/test_stage7_app.py`, `src/cthru/site_pages/demo.py` |
| **Stage 7.3** | Multipage site shell (Home, Achievements, Metrics, Research, Live Demo, Try the Model, Contact, Privacy, Account) | `2026-11-28` *(file mtime)* | `app.py`, `src/cthru/site_pages/*`, `tests/test_stage73_multipage.py` |
| **Stage 7.4** | Local SQLite auth (`bcrypt`, lockout, demo plans, daily usage, DB-isolation test fixture) | `2026-11-28` *(file mtime)* | `src/cthru/auth.py`, `tests/test_stage74_auth.py`, `tests/conftest.py` |
| **Stage 8.0 / 8.1** | Subprocess startup test, sticky glass header, custom cursor, command palette, Playwright screenshots | `2026-11-28` *(file mtime)* | `src/cthru/web/app_style.css`, `app_bundle.js`, `tests/test_stage80_subprocess.py`, `tests/test_stage81_playwright.py` |
| **Stage 8.2 / 8.2.1** | Locally vendored Three.js r160 3D scenes (Planet Hero, SAR Relief, 3D Bars), adaptive quality & Effects toggle, 16 viewport screenshots | `2026-11-28` | `src/cthru/web/three.min.js`, `three_scenes.py`, `tests/test_stage82_threejs.py` |
| **Stage 8.2.2** | Eval-only `metrics.json` provenance protocol *(referenced in 8.2.3 prompt; implemented in 8.2.3)* | **unverified** | Implemented in `scripts/eval_ckpt.py --write-json` on `2026-11-30` |
| **Stage 8.2.3** | Visual bug fixes A–E (iframe 3D mounting, `clean_html` de-indentation, canonical nav slugs, native glass containers & high-contrast inputs, `eval_ckpt.py --write-json` provenance; 46/46 fast tests + Playwright passed) | `2026-11-30` | `results/metrics.json`, `tests/test_stage81_playwright.py`, `tests/test_stage82_threejs.py` |
| **Stage 8.2.4** | Default route `/` → Home, `/live-demo` → Live Demo, extended Playwright checks, 2× Lite FPS, clean 15s shutdown, `.gitignore` audit | *In progress (paused at Stage 8.3)* | Partial working-tree edits on `2026-12-03` |
| **Stage 8.3** | `PROJECT_BRIEF.md` documentation (no code changes) | `2026-12-03` | `PROJECT_BRIEF.md` |
| **Stage 8.3.1** | Pin `streamlit==1.58.0`, `bcrypt==5.0.0`, `playwright==1.61.0`; add Model Selection Protocol, Hard Rules ownership, fake-account cleanup note, Do-Not-Upgrade Streamlit note, and Colab baseline/flag state | `2026-12-03` | `requirements.txt`, `PROJECT_BRIEF.md` |
| **Stage 9.0** | Add `--mask_mode {brightness_cirrus, brightness_only}` (supports 3-band optical) & `--sar_off` ablation flag across dataset/train/eval/infer/app; checkpoint metadata round-trip & mismatch refusal; update `scripts/colab_run.sh` to Runs A/B/C (40 epochs, resumable); real-data `brightness_only` mask stats on train & val | `2026-12-03` | `src/cthru/data/{raster,dataset}.py`, `src/cthru/models/inference.py`, `scripts/{train,eval_ckpt,infer}.py`, `scripts/colab_run.sh`, `src/cthru/site_pages/demo.py`, `tests/test_stage90_flags_metadata.py` |
| **Phases 1–8 (Refactored Pipeline)** | Dataset audit, fail-closed compliance guard, v2.0 preprocessing (`configs/preprocess.yaml`), Phase 3 baselines (`results/baselines.csv` on VAL 108 & TEST 112), Phase 4/5 U-Net & cGAN trainers + lossless Colab pack (`data/processed/colab_pack.zip`), Phase 6 TEAF fusion & MC Dropout uncertainty, UI cleanup | `2026-12-04` – `2026-12-09` | `src/cthru/compliance/guard.py`, `src/cthru/teaf/fusion.py`, `scripts/{train_unet,train_cgan,eval_unet,eval_uncertainty,eval_baselines,make_report_tables,colab_preflight}.py`, `results/baselines.csv` |
| **Phase A (Code, Compute & Paper Eval)** | A1 fixes (`load_train_target_mean`, single-process pytest cache/GC cleanup, `width="stretch"`, 3-band `brightness_only` upload, `contact.py` SQLite persistence, diffusion entitlement removed, `pyproject.toml` fixed); A2 bibliography (10 PDFs moved to `references/`, real `parse_pdf_file()`, 13 verified entries in `references.bib` & `papers_table.json`); A3 supercomputing (`--amp`/`--ddp`, `scripts/hpc/train_array.sbatch`, `docs/HPC.md`, batched MC Dropout + `--workers`, parallel scene-scale cosine-blended inference with byte-identical clear pixels, parallel bootstrap CIs, `scripts/benchmark_speed.py` -> `results/speed.csv`); A4 paper eval (`ERGAS`, per-band MAE, NDVI error, `<20`/`20-50`/`>50` cloud bins, VAL-calibrated hallucination `tau=0.1027`, Wilcoxon + paired bootstrap, unvalidated heuristic shadow report `results/shadow_validation_val.json`, DSen2-CR context table, `results/figures/*.png`); A5 cleanup (deleted `data/users_backup.db`, `debug.log`, `debug_link.py`, `code.zip`, `cthru_colab_bundle.zip`) and Colab preflight rebuilt | `2026-12-16` | `results/{speed.csv,paper_metrics_val.json,hallucination_tau_val.json,shadow_validation_val.json,dsen2cr_context.md,figures/*}`, `scripts/hpc/train_array.sbatch`, `docs/HPC.md`, `tests/test_phaseA_*.py` |
