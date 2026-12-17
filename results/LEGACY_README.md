# LEGACY Artifacts Notice (Pre-Phase 3 Preprocessing)

**Status:** All pre-Phase-3 checkpoints, smoke-test experiment folders, and `results/metrics.json` listed below are **LEGACY** artifacts. They are preserved on disk for historical auditability and existing stage-test compatibility, and are **NOT** deleted or edited.

**They MUST NOT be reported as experimental results in the paper, README, or Streamlit web app** (UI gating / removal of legacy display is scheduled for Phase 8).

---

## Why These Artifacts Are LEGACY

1. **Superseded SAR preprocessing (`legacy_v1`):**
   - Trained/evaluated with single-bound SAR clipping `[-25.0, 0.0]` dB applied identically to both VV and VH, which saturated **6.15%** of real Sentinel-1 VH pixels to `0.0`.
   - Superseded in Phase 3 (`configs/preprocess.yaml`, `preprocess_version: "2.0"`) by per-channel clipping **VV `[-25.0, 0.0]` dB** and **VH `[-32.5, 0.0]` dB** (0.17% VH clipped) plus dtype-based Sentinel-2 reflectance scaling and NaN/Inf sanitization.
2. **Smoke runs only (1–3 epochs, not trained models):**
   - None of these checkpoints were trained to convergence or evaluated on the held-out test split (Scene `112`).

---

## Inventory of LEGACY Artifacts

| Path | Category | Basis / Notes |
|---|---|---|
| `results/metrics.json` | LEGACY evaluation JSON | Produced `2026-11-30 16:24:51 UTC` from 3-epoch `experiments/smoke2/checkpoints/gen_only.pth` on `val` Scene `108` under `legacy_v1` preprocessing. |
| `experiments/smoke_test/` (`train_log.csv`, `checkpoints/*.pth`, `samples/*.png`) | LEGACY smoke run | 2-epoch cGAN smoke run (`2026-11-23/24`) under `legacy_v1` preprocessing. |
| `experiments/smoke2/` (`train_log.csv`, `checkpoints/*.pth`, `samples/*.png`) | LEGACY smoke run | 3-epoch cGAN smoke run (`2026-11-24`) under `legacy_v1` preprocessing. |
| `experiments/resume_test/` (`train_log.csv`, `checkpoints/*.pth`, `samples/*.png`) | LEGACY smoke run | 3-epoch resume verification run (`2026-11-24`) under `legacy_v1` preprocessing. |
| `experiments/portable_smoke/` (`train_log.csv`, `checkpoints/*.pth`, `samples/*.png`) | LEGACY smoke run | 1-epoch portability check (`max_train_tiles=8`, `2026-11-24`) under `legacy_v1` preprocessing. |

---

## Current Reportable Results (Phase 3+, `preprocess_version: "2.0"`)

All reportable results from Phase 3 onward are accompanied by `run_meta.json` recording `preprocess_config_sha256`, `splits_sha256`, `manifest_sha256`, `git_commit`, and runtime versions:
- `results/baselines.csv` & `results/baselines_per_tile.csv` (+ `results/run_meta.json`)
