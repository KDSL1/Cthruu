# C-THRU Kaggle Training Guide (2xT4, Resumable After Shutdown)

This folder provides the Kaggle-first training workflow for C-THRU on **Kaggle 2x NVIDIA T4 GPUs** (up to 30 GPU hours/week, 9–12 hour continuous sessions).

> **Hard Rules Enforced Automatically:**
> - **Real data only:** Uses the verified lossless SEN12MS-CR (`ROIs2017_winter`) pack (`colab_pack.zip`, 1,275 SHA-256 verified files).
> - **Scene 112 (test) stays locked:** Kaggle runs train on `train` (819 tiles) and select checkpoints on `val` (294 tiles, Scene 108) only. `--final-test` is never called on Kaggle.
> - **No `MAX_MINUTES=40` premature cap:** Unlike the Colab quick-cap default, the Kaggle notebook defaults to `MAX_MINUTES = None` so 80-epoch runs converge (or trigger early stopping cleanly).

---

## 1. Prepare Upload Archives Locally (Windows)

From `A:\CTHRU`, run preflight to verify `colab_pack.zip` and refresh `cthru_code.zip` with the latest code:

```powershell
cd A:\CTHRU
python scripts/colab_preflight.py
```

Confirm the output ends with `OVERALL PREFLIGHT RESULT: PASS` and note the two files under `A:\CTHRU\data\processed\`:
- `data/processed/colab_pack.zip` (~1.22 GB — verified `train` + `val` + `test` lossless tiles + `pack_manifest.json`)
- `data/processed/cthru_code.zip` (~420 KB — `src/`, `scripts/`, `configs/`, `pyproject.toml`, `README.md`)

---

## 2. Upload as a Private Kaggle Dataset

### Option A — Kaggle Web UI (Recommended)
1. Sign in to [kaggle.com](https://www.kaggle.com) and go to **Datasets** -> **+ New Dataset**.
2. Name the dataset **`cthru-pack`** (slug becomes `/kaggle/input/cthru-pack`) and set visibility to **Private**.
3. Drag and drop both files:
   - `A:\CTHRU\data\processed\colab_pack.zip`
   - `A:\CTHRU\data\processed\cthru_code.zip`
   *(Tip: Kaggle sometimes auto-extracts uploaded `.zip` files into subfolders. The notebook supports both raw `.zip` archives and Kaggle-extracted directories automatically.)*
4. Click **Create** and wait for dataset processing to complete.

### Option B — Kaggle CLI (from PowerShell)
```powershell
pip install kaggle
# Place your kaggle.json token in %USERPROFILE%\.kaggle\kaggle.json
mkdir scratch\kaggle_upload -Force
Copy-Item data\processed\colab_pack.zip scratch\kaggle_upload\
Copy-Item data\processed\cthru_code.zip scratch\kaggle_upload\
kaggle datasets init -p scratch\kaggle_upload
# Edit scratch\kaggle_upload\dataset-metadata.json: set title="cthru-pack" and id="<your-kaggle-username>/cthru-pack"
kaggle datasets create -p scratch\kaggle_upload --dir-mode zip
```

*(Whenever repo code changes, upload only the refreshed `cthru_code.zip` as a new version of `cthru-pack`, or upload it as a separate small dataset `cthru-code`.)*

---

## 3. Create & Configure the Kaggle Notebook

1. Go to **Code** -> **+ New Notebook**, then **File -> Import Notebook** and select:
   ```text
   A:\CTHRU\kaggle\cthru_kaggle_train.ipynb
   ```
2. In the right-hand **Notebook options** panel:
   - **Accelerator:** `GPU T4 x2`
   - **Internet:** `On` *(required once per session to install `rasterio`)*
   - **Persistence:** `Files only` *(preserves `/kaggle/working/runs` across interactive restarts)*
3. Under **Input** -> **+ Add Input**, search for your private dataset **`cthru-pack`** and attach it.

---

## 4. Choose Mode & Run Training

Edit **Cell 1 (Settings)** in `kaggle/cthru_kaggle_train.ipynb`:

| Variable | Recommended Value | Notes |
|---|---|---|
| `CONFIG` | `"unet_opt_mask"`, `"unet_sar_opt_mask"`, `"cgan_sar_opt_mask"`, `"diffusion_sar_opt_mask"`, or `"diffusion_opt_mask"` | Canonical config names matching `configs/*.yaml` |
| `SEED` | `42` (then `137`, `2026`) | Single-seed mode (`RUN_MODE = "single"` or `"ddp"`) |
| `RUN_MODE` | `"single"`, `"ddp"`, or `"matrix"` | `"single"` runs `(CONFIG, SEED)` on GPU 0; `"ddp"` runs `(CONFIG, SEED)` across 2xT4 via `torchrun --ddp`; `"matrix"` runs the core 3×3 U-Net/cGAN matrix + `diffusion_sar_opt_mask` (1 seed default, 3 seeds if `DIFFUSION_ALL_SEEDS = True`) in parallel across 2xT4 via `scripts/cloud_train_matrix.py` |
| `INCLUDE_DIFFUSION` / `DIFFUSION_ALL_SEEDS` | `True` / `False` | Matrix mode defaults to 1 seed (`42`) for `diffusion_sar_opt_mask`; set `DIFFUSION_ALL_SEEDS = True` for all 3 seeds or `INCLUDE_DIFFUSION_OPT = True` for the SAR-off ablation |
| `QUICK_TEST` | `False` | Use `True` once only for a 2-epoch sanity check (flagged `NOT REPORTABLE`) |
| `USE_AMP` | `True` | Passes `--amp` for T4 FP16 Tensor Core speedup |
| `MAX_MINUTES` | `None` (or `480`) | `None` trains to full convergence / early stopping. Set `480` (8h) if running a multi-seed batch or diffusion run to exit cleanly with `stop_reason=time_cap` before Kaggle's 9–12h hard cutoff |

> **Diffusion Runtime Note:** Diffusion training (`diffusion_sar_opt_mask` / `diffusion_opt_mask`) with EMA and periodic DDIM validation sampling is **much slower than the U-Nets and cGAN**. On Kaggle's 9–12h GPU session limit, set `MAX_MINUTES = 480` (or run `CONFIG = "diffusion_sar_opt_mask"` in `"single"` or `"ddp"` mode) and resume across sessions with `RESUME_FROM_DIR` if `train_log.csv` ends with `stop_reason=time_cap`.

Run **Cells 1–6** in order (or click **Save Version -> Save & Run All (Commit)** for unattended background execution).

All checkpoints (`checkpoints/best.pth`, `checkpoints/last.pth`), `train_log.csv`, and `run_meta.json` are written directly to:
```text
/kaggle/working/runs/<experiment_name>_seed<SEED>/
```

---

## 5. Resuming After a Kaggle Session Shutdown

Every training script saves `checkpoints/last.pth`, `checkpoints/best.pth`, `train_log.csv`, and `run_meta.json` atomically after every epoch and accepts `--resume`.

### Case A — Interactive Session Restart (with Persistence = Files only)
1. Reopen the notebook and confirm `/kaggle/working/runs/<run_id>/checkpoints/last.pth` is still present.
2. Keep the same `CONFIG`, `SEED`, and `RUN_MODE` in **Cell 1**, and re-run **Cells 1–5**.
3. `--resume` automatically continues from `epoch = last_epoch + 1`.

### Case B — Background Commit ("Save Version") Cutoff / New Session
1. Open the finished or timed-out notebook version's **Output** tab and either keep it as a Notebook Output or click **New Dataset** (e.g. `cthru-runs-ckpt`).
2. In your new notebook session, click **+ Add Input** and attach that previous Notebook Output (mounted read-only at e.g. `/kaggle/input/<notebook-slug>/runs`).
3. In **Cell 1**, set:
   ```python
   RESUME_FROM_DIR = "/kaggle/input/<notebook-slug>/runs"
   ```
4. Run **Cells 1–5**. Cell 5 copies existing run folders from `RESUME_FROM_DIR` into `/kaggle/working/runs/` before launching with `--resume`. Completed runs are skipped automatically; partial runs continue from `last.pth`.

---

## 6. Download & Evaluate Locally on VAL Scene 108 Only

1. After training completes, download `/kaggle/working/runs/<run_id>` from Kaggle's **Output** tab (or via `kaggle kernels output <username>/<kernel-slug> -p scratch\colab_downloads`).
2. Verify `A:\CTHRU\scratch\colab_downloads\<run_id>\run_meta.json`, `train_log.csv`, and `checkpoints\best.pth` exist.
3. Import and evaluate on **VAL Scene 108 only** (Scene 112 stays locked):
   ```powershell
   cd A:\CTHRU
   .\scripts\after_colab.ps1 -RunDir "A:\CTHRU\scratch\colab_downloads\<run_id>"
   ```
