# C-THRU Phase 4 — Beginner Guide to Running Training on Google Colab

This guide walks you step-by-step through training the Phase 4 SAR-Conditioned U-Net models on Google Colab's free GPU, bringing the trained runs back to your Windows PC (`A:\CTHRU`), and evaluating them locally.

> **Important rules enforced by this workflow:**
> - **Never touch `data\raw`**. Everything uploads from `A:\CTHRU\data\processed\`.
> - **No Google credentials go in code or GitHub**. You sign in to Google Drive and Google Colab directly in your own browser.
> - **Test split (Scene 112) is never touched during training**. Colab trains on `train` (819 tiles) and validates on `val` (294 tiles, Scene 108) only.

---

## Step 1: Run the Local Preflight Check First

Before uploading anything, open PowerShell in `A:\CTHRU` and run:

```powershell
cd A:\CTHRU
python scripts/colab_preflight.py
```

What this does:
- Verifies `data\processed\colab_pack.zip` exists and its SHA-256 hash matches `pack_manifest.json` and the recorded hash.
- Checks `data\processed\cthru_code.zip` and automatically rebuilds it if any file under `src/`, `scripts/`, or `configs/` changed.
- Verifies `notebooks\colab_phase4.ipynb` is ready.
- Prints a `[PASS]`/`[FAIL]` checklist and the exact file sizes to upload.

Only proceed to Step 2 when the final line says:
`OVERALL PREFLIGHT RESULT: PASS — READY FOR COLAB UPLOAD`.

---

## Step 2: Create the Exact Folder in Google Drive & Upload the 2 Zip Files

1. Open [Google Drive](https://drive.google.com) in your browser and go to **My Drive**.
2. Click **+ New -> New folder** and name it **exactly**:
   ```text
   CTHRU
   ```
   *(Case-sensitive: all uppercase `CTHRU`, directly inside `My Drive`, so the path in Colab is `/content/drive/MyDrive/CTHRU`.)*
3. Open the `CTHRU` folder and upload these **2 files** from your PC:
   - `A:\CTHRU\data\processed\colab_pack.zip` (~1.22 GB / 1,248 MB)
   - `A:\CTHRU\data\processed\cthru_code.zip` (~340 KB)

### Alternative for Slow or Unstable Internet Connections: Google Drive for Desktop

If the browser upload of the 1.22 GB `colab_pack.zip` stalls or resets on a slow connection:
1. Install **Google Drive for Desktop** on Windows (from Google's official Drive download page) and sign in to your Google account.
2. Open File Explorer and open your mounted Google Drive (usually `G:\My Drive\`).
3. Create the folder `G:\My Drive\CTHRU\`.
4. Copy `A:\CTHRU\data\processed\colab_pack.zip` and `A:\CTHRU\data\processed\cthru_code.zip` into `G:\My Drive\CTHRU\` using Windows Explorer.
5. Wait until the Google Drive tray icon says **"Everything is up to date"** (green checkmark). Drive for Desktop handles pauses, reconnects, and resume automatically in the background.

*(Do **not** move or delete the original files in `A:\CTHRU\data\processed\` — copy them.)*

---

## Step 3: Open the Notebook in Google Colab & Switch to T4 GPU

1. Go to [Google Colab](https://colab.research.google.com).
2. Click **File -> Upload notebook** (or drag-and-drop) and select:
   ```text
   A:\CTHRU\notebooks\colab_phase4.ipynb
   ```
3. **Switch to the T4 GPU (required):**
   - In the top menu bar, click **Runtime -> Change runtime type**.
   - Under **Hardware accelerator**, choose **T4 GPU** (or L4/A100 if you have Colab Pro).
   - Click **Save**.
4. In the top-right corner, click **Connect** (or just run Cell 1 — Colab connects automatically).

---

## Step 4: Run a Quick Sanity Test First (`QUICK_TEST = True`)

Always do one short sanity test before committing GPU hours to full training:

1. In **Cell 1 (Settings)**, confirm the three lines look like:
   ```python
   CONFIG = "unet_sar_opt_mask"
   NUM_SEEDS = 3
   QUICK_TEST = True
   ```
2. Run each cell **in order, one by one** (click the Play button on the left of each cell, or press `Shift + Enter`):
   - **Cell 1 (Settings):** Should print `SETTINGS OK`.
   - **Cell 2 (Mount Drive & Check GPU):** A Google popup asks permission to access Google Drive — click **Connect to Google Drive -> Allow**. Should print `CUDA available: True`, `GPU: Tesla T4`, and `DRIVE FILES OK`.
   - **Cell 3 (Unpack Code & Install Deps):** Extracts `cthru_code.zip` and installs pinned dependencies. Ends with `CODE & DEPENDENCIES READY in /content/CTHRU`.
   - **Cell 4 (Unzip Pack & Verify Hashes):** Extracts `colab_pack.zip` to Colab's fast local SSD and checks all 1,275 SHA-256 hashes. Ends with `ALL PACK HASHES VERIFIED OK!`.
   - **Cell 5 (Train U-Net):** Runs 2 epochs on 1 seed and writes to `MyDrive/CTHRU/runs/unet_sar_opt_mask_seed42_quicktest/`. Ends with `TRAINING FINISHED SUCCESSFULLY!`.
   - **Cell 6 (Download List):** Prints the exact Drive folder path and the 3 files to download (`run_meta.json`, `train_log.csv`, `checkpoints/best.pth`).

> **Note:** Any `QUICK_TEST = True` run is automatically flagged **`NOT REPORTABLE`** by the training script, the local importer, and the evaluator. It is only for verifying that your Colab-to-PC pipeline works end-to-end.

---

## Step 5: Run Full Training (`QUICK_TEST = False`)

Once the quick test works:

1. In **Cell 1**, change:
   ```python
   CONFIG = "unet_sar_opt_mask"   # Full model with SAR
   NUM_SEEDS = 3                  # Set to 1 or 2 if free GPU quota is tight
   QUICK_TEST = False
   ```
2. Run **Cell 1**, then **Cell 5** (if you are in the same active session, Cells 2–4 do not need to be re-run; if you started a new session, run Cells 1–5 in order).
3. Run **Cell 6** to verify all seed run folders finished cleanly (`[OK]` on `run_meta.json`, `train_log.csv`, `checkpoints/best.pth`).
4. Next, run the **no-SAR ablation** so we can compare SAR vs no-SAR fairly:
   - In **Cell 1**, change `CONFIG = "unet_opt_mask"` (keep `QUICK_TEST = False` and the same `NUM_SEEDS`).
   - Run **Cell 1**, then **Cell 5**, then **Cell 6**.

---

## Step 6: What to Do If Colab Disconnects Mid-Training

Colab free sessions can disconnect after inactivity or after several hours. **You do not lose completed epochs** because `train_unet.py` saves `checkpoints/last.pth`, `checkpoints/best.pth`, and `train_log.csv` directly to Google Drive after every epoch.

To resume after a disconnect:
1. Click **Reconnect** (and confirm **Runtime -> Change runtime type** is still **T4 GPU**).
2. Make sure **Cell 1** has the exact same `CONFIG`, `NUM_SEEDS`, and `QUICK_TEST` you were running.
3. Run **Cells 1, 2, 3, 4, and 5** in order.
   - Cell 5 already includes `--resume`, so you will see:
     `Resumed from epoch <N> (best_val_loss=...)`
   - Any seeds that already finished all epochs (or triggered early stopping) will finish immediately, and the interrupted seed continues from epoch `N + 1`.

---

## Step 7: Download the Run Folder Back to Windows

1. Open [Google Drive](https://drive.google.com) -> **My Drive** -> **CTHRU** -> **runs**.
2. Find the completed run folder listed by **Cell 6** (for example, `unet_sar_opt_mask_seed42`).
3. Right-click that folder -> **Download**.
   - Google Drive zips the folder into a `.zip` download (or if using Drive for Desktop, just copy the folder directly from `G:\My Drive\CTHRU\runs\<run_id>`).
   - You only need these 3 files inside the run folder:
     - `run_meta.json`
     - `train_log.csv`
     - `checkpoints/best.pth`
     *(You can delete `checkpoints/last.pth` locally after download if you want to save disk space; keep it on Drive only while resuming.)*
4. Unzip/place the folder into:
   ```text
   A:\CTHRU\scratch\colab_downloads\<run_id>\
   ```
   Verify that `A:\CTHRU\scratch\colab_downloads\<run_id>\run_meta.json` exists directly inside that folder (not nested one extra folder deeper).

---

## Step 8: Import & Evaluate on Validation Split (One Command)

Open PowerShell in `A:\CTHRU` and run:

```powershell
cd A:\CTHRU
.\scripts\after_colab.ps1 -RunDir "A:\CTHRU\scratch\colab_downloads\<run_id>"
```

What `after_colab.ps1` does automatically:
1. Runs `scripts/import_colab_run.py` to verify all SHA-256 hashes (`preprocess.yaml`, `splits.json`, `pack_manifest.json`) and copies the run into `experiments\phase4_unet\<run_id>\`.
2. Runs `scripts/eval_unet.py` on the **`val` split (Scene 108) ONLY** and prints exact paths to the saved CSVs and best/worst visual PNGs.
3. **Never touches the test split** (it strictly refuses `--final-test`).

### Final Held-Out Test Evaluation (Manual, Run Once at the End Only)

Only after you have finished all training and chosen your final model(s) using `val` metrics, evaluate on the held-out `test` split (Scene 112) manually with:

```powershell
python scripts/eval_unet.py --run-dir experiments/phase4_unet/<run_id> --split test --final-test --pack-dir data/processed/colab_pack
```

---

## Common Errors & Fixes

| Error / Symptom | Likely Cause | How to Fix |
|---|---|---|
| **`No GPU detected!`** in Cell 2 | Runtime is set to CPU | Click **Runtime -> Change runtime type -> T4 GPU -> Save**, then re-run Cells 1 and 2. |
| **`Drive not mounted` / `Folder not found: /content/drive/MyDrive/CTHRU`** | Drive permission dialog was skipped, or folder was named differently (e.g. `cthru` lowercase) | Re-run Cell 2 and click **Allow** on the Google popup. Confirm the folder in Google Drive is named `CTHRU` (all caps) directly under `My Drive`. |
| **`PACK VERIFICATION FAILED` / SHA-256 hash mismatch** in Cell 4 | `colab_pack.zip` was corrupted or partially uploaded to Drive | Re-run `python scripts/colab_preflight.py` locally to verify your PC copy is clean, delete `colab_pack.zip` from Drive, re-upload it (use Google Drive for Desktop if your connection drops), delete `/content/colab_pack` in Colab (`!rm -rf /content/colab_pack`), and re-run Cell 4. |
| **`CUDA out of memory` (OOM)** in Cell 5 | GPU memory exceeded (rare on T4 15 GB with batch size 16 and 128×128 crops) | Restart the runtime (**Runtime -> Restart session**), then re-run Cells 1–5. If it still occurs on a smaller GPU, lower `batch_size` from `16` to `8` in `configs/<CONFIG>.yaml` locally, re-run `python scripts/colab_preflight.py` to rebuild `cthru_code.zip`, and re-upload `cthru_code.zip`. |
| **Session timeout / Colab disconnected** mid-epoch | Free Colab idle timeout or session limit | Reconnect to T4 GPU and re-run Cells 1–5. Cell 5 passes `--resume`, so training picks up automatically from `checkpoints/last.pth` on Google Drive. |
| **`IMPORT REFUSED: hash mismatch`** when running `after_colab.ps1` | Local `configs/preprocess.yaml`, `data/splits.json`, or `pack_manifest.json` changed after Colab training started, or wrong folder was downloaded | Check the exact hash mismatch printed in red. Do not bypass the verifier — ensure the Colab run was trained with the current `colab_pack.zip` and `cthru_code.zip`. |
| **PowerShell says running scripts is disabled** (`ExecutionPolicy`) | Windows default PowerShell execution policy | Run with bypass for that one command: `powershell -ExecutionPolicy Bypass -File .\scripts\after_colab.ps1 -RunDir "A:\CTHRU\scratch\colab_downloads\<run_id>"`. |
