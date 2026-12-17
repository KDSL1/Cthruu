# C-THRU — Cloud Academic Credits & Multi-GPU Compute Guide

This guide explains how to train the full C-THRU experiment matrix (**core 3 models × 3 seeds = 9 runs**, plus **SAR-conditioned diffusion `diffusion_sar_opt_mask` — 1 seed by default, 3 seeds optional — and optional SAR-off `diffusion_opt_mask`**, with no 40-minute Colab time cap) using **Cloud Academic Credits** (GCP, AWS, Azure, or free Kaggle 2×T4 GPUs) and bring verified results safely back to `A:\CTHRU`.

> **Hard Rules Enforced Automatically:**
> - **Test Scene 112 isolation:** `scripts/cloud_train_matrix.py`, `scripts/train_diffusion.py`, and `scripts/after_cloud.ps1` strictly refuse `--final-test` / `--split test`. Scene 112 is evaluated **locally once** only after all model selection on VAL (Scene 108) is locked.
> - **No cloud credentials in the repository:** Authenticate only via `gcloud auth`, `aws configure`, or VM IAM roles — never commit keys or `.env` files.
> - **Spot/Preemptible VM safety:** `train_unet.py`, `train_cgan.py`, and `train_diffusion.py` write `last.pth`, `best.pth`, and `run_meta.json` atomically (`tmp` + `os.replace`), record `stop_reason` directly in `train_log.csv`, and trap `SIGTERM` so a Spot preemption cleanly finishes the current epoch, marks `preempted`, and syncs checkpoints for automatic `--resume`.
> - **Diffusion runtime note:** Diffusion training (`diffusion_sar_opt_mask` / `diffusion_opt_mask`) with EMA and periodic DDIM validation sampling is **much slower than the U-Nets and cGAN**. That is why the default matrix schedules 1 seed (`42`) for `diffusion_sar_opt_mask` (pass `--diffusion-all-seeds` for all 3 seeds, or `--no-diffusion` to train only the 9 U-Net/cGAN runs first).

---

## 1. Why Multi-GPU Job-Level Parallelism (Instead of DDP)?

On the current `ROIs2017_winter` dataset (**819 train tiles**, `128×128` crops, batch size `16` ≈ 51 batches/epoch):
- `scripts/cloud_train_matrix.py` assigns **1 `(model, seed)` run per GPU in parallel** across all detected GPUs (`CUDA_VISIBLE_DEVICES`).
- On a **4× L4 / 4× A10G** VM, all 9 runs finish in ~3 waves with **linear speedup**, zero distributed communication overhead, and **100% identical BatchNorm / seed reproducibility** to single-GPU training.
- On a **1× L4 / 1× A10G / 1× T4** VM, it runs all 9 jobs back-to-back unattended inside `tmux` with automatic resume and bucket sync.

---

## 2. Step 1 (Local Windows): Build & Verify Upload Archives

Run preflight in `A:\CTHRU` to verify `colab_pack.zip` hashes and auto-rebuild `cthru_code.zip` (which automatically includes `scripts/cloud_train_matrix.py` and `scripts/cloud_bootstrap.sh`):

```powershell
cd A:\CTHRU
python scripts/colab_preflight.py
```

Confirm `OVERALL PREFLIGHT RESULT: PASS` before uploading:
- `A:\CTHRU\data\processed\colab_pack.zip` (~1.22 GB)
- `A:\CTHRU\data\processed\cthru_code.zip` (< 500 KB)

---

## 3. Step 2: Launch on Your Cloud Provider

### Option A — Google Cloud (GCP Education / Research Credits) — Recommended
1. **Upload archives to a GCS bucket** (from Windows with Google Cloud CLI):
   ```powershell
   gcloud storage buckets create gs://<YOUR-BUCKET> --location=us-central1
   gcloud storage cp A:\CTHRU\data\processed\colab_pack.zip gs://<YOUR-BUCKET>/
   gcloud storage cp A:\CTHRU\data\processed\cthru_code.zip gs://<YOUR-BUCKET>/
   gcloud storage cp A:\CTHRU\scripts\cloud_bootstrap.sh gs://<YOUR-BUCKET>/
   ```
2. **Create a Spot GPU VM** (`g2-standard-4` with **1× NVIDIA L4 24 GB**, or `g2-standard-24` with **2× L4** / `g2-standard-48` with **4× L4** if you have quota):
   ```bash
   gcloud compute instances create cthru-gpu-1 \
     --zone=us-central1-a \
     --machine-type=g2-standard-4 \
     --provisioning-model=SPOT \
     --instance-termination-action=STOP \
     --maintenance-policy=TERMINATE \
     --image-family=pytorch-latest-gpu \
     --image-project=deeplearning-platform-release \
     --boot-disk-size=100GB \
     --scopes=storage-rw
   ```
3. **SSH in, start `tmux`, and run all 9 jobs:**
   ```bash
   gcloud compute ssh cthru-gpu-1 --zone=us-central1-a
   tmux new -s cthru
   gcloud storage cp gs://<YOUR-BUCKET>/cloud_bootstrap.sh /tmp/cloud_bootstrap.sh
   bash /tmp/cloud_bootstrap.sh --bucket gs://<YOUR-BUCKET> --work-dir /tmp/cthru_work
   ```
   *(Detach safely with `Ctrl+B`, then `D`. Reattach anytime with `tmux attach -t cthru`.)*
4. **If preempted:** Start the stopped VM again and re-run the same `bash /tmp/cloud_bootstrap.sh ...` command — it pulls existing checkpoints from `gs://<YOUR-BUCKET>/runs`, skips completed runs, and resumes interrupted runs automatically.
5. **Delete the VM** when finished so credits don't drain while idle:
   ```bash
   gcloud compute instances delete cthru-gpu-1 --zone=us-central1-a
   ```

### Option B — AWS (AWS Cloud Credit for Research)
1. **Upload archives to S3:**
   ```powershell
   aws s3 mb s3://<YOUR-BUCKET>
   aws s3 cp A:\CTHRU\data\processed\colab_pack.zip s3://<YOUR-BUCKET>/
   aws s3 cp A:\CTHRU\data\processed\cthru_code.zip s3://<YOUR-BUCKET>/
   aws s3 cp A:\CTHRU\scripts\cloud_bootstrap.sh s3://<YOUR-BUCKET>/
   ```
2. **Launch a Spot GPU EC2 instance:**
   - Instance type: **`g5.xlarge`** (1× NVIDIA A10G, 24 GB) or **`g5.12xlarge`** (4× A10G) as a **Spot Instance**.
   - AMI: **AWS Deep Learning OSS Nvidia Driver AMI GPU PyTorch (Ubuntu)**.
   - IAM Role: Attach S3 Read/Write access for `<YOUR-BUCKET>`.
3. **SSH in, start `tmux`, and run:**
   ```bash
   tmux new -s cthru
   aws s3 cp s3://<YOUR-BUCKET>/cloud_bootstrap.sh /tmp/cloud_bootstrap.sh
   bash /tmp/cloud_bootstrap.sh --bucket s3://<YOUR-BUCKET> --work-dir /tmp/cthru_work
   ```
4. **Terminate the EC2 instance** once `cloud_matrix_status.json` shows `"ok": true`.

### Option C — Kaggle Free 2× T4 GPU (Immediate Zero-Cost Fallback)
While waiting for GCP/AWS/Azure academic credit approval:
1. Upload `colab_pack.zip` and `cthru_code.zip` as a private Kaggle Dataset (e.g., `cthru-pack`).
2. Create a Kaggle Notebook with **Accelerator = GPU T4 ×2** and run:
   ```bash
   unzip -q /kaggle/input/cthru-pack/cthru_code.zip -d /kaggle/working/code
   unzip -q /kaggle/input/cthru-pack/colab_pack.zip -d /kaggle/working/colab_pack
   pip install -q rasterio
   pip install -q -e /kaggle/working/code --no-deps
   python /kaggle/working/code/scripts/cloud_train_matrix.py \
       --pack-dir /kaggle/working/colab_pack \
       --out-root /kaggle/working/runs
   ```
   `cloud_train_matrix.py` automatically detects both T4 GPUs and trains 2 runs in parallel!

### Useful `cloud_train_matrix.py` Flags
- `--dry-run`: Preview the full job plan (10 jobs by default: 3×3 U-Net/cGAN + 1-seed `diffusion_sar_opt_mask`), GPU slots, and exact CLI commands without training.
- `--diffusion-all-seeds`: Expand `diffusion_sar_opt_mask` from 1 seed (`42`) to all 3 seeds (`42, 137, 2026`).
- `--include-diffusion-opt`: Also add the SAR-off `diffusion_opt_mask` ablation to the default matrix.
- `--no-diffusion`: Run only the 9 core U-Net/cGAN runs without diffusion.
- `--quick-test`: Run a 2-epoch, 1-seed pipeline sanity check (flagged `NOT REPORTABLE`).
- `--models unet_sar_opt_mask cgan_sar_opt_mask diffusion_sar_opt_mask`: Train an explicit subset of architectures.
- `--seeds 42 137`: Train specific seeds.
- `--gpus 0,1`: Pin to specific GPU indices.

---

## 4. Step 3 (Local Windows): Download, Verify & Evaluate on VAL Only

1. **Sync finished runs back to Windows:**
   - **GCP:**
     ```powershell
     gcloud storage cp -r gs://<YOUR-BUCKET>/runs A:\CTHRU\scratch\cloud_downloads\
     ```
   - **AWS:**
     ```powershell
     aws s3 sync s3://<YOUR-BUCKET>/runs A:\CTHRU\scratch\cloud_downloads\runs
     ```
2. **Run one command to verify SHA-256 hashes, import all completed runs, evaluate on VAL (Scene 108) only, and rebuild VAL report tables:**
   ```powershell
   .\scripts\after_cloud.ps1 -RunsDir "A:\CTHRU\scratch\cloud_downloads\runs"
   ```
3. **Final Held-Out Test Evaluation (Manual, Run Once After Model Selection Only):**
   After choosing the winning model strictly on VAL SSIM & SAM (never PSNR alone):
   ```powershell
   python scripts/eval_unet.py --run-dir experiments/phase4_unet/<winning_run_id> --split test --final-test --pack-dir data/processed/colab_pack
   python scripts/make_report_tables.py --split test
   ```

---

## 5. Academic Cloud Credit Proposal Template (1-Page Ready Draft)

Copy and adapt the block below when applying for **AWS Cloud Credit for Research**, **Google Cloud Research Credits**, or **Microsoft Azure Research Grants** (with your faculty advisor as PI if required):

> **Project Title:** C-THRU — SAR-Conditioned Deep Learning with Evidence-Preserving Fusion and Uncertainty Quantification for Optical Satellite Cloud Removal
>
> **Summary & Research Objective:**
> Optical Earth observation (Sentinel-2) is frequently obscured by persistent cloud cover. This final-year B.Tech AI/ML research project develops and rigorously evaluates SAR-conditioned deep learning models (U-Net and PatchGAN cGAN) that fuse cloud-penetrating Sentinel-1 SAR (VV/VH backscatter) with cloudy Sentinel-2 false-colour optical bands (Green B3, Red B4, NIR B8) on the public CC-BY 4.0 SEN12MS-CR dataset. The pipeline enforces zero geographic leakage via scene-disjoint splits, verbatim preservation of clear optical pixels, and MC Dropout uncertainty calibration that flags insufficient-evidence regions rather than fabricating surface features.
>
> **Why Cloud GPU Compute Is Needed:**
> Free notebook tiers enforce short wall-clock time caps that truncate training before convergence and prevent multi-seed statistical evaluation. Cloud GPU credits allow full 80-epoch convergence across multi-seed ablations (optical-only U-Net vs. SAR-conditioned U-Net vs. SAR-conditioned cGAN), uncertainty calibration, and optional expansion from the initial winter subset (`ROIs2017_winter`, 1,272 filtered triplets) to all-season SEN12MS-CR scenes and conditional diffusion baselines.
>
> **Requested Compute Budget (Spot/Preemptible GPU Instances):**
>
> | Workload | Instance / GPU | Est. Hours | Est. Cost (Spot) |
> | :--- | :--- | ---: | ---: |
> | Phase 4–5 Core Matrix (3 models × 3 seeds, 80 epochs, winter subset) | 1× L4 / A10G (24 GB) | 4–6 hrs | ~\$3–\$5 |
> | Hyperparameter, mask-mode & MC Dropout uncertainty calibration sweeps | 1× L4 / A10G (24 GB) | 15–25 hrs | ~\$10–\$18 |
> | Optional Scale-Up: All-season SEN12MS-CR + Conditional Diffusion baseline | 1× A100 (40/80 GB) or 4× L4 | 60–100 hrs | ~\$120–\$220 |
> | Object Storage (GCS/S3) for datasets & checkpoints (~250 GB × 3 months) | Standard Bucket | — | ~\$15–\$20 |
> | **Total Requested Credits** | | | **\$150–\$300** |
>
> **Reproducibility & Cost Controls:**
> Training scripts implement mixed precision (AMP), atomic checkpointing, `SIGTERM` preemption trapping, and automated resume so Spot/Preemptible GPUs are used safely at 60–75% lower cost. All runs emit SHA-256 provenance manifests (`run_meta.json`) and strict bootstrap 95% confidence intervals.
