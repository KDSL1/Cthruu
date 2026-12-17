# C-THRU HPC / Supercomputing Setup Guide

This guide documents how to run C-THRU training, evaluation, MC Dropout uncertainty calibration, scene-scale inference, and speed benchmarking on SLURM HPC clusters and multi-GPU nodes.

> **Data & Test Isolation Policy:** All jobs read the verified `ROIs2017_winter` subset of SEN12MS-CR (`819` train / `294` val Scene 108 / `159` held-out test Scene 112). Training and validation jobs **never touch Scene 112**. Run `--split test --final-test` exactly once after model selection on VAL is complete.

---

## 1. Environment Setup on an HPC Cluster

```bash
# Load site-specific Python and CUDA modules (adjust to your cluster)
module load python/3.11 cuda/12.1

# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .

# Stage and verify the lossless data pack on fast scratch storage
unzip -q colab_pack.zip -d "$SCRATCH/cthru_pack"
export CTHRU_PACK_DIR="$SCRATCH/cthru_pack"
```

---

## 2. SLURM Job Array (Core 3×3 Matrix + Diffusion)

`scripts/hpc/train_array.sbatch` launches **10 runs by default (`#SBATCH --array=0-9`)**:
- Tasks `0..2`: `unet_opt_mask` (seeds `42, 137, 2026`)
- Tasks `3..5`: `unet_sar_opt_mask` (seeds `42, 137, 2026`)
- Tasks `6..8`: `cgan_sar_opt_mask` (seeds `42, 137, 2026`)
- Task `9`: `diffusion_sar_opt_mask` (seed `42` — 1 seed default)

All jobs use CUDA AMP (`--amp`), atomic resume checkpoints (`--resume`), `SIGTERM` preemption handling (`#SBATCH --signal=B:TERM@120`), and VAL-only validation (Scene 108):

```bash
# Default: 3x3 core models + 1 seed of SAR-conditioned diffusion (10 tasks)
sbatch scripts/hpc/train_array.sbatch

# Optional: all 3 seeds of diffusion_sar_opt_mask (12 tasks)
sbatch --array=0-11 scripts/hpc/train_array.sbatch

# Optional: also include SAR-off diffusion_opt_mask x 3 seeds (15 tasks)
sbatch --array=0-14 scripts/hpc/train_array.sbatch
squeue -u "$USER"
```

> **Runtime Note:** Diffusion training (`scripts/train_diffusion.py`) — especially periodic multi-step DDIM validation sampling — is **much slower than the U-Nets and cGAN**. Budget substantially more GPU wall-clock time for tasks `9..14`, and rely on `--resume` if a job hits the SLURM time limit.

If a job hits the wall-clock limit or receives `SIGTERM`, resubmit the same array index — `--resume` continues from `checkpoints/last.pth` without losing completed epochs.

---

## 3. Multi-GPU Distributed Data Parallel (`torchrun`)

`scripts/train_unet.py`, `scripts/train_cgan.py`, and `scripts/train_diffusion.py` all support single-node multi-GPU DDP behind `--ddp` and explicit mixed precision behind `--amp` / `--no-amp`:

```bash
torchrun --standalone --nproc_per_node=4 scripts/train_unet.py \
    --config configs/unet_sar_opt_mask.yaml \
    --pack-dir "$CTHRU_PACK_DIR" \
    --seeds 42 \
    --device cuda \
    --num-workers 4 \
    --amp \
    --ddp \
    --resume
```

- Defaults (`--ddp` omitted) preserve single-device behaviour identically.
- `DistributedSampler` uses `sampler.set_epoch(epoch)` and rank-offset seeds for reproducibility.
- Only rank 0 writes `train_log.csv`, `run_meta.json`, and checkpoints.

---

## 4. Parallel MC Dropout Uncertainty, Scene Inference & Bootstrap CIs

```bash
# Batched GPU MC Dropout + multi-worker sharding across GPUs/processes (VAL only)
python scripts/eval_uncertainty.py \
    --run-dir experiments/phase4_unet/unet_sar_opt_mask_seed42 \
    --pack-dir "$CTHRU_PACK_DIR" \
    --device cuda \
    --mc-batch-size 10 \
    --workers 4 \
    --save-config

# Parallel tiled scene-scale GeoTIFF inference (cosine-weighted seam-free blending)
python scripts/infer.py \
    --checkpoint experiments/phase4_unet/unet_sar_opt_mask_seed42/checkpoints/best.pth \
    --cloudy_path scene_cloudy.tif \
    --sar_path scene_sar.tif \
    --out_path scene_reconstructed.tif \
    --batch-size 8 \
    --workers 4 \
    --composite

# Speed & complexity benchmark (records exact hardware, params, FLOPs, AMP vs FP32)
python scripts/benchmark_speed.py --out results/speed.csv
```
