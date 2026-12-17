#!/bin/bash
#SBATCH --job-name=cthru-train
#SBATCH --array=0-9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --signal=B:TERM@120
#SBATCH --output=logs/slurm_%A_%a.out
#SBATCH --error=logs/slurm_%A_%a.err

# ==============================================================================
# C-THRU SLURM Job Array: Core 3x3 Matrix + SAR-Conditioned Diffusion
#   Default (--array=0-9, 10 runs):
#     Task 0..2  : unet_opt_mask          (seeds 42, 137, 2026)
#     Task 3..5  : unet_sar_opt_mask      (seeds 42, 137, 2026)
#     Task 6..8  : cgan_sar_opt_mask      (seeds 42, 137, 2026)
#     Task 9     : diffusion_sar_opt_mask (seed 42 — 1 seed default)
#   Optional overrides at submission time:
#     sbatch --array=0-11 scripts/hpc/train_array.sbatch  # + diffusion_sar_opt_mask x 3 seeds
#     sbatch --array=0-14 scripts/hpc/train_array.sbatch  # + diffusion_opt_mask (SAR-off) x 3 seeds
#
# Note: Diffusion training and periodic DDIM validation sampling are much slower
# than the U-Net/cGAN runs; allocate longer wall-clock time when scaling diffusion.
#
# Safety Guarantees:
#   - Uses --amp and --resume (atomic checkpoints; safe across preemption)
#   - Evaluates on VAL split (Scene 108) ONLY — NEVER touches held-out Scene 112
#   - Automatically uses torchrun --ddp if SLURM_GPUS_ON_NODE > 1
# ==============================================================================

set -euo pipefail

mkdir -p logs

# Customize module/venv activation for your cluster:
# module load cuda/12.1 python/3.11
if [ -f ".venv/bin/activate" ]; then
    source .venv/bin/activate
fi

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
PACK_DIR="${CTHRU_PACK_DIR:-data/processed/colab_pack}"

MODELS=(
    "unet_opt_mask configs/unet_opt_mask.yaml scripts/train_unet.py experiments/phase4_unet"
    "unet_sar_opt_mask configs/unet_sar_opt_mask.yaml scripts/train_unet.py experiments/phase4_unet"
    "cgan_sar_opt_mask configs/cgan_sar_opt_mask.yaml scripts/train_cgan.py experiments/phase5_cgan"
    "diffusion_sar_opt_mask configs/diffusion_sar_opt_mask.yaml scripts/train_diffusion.py experiments/stage3_diffusion"
    "diffusion_opt_mask configs/diffusion_opt_mask.yaml scripts/train_diffusion.py experiments/stage3_diffusion"
)
SEEDS=(42 137 2026)

TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
MODEL_IDX=$(( TASK_ID / 3 ))
SEED_IDX=$(( TASK_ID % 3 ))

read -r MODEL_NAME CFG_PATH TRAIN_SCRIPT OUT_ROOT <<< "${MODELS[$MODEL_IDX]}"
SEED="${SEEDS[$SEED_IDX]}"
RUN_DIR="${OUT_ROOT}/${MODEL_NAME}_seed${SEED}"

echo "=================================================================="
echo "SLURM Job ${SLURM_JOB_ID:-local} | Array Task ${TASK_ID}"
echo "Model: ${MODEL_NAME} | Seed: ${SEED} | Pack: ${PACK_DIR}"
echo "Host : $(hostname) | GPUs: ${SLURM_GPUS_ON_NODE:-1}"
echo "=================================================================="
nvidia-smi || true

NGPUS="${SLURM_GPUS_ON_NODE:-1}"
if [ "${NGPUS}" -gt 1 ]; then
    torchrun --standalone --nproc_per_node="${NGPUS}" "${TRAIN_SCRIPT}" \
        --config "${CFG_PATH}" \
        --pack-dir "${PACK_DIR}" \
        --out-root "${OUT_ROOT}" \
        --seeds "${SEED}" \
        --device cuda \
        --num-workers 4 \
        --amp \
        --ddp \
        --resume
else
    python "${TRAIN_SCRIPT}" \
        --config "${CFG_PATH}" \
        --pack-dir "${PACK_DIR}" \
        --out-root "${OUT_ROOT}" \
        --seeds "${SEED}" \
        --device cuda \
        --num-workers 4 \
        --amp \
        --resume
fi

# VAL-only evaluation (Scene 108) — NEVER passes --final-test
if [[ "${MODEL_NAME}" == diffusion_* ]]; then
    echo "[INFO] Diffusion VAL metrics logged in ${RUN_DIR}/train_log.csv (full diffusion evaluator in Stage 5)."
else
    python scripts/eval_unet.py \
        --run-dir "${RUN_DIR}" \
        --split val \
        --pack-dir "${PACK_DIR}" \
        --out-dir results \
        --bootstrap-workers "${SLURM_CPUS_PER_TASK:-4}"
fi

echo "[DONE] Task ${TASK_ID} (${MODEL_NAME}, seed ${SEED}) finished cleanly."
