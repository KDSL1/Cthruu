#!/usr/bin/env bash
# ==============================================================================
# C-THRU: Google Colab Full Training & Evaluation Pipeline (Stage 9.0)
#
# Run Matrix (all 40 epochs, each resumable via checkpoints/last.pth):
#   A: brightness_cirrus (cirrus_threshold=0.015), SAR on,  seed 42
#   B: brightness_only   (Green/Red/NIR + dilation), SAR on, seed 42
#   C: brightness_cirrus (cirrus_threshold=0.015), --sar_off, seed 42
#
# Usage:
#   bash scripts/colab_run.sh [--timing]
#
# Options:
#   --timing    Run in timing mode (3 epochs) to measure seconds per epoch.
# ==============================================================================

set -euo pipefail

TIMING_MODE=0
EPOCHS=40

if [[ "${1:-}" == "--timing" ]]; then
    TIMING_MODE=1
    EPOCHS=3
    echo "[*] Running in TIMING MODE: --epochs 3"
else
    echo "[*] Running in FULL TRAINING MODE: --epochs 40"
fi

DRIVE_OUT="/content/drive/MyDrive/cthru_colab_experiments"
mkdir -p "${DRIVE_OUT}"

# 1. Unzip bundle if not already present
if [ ! -f "data/manifest.csv" ]; then
    echo "[*] Unzipping cthru_colab_bundle.zip..."
    unzip -q /content/drive/MyDrive/cthru_colab_bundle.zip -d /content/CTHRU || unzip -q cthru_colab_bundle.zip
fi

# 2. Install editable package
echo "[*] Installing cthru in editable mode..."
pip install -q -e .

# 3. Verify GPU
echo "[*] Checking GPU..."
python -c "import torch; print('CUDA Available:', torch.cuda.is_available()); print('Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"

# 4. Run list: TAG MASK_MODE CIRRUS_THRESH SAR_OFF SEED
RUNS=(
    "runA_brightness_cirrus_0.015_seed42 brightness_cirrus 0.015 false 42"
    "runB_brightness_only_seed42 brightness_only 0.015 false 42"
    "runC_brightness_cirrus_0.015_sar_off_seed42 brightness_cirrus 0.015 true 42"
)

for RUN in "${RUNS[@]}"; do
    read -r TAG MASK_MODE THRESH SAR_OFF SEED <<< "${RUN}"
    OUT_DIR="experiments/${TAG}"
    CHECKPOINT_DIR="${OUT_DIR}/checkpoints"
    LAST_CKPT="${CHECKPOINT_DIR}/last.pth"
    BEST_SSIM_CKPT="${CHECKPOINT_DIR}/gen_only_best_ssim.pth"
    DRIVE_RUN_DIR="${DRIVE_OUT}/${TAG}"

    mkdir -p "${OUT_DIR}"
    mkdir -p "${DRIVE_RUN_DIR}"

    echo ""
    echo "=========================================================="
    echo " Run: ${TAG}"
    echo " Mask Mode: ${MASK_MODE} | Cirrus: ${THRESH} | SAR Off: ${SAR_OFF} | Seed: ${SEED} | Epochs: ${EPOCHS}"
    echo "=========================================================="

    # Save pip freeze and nvidia-smi in run folder
    pip freeze > "${OUT_DIR}/pip_freeze.txt"
    cp "${OUT_DIR}/pip_freeze.txt" "${DRIVE_RUN_DIR}/" || true

    if command -v nvidia-smi &> /dev/null; then
        nvidia-smi > "${OUT_DIR}/nvidia_smi.txt"
        cp "${OUT_DIR}/nvidia_smi.txt" "${DRIVE_RUN_DIR}/" || true
    fi

    # Restore last.pth from Drive if available locally missing (resumable across Colab disconnects)
    if [ ! -f "${LAST_CKPT}" ] && [ -f "${DRIVE_RUN_DIR}/checkpoints/last.pth" ]; then
        echo "[*] Restoring checkpoints from Drive for resume..."
        mkdir -p "${CHECKPOINT_DIR}"
        cp -r "${DRIVE_RUN_DIR}/checkpoints/." "${CHECKPOINT_DIR}/" || true
    fi

    # Check if run already finished
    if [ -f "${BEST_SSIM_CKPT}" ] && [ -f "${OUT_DIR}/eval_results.txt" ]; then
        echo "[*] Run ${TAG} already completed. Skipping to next run..."
        continue
    fi

    # Prepare resume argument if last.pth exists
    RESUME_ARG=""
    if [ -f "${LAST_CKPT}" ]; then
        echo "[*] Found existing checkpoint ${LAST_CKPT}. Resuming training..."
        RESUME_ARG="--resume ${LAST_CKPT}"
    fi

    SAR_ARG=""
    if [ "${SAR_OFF}" == "true" ]; then
        SAR_ARG="--sar_off"
    fi

    START_TIME=$(date +%s)

    python scripts/train.py \
        --model gan \
        --mask_mode "${MASK_MODE}" \
        --cirrus_threshold "${THRESH}" \
        ${SAR_ARG} \
        --epochs "${EPOCHS}" \
        --batch_size 16 \
        --lr 0.0002 \
        --seed "${SEED}" \
        --out_dir "${OUT_DIR}" \
        --device cuda \
        ${RESUME_ARG}

    END_TIME=$(date +%s)
    TOTAL_SEC=$((END_TIME - START_TIME))
    SEC_PER_EPOCH=$(awk "BEGIN {printf \"%.2f\", ${TOTAL_SEC} / ${EPOCHS}}")
    echo "[*] Run timing: ${TOTAL_SEC}s total (${SEC_PER_EPOCH}s per epoch)"
    echo "Total_seconds: ${TOTAL_SEC}, Seconds_per_epoch: ${SEC_PER_EPOCH}" > "${OUT_DIR}/timing.txt"
    cp "${OUT_DIR}/timing.txt" "${DRIVE_RUN_DIR}/" || true

    # Evaluate best SSIM checkpoint on fixed 0.015 common cloud region (Scene 108 val split)
    echo "[*] Evaluating best SSIM checkpoint on val split (fixed 0.015 region)..."
    python scripts/eval_ckpt.py \
        --checkpoint "${BEST_SSIM_CKPT}" \
        --mask_mode "${MASK_MODE}" \
        ${SAR_ARG} \
        --device cuda \
        --write-json "${OUT_DIR}/metrics.json" | tee "${OUT_DIR}/eval_results.txt"

    # Backup run results to Google Drive
    echo "[*] Backing up ${TAG} to Google Drive..."
    cp -r "${CHECKPOINT_DIR}" "${DRIVE_RUN_DIR}/" || true
    cp "${OUT_DIR}/train_log.csv" "${DRIVE_RUN_DIR}/" || true
    cp "${OUT_DIR}/eval_results.txt" "${DRIVE_RUN_DIR}/" || true
    cp "${OUT_DIR}/metrics.json" "${DRIVE_RUN_DIR}/" || true
    if [ -d "${OUT_DIR}/samples" ]; then
        cp -r "${OUT_DIR}/samples" "${DRIVE_RUN_DIR}/" || true
    fi
done

echo ""
echo "=========================================================="
echo " All Colab Runs (A, B, C) Completed Successfully!"
echo " Backed up to: ${DRIVE_OUT}"
echo "=========================================================="
