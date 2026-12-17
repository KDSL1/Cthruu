#!/usr/bin/env bash
# C-THRU Cloud GPU VM Bootstrap & Multi-GPU Matrix Runner (Linux)
#
# Works on GCP (L4/T4/A100 Spot VMs), AWS (g5/p4d Spot instances), Azure NC-series,
# Kaggle, or any CUDA Linux server.
#
# Expected uploaded archives (from `python scripts/colab_preflight.py` on Windows):
#   - <BUCKET_URI>/colab_pack.zip
#   - <BUCKET_URI>/cthru_code.zip
#
# Usage examples:
#   # GCP (inside tmux):
#   bash cloud_bootstrap.sh --bucket gs://my-cthru-bucket --work-dir /tmp/cthru_work
#
#   # AWS (inside tmux):
#   bash cloud_bootstrap.sh --bucket s3://my-cthru-bucket --work-dir /tmp/cthru_work
#
#   # Local zips already copied via scp / Kaggle dataset mount:
#   bash cloud_bootstrap.sh --local-zips /kaggle/input/cthru-pack --work-dir /kaggle/working/cthru
#
#   # Quick 2-epoch sanity test first:
#   bash cloud_bootstrap.sh --bucket gs://my-cthru-bucket --quick-test

set -euo pipefail

BUCKET_URI=""
LOCAL_ZIPS=""
WORK_DIR="/tmp/cthru_work"
SYNC_URI=""
EXTRA_MATRIX_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --bucket)
      BUCKET_URI="${2%/}"
      shift 2
      ;;
    --local-zips)
      LOCAL_ZIPS="${2%/}"
      shift 2
      ;;
    --work-dir)
      WORK_DIR="${2%/}"
      shift 2
      ;;
    --sync-uri)
      SYNC_URI="${2%/}"
      shift 2
      ;;
    --help|-h)
      sed -n '2,25p' "$0"
      exit 0
      ;;
    *)
      EXTRA_MATRIX_ARGS+=("$1")
      shift
      ;;
  esac
done

if [[ -z "$BUCKET_URI" && -z "$LOCAL_ZIPS" ]]; then
  echo "ERROR: Pass either --bucket (gs://... or s3://...) or --local-zips <dir>." >&2
  exit 2
fi

if [[ -z "$SYNC_URI" && -n "$BUCKET_URI" ]]; then
  SYNC_URI="${BUCKET_URI}/runs"
fi

echo "================================================================================"
echo "C-THRU CLOUD GPU BOOTSTRAP"
echo "  Work dir   : ${WORK_DIR}"
echo "  Bucket URI : ${BUCKET_URI:-<none>}"
echo "  Local zips : ${LOCAL_ZIPS:-<none>}"
echo "  Sync URI   : ${SYNC_URI:-<none>}"
echo "================================================================================"

mkdir -p "${WORK_DIR}/zips" "${WORK_DIR}/code" "${WORK_DIR}/colab_pack" "${WORK_DIR}/runs"

# 1. Check GPU availability
if command -v nvidia-smi >/dev/null 2>&1; then
  echo "[1/5] Detected NVIDIA GPU(s):"
  nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
else
  echo "[1/5] WARNING: nvidia-smi not found (CPU fallback)."
fi

# 2. Fetch archives onto fast local SSD
PACK_ZIP="${WORK_DIR}/zips/colab_pack.zip"
CODE_ZIP="${WORK_DIR}/zips/cthru_code.zip"

echo "[2/5] Staging colab_pack.zip and cthru_code.zip..."
if [[ -n "$BUCKET_URI" ]]; then
  if [[ "$BUCKET_URI" == gs://* ]]; then
    if command -v gcloud >/dev/null 2>&1; then
      [[ -f "$PACK_ZIP" ]] || gcloud storage cp "${BUCKET_URI}/colab_pack.zip" "$PACK_ZIP"
      gcloud storage cp "${BUCKET_URI}/cthru_code.zip" "$CODE_ZIP"
    else
      [[ -f "$PACK_ZIP" ]] || gsutil -m cp "${BUCKET_URI}/colab_pack.zip" "$PACK_ZIP"
      gsutil cp "${BUCKET_URI}/cthru_code.zip" "$CODE_ZIP"
    fi
  elif [[ "$BUCKET_URI" == s3://* ]]; then
    [[ -f "$PACK_ZIP" ]] || aws s3 cp "${BUCKET_URI}/colab_pack.zip" "$PACK_ZIP"
    aws s3 cp "${BUCKET_URI}/cthru_code.zip" "$CODE_ZIP"
  else
    echo "ERROR: Unsupported bucket scheme in '${BUCKET_URI}'. Use gs:// or s3:// (or --local-zips)." >&2
    exit 2
  fi
else
  PACK_ZIP="${LOCAL_ZIPS}/colab_pack.zip"
  CODE_ZIP="${LOCAL_ZIPS}/cthru_code.zip"
fi

if [[ ! -f "$PACK_ZIP" ]]; then
  echo "ERROR: Missing colab_pack.zip at ${PACK_ZIP}" >&2
  exit 1
fi
if [[ ! -f "$CODE_ZIP" ]]; then
  echo "ERROR: Missing cthru_code.zip at ${CODE_ZIP}" >&2
  exit 1
fi

# 3. Unzip code & pack
echo "[3/5] Unpacking code and lossless data pack to fast local SSD..."
rm -rf "${WORK_DIR}/code"
mkdir -p "${WORK_DIR}/code"
unzip -q -o "$CODE_ZIP" -d "${WORK_DIR}/code"

if [[ ! -f "${WORK_DIR}/colab_pack/pack_manifest.json" ]]; then
  unzip -q -o "$PACK_ZIP" -d "${WORK_DIR}/colab_pack"
else
  echo "      colab_pack already unpacked at ${WORK_DIR}/colab_pack (will still SHA-256 verify)."
fi

# 4. Install lightweight dependencies + editable cthru package
echo "[4/5] Installing Python dependencies..."
cd "${WORK_DIR}/code"
python3 -m pip install -q --upgrade pip
python3 -m pip install -q pyyaml scipy pandas matplotlib scikit-image rasterio
python3 -m pip install -q -e . --no-deps

# 5. Launch multi-GPU matrix orchestrator
echo "[5/5] Launching scripts/cloud_train_matrix.py (no time cap, auto-resume, Spot-safe)..."
CMD=(
  python3 scripts/cloud_train_matrix.py
  --pack-dir "${WORK_DIR}/colab_pack"
  --out-root "${WORK_DIR}/runs"
)
if [[ -n "$SYNC_URI" ]]; then
  CMD+=(--sync-uri "$SYNC_URI")
fi
if [[ ${#EXTRA_MATRIX_ARGS[@]} -gt 0 ]]; then
  CMD+=("${EXTRA_MATRIX_ARGS[@]}")
fi

echo "Running: ${CMD[*]}"
exec "${CMD[@]}"
