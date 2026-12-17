FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

# Runtime shared libs for PyTorch (OpenMP) and rasterio/GDAL wheels
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
        libexpat1 \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces runs containers as non-root user UID 1000
RUN useradd -m -u 1000 user

WORKDIR /home/user/app

# Install Python dependencies first for better layer caching
COPY requirements-hf.txt ./
RUN pip install --no-cache-dir -r requirements-hf.txt

# Copy project source and install cthru in editable mode so resolve_path()
# resolves relative to /home/user/app
COPY --chown=user:user . /home/user/app
RUN pip install --no-cache-dir --no-deps --no-build-isolation -e . && \
    mkdir -p /home/user/app/data/processed /home/user/app/data/user_data /home/user/app/checkpoints && \
    chown -R user:user /home/user/app

USER user

ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONPATH=/home/user/app/src \
    MPLCONFIGDIR=/tmp/matplotlib \
    PORT=7860

EXPOSE 7860

CMD ["python", "scripts/hf_entrypoint.py"]
