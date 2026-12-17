"""Portable isolated smoke test script to run inside an external unzipped folder."""

import os
import subprocess
import sys
from pathlib import Path

# Set PYTHONPATH to point to the current working dir's src
curr_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(curr_dir / "src"))

print(f"Running portability smoke test from: {curr_dir}")

# Confirm data_root is current directory
data_root = curr_dir

# 1. Run 1-epoch train using only files in this directory
train_cmd = [
    sys.executable,
    str(curr_dir / "scripts" / "train.py"),
    "--model", "gan",
    "--epochs", "1",
    "--batch_size", "4",
    "--max_train_tiles", "8",
    "--max_val_tiles", "4",
    "--data_root", str(data_root),
    "--data_dir", str(curr_dir / "data" / "manifest.csv"),
    "--splits", str(curr_dir / "data" / "splits.json"),
    "--out_dir", str(curr_dir / "experiments" / "portable_smoke"),
    "--device", "cpu",
]

env = os.environ.copy()
env["PYTHONPATH"] = str(curr_dir / "src")

print("\n--- Executing 1-epoch smoke train in external folder ---")
res = subprocess.run(train_cmd, cwd=str(curr_dir), env=env, capture_output=True, text=True)
print(res.stdout)
if res.returncode != 0:
    print(res.stderr)
    sys.exit(res.returncode)

# 2. Run eval_ckpt.py
eval_cmd = [
    sys.executable,
    str(curr_dir / "scripts" / "eval_ckpt.py"),
    "--checkpoint", str(curr_dir / "experiments" / "portable_smoke" / "checkpoints" / "gen_only.pth"),
    "--manifest", str(curr_dir / "data" / "manifest.csv"),
    "--splits", str(curr_dir / "data" / "splits.json"),
    "--data_root", str(data_root),
    "--device", "cpu",
]

print("\n--- Executing eval_ckpt.py in external folder ---")
res2 = subprocess.run(eval_cmd, cwd=str(curr_dir), env=env, capture_output=True, text=True)
print(res2.stdout)
if res2.returncode != 0:
    print(res2.stderr)
    sys.exit(res2.returncode)

print("\nPortability test successfully verified!")
