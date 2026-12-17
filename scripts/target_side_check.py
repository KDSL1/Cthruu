"""Target-side cloud check on real SEN12MS-CR train and val tiles.

Evaluates mask rules at cirrus threshold 0.015 and 0.030 on the CLOUD-FREE TARGETS.
Reports per-scene:
  - Mean mask area % on target vs on cloudy input
  - Mean Band 10 (Cirrus) reflectance on cloudy input vs target
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio
import scipy.ndimage


def get_mask(opt, cirrus, valid_mask, cirrus_thresh, struct):
    bright = (opt[0] > 0.20) & (opt[1] > 0.20) & (opt[2] > 0.16) & valid_mask
    c_cloud = (cirrus > cirrus_thresh) & valid_mask
    raw = (bright | c_cloud) & valid_mask
    if np.any(raw):
        mask = scipy.ndimage.binary_dilation(raw, structure=struct, iterations=3) & valid_mask
    else:
        mask = raw
    return mask


def run_target_check():
    manifest_path = Path("data/manifest.csv")
    splits_path = Path("data/splits.json")

    df = pd.read_csv(manifest_path)
    with open(splits_path, "r") as f:
        splits = json.load(f)

    train_val_ids = set(splits["train"] + splits["val"])
    df_subset = df[df["pair_id"].isin(train_val_ids)].copy().reset_index(drop=True)

    struct = scipy.ndimage.generate_binary_structure(2, 1)

    records = []

    for idx, row in df_subset.iterrows():
        cloudy_path = row["cloudy_optical_path"]
        clear_path = row["clear_optical_path"]
        scene_id = str(row["scene_id"])
        pair_id = row["pair_id"]

        with rasterio.open(cloudy_path) as src:
            cloudy_raw = src.read()
        with rasterio.open(clear_path) as src:
            clear_raw = src.read()

        c_fl = (cloudy_raw.astype(np.float32) / 10000.0).clip(0.0, 1.0)
        t_fl = (clear_raw.astype(np.float32) / 10000.0).clip(0.0, 1.0)

        c_opt = c_fl[[2, 3, 7]]  # Green, Red, NIR
        t_opt = t_fl[[2, 3, 7]]
        c_b10 = c_fl[10]         # Cirrus B10
        t_b10 = t_fl[10]

        valid_c = np.any(c_opt > 0.0001, axis=0)
        valid_t = np.any(t_opt > 0.0001, axis=0)

        # Masks on cloudy input
        m_c_015 = get_mask(c_opt, c_b10, valid_c, 0.015, struct)
        m_c_030 = get_mask(c_opt, c_b10, valid_c, 0.030, struct)

        # Masks on clear target
        m_t_015 = get_mask(t_opt, t_b10, valid_t, 0.015, struct)
        m_t_030 = get_mask(t_opt, t_b10, valid_t, 0.030, struct)

        records.append({
            "pair_id": pair_id,
            "scene_id": scene_id,
            "c_b10_mean": float(c_b10[valid_c].mean()) if valid_c.any() else float("nan"),
            "t_b10_mean": float(t_b10[valid_t].mean()) if valid_t.any() else float("nan"),
            "c_mask_015_pct": float(m_c_015.mean() * 100.0),
            "t_mask_015_pct": float(m_t_015.mean() * 100.0),
            "c_mask_030_pct": float(m_c_030.mean() * 100.0),
            "t_mask_030_pct": float(m_t_030.mean() * 100.0),
        })

    res_df = pd.DataFrame(records)

    print("=" * 95)
    print(" 1. TARGET-SIDE CLOUD CHECK ON CLOUD-FREE TARGETS (TRAIN & VAL SPLITS)")
    print("=" * 95)
    print(f"{'Scene':<8}{'Count':<8}{'Input B10':<12}{'Target B10':<12}{'In Mask 0.015':<16}{'Tgt Mask 0.015':<16}{'In Mask 0.030':<16}{'Tgt Mask 0.030':<16}")
    print("-" * 104)

    scenes = sorted(res_df["scene_id"].unique())
    for s in scenes:
        sub = res_df[res_df["scene_id"] == s]
        print(
            f"{s:<8}{len(sub):<8}"
            f"{sub['c_b10_mean'].mean():<12.4f}"
            f"{sub['t_b10_mean'].mean():<12.4f}"
            f"{sub['c_mask_015_pct'].mean():>6.2f}%         "
            f"{sub['t_mask_015_pct'].mean():>6.2f}%         "
            f"{sub['c_mask_030_pct'].mean():>6.2f}%         "
            f"{sub['t_mask_030_pct'].mean():>6.2f}%"
        )

    print("-" * 104)
    print(
        f"{'TOTAL':<8}{len(res_df):<8}"
        f"{res_df['c_b10_mean'].mean():<12.4f}"
        f"{res_df['t_b10_mean'].mean():<12.4f}"
        f"{res_df['c_mask_015_pct'].mean():>6.2f}%         "
        f"{res_df['t_mask_015_pct'].mean():>6.2f}%         "
        f"{res_df['c_mask_030_pct'].mean():>6.2f}%         "
        f"{res_df['t_mask_030_pct'].mean():>6.2f}%"
    )
    print("=" * 95)


if __name__ == "__main__":
    run_target_check()
