"""Diagnostic review sheet generator for Stage 0.3.2.

Selects (seed=42):
- 12 triplets dropped for input cloud > 95%
- 12 triplets dropped for input cloud < 10%
- 12 random kept triplets with input cloud 10-60%

For each, saves 4-panel figure:
[Cloudy FCC + Mask Outline | Cloudy True-Colour | SAR VV | Target True-Colour]
Prints metrics: cloud % input, cloud % target, mean brightness input, unmasked MAD.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import rasterio

from cthru.data.manifest import extract_patch_num
from cthru.data.raster import extract_s2_bands_and_mask, validate_sar_db

base = Path("data/raw/sen12mscr")
scenes = ["102", "104", "107", "108", "112", "116"]

# Categories
high_cloud_candidates = []
low_cloud_candidates = []
kept_mid_candidates = []

print("Scanning triplets...")

for sc in scenes:
    s1_dir = base / f"ROIs2017_winter_s1/s1_{sc}"
    s2c_dir = base / f"ROIs2017_winter_s2_cloudy/s2_cloudy_{sc}"
    s2f_dir = base / f"ROIs2017_winter_s2/s2_{sc}"

    s1_patches = {extract_patch_num(f.name): f for f in s1_dir.glob("*.tif")}
    s2c_patches = {extract_patch_num(f.name): f for f in s2c_dir.glob("*.tif")}
    s2f_patches = {extract_patch_num(f.name): f for f in s2f_dir.glob("*.tif")}

    common = sorted(list(set(s1_patches.keys()) & set(s2c_patches.keys()) & set(s2f_patches.keys())))

    for p_id in common:
        s1_f = s1_patches[p_id]
        s2c_f = s2c_patches[p_id]
        s2f_f = s2f_patches[p_id]

        try:
            with rasterio.open(s2c_f) as c_src:
                s2c_data = c_src.read()
            with rasterio.open(s2f_f) as f_src:
                s2f_data = f_src.read()
            with rasterio.open(s1_f) as s_src:
                s1_data = s_src.read()
        except Exception:
            continue

        # Non-identical check
        diff = np.abs(s2c_data.astype(float) - s2f_data.astype(float))
        if np.mean(diff) == 0.0:
            continue

        # SAR validity
        v1, _, _ = validate_sar_db(s1_data[0])
        v2, _, _ = validate_sar_db(s1_data[1])
        if not (v1 and v2):
            continue

        # Cloud detection
        _, _, c_cloud_pct, _ = extract_s2_bands_and_mask(s2c_data)
        _, _, f_cloud_pct, _ = extract_s2_bands_and_mask(s2f_data)

        info = {
            "scene": sc,
            "patch": p_id,
            "s1_file": s1_f,
            "s2c_file": s2c_f,
            "s2f_file": s2f_f,
            "c_cloud_pct": c_cloud_pct,
            "f_cloud_pct": f_cloud_pct,
        }

        if c_cloud_pct > 95.0:
            high_cloud_candidates.append(info)
        elif c_cloud_pct < 10.0:
            low_cloud_candidates.append(info)
        elif 10.0 <= c_cloud_pct <= 60.0 and f_cloud_pct <= 5.0:
            kept_mid_candidates.append(info)

print(f"Candidates found: High (>95%): {len(high_cloud_candidates)}, Low (<10%): {len(low_cloud_candidates)}, Kept Mid (10-60%): {len(kept_mid_candidates)}")

rng = np.random.RandomState(42)

high_indices = rng.choice(len(high_cloud_candidates), size=12, replace=False)
low_indices = rng.choice(len(low_cloud_candidates), size=12, replace=False)
kept_indices = rng.choice(len(kept_mid_candidates), size=12, replace=False)

selected_high = [high_cloud_candidates[i] for i in sorted(high_indices)]
selected_low = [low_cloud_candidates[i] for i in sorted(low_indices)]
selected_kept = [kept_mid_candidates[i] for i in sorted(kept_indices)]


def stretch(channel, pmin=2, pmax=98):
    c_valid = channel[np.isfinite(channel)]
    if len(c_valid) == 0:
        return np.zeros_like(channel)
    p2, p98 = np.percentile(c_valid, pmin), np.percentile(c_valid, pmax)
    if p98 > p2:
        return np.clip((channel - p2) / (p98 - p2), 0.0, 1.0)
    return np.clip(channel, 0.0, 1.0)


def process_and_plot(item, out_dir, group_name):
    out_dir.mkdir(parents=True, exist_ok=True)
    sc = item["scene"]
    p_id = item["patch"]
    out_png = out_dir / f"scene_{sc}_patch_{p_id}.png"

    with rasterio.open(item["s2c_file"]) as src:
        c_raw = src.read()
    with rasterio.open(item["s2f_file"]) as src:
        f_raw = src.read()
    with rasterio.open(item["s1_file"]) as src:
        s_raw = src.read()

    # Extract reflectance and mask
    c_rgb_nir, c_mask, c_cloud_pct, _ = extract_s2_bands_and_mask(c_raw)
    f_rgb_nir, f_mask, f_cloud_pct, _ = extract_s2_bands_and_mask(f_raw)

    # c_rgb_nir is [Green=0, Red=1, NIR=2]
    # S2 full bands: B2(Blue) is band index 1 (0-indexed)
    c_blue = (c_raw[1].astype(np.float32) / 10000.0).clip(0.0, 1.0)
    f_blue = (f_raw[1].astype(np.float32) / 10000.0).clip(0.0, 1.0)

    # True-colour: Red=c_rgb_nir[1], Green=c_rgb_nir[0], Blue=c_blue
    c_tc = np.stack([stretch(c_rgb_nir[1]), stretch(c_rgb_nir[0]), stretch(c_blue)], axis=-1)
    f_tc = np.stack([stretch(f_rgb_nir[1]), stretch(f_rgb_nir[0]), stretch(f_blue)], axis=-1)

    # False-colour (NIR, Red, Green)
    c_fcc = np.stack([stretch(c_rgb_nir[2]), stretch(c_rgb_nir[1]), stretch(c_rgb_nir[0])], axis=-1)

    # SAR VV
    sar_vv = stretch(s_raw[0])

    # Unmasked pixels difference
    # Unmasked where cloud_mask == 0
    unmasked = (c_mask[0] == 0)
    diff = np.abs(c_rgb_nir - f_rgb_nir)  # (3, H, W)
    mean_diff = np.mean(diff, axis=0)     # (H, W)

    if np.any(unmasked):
        unmasked_mad = float(np.mean(mean_diff[unmasked]))
    else:
        unmasked_mad = float("nan")

    # Mean brightness of input across VIS/NIR
    mean_brightness = float(np.mean(c_rgb_nir))

    # Figure
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))

    # 1. Cloudy FCC + detected mask outline
    axes[0].imshow(c_fcc)
    if np.any(c_mask[0] > 0.5):
        axes[0].contour(c_mask[0] > 0.5, levels=[0.5], colors=["yellow"], linewidths=[1.0])
    axes[0].set_title(f"Cloudy Input FCC (NIR/R/G)\nMask Outlined (Yellow)\nCloud: {c_cloud_pct:.1f}%", fontsize=9)
    axes[0].axis("off")

    # 2. Cloudy True-Colour
    axes[1].imshow(c_tc)
    axes[1].set_title(f"Cloudy Input True-Colour\nMean Brightness: {mean_brightness:.3f}", fontsize=9)
    axes[1].axis("off")

    # 3. SAR VV
    axes[2].imshow(sar_vv, cmap="gray")
    axes[2].set_title(f"Sentinel-1 SAR (VV dB)\nMean: {np.mean(s_raw[0]):.1f} dB", fontsize=9)
    axes[2].axis("off")

    # 4. Target True-Colour
    axes[3].imshow(f_tc)
    axes[3].set_title(f"Cloud-Free Target True-Colour\nTarget Cloud: {f_cloud_pct:.1f}%\nUnmasked MAD: {unmasked_mad:.3f}", fontsize=9)
    axes[3].axis("off")

    plt.suptitle(f"[{group_name}] Scene {sc} | Patch {p_id}", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_png, dpi=120, bbox_inches="tight")
    plt.close(fig)

    return {
        "scene": sc,
        "patch": p_id,
        "c_cloud_pct": c_cloud_pct,
        "f_cloud_pct": f_cloud_pct,
        "mean_brightness": mean_brightness,
        "unmasked_mad": unmasked_mad,
        "png": str(out_png),
    }


print("\nProcessing High Cloud (>95%) dropped review...")
high_dir = Path("outputs/dropped_review/high_cloud")
high_results = [process_and_plot(item, high_dir, "HIGH CLOUD DROPPED (>95%)") for item in selected_high]

print("Processing Low Cloud (<10%) dropped review...")
low_dir = Path("outputs/dropped_review/low_cloud")
low_results = [process_and_plot(item, low_dir, "LOW CLOUD DROPPED (<10%)") for item in selected_low]

print("Processing Kept Mid Cloud (10-60%) review...")
kept_dir = Path("outputs/kept_review")
kept_results = [process_and_plot(item, kept_dir, "KEPT VALID (10-60%)") for item in selected_kept]

print("\n" + "=" * 80)
print("1. DROPPED HIGH CLOUD (>95%) SAMPLES (N=12)")
print("=" * 80)
print(f"{'Scene':<7} {'Patch':<7} {'Input Cloud %':<15} {'Target Cloud %':<16} {'Mean Brightness':<17} {'Unmasked MAD':<14}")
print("-" * 80)
for r in high_results:
    mad_str = f"{r['unmasked_mad']:.4f}" if not np.isnan(r['unmasked_mad']) else "N/A (100% mask)"
    print(f"{r['scene']:<7} {r['patch']:<7} {r['c_cloud_pct']:<15.2f} {r['f_cloud_pct']:<16.2f} {r['mean_brightness']:<17.4f} {mad_str:<14}")

print("\n" + "=" * 80)
print("2. DROPPED LOW CLOUD (<10%) SAMPLES (N=12)")
print("=" * 80)
print(f"{'Scene':<7} {'Patch':<7} {'Input Cloud %':<15} {'Target Cloud %':<16} {'Mean Brightness':<17} {'Unmasked MAD':<14}")
print("-" * 80)
for r in low_results:
    mad_str = f"{r['unmasked_mad']:.4f}" if not np.isnan(r['unmasked_mad']) else "N/A"
    print(f"{r['scene']:<7} {r['patch']:<7} {r['c_cloud_pct']:<15.2f} {r['f_cloud_pct']:<16.2f} {r['mean_brightness']:<17.4f} {mad_str:<14}")

print("\n" + "=" * 80)
print("3. KEPT SAMPLES (10-60% CLOUD) (N=12)")
print("=" * 80)
print(f"{'Scene':<7} {'Patch':<7} {'Input Cloud %':<15} {'Target Cloud %':<16} {'Mean Brightness':<17} {'Unmasked MAD':<14}")
print("-" * 80)
for r in kept_results:
    mad_str = f"{r['unmasked_mad']:.4f}" if not np.isnan(r['unmasked_mad']) else "N/A"
    print(f"{r['scene']:<7} {r['patch']:<7} {r['c_cloud_pct']:<15.2f} {r['f_cloud_pct']:<16.2f} {r['mean_brightness']:<17.4f} {mad_str:<14}")
