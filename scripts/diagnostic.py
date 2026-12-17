import re
from pathlib import Path
import numpy as np
import rasterio

from cthru.data.manifest import extract_patch_num
from cthru.data.raster import extract_s2_bands_and_mask, validate_sar_db

base = Path('data/raw/sen12mscr')
scenes = ['102', '104', '107', '108', '112', '116']

stats = {
    sc: {
        'total_triplets': 0,
        'unreadable': 0,
        'identical': 0,
        'input_cloud_low': 0,    # < 10%
        'input_cloud_high': 0,   # > 95%
        'target_cloud_drop': 0,  # target > 5%
        'sar_invalid': 0,
        'kept': 0
    }
    for sc in scenes
}

all_input_cloud_pcts = []
all_target_cloud_pcts = []

target_exceed_1 = 0
target_exceed_5 = 0
target_exceed_10 = 0
total_checked = 0

for sc in scenes:
    s1_dir = base / f'ROIs2017_winter_s1/s1_{sc}'
    s2c_dir = base / f'ROIs2017_winter_s2_cloudy/s2_cloudy_{sc}'
    s2f_dir = base / f'ROIs2017_winter_s2/s2_{sc}'
    
    s1_patches = {extract_patch_num(f.name): f for f in s1_dir.glob('*.tif')}
    s2c_patches = {extract_patch_num(f.name): f for f in s2c_dir.glob('*.tif')}
    s2f_patches = {extract_patch_num(f.name): f for f in s2f_dir.glob('*.tif')}
    
    common = sorted(list(set(s1_patches.keys()) & set(s2c_patches.keys()) & set(s2f_patches.keys())))
    stats[sc]['total_triplets'] = len(common)
    
    for p_id in common:
        total_checked += 1
        s1_f = s1_patches[p_id]
        s2c_f = s2c_patches[p_id]
        s2f_f = s2f_patches[p_id]
        
        try:
            with rasterio.open(s1_f) as s1_src:
                s1_data = s1_src.read()
            with rasterio.open(s2c_f) as s2c_src:
                s2c_data = s2c_src.read()
            with rasterio.open(s2f_f) as s2f_src:
                s2f_data = s2f_src.read()
        except Exception:
            stats[sc]['unreadable'] += 1
            continue
            
        diff = np.abs(s2c_data.astype(float) - s2f_data.astype(float))
        if np.mean(diff) == 0.0:
            stats[sc]['identical'] += 1
            continue
            
        # Target cloud
        _, _, f_cloud_pct, _ = extract_s2_bands_and_mask(s2f_data)
        if f_cloud_pct > 1.0: target_exceed_1 += 1
        if f_cloud_pct > 5.0: target_exceed_5 += 1
        if f_cloud_pct > 10.0: target_exceed_10 += 1
        
        # Cloudy input cloud
        _, _, c_cloud_pct, _ = extract_s2_bands_and_mask(s2c_data)
        
        # Filter check cascade (matching build_manifest exactly)
        if c_cloud_pct < 10.0:
            stats[sc]['input_cloud_low'] += 1
            continue
        if c_cloud_pct > 95.0:
            stats[sc]['input_cloud_high'] += 1
            continue
        if f_cloud_pct > 5.0:
            stats[sc]['target_cloud_drop'] += 1
            continue
            
        # SAR check
        v1, _, _ = validate_sar_db(s1_data[0])
        v2, _, _ = validate_sar_db(s1_data[1])
        if not (v1 and v2):
            stats[sc]['sar_invalid'] += 1
            continue
            
        stats[sc]['kept'] += 1
        all_input_cloud_pcts.append(c_cloud_pct)
        all_target_cloud_pcts.append(f_cloud_pct)

print('=== FILTER DROPS BREAKDOWN ===')
for sc in scenes:
    st = stats[sc]
    total_reasons = (st['unreadable'] + st['identical'] + st['input_cloud_low'] + 
                     st['input_cloud_high'] + st['target_cloud_drop'] + st['sar_invalid'] + st['kept'])
    print(f"Scene {sc}: Total={st['total_triplets']}, Kept={st['kept']}, "
          f"LowCloud(<10%)={st['input_cloud_low']}, HighCloud(>95%)={st['input_cloud_high']}, "
          f"TargetCloud(>5%)={st['target_cloud_drop']}, Identical={st['identical']}, "
          f"Corrupt={st['unreadable']}, SAR_Invalid={st['sar_invalid']} | SumCheck={total_reasons == st['total_triplets']}")

print(f'\nTotal checked common triplets: {total_checked}')
print(f'Target cloud exceed 1%: {target_exceed_1} ({target_exceed_1/total_checked*100:.2f}%)')
print(f'Target cloud exceed 5%: {target_exceed_5} ({target_exceed_5/total_checked*100:.2f}%)')
print(f'Target cloud exceed 10%: {target_exceed_10} ({target_exceed_10/total_checked*100:.2f}%)')

in_arr = np.array(all_input_cloud_pcts)
tgt_arr = np.array(all_target_cloud_pcts)
print(f'\n=== KEPT TRIPLETS CLOUD DISTRIBUTION (N={len(in_arr)}) ===')
print(f'Input Cloudy: Min={in_arr.min():.2f}%, Mean={in_arr.mean():.2f}%, Median={np.median(in_arr):.2f}%, Max={in_arr.max():.2f}%')
print(f'  Bins: 0-10%: {np.sum(in_arr < 10)}, 10-30%: {np.sum((in_arr >= 10) & (in_arr < 30))}, '
      f'30-60%: {np.sum((in_arr >= 30) & (in_arr < 60))}, 60-100%: {np.sum(in_arr >= 60)}')
print(f'Target Cloud-free: Min={tgt_arr.min():.2f}%, Mean={tgt_arr.mean():.2f}%, Median={np.median(tgt_arr):.2f}%, Max={tgt_arr.max():.2f}%')
print(f'  Bins: 0-1%: {np.sum(tgt_arr <= 1.0)}, 1-3%: {np.sum((tgt_arr > 1.0) & (tgt_arr <= 3.0))}, '
      f'3-5%: {np.sum((tgt_arr > 3.0) & (tgt_arr <= 5.0))}, >5%: {np.sum(tgt_arr > 5.0)}')
