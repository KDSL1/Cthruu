# C-THRU Experiment Table (TEST Split — SEN12MS-CR ROIs2017_winter)

> Built strictly from verified, reportable files in `results/`. Legacy and quicktest runs are excluded.
> Missing runs are explicitly marked `NOT COMPLETED` — no placeholder or synthetic numbers are ever filled in.

| Experiment | Status | Training Status | Tiles | Cloud PSNR (dB) | Cloud SSIM | Cloud MAE | Cloud RMSE | Cloud Skill | Source |
|---|---|---|---:|---|---|---|---|---|---|
| Baseline: Cloudy Input As-Is | COMPLETED | deterministic baseline | 159 | 19.15 [18.35, 19.97] | 0.5670 [0.5357, 0.5995] | 0.1133 [0.1025, 0.1243] | 0.1339 [0.1211, 0.1470] | -13.2129 [-15.7979, -10.7558] | `baselines.csv` |
| Baseline: Train-Mean Constant | COMPLETED | deterministic baseline | 159 | 27.87 [27.58, 28.16] | 0.8226 [0.8156, 0.8289] | 0.0257 [0.0250, 0.0263] | 0.0414 [0.0400, 0.0428] | 0.0000 [0.0000, 0.0000] | `baselines.csv` |
| Baseline: SAR-Only Ridge Regression | COMPLETED | deterministic baseline | 159 | 27.93 [27.64, 28.22] | 0.8236 [0.8167, 0.8299] | 0.0250 [0.0244, 0.0257] | 0.0411 [0.0397, 0.0425] | 0.0135 [0.0099, 0.0170] | `baselines.csv` |
| Phase 4: U-Net (Optical + Mask, No SAR) | NOT COMPLETED | NOT COMPLETED | 0 | NOT COMPLETED | NOT COMPLETED | NOT COMPLETED | NOT COMPLETED | NOT COMPLETED | `NOT COMPLETED` |
| Phase 4: SAR-Conditioned U-Net (Optical + Mask + SAR) | NOT COMPLETED | NOT COMPLETED | 0 | NOT COMPLETED | NOT COMPLETED | NOT COMPLETED | NOT COMPLETED | NOT COMPLETED | `NOT COMPLETED` |
| Phase 5: SAR-Conditioned cGAN (U-Net G + PatchGAN D) | NOT COMPLETED | NOT COMPLETED | 0 | NOT COMPLETED | NOT COMPLETED | NOT COMPLETED | NOT COMPLETED | NOT COMPLETED | `NOT COMPLETED` |
| Phase 6: Evidence-Preserving Fusion + MC Dropout Uncertainty | NOT COMPLETED | NOT COMPLETED | 0 | NOT COMPLETED | NOT COMPLETED | NOT COMPLETED | NOT COMPLETED | NOT COMPLETED | `NOT COMPLETED` |
