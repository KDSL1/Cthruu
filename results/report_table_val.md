# C-THRU Experiment Table (VAL Split — SEN12MS-CR ROIs2017_winter)

> Built strictly from verified, reportable files in `results/`. Legacy and quicktest runs are excluded.
> Missing runs are explicitly marked `NOT COMPLETED` — no placeholder or synthetic numbers are ever filled in.

| Experiment | Status | Training Status | Tiles | Cloud PSNR (dB) | Cloud SSIM | Cloud MAE | Cloud RMSE | Cloud Skill | Source |
|---|---|---|---:|---|---|---|---|---|---|
| Baseline: Cloudy Input As-Is | COMPLETED | deterministic baseline | 294 | 18.26 [17.67, 18.86] | 0.5650 [0.5437, 0.5868] | 0.1273 [0.1197, 0.1349] | 0.1422 [0.1340, 0.1505] | -10.0624 [-11.1508, -9.0152] | `baselines.csv` |
| Baseline: Train-Mean Constant | COMPLETED | deterministic baseline | 294 | 27.76 [27.38, 28.13] | 0.7749 [0.7645, 0.7855] | 0.0346 [0.0329, 0.0364] | 0.0442 [0.0422, 0.0464] | 0.0000 [0.0000, 0.0000] | `baselines.csv` |
| Baseline: SAR-Only Ridge Regression | COMPLETED | deterministic baseline | 294 | 27.72 [27.30, 28.12] | 0.7681 [0.7566, 0.7799] | 0.0352 [0.0333, 0.0374] | 0.0452 [0.0429, 0.0476] | -0.0772 [-0.0861, -0.0673] | `baselines.csv` |
| Phase 4: U-Net (Optical + Mask, No SAR) | NOT COMPLETED | NOT COMPLETED | 0 | NOT COMPLETED | NOT COMPLETED | NOT COMPLETED | NOT COMPLETED | NOT COMPLETED | `NOT COMPLETED` |
| Phase 4: SAR-Conditioned U-Net (Optical + Mask + SAR) | NOT COMPLETED | NOT COMPLETED | 0 | NOT COMPLETED | NOT COMPLETED | NOT COMPLETED | NOT COMPLETED | NOT COMPLETED | `NOT COMPLETED` |
| Phase 5: SAR-Conditioned cGAN (U-Net G + PatchGAN D) | NOT COMPLETED | NOT COMPLETED | 0 | NOT COMPLETED | NOT COMPLETED | NOT COMPLETED | NOT COMPLETED | NOT COMPLETED | `NOT COMPLETED` |
| Phase 6: Evidence-Preserving Fusion + MC Dropout Uncertainty | NOT COMPLETED | NOT COMPLETED | 0 | NOT COMPLETED | NOT COMPLETED | NOT COMPLETED | NOT COMPLETED | NOT COMPLETED | `NOT COMPLETED` |
