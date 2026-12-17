"""PyTorch Dataset & DataLoader for real SEN12MS-CR paired satellite tiles."""

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import rasterio
import torch
from torch.utils.data import DataLoader, Dataset

from cthru.data.geospatial import read_geotiff
from cthru.data.preprocess import (
    DEFAULT_PREPROCESS_CONFIG_PATH,
    PreprocessConfig,
    load_preprocess_config,
    normalize_sar_vv_vh,
)
from cthru.data.raster import VALID_MASK_MODES, extract_s2_bands_and_mask


class SatelliteFusionDataset(Dataset):
    """PyTorch Dataset yielding fused (6, 256, 256) X and (3, 256, 256) Y real pairs.

    Preprocessing is driven strictly by ``configs/preprocess.yaml``:
    - Optical: Green (B3), Red (B4), NIR (B8) scaled by dtype / explicit flag to [0, 1]
    - SAR: per-channel dB clipping VV [-25.0, 0.0] dB, VH [-32.5, 0.0] dB -> [0, 1]
      with NaN/Inf sanitization.
    - When sar_off=True, channels 4 and 5 (SAR_VV, SAR_VH) are set identically to 0.0.
    """

    def __init__(
        self,
        manifest_csv: Path | str,
        split_pair_ids: Optional[List[str]] = None,
        data_root: Optional[Path | str] = None,
        pack_dir: Optional[Path | str] = None,
        preprocess_config: Optional[PreprocessConfig | Path | str] = None,
        cloud_brightness_thresh: Optional[float] = None,
        cloud_cirrus_thresh: Optional[float] = None,
        dilation_radius_px: Optional[int] = None,
        mask_mode: Optional[str] = None,
        sar_off: bool = False,
        augment: bool = False,
        crop_size: Optional[int] = None,
    ):
        super().__init__()
        if isinstance(preprocess_config, PreprocessConfig):
            cfg = preprocess_config
        elif preprocess_config is None:
            cfg = load_preprocess_config(DEFAULT_PREPROCESS_CONFIG_PATH)
        else:
            cfg = load_preprocess_config(preprocess_config)

        eff_mask_mode = cfg.default_mask_mode if mask_mode is None else mask_mode
        if eff_mask_mode not in VALID_MASK_MODES:
            raise ValueError(f"Invalid mask_mode {eff_mask_mode!r}; expected one of {VALID_MASK_MODES}")

        self.manifest_csv = Path(manifest_csv)
        if not self.manifest_csv.exists():
            raise FileNotFoundError(f"Manifest not found: {self.manifest_csv}")

        self.data_root = Path(data_root) if data_root is not None else Path(".")
        self.pack_dir = Path(pack_dir) if pack_dir is not None else None
        if self.pack_dir is not None and not (self.pack_dir / "tiles").is_dir():
            raise FileNotFoundError(f"Colab pack tiles directory not found: {self.pack_dir / 'tiles'}")

        if crop_size is not None and (int(crop_size) <= 0 or int(crop_size) > 256):
            raise ValueError(f"crop_size must be in (0, 256], got {crop_size}")
        self.crop_size = int(crop_size) if crop_size is not None else None

        df = pd.read_csv(self.manifest_csv)
        if split_pair_ids is not None:
            df = df[df["pair_id"].isin(split_pair_ids)].reset_index(drop=True)

        self.df = df
        self.preprocess_config = cfg
        self.s2_scale_factor = cfg.s2_scale_factor
        self.cloud_brightness_thresh = (
            cfg.cloud_brightness_thresh if cloud_brightness_thresh is None else float(cloud_brightness_thresh)
        )
        self.cloud_cirrus_thresh = (
            cfg.cloud_cirrus_thresh if cloud_cirrus_thresh is None else float(cloud_cirrus_thresh)
        )
        self.dilation_radius_px = (
            cfg.dilation_radius_px if dilation_radius_px is None else int(dilation_radius_px)
        )
        self.mask_mode = eff_mask_mode
        self.sar_off = bool(sar_off)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.df)

    def _normalize_sar(self, sar_arr: np.ndarray) -> np.ndarray:
        """Apply per-channel SAR VV/VH dB clipping and [0, 1] scaling from preprocess config."""
        return normalize_sar_vv_vh(sar_arr, self.preprocess_config)

    def _resolve_path(self, path_str: str) -> Path:
        """Resolve path against data_root if relative or if prefix matches."""
        p = Path(path_str)
        if p.is_absolute() and p.exists():
            return p
        # Check relative to data_root
        candidate = self.data_root / p
        if candidate.exists():
            return candidate
        # If path_str was absolute but drive/root changed
        # e.g. A:\CTHRU\data\raw\... -> data_root / data/raw/...
        parts = p.parts
        for i, part in enumerate(parts):
            if part.lower() in ("data", "raw", "sen12mscr"):
                rel_sub = Path(*parts[i:])
                cand2 = self.data_root / rel_sub
                if cand2.exists():
                    return cand2
        return candidate

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.df.iloc[idx]
        pair_id = str(row["pair_id"])

        if self.pack_dir is not None:
            tile_npz = self.pack_dir / "tiles" / f"{pair_id}.npz"
            if not tile_npz.exists():
                raise FileNotFoundError(f"Packed tile missing from Colab pack: {tile_npz}")
            with np.load(tile_npz, allow_pickle=False) as z:
                cloudy_raw = z["s2_cloudy"]
                clear_raw = z["s2_clear"]
                sar_raw = z["sar"]
                transform_tuple = tuple(float(v) for v in z["transform"][:6])
                crs_str = str(z["crs"].item()) if z["crs"].ndim == 0 else str(z["crs"])
        else:
            cloudy_path = self._resolve_path(row["cloudy_optical_path"])
            cloudy_raw, cloudy_meta = read_geotiff(cloudy_path)
            clear_path = self._resolve_path(row["clear_optical_path"])
            clear_raw, _ = read_geotiff(clear_path)
            sar_path = self._resolve_path(row["sar_vv_path"])
            sar_raw, _ = read_geotiff(sar_path)
            raw_transform = cloudy_meta.get("transform")
            transform_tuple = tuple(raw_transform)[:6] if raw_transform is not None else (0.0,) * 6
            crs_str = str(cloudy_meta.get("crs")) if cloudy_meta.get("crs") is not None else ""

        # Extract Green (B3), Red (B4), NIR (B8), and compute cloud mask from real pixels
        cloudy_opt, cloud_mask, _, _ = extract_s2_bands_and_mask(
            cloudy_raw,
            scale_factor=self.s2_scale_factor,
            brightness_thresh=self.cloud_brightness_thresh,
            cirrus_thresh=self.cloud_cirrus_thresh,
            dilation_radius_px=self.dilation_radius_px,
            mask_mode=self.mask_mode,
        )

        clear_opt, _, _, _ = extract_s2_bands_and_mask(
            clear_raw,
            scale_factor=self.s2_scale_factor,
            brightness_thresh=self.cloud_brightness_thresh,
            cirrus_thresh=self.cloud_cirrus_thresh,
            dilation_radius_px=0,
            mask_mode=self.mask_mode,
        )

        # Sentinel-1 SAR (2 bands: VV=0, VH=1)
        if sar_raw.shape[0] >= 2:
            sar_vv_vh = sar_raw[:2]
        else:
            sar_vv_vh = np.concatenate([sar_raw, sar_raw], axis=0)

        sar_norm = self._normalize_sar(sar_vv_vh)
        if self.sar_off:
            sar_norm = np.zeros_like(sar_norm, dtype=np.float32)

        # Ensure exact 256x256 dimensions
        if cloudy_opt.shape[1:] != (256, 256):
            cloudy_opt = cloudy_opt[:, :256, :256]
            cloud_mask = cloud_mask[:, :256, :256]
            clear_opt = clear_opt[:, :256, :256]
            sar_norm = sar_norm[:, :256, :256]

        # Assemble Input X = [Green, Red, NIR, CloudMask, SAR_VV, SAR_VH] -> (6, H, W)
        x_np = np.concatenate([cloudy_opt, cloud_mask, sar_norm], axis=0).astype(np.float32)
        # Target Y = [Green, Red, NIR] -> (3, H, W)
        y_np = clear_opt.astype(np.float32)

        # Random spatial crop (training speed; full 256x256 when crop_size is None)
        if self.crop_size is not None and self.crop_size < x_np.shape[1]:
            h_in, w_in = x_np.shape[1], x_np.shape[2]
            top = int(np.random.randint(0, h_in - self.crop_size + 1))
            left = int(np.random.randint(0, w_in - self.crop_size + 1))
            x_np = np.ascontiguousarray(x_np[:, top : top + self.crop_size, left : left + self.crop_size])
            y_np = np.ascontiguousarray(y_np[:, top : top + self.crop_size, left : left + self.crop_size])
            cloud_mask = np.ascontiguousarray(
                cloud_mask[:, top : top + self.crop_size, left : left + self.crop_size]
            )

        # Geometric Augmentation (Flips / 90° Rotations ONLY)
        if self.augment:
            x_np, y_np, cloud_mask = self._apply_geometric_aug(x_np, y_np, cloud_mask)

        x_t = torch.from_numpy(x_np)
        y_t = torch.from_numpy(y_np)
        mask_t = torch.from_numpy(cloud_mask)
        transform_t = torch.tensor(transform_tuple, dtype=torch.float64)

        return {
            "x": x_t,
            "y": y_t,
            "mask": mask_t,
            "sar": x_t[4:6].clone(),
            "cloudy_optical": x_t[0:3].clone(),
            "clear_optical": y_t,
            "pair_id": pair_id,
            "scene_id": str(row["scene_id"]),
            "patch_id": str(row["patch_id"]),
            "transform": transform_t,
            "crs": crs_str,
        }

    def _apply_geometric_aug(
        self, x: np.ndarray, y: np.ndarray, mask: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Apply random dihedral transformations (flips + 90 deg rotations)."""
        # Horizontal flip
        if np.random.rand() > 0.5:
            x = np.flip(x, axis=2)
            y = np.flip(y, axis=2)
            mask = np.flip(mask, axis=2)
        # Vertical flip
        if np.random.rand() > 0.5:
            x = np.flip(x, axis=1)
            y = np.flip(y, axis=1)
            mask = np.flip(mask, axis=1)
        # 90 deg rotations
        k = np.random.randint(0, 4)
        if k > 0:
            x = np.rot90(x, k=k, axes=(1, 2))
            y = np.rot90(y, k=k, axes=(1, 2))
            mask = np.rot90(mask, k=k, axes=(1, 2))

        return np.ascontiguousarray(x), np.ascontiguousarray(y), np.ascontiguousarray(mask)


def create_dataloader(
    dataset: SatelliteFusionDataset,
    batch_size: int = 8,
    shuffle: bool = True,
    is_windows: bool = True,
) -> DataLoader:
    """Create DataLoader honoring Windows num_workers=0 constraint."""
    num_workers = 0 if is_windows else 4
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
