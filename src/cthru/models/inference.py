"""Model loading, checkpoint metadata validation, inference, and seamless compositing utilities."""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch

from cthru.data.geospatial import tile as tile_array, untile as untile_array
from cthru.data.preprocess import (
    DEFAULT_PREPROCESS_CONFIG_PATH,
    PreprocessConfig,
    load_preprocess_config,
    normalize_sar_vv_vh,
)
from cthru.data.raster import VALID_MASK_MODES, extract_s2_bands_and_mask
from cthru.models.unet import Pix2PixGenerator, SARConditionedUNet


def read_checkpoint_metadata(checkpoint_path: Path | str) -> Dict[str, Any]:
    """Read training and preprocessing metadata from a checkpoint.

    Checkpoints saved prior to Phase 3 (lacking ``preprocess_config`` /
    ``preprocess_version``) are flagged with ``legacy_preprocessing: True``.
    """
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        return {
            "mask_mode": "brightness_cirrus",
            "sar_off": False,
            "cirrus_threshold": 0.015,
            "epochs": 1,
            "in_channels": 6,
            "out_channels": 3,
            "ngf": 64,
            "preprocess_version": "legacy_v1",
            "preprocess_config_sha256": None,
            "legacy_preprocessing": True,
        }

    preprocess_meta = ckpt.get("preprocess_config")
    has_v2_preprocess = isinstance(preprocess_meta, dict) and "sar_vh_db_min" in preprocess_meta

    return {
        "mask_mode": str(ckpt.get("mask_mode", "brightness_cirrus")),
        "sar_off": bool(ckpt.get("sar_off", False)),
        "cirrus_threshold": float(ckpt.get("cirrus_threshold", 0.015)),
        "epochs": int(ckpt.get("best_epoch", ckpt.get("epoch", ckpt.get("epochs", 1)))),
        "in_channels": int(ckpt.get("in_channels", 6)),
        "out_channels": int(ckpt.get("out_channels", 3)),
        "ngf": int(ckpt.get("ngf", 64)),
        "preprocess_version": str(preprocess_meta.get("preprocess_version", "2.0")) if has_v2_preprocess else "legacy_v1",
        "preprocess_config_sha256": preprocess_meta.get("config_sha256") if has_v2_preprocess else None,
        "preprocess_config": preprocess_meta if has_v2_preprocess else None,
        "legacy_preprocessing": not has_v2_preprocess,
    }


def validate_checkpoint_config(
    ckpt_meta: Dict[str, Any],
    mask_mode: Optional[str] = None,
    sar_off: Optional[bool] = None,
    cirrus_threshold: Optional[float] = None,
    force: bool = False,
) -> Tuple[str, bool, float]:
    """Resolve effective (mask_mode, sar_off, cirrus_threshold) against checkpoint metadata.

    Refuses any explicit mismatch with ValueError unless force=True.
    """
    ckpt_mask_mode = str(ckpt_meta.get("mask_mode", "brightness_cirrus"))
    ckpt_sar_off = bool(ckpt_meta.get("sar_off", False))
    ckpt_cirrus = float(ckpt_meta.get("cirrus_threshold", 0.015))

    eff_mask_mode = ckpt_mask_mode if mask_mode is None else str(mask_mode)
    eff_sar_off = ckpt_sar_off if sar_off is None else bool(sar_off)
    eff_cirrus = ckpt_cirrus if cirrus_threshold is None else float(cirrus_threshold)

    if eff_mask_mode not in VALID_MASK_MODES:
        raise ValueError(f"Invalid mask_mode {eff_mask_mode!r}; expected one of {VALID_MASK_MODES}")

    mismatches = []
    if mask_mode is not None and eff_mask_mode != ckpt_mask_mode:
        mismatches.append(f"mask_mode requested={eff_mask_mode!r} vs checkpoint={ckpt_mask_mode!r}")
    if sar_off is not None and eff_sar_off != ckpt_sar_off:
        mismatches.append(f"sar_off requested={eff_sar_off} vs checkpoint={ckpt_sar_off}")
    if (
        cirrus_threshold is not None
        and eff_mask_mode == "brightness_cirrus"
        and abs(eff_cirrus - ckpt_cirrus) > 1e-6
    ):
        mismatches.append(f"cirrus_threshold requested={eff_cirrus:.4f} vs checkpoint={ckpt_cirrus:.4f}")

    if mismatches and not force:
        raise ValueError(
            "Checkpoint metadata mismatch (pass --force / enable force override to proceed): "
            + "; ".join(mismatches)
        )

    return eff_mask_mode, eff_sar_off, eff_cirrus


def load_generator(checkpoint_path: Path | str, device: torch.device) -> Pix2PixGenerator:
    """Load generator weights from gen_only.pth or full training checkpoint."""
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)

    if "state_dict" in ckpt:
        state_dict = ckpt["state_dict"]
        in_nc = ckpt.get("in_channels", 6)
        out_nc = ckpt.get("out_channels", 3)
        ngf = ckpt.get("ngf", 64)
    elif "net_g" in ckpt:
        state_dict = ckpt["net_g"]
        in_nc = 6
        out_nc = 3
        ngf = 64
    else:
        state_dict = ckpt
        in_nc = 6
        out_nc = 3
        ngf = 64

    gen = Pix2PixGenerator(in_channels=in_nc, out_channels=out_nc, ngf=ngf)
    gen.load_state_dict(state_dict)
    gen.to(device)
    gen.eval()
    return gen


def predict_tile(
    generator: Pix2PixGenerator,
    cloudy_s2_data: np.ndarray,
    sar_s1_data: Optional[np.ndarray],
    device: torch.device,
    preprocess_config: Optional[PreprocessConfig | Path | str] = None,
    brightness_thresh: Optional[float] = None,
    cirrus_thresh: Optional[float] = None,
    mask_mode: Optional[str] = None,
    sar_off: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run inference on a single aligned 256x256 patch using configs/preprocess.yaml.

    Supports both 13-band and 3-band optical inputs (3-band uses brightness_only rule).
    When sar_off=True, channels 4 and 5 (SAR VV/VH) are zeroed out in the generator input.

    Returns:
        pred_rgb_nir: (3, H, W) in [0, 1]
        composite_rgb_nir: (3, H, W) in [0, 1] (blends clear input where cloud_mask == 0)
        cloud_mask: (1, H, W) binary mask (1.0 = cloud)
    """
    if isinstance(preprocess_config, PreprocessConfig):
        cfg = preprocess_config
    elif preprocess_config is None:
        cfg = load_preprocess_config(DEFAULT_PREPROCESS_CONFIG_PATH)
    else:
        cfg = load_preprocess_config(preprocess_config)

    rgb_nir, mask, _, _ = extract_s2_bands_and_mask(
        cloudy_s2_data,
        scale_factor=cfg.s2_scale_factor,
        brightness_thresh=cfg.cloud_brightness_thresh if brightness_thresh is None else brightness_thresh,
        cirrus_thresh=cfg.cloud_cirrus_thresh if cirrus_thresh is None else cirrus_thresh,
        mask_mode=cfg.default_mask_mode if mask_mode is None else mask_mode,
    )

    _, h, w = rgb_nir.shape
    if sar_off or sar_s1_data is None:
        sar_norm = np.zeros((2, h, w), dtype=np.float32)
    else:
        sar_arr = sar_s1_data if sar_s1_data.shape[0] >= 2 else np.concatenate([sar_s1_data, sar_s1_data], axis=0)
        sar_norm = normalize_sar_vv_vh(sar_arr, cfg)

    x_np = np.concatenate([rgb_nir, mask, sar_norm], axis=0)
    x_tensor = torch.from_numpy(x_np).float().unsqueeze(0).to(device)

    with torch.no_grad():
        pred_tensor = generator(x_tensor)

    pred_np = pred_tensor.squeeze(0).cpu().numpy().clip(0.0, 1.0)
    composite = np.where(mask > 0.5, pred_np, rgb_nir).astype(np.float32)

    return pred_np, composite, mask


def load_any_generator(checkpoint_path: Path | str, device: torch.device) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    """Load either a Phase 4/5 SARConditionedUNet/CGAN generator or a legacy Pix2PixGenerator."""
    checkpoint_path = Path(checkpoint_path)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and ckpt.get("architecture") in ("SARConditionedUNet", "SARConditionedCGAN"):
        model = SARConditionedUNet(
            in_channels=int(ckpt["in_channels"]),
            out_channels=int(ckpt.get("out_channels", 3)),
            base_channels=int(ckpt.get("base_channels", 64)),
            depth=int(ckpt.get("depth", 4)),
            dropout=float(ckpt.get("dropout", 0.2)),
        ).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        return model, ckpt
    gen = load_generator(checkpoint_path, device)
    meta = ckpt if isinstance(ckpt, dict) else {}
    return gen, meta


def _cpu_tile_worker(args: Tuple[str, List[np.ndarray], int, bool]) -> List[np.ndarray]:
    """Worker function for CPU multiprocessing tiled inference."""
    ckpt_path_str, x_tiles, batch_size, use_sar_model = args
    dev = torch.device("cpu")
    model, _ = load_any_generator(ckpt_path_str, dev)
    preds: List[np.ndarray] = []
    bs = max(1, int(batch_size))
    with torch.no_grad():
        for i in range(0, len(x_tiles), bs):
            chunk = x_tiles[i : i + bs]
            batch_np = np.stack([t if use_sar_model else t[0:4] for t in chunk], axis=0)
            batch_t = torch.from_numpy(batch_np).float().to(dev)
            out = model(batch_t).cpu().numpy().clip(0.0, 1.0).astype(np.float32)
            for j in range(out.shape[0]):
                preds.append(out[j])
    return preds


def predict_scene_parallel(
    generator: Optional[torch.nn.Module],
    cloudy_s2_data: np.ndarray,
    sar_s1_data: Optional[np.ndarray],
    device: torch.device,
    *,
    checkpoint_path: Optional[Path | str] = None,
    preprocess_config: Optional[PreprocessConfig | Path | str] = None,
    brightness_thresh: Optional[float] = None,
    cirrus_thresh: Optional[float] = None,
    mask_mode: Optional[str] = None,
    sar_off: bool = False,
    tile_size: int = 256,
    overlap: int = 32,
    batch_size: int = 4,
    workers: int = 1,
    use_sar_model: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parallel scene-scale tiled inference with cosine-weighted seam-free blending.

    - Supports batched GPU (or CPU) inference via `batch_size`, and CPU multiprocessing
      via `workers > 1` (requires `checkpoint_path` when `workers > 1` on CPU).
    - Blends overlapping tiles using 2D cosine/Hann weights (`untile(..., blend=True)`).
    - Preserves clear pixels outside the cloud mask BYTE-IDENTICAL to the calibrated
      optical input (`np.where(mask > 0.5, pred_scene, rgb_nir)`).
    """
    if isinstance(preprocess_config, PreprocessConfig):
        cfg = preprocess_config
    elif preprocess_config is None:
        cfg = load_preprocess_config(DEFAULT_PREPROCESS_CONFIG_PATH)
    else:
        cfg = load_preprocess_config(preprocess_config)

    rgb_nir, mask, _, _ = extract_s2_bands_and_mask(
        cloudy_s2_data,
        scale_factor=cfg.s2_scale_factor,
        brightness_thresh=cfg.cloud_brightness_thresh if brightness_thresh is None else brightness_thresh,
        cirrus_thresh=cfg.cloud_cirrus_thresh if cirrus_thresh is None else cirrus_thresh,
        mask_mode=cfg.default_mask_mode if mask_mode is None else mask_mode,
    )

    _, h, w = rgb_nir.shape
    if sar_off or sar_s1_data is None:
        sar_norm = np.zeros((2, h, w), dtype=np.float32)
    else:
        sar_arr = sar_s1_data if sar_s1_data.shape[0] >= 2 else np.concatenate([sar_s1_data, sar_s1_data], axis=0)
        sar_norm = normalize_sar_vv_vh(sar_arr, cfg)

    full_x = np.concatenate([rgb_nir, mask, sar_norm], axis=0).astype(np.float32)  # (6, H, W)
    eff_tile = min(int(tile_size), h, w)
    eff_overlap = min(int(overlap), max(0, eff_tile // 2))
    x_tiles, positions = tile_array(full_x, size=eff_tile, overlap=eff_overlap)

    n_workers = max(1, int(workers))
    bs = max(1, int(batch_size))

    if device.type == "cpu" and n_workers > 1 and len(x_tiles) > 1:
        n_shards = min(n_workers, len(x_tiles))
        shards: List[List[np.ndarray]] = [[] for _ in range(n_shards)]
        shard_indices: List[List[int]] = [[] for _ in range(n_shards)]
        for idx, t_arr in enumerate(x_tiles):
            s = idx % n_shards
            shards[s].append(t_arr)
            shard_indices[s].append(idx)

        use_processes = (sys.platform != "win32") and (checkpoint_path is not None)
        pred_tiles: List[Optional[np.ndarray]] = [None] * len(x_tiles)
        ran_mp = False
        if use_processes:
            try:
                tasks = [(str(checkpoint_path), shards[s], bs, bool(use_sar_model)) for s in range(n_shards)]
                with ProcessPoolExecutor(max_workers=n_shards) as ex:
                    for s, shard_out in enumerate(ex.map(_cpu_tile_worker, tasks)):
                        for local_k, global_idx in enumerate(shard_indices[s]):
                            pred_tiles[global_idx] = shard_out[local_k]
                ran_mp = True
            except Exception:
                ran_mp = False

        if not ran_mp:
            if generator is None:
                if checkpoint_path is None:
                    raise ValueError("Either generator or checkpoint_path must be provided.")
                generator, _ = load_any_generator(checkpoint_path, device)
            generator.eval()

            def _run_shard_thread(shard_tiles: List[np.ndarray]) -> List[np.ndarray]:
                out_list: List[np.ndarray] = []
                with torch.no_grad():
                    for i in range(0, len(shard_tiles), bs):
                        chunk = shard_tiles[i : i + bs]
                        batch_np = np.stack([t if use_sar_model else t[0:4] for t in chunk], axis=0)
                        batch_t = torch.from_numpy(batch_np).float().to(device)
                        out = generator(batch_t).detach().cpu().numpy().clip(0.0, 1.0).astype(np.float32)
                        for j in range(out.shape[0]):
                            out_list.append(out[j])
                return out_list

            with ThreadPoolExecutor(max_workers=n_shards) as ex:
                for s, shard_out in enumerate(ex.map(_run_shard_thread, shards)):
                    for local_k, global_idx in enumerate(shard_indices[s]):
                        pred_tiles[global_idx] = shard_out[local_k]
        final_pred_tiles = [p for p in pred_tiles if p is not None]
    else:
        if generator is None:
            if checkpoint_path is None:
                raise ValueError("Either generator or checkpoint_path must be provided.")
            generator, _ = load_any_generator(checkpoint_path, device)
        generator.eval()
        final_pred_tiles = []
        with torch.no_grad():
            for i in range(0, len(x_tiles), bs):
                chunk = x_tiles[i : i + bs]
                batch_np = np.stack([t if use_sar_model else t[0:4] for t in chunk], axis=0)
                batch_t = torch.from_numpy(batch_np).float().to(device)
                out = generator(batch_t).detach().cpu().numpy().clip(0.0, 1.0).astype(np.float32)
                for j in range(out.shape[0]):
                    final_pred_tiles.append(out[j])

    pred_scene = untile_array(final_pred_tiles, positions, out_shape=(3, h, w)).clip(0.0, 1.0).astype(np.float32)
    # Strict byte-identical preservation of clear pixels outside the cloud mask
    composite = np.where(mask > 0.5, pred_scene, rgb_nir).astype(np.float32)
    return pred_scene, composite, mask
