"""Phase 6 evidence-preserving fusion and MC Dropout uncertainty estimation."""

from .fusion import (
    DEFAULT_UNCERTAINTY_CONFIG_PATH,
    PROVENANCE_ESTIMATED,
    PROVENANCE_INSUFFICIENT,
    PROVENANCE_LEGEND,
    PROVENANCE_OBSERVED,
    composite_diffusion_samples,
    diffusion_predict,
    fuse_evidence_preserving,
    fuse_model_prediction,
    has_active_dropout,
    load_uncertainty_config,
    mc_dropout_predict,
    save_calibrated_threshold,
    write_fused_geotiff,
)

__all__ = [
    "DEFAULT_UNCERTAINTY_CONFIG_PATH",
    "PROVENANCE_OBSERVED",
    "PROVENANCE_ESTIMATED",
    "PROVENANCE_INSUFFICIENT",
    "PROVENANCE_LEGEND",
    "has_active_dropout",
    "load_uncertainty_config",
    "save_calibrated_threshold",
    "mc_dropout_predict",
    "diffusion_predict",
    "composite_diffusion_samples",
    "fuse_model_prediction",
    "fuse_evidence_preserving",
    "write_fused_geotiff",
]
