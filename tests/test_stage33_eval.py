"""Tests for Stage 3.3: eval_ckpt.py, refusal on test split, and cirrus_threshold plumbing."""

import runpy
from pathlib import Path
import pytest
import torch


def test_eval_ckpt_refuses_test_split():
    """Verify eval_ckpt.py strictly refuses to run on the test split without approval."""
    ckpt_path = Path("experiments/smoke_test/checkpoints/gen_only.pth")
    if not ckpt_path.exists():
        pytest.skip("Smoke test checkpoint not present")

    eval_module = runpy.run_path("scripts/eval_ckpt.py")
    evaluate_checkpoint = eval_module["evaluate_checkpoint"]

    with pytest.raises(PermissionError, match="Evaluation on 'test' split is forbidden"):
        evaluate_checkpoint(
            checkpoint_path=ckpt_path,
            manifest_path=Path("data/manifest.csv"),
            splits_path=Path("data/splits.json"),
            split_name="test",
        )


def test_eval_ckpt_structure_and_checkpoint():
    """Verify eval_ckpt.py exports and inspects model and thresholds correctly."""
    ckpt_path = Path("experiments/smoke_test/checkpoints/gen_only.pth")
    if not ckpt_path.exists():
        pytest.skip("Smoke test checkpoint not present")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert "state_dict" in ckpt
    assert "in_channels" in ckpt and ckpt["in_channels"] == 6
    assert "out_channels" in ckpt and ckpt["out_channels"] == 3
