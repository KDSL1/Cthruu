"""Stage 1 tests: Kaggle 2xT4 workflow and canonical config-name consistency across notebooks."""

from __future__ import annotations

import json
import re
from pathlib import Path
import yaml

from cthru.paths import resolve_path

KAGGLE_README = resolve_path("kaggle/README.md")
KAGGLE_NB = resolve_path("kaggle/cthru_kaggle_train.ipynb")
COLAB_NB = resolve_path("notebooks/colab_phase4.ipynb")
CANONICAL_CONFIGS = ("unet_opt_mask", "unet_sar_opt_mask", "cgan_sar_opt_mask")


def _extract_code_cells(nb_path: Path) -> list[str]:
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    return ["".join(c.get("source", [])) for c in nb["cells"] if c.get("cell_type") == "code"]


def test_kaggle_readme_covers_upload_2xt4_and_resume():
    assert KAGGLE_README.exists(), "Missing kaggle/README.md"
    text = KAGGLE_README.read_text(encoding="utf-8")
    assert "colab_pack.zip" in text
    assert "cthru_code.zip" in text
    assert "T4 x2" in text or "2x" in text
    assert "/kaggle/working/runs" in text
    assert "RESUME_FROM_DIR" in text
    assert "--resume" in text
    assert "Scene 112" in text


def test_kaggle_notebook_valid_syntax_and_contracts():
    assert KAGGLE_NB.exists(), "Missing kaggle/cthru_kaggle_train.ipynb"
    code_cells = _extract_code_cells(KAGGLE_NB)
    assert len(code_cells) >= 6

    for idx, src in enumerate(code_cells):
        compile(src, f"kaggle_cell_{idx}", "exec")

    settings = code_cells[0]
    for cfg_name in CANONICAL_CONFIGS:
        assert f'"{cfg_name}"' in settings
        cfg_yaml = resolve_path(f"configs/{cfg_name}.yaml")
        assert cfg_yaml.exists()
        cfg_obj = yaml.safe_load(cfg_yaml.read_text(encoding="utf-8"))
        assert cfg_obj["experiment_name"] == cfg_name

    assert "MAX_MINUTES = None" in settings
    assert 'WORK_DIR = "/kaggle/working"' in settings
    assert "RESUME_FROM_DIR" in settings

    all_code = "\n".join(code_cells)
    assert "--resume" in all_code
    assert "--ddp" in all_code
    assert "cloud_train_matrix.py" in all_code
    assert "verify_colab_pack" in all_code
    # Must never execute --final-test in code cells
    non_comment_code = "\n".join(
        line for line in all_code.splitlines() if not line.strip().startswith("#")
    )
    assert "--final-test" not in non_comment_code


def test_colab_notebook_canonical_config_names_match_yaml():
    code_cells = _extract_code_cells(COLAB_NB)
    for idx, src in enumerate(code_cells):
        compile(src, f"colab_cell_{idx}", "exec")

    settings = code_cells[0]
    # Canonical keys in CONFIG_SPEC match configs/*.yaml experiment_name
    spec_block = re.search(r"CONFIG_SPEC\s*=\s*\{(.*?)\}", settings, flags=re.S)
    assert spec_block is not None
    keys = re.findall(r'"([^"]+)"\s*:\s*\("([^"]+)"', spec_block.group(1))
    assert {k for k, _ in keys} == set(CANONICAL_CONFIGS)
    for k, yaml_rel in keys:
        cfg_obj = yaml.safe_load(resolve_path(yaml_rel).read_text(encoding="utf-8"))
        assert cfg_obj["experiment_name"] == k
