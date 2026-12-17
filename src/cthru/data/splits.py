"""Scene-based train / validation / test splitting for SEN12MS-CR."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import yaml


def split_by_scenes(
    manifest_csv: Path | str,
    output_json: Path | str,
    train_scenes: Optional[List[str]] = None,
    val_scenes: Optional[List[str]] = None,
    test_scenes: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Split manifest pairs into train, val, and test strictly by scene_id."""
    manifest_csv = Path(manifest_csv)
    output_json = Path(output_json)

    if not manifest_csv.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_csv}")

    df = pd.read_csv(manifest_csv, dtype={"scene_id": str})
    if df.empty:
        raise ValueError("Manifest is empty.")

    if train_scenes is None:
        train_scenes = ["102", "104", "107", "116"]
    if val_scenes is None:
        val_scenes = ["108"]
    if test_scenes is None:
        test_scenes = ["112"]

    train_scenes = [str(s) for s in train_scenes]
    val_scenes = [str(s) for s in val_scenes]
    test_scenes = [str(s) for s in test_scenes]

    train_df = df[df["scene_id"].isin(train_scenes)]
    val_df = df[df["scene_id"].isin(val_scenes)]
    test_df = df[df["scene_id"].isin(test_scenes)]

    splits = {
        "train": train_df["pair_id"].tolist(),
        "val": val_df["pair_id"].tolist(),
        "test": test_df["pair_id"].tolist(),
        "scenes": {
            "train": train_scenes,
            "val": val_scenes,
            "test": test_scenes,
        },
        "counts": {
            "train": len(train_df),
            "val": len(val_df),
            "test": len(test_df),
            "total": len(df),
        },
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2)

    return splits


# For backward compatibility
split_by_region = split_by_scenes


def _resolve_manifest_path(path_str: str, data_root: Path) -> Path:
    """Resolve a manifest raster path relative to data_root if needed."""
    p = Path(path_str)
    if p.is_absolute() and p.exists():
        return p
    cand = data_root / p
    if cand.exists():
        return cand
    parts = p.parts
    for idx, part in enumerate(parts):
        if part.lower() in ("data", "raw", "sen12mscr"):
            cand2 = data_root / Path(*parts[idx:])
            if cand2.exists():
                return cand2
    return p if p.is_absolute() else cand


def _extract_scene_and_patch_from_filename(filename: str) -> tuple[Optional[str], Optional[str]]:
    """Extract (scene_id, patch_id) from a SEN12MS-CR GeoTIFF filename."""
    import re

    m = re.search(r"_(?:s1|s2_cloudy|s2)_(\d+)_p(\d+)\.tif$", filename)
    if m:
        return m.group(1), m.group(2)
    return None, None


def verify_splits(
    splits_json: Path | str,
    manifest_csv: Path | str,
    data_root: Path | str = ".",
) -> Dict[str, Any]:
    """Verify zero scene/pair leakage across splits and disk existence of all 3 modalities.

    Returns a structured report dict with ``ok: bool``, ``errors: list[str]``,
    ``split_counts``, ``per_split_scenes``, and ``per_scene_counts``.
    """
    splits_path = Path(splits_json)
    manifest_path = Path(manifest_csv)
    root_path = Path(data_root)

    errors: List[str] = []
    if not splits_path.exists():
        raise FileNotFoundError(f"Splits JSON not found: {splits_path}")
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest CSV not found: {manifest_path}")

    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    df = pd.read_csv(manifest_path, dtype={"pair_id": str, "scene_id": str, "patch_id": str})

    if df["pair_id"].duplicated().any():
        dups = df[df["pair_id"].duplicated()]["pair_id"].tolist()[:10]
        errors.append(f"Duplicate pair_id rows found in manifest.csv: {dups}")

    manifest_by_id = df.set_index("pair_id", drop=False).to_dict(orient="index")

    split_names = ("train", "val", "test")
    split_pair_sets: Dict[str, set[str]] = {}
    per_split_scenes: Dict[str, List[str]] = {}
    per_split_file_scenes: Dict[str, set[str]] = {}
    per_scene_counts: Dict[str, Dict[str, int]] = {}
    split_counts: Dict[str, int] = {}
    missing_from_manifest: List[str] = []
    missing_on_disk: List[Dict[str, str]] = []
    modality_mismatches: List[str] = []

    for name in split_names:
        if name not in splits or not isinstance(splits[name], list):
            errors.append(f"Splits JSON missing list key '{name}'.")
            split_pair_sets[name] = set()
            per_split_scenes[name] = []
            per_split_file_scenes[name] = set()
            per_scene_counts[name] = {}
            split_counts[name] = 0
            continue

        pair_list = [str(pid) for pid in splits[name]]
        split_counts[name] = len(pair_list)

        # Duplicate pair_ids inside a single split
        if len(pair_list) != len(set(pair_list)):
            errors.append(
                f"Duplicate pair_ids within split '{name}' "
                f"({len(pair_list)} entries vs {len(set(pair_list))} unique)."
            )
        split_pair_sets[name] = set(pair_list)

        scene_counter: Dict[str, int] = {}
        file_scenes: set[str] = set()

        for pid in pair_list:
            row = manifest_by_id.get(pid)
            if row is None:
                missing_from_manifest.append(f"{name}:{pid}")
                continue

            sc = str(row["scene_id"])
            pt = str(row["patch_id"])
            scene_counter[sc] = scene_counter.get(sc, 0) + 1

            s1_p = _resolve_manifest_path(str(row["sar_vv_path"]), root_path)
            s1_vh_p = _resolve_manifest_path(str(row["sar_vh_path"]), root_path)
            s2c_p = _resolve_manifest_path(str(row["cloudy_optical_path"]), root_path)
            s2f_p = _resolve_manifest_path(str(row["clear_optical_path"]), root_path)

            for mod_label, fpath in (
                ("s1_vv", s1_p),
                ("s1_vh", s1_vh_p),
                ("s2_cloudy", s2c_p),
                ("s2_clear", s2f_p),
            ):
                if not fpath.exists() or not fpath.is_file() or fpath.stat().st_size == 0:
                    missing_on_disk.append(
                        {"split": name, "pair_id": pid, "modality": mod_label, "path": str(fpath)}
                    )

            # Verify three distinct modality paths and consistent (scene, patch) in filenames
            if s2c_p.resolve() == s2f_p.resolve() or s1_p.resolve() == s2c_p.resolve() or s1_p.resolve() == s2f_p.resolve():
                modality_mismatches.append(f"{pid}: non-distinct modality file paths")

            for mod_label, fpath in (("s1", s1_p), ("s2_cloudy", s2c_p), ("s2", s2f_p)):
                f_sc, f_pt = _extract_scene_and_patch_from_filename(fpath.name)
                if f_sc is not None:
                    file_scenes.add(f_sc)
                    if f_sc != sc or f_pt != pt:
                        modality_mismatches.append(
                            f"{pid} ({mod_label}): filename ({f_sc}, p{f_pt}) != manifest ({sc}, p{pt})"
                        )

        per_scene_counts[name] = dict(sorted(scene_counter.items(), key=lambda kv: (int(kv[0]) if kv[0].isdigit() else 10**9, kv[0])))
        per_split_scenes[name] = list(per_scene_counts[name].keys())
        per_split_file_scenes[name] = file_scenes

    # Pair-level leakage check across splits
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        pair_overlap = sorted(split_pair_sets[a] & split_pair_sets[b])
        if pair_overlap:
            errors.append(f"Pair leakage between '{a}' and '{b}': {len(pair_overlap)} overlapping pair_ids (e.g. {pair_overlap[:5]})")

    # Scene-level leakage check (manifest scene_id)
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        scene_overlap = sorted(set(per_split_scenes[a]) & set(per_split_scenes[b]))
        if scene_overlap:
            errors.append(f"SCENE LEAKAGE (manifest) between '{a}' and '{b}': overlapping scenes {scene_overlap}")

    # Scene-level leakage check (parsed from disk filenames)
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        file_scene_overlap = sorted(per_split_file_scenes[a] & per_split_file_scenes[b])
        if file_scene_overlap:
            errors.append(f"SCENE LEAKAGE (filenames) between '{a}' and '{b}': overlapping scenes {file_scene_overlap}")

    # Declared splits["scenes"] consistency check
    declared_scenes = splits.get("scenes", {})
    if isinstance(declared_scenes, dict):
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            dec_a = {str(s) for s in declared_scenes.get(a, [])}
            dec_b = {str(s) for s in declared_scenes.get(b, [])}
            dec_overlap = sorted(dec_a & dec_b)
            if dec_overlap:
                errors.append(f"SCENE LEAKAGE (declared metadata) between '{a}' and '{b}': {dec_overlap}")
        for name in split_names:
            dec_set = {str(s) for s in declared_scenes.get(name, [])}
            actual_set = set(per_split_scenes[name])
            if dec_set and not actual_set.issubset(dec_set):
                errors.append(
                    f"Split '{name}' contains tiles from undeclared scenes: "
                    f"actual={sorted(actual_set)} vs declared={sorted(dec_set)}"
                )

    if missing_from_manifest:
        errors.append(f"{len(missing_from_manifest)} split pair_ids missing from manifest.csv (e.g. {missing_from_manifest[:5]})")
    if missing_on_disk:
        errors.append(f"{len(missing_on_disk)} modality files missing or empty on disk (e.g. {missing_on_disk[:5]})")
    if modality_mismatches:
        errors.append(f"{len(modality_mismatches)} modality/filename mismatches (e.g. {modality_mismatches[:5]})")

    return {
        "ok": len(errors) == 0,
        "splits_json": str(splits_path),
        "manifest_csv": str(manifest_path),
        "split_counts": split_counts,
        "total_split_tiles": sum(split_counts.values()),
        "manifest_rows": len(df),
        "per_split_scenes": per_split_scenes,
        "per_scene_counts": per_scene_counts,
        "missing_from_manifest_count": len(missing_from_manifest),
        "missing_on_disk_count": len(missing_on_disk),
        "modality_mismatch_count": len(modality_mismatches),
        "errors": errors,
    }
