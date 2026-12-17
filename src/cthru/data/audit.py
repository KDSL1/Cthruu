"""Read-only dataset audit and manifest generator for SEN12MS-CR (Phase 1).

Reuses scene/patch discovery from ``cthru.data.manifest`` (no duplicated
layout logic). Never writes to or modifies anything under ``data/raw``.
Writes derived audit results to ``data/processed/data_manifest.json``.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from cthru.data.manifest import SEN12MSCR_MODALITIES, discover_sen12mscr_modalities
from cthru.paths import resolve_path

PARTIAL_ARCHIVE_STATUS = "partial archive, cannot be verified"


def compute_file_hash(path: Path, algorithm: str = "sha256", chunk_size: int = 1024 * 1024) -> str:
    """Compute hex digest of a file using streaming reads."""
    h = hashlib.new(algorithm)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_supporting_document(doc_path: Path) -> Dict[str, Any]:
    """Read official SEN12MS-CR SupportingDocument.txt verbatim and parse its sections."""
    if not doc_path.exists():
        return {
            "source_file": str(doc_path),
            "present": False,
            "sections": {},
            "verbatim_text": None,
        }

    text = doc_path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    sections: Dict[str, str] = {}

    idx = 0
    current_heading: Optional[str] = None
    buffer: List[str] = []

    def _flush() -> None:
        if current_heading is not None:
            sections[current_heading] = "\n".join(buffer).strip()

    while idx < len(lines):
        line = lines[idx]
        next_line = lines[idx + 1] if (idx + 1) < len(lines) else ""
        if line.strip() and next_line.strip() and set(next_line.strip()) == {"="} and len(next_line.strip()) >= 3:
            _flush()
            current_heading = line.strip().rstrip(":")
            buffer = []
            idx += 2
            continue
        if current_heading is not None:
            buffer.append(line)
        idx += 1

    _flush()

    return {
        "source_file": str(doc_path),
        "present": True,
        "sections": sections,
        "verbatim_text": text,
    }


def parse_sha512_file(checksum_path: Path) -> Dict[str, str]:
    """Parse standard `<sha512>  <filename>` entries from checksums.sha512."""
    expected: Dict[str, str] = {}
    if not checksum_path.exists():
        return expected

    for raw_line in checksum_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(maxsplit=1)
        if len(parts) != 2:
            continue
        digest, fname = parts[0].strip().lower(), parts[1].strip()
        if fname.startswith("./"):
            fname = fname[2:]
        expected[fname] = digest
    return expected


def _is_partial_archive(path: Path, expected_sha512: Dict[str, str]) -> bool:
    """Detect partial .tar.gz archives (e.g., *_part.tar.gz or unlisted tarballs)."""
    name_lower = path.name.lower()
    if not name_lower.endswith(".tar.gz"):
        return False
    if "_part." in name_lower or name_lower.endswith("_part.tar.gz"):
        return True
    # Any .tar.gz not matching an official full-archive entry is treated as partial/unlisted
    return path.name not in expected_sha512


def _sort_scene_ids(scene_ids: List[str]) -> List[str]:
    return sorted(scene_ids, key=lambda s: (int(s) if s.isdigit() else 10**9, s))


def _sort_patch_ids(patch_ids: List[str]) -> List[str]:
    return sorted(patch_ids, key=lambda s: (int(s) if s.isdigit() else 10**9, s))


def audit_sen12mscr(
    raw_dir: Path | str = "data/raw/sen12mscr",
    output_json: Optional[Path | str] = "data/processed/data_manifest.json",
    compute_patch_checksums: bool = True,
) -> Dict[str, Any]:
    """Audit SEN12MS-CR raw directory read-only and write data_manifest.json."""
    raw_path = resolve_path(raw_dir)
    if not raw_path.exists() or not raw_path.is_dir():
        raise FileNotFoundError(f"SEN12MS-CR raw directory not found: {raw_path}")

    discovery = discover_sen12mscr_modalities(raw_path)
    scene_patches: Dict[str, Dict[str, Dict[str, Path]]] = discovery["scene_patches"]
    all_scenes = _sort_scene_ids(discovery["all_scenes"])
    common_scenes = _sort_scene_ids(discovery["common_scenes"])

    # Official documentation & checksums.sha512
    supporting_doc = parse_supporting_document(raw_path / "SupportingDocument.txt")
    expected_sha512 = parse_sha512_file(raw_path / "checksums.sha512")

    # Classify scenes, matched triplets, and unpaired patches/files
    scenes_report: Dict[str, Dict[str, Any]] = {}
    complete_scenes: List[str] = []
    partial_scenes: List[Dict[str, Any]] = []
    unpaired_scenes: List[Dict[str, Any]] = []
    matched_triplets: List[Dict[str, str]] = []
    unpaired_files: List[Dict[str, Any]] = []

    modality_totals = {"s1": 0, "s2_cloudy": 0, "s2": 0}
    matched_file_relpaths: set[str] = set()

    for scene_id in all_scenes:
        s1_map = scene_patches["s1"].get(scene_id, {})
        s2c_map = scene_patches["s2_cloudy"].get(scene_id, {})
        s2f_map = scene_patches["s2"].get(scene_id, {})

        modality_totals["s1"] += len(s1_map)
        modality_totals["s2_cloudy"] += len(s2c_map)
        modality_totals["s2"] += len(s2f_map)

        present_mods = [m for m, mp in (("s1", s1_map), ("s2_cloudy", s2c_map), ("s2", s2f_map)) if len(mp) > 0]
        missing_mods = [m for m in ("s1", "s2_cloudy", "s2") if m not in present_mods]

        s1_ids = set(s1_map.keys())
        s2c_ids = set(s2c_map.keys())
        s2f_ids = set(s2f_map.keys())
        union_ids = _sort_patch_ids(list(s1_ids | s2c_ids | s2f_ids))
        matched_ids = _sort_patch_ids(list(s1_ids & s2c_ids & s2f_ids))
        unpaired_patch_ids = [pid for pid in union_ids if pid not in set(matched_ids)]

        for pid in matched_ids:
            rel_s1 = s1_map[pid].relative_to(raw_path).as_posix()
            rel_s2c = s2c_map[pid].relative_to(raw_path).as_posix()
            rel_s2f = s2f_map[pid].relative_to(raw_path).as_posix()
            matched_file_relpaths.update((rel_s1, rel_s2c, rel_s2f))
            matched_triplets.append(
                {
                    "scene_id": scene_id,
                    "patch_id": pid,
                    "s1": rel_s1,
                    "s2_cloudy": rel_s2c,
                    "s2": rel_s2f,
                }
            )

        unpaired_patch_details: List[Dict[str, Any]] = []
        for pid in unpaired_patch_ids:
            present_for_patch = []
            missing_for_patch = []
            for mod_key, mp in (("s1", s1_map), ("s2_cloudy", s2c_map), ("s2", s2f_map)):
                if pid in mp:
                    present_for_patch.append(mod_key)
                else:
                    missing_for_patch.append(mod_key)
            unpaired_patch_details.append(
                {
                    "patch_id": pid,
                    "present": present_for_patch,
                    "missing": missing_for_patch,
                }
            )
            for mod_key, mp in (("s1", s1_map), ("s2_cloudy", s2c_map), ("s2", s2f_map)):
                if pid in mp:
                    unpaired_files.append(
                        {
                            "rel_path": mp[pid].relative_to(raw_path).as_posix(),
                            "scene_id": scene_id,
                            "patch_id": pid,
                            "modality": mod_key,
                            "missing_modalities": missing_for_patch,
                        }
                    )

        if not missing_mods and len(unpaired_patch_ids) == 0:
            status = "complete"
            complete_scenes.append(scene_id)
        elif not missing_mods:
            status = "partial"
            partial_scenes.append(
                {
                    "scene_id": scene_id,
                    "s1": len(s1_map),
                    "s2_cloudy": len(s2c_map),
                    "s2": len(s2f_map),
                    "matched_triplets": len(matched_ids),
                    "unpaired_patch_count": len(unpaired_patch_ids),
                    "note": (
                        f"Scene {scene_id} has all 3 modality folders but incomplete patch overlap "
                        f"(s1={len(s1_map)}, s2_cloudy={len(s2c_map)}, s2={len(s2f_map)}; "
                        f"{len(matched_ids)} matched triplets)."
                    ),
                }
            )
        else:
            status = "incomplete_missing_modality"
            note = (
                f"Scene {scene_id} missing modalities {missing_mods} "
                f"(s1={len(s1_map)}, s2_cloudy={len(s2c_map)}, s2={len(s2f_map)})."
            )
            if len(present_mods) >= 2 and len({len(s1_map), len(s2c_map), len(s2f_map)} - {0}) > 1:
                note += " Present modalities also have unequal patch counts (partial extraction)."
            unpaired_scenes.append(
                {
                    "scene_id": scene_id,
                    "present_modalities": present_mods,
                    "missing_modalities": missing_mods,
                    "s1": len(s1_map),
                    "s2_cloudy": len(s2c_map),
                    "s2": len(s2f_map),
                    "note": note,
                }
            )

        scenes_report[scene_id] = {
            "status": status,
            "present_modalities": present_mods,
            "missing_modalities": missing_mods,
            "counts": {
                "s1": len(s1_map),
                "s2_cloudy": len(s2c_map),
                "s2": len(s2f_map),
                "union_patches": len(union_ids),
                "matched_triplets": len(matched_ids),
                "unpaired_patches": len(unpaired_patch_ids),
            },
            "unpaired_patches": unpaired_patch_details,
        }

    # Walk EVERY file in raw_path to build complete file inventory + checksums
    files_inventory: List[Dict[str, Any]] = []
    auxiliary_files: List[Dict[str, Any]] = []
    archive_files: List[Dict[str, Any]] = []

    all_disk_files = sorted(
        (p for p in raw_path.rglob("*") if p.is_file()),
        key=lambda p: p.relative_to(raw_path).as_posix(),
    )

    modality_folder_lookup = {folder: mod for mod, (folder, _) in SEN12MSCR_MODALITIES.items()}

    for file_path in all_disk_files:
        rel_path = file_path.relative_to(raw_path).as_posix()
        size_bytes = file_path.stat().st_size
        top_part = file_path.relative_to(raw_path).parts[0]

        if file_path.suffix.lower() == ".tif" and top_part in modality_folder_lookup:
            mod_key = modality_folder_lookup[top_part]
            sha256_hex = compute_file_hash(file_path, "sha256") if compute_patch_checksums else None
            files_inventory.append(
                {
                    "rel_path": rel_path,
                    "category": "patch_tif",
                    "modality": mod_key,
                    "paired_in_triplet": rel_path in matched_file_relpaths,
                    "size_bytes": size_bytes,
                    "sha256": sha256_hex,
                }
            )
        elif _is_partial_archive(file_path, expected_sha512):
            archive_entry = {
                "rel_path": rel_path,
                "category": "partial_archive",
                "size_bytes": size_bytes,
                "checksum_status": PARTIAL_ARCHIVE_STATUS,
                "sha256": None,
                "sha512_verification": PARTIAL_ARCHIVE_STATUS,
            }
            archive_files.append(archive_entry)
            files_inventory.append(archive_entry)
        else:
            sha256_hex = compute_file_hash(file_path, "sha256")
            sha512_status = "not_listed_in_checksums_sha512"
            sha512_hex = None
            if file_path.name in expected_sha512:
                sha512_hex = compute_file_hash(file_path, "sha512")
                sha512_status = "verified" if sha512_hex == expected_sha512[file_path.name] else "mismatch"

            aux_entry = {
                "rel_path": rel_path,
                "category": "auxiliary_file",
                "size_bytes": size_bytes,
                "sha256": sha256_hex,
                "sha512": sha512_hex,
                "sha512_verification": sha512_status,
            }
            auxiliary_files.append(aux_entry)
            files_inventory.append(aux_entry)

    manifest: Dict[str, Any] = {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "SEN12MS-CR (ROIs2017_winter partial subset)",
        "raw_dir": str(raw_path),
        "raw_dir_modified": False,
        "summary": {
            "total_files_on_disk": len(all_disk_files),
            "radar_s1_patches": modality_totals["s1"],
            "cloudy_s2_patches": modality_totals["s2_cloudy"],
            "cloud_free_s2_patches": modality_totals["s2"],
            "total_tif_patches": sum(modality_totals.values()),
            "matched_triplets": len(matched_triplets),
            "unpaired_tif_files": len(unpaired_files),
            "all_scenes": all_scenes,
            "common_scenes": common_scenes,
            "complete_scenes": complete_scenes,
            "partial_scenes": partial_scenes,
            "unpaired_scenes": unpaired_scenes,
            "patch_checksums_computed": compute_patch_checksums,
        },
        "official_documentation": supporting_doc,
        "auxiliary_files": auxiliary_files,
        "archive_files": archive_files,
        "scenes": scenes_report,
        "matched_triplets": matched_triplets,
        "unpaired_files": unpaired_files,
        "files": files_inventory,
    }

    if output_json is not None:
        out_path = resolve_path(output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return manifest


def print_audit_report(manifest: Dict[str, Any], output_json: Optional[Path] = None) -> None:
    """Print concise, human-readable audit summary plus verbatim licence & citation."""
    s = manifest["summary"]
    print("=" * 78)
    print("C-THRU PHASE 1 DATASET AUDIT (SEN12MS-CR)")
    print("=" * 78)
    print(f"Raw directory:            {manifest['raw_dir']} (read-only)")
    if output_json is not None:
        print(f"Manifest written to:      {output_json}")
    print(f"Total files on disk:      {s['total_files_on_disk']}")
    print(f"Radar (s1) patches:       {s['radar_s1_patches']}")
    print(f"Cloudy (s2_cloudy):       {s['cloudy_s2_patches']}")
    print(f"Cloud-free (s2):          {s['cloud_free_s2_patches']}")
    print(f"Total .tif patches:       {s['total_tif_patches']}")
    print(f"Matched complete triplets:{s['matched_triplets']}")
    print(f"Unpaired .tif files:      {s['unpaired_tif_files']}")
    print(f"All scenes found:         {s['all_scenes']}")
    print(f"Common scenes (3 mods):   {s['common_scenes']}")
    print(f"Complete scenes:          {s['complete_scenes']}")

    print("\n--- Per-Scene Breakdown ---")
    for scene_id, info in manifest["scenes"].items():
        c = info["counts"]
        print(
            f"  Scene {scene_id:>3}: s1={c['s1']:>4}, s2_cloudy={c['s2_cloudy']:>4}, "
            f"s2={c['s2']:>4} | matched={c['matched_triplets']:>4}, "
            f"unpaired_patches={c['unpaired_patches']:>4} | status={info['status']}"
        )

    if s["partial_scenes"]:
        print("\n--- Partial Common Scenes ---")
        for item in s["partial_scenes"]:
            print(f"  - {item['note']}")

    if s["unpaired_scenes"]:
        print("\n--- Unpaired / Incomplete Scenes ---")
        for item in s["unpaired_scenes"]:
            print(f"  - {item['note']}")

    print("\n--- Auxiliary & Archive Checksum Status ---")
    for aux in manifest["auxiliary_files"]:
        print(
            f"  - {aux['rel_path']} ({aux['size_bytes']} B): "
            f"sha256={aux['sha256'][:16]}... | sha512={aux['sha512_verification']}"
        )
    for arc in manifest["archive_files"]:
        print(
            f"  - {arc['rel_path']} ({arc['size_bytes']} B): "
            f"{arc['checksum_status']}"
        )

    doc = manifest["official_documentation"]
    print("\n" + "=" * 78)
    print("OFFICIAL DATASET LICENCE & CITATION (VERBATIM FROM SupportingDocument.txt)")
    print("=" * 78)
    if doc["present"]:
        sections = doc["sections"]
        for key in ("Dataset name", "Year of publication", "Author", "License", "Associated publication", "Links", "Please note"):
            if key in sections:
                print(f"[{key}]\n{sections[key]}\n")
    else:
        print(f"WARNING: Official SupportingDocument.txt not found at {doc['source_file']}")
    print("=" * 78)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Read-only audit of SEN12MS-CR raw dataset and manifest generation."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw/sen12mscr"),
        help="Path to raw SEN12MS-CR folder (default: data/raw/sen12mscr)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/data_manifest.json"),
        help="Output path for data_manifest.json (default: data/processed/data_manifest.json)",
    )
    parser.add_argument(
        "--skip-patch-checksums",
        action="store_true",
        default=False,
        help="Skip SHA-256 hashing of individual .tif patches (default: False; full SHA-256 computed)",
    )
    args = parser.parse_args()

    out_resolved = resolve_path(args.output)
    manifest = audit_sen12mscr(
        raw_dir=args.raw_dir,
        output_json=out_resolved,
        compute_patch_checksums=not args.skip_patch_checksums,
    )
    print_audit_report(manifest, output_json=out_resolved)


if __name__ == "__main__":
    main()
