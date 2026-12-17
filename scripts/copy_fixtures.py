"""Copy small real patch fixtures from data/raw/sen12mscr into tests/fixtures/sen12mscr."""

from pathlib import Path
import shutil

RAW_BASE = Path("data/raw/sen12mscr")
FIXTURES_BASE = Path("tests/fixtures/sen12mscr")

SCENE_ID = "102"
PATCH_IDS = ["100", "101", "102", "103", "104"]


def copy_fixtures():
    if not RAW_BASE.exists():
        print(f"Error: {RAW_BASE} does not exist.")
        return

    s1_dir = RAW_BASE / "ROIs2017_winter_s1" / f"s1_{SCENE_ID}"
    s2c_dir = RAW_BASE / "ROIs2017_winter_s2_cloudy" / f"s2_cloudy_{SCENE_ID}"
    s2f_dir = RAW_BASE / "ROIs2017_winter_s2" / f"s2_{SCENE_ID}"

    dst_s1 = FIXTURES_BASE / "ROIs2017_winter_s1" / f"s1_{SCENE_ID}"
    dst_s2c = FIXTURES_BASE / "ROIs2017_winter_s2_cloudy" / f"s2_cloudy_{SCENE_ID}"
    dst_s2f = FIXTURES_BASE / "ROIs2017_winter_s2" / f"s2_{SCENE_ID}"

    dst_s1.mkdir(parents=True, exist_ok=True)
    dst_s2c.mkdir(parents=True, exist_ok=True)
    dst_s2f.mkdir(parents=True, exist_ok=True)

    copied = 0
    for p_id in PATCH_IDS:
        s1_f = s1_dir / f"ROIs2017_winter_s1_{SCENE_ID}_p{p_id}.tif"
        s2c_f = s2c_dir / f"ROIs2017_winter_s2_cloudy_{SCENE_ID}_p{p_id}.tif"
        s2f_f = s2f_dir / f"ROIs2017_winter_s2_{SCENE_ID}_p{p_id}.tif"

        if s1_f.exists() and s2c_f.exists() and s2f_f.exists():
            shutil.copy2(s1_f, dst_s1 / s1_f.name)
            shutil.copy2(s2c_f, dst_s2c / s2c_f.name)
            shutil.copy2(s2f_f, dst_s2f / s2f_f.name)
            copied += 1
            print(f"Copied real patch p{p_id} (S1, S2_cloudy, S2_cloudfree)")

    print(f"\nSuccessfully copied {copied} real patch triplets to {FIXTURES_BASE.resolve()}")


if __name__ == "__main__":
    copy_fixtures()
