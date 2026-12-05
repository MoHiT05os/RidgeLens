"""Download real open-source airborne LiDAR samples (fast GitHub CDN + bulk guide).

Downloads verified open-source airborne LiDAR files (`autzen_trim.laz` and
`vegetation_1_3.las` from the laspy/PDAL open test datasets) into data/raw/,
and prints instructions for large-scale USGS 3DEP / NZ LINZ tiles.
"""

from pathlib import Path
import requests


SAMPLE_URLS = {
    "autzen_trim.laz": "https://raw.githubusercontent.com/laspy/laspy/master/tests/data/autzen_trim.laz",
    "vegetation_1_3.las": "https://raw.githubusercontent.com/laspy/laspy/master/tests/data/vegetation_1_3.las",
}


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url} -> {dest} ...")
    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        downloaded = 0
        with open(dest, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 128):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
        print(f"Done ({downloaded / 1024:.1f} KB).")


def print_bulk_instructions() -> None:
    print("\n--- Additional Open-Source LiDAR Sources (Large Tiles) ---")
    print("1. USGS 3DEP (Public S3 / RockyWeb LAZ & EPT):")
    print("   https://prd-tnm.s3.amazonaws.com/?list-type=2&prefix=StagedProducts/Elevation/LPC/Projects/")
    print("2. NZ LINZ Open Elevation (AWS S3 public bucket, DEM/DSM):")
    print("   aws s3 ls --no-sign-request s3://nz-elevation/wellington/")


if __name__ == "__main__":
    raw_dir = Path(__file__).resolve().parent.parent / "data" / "raw"
    for fname, url in SAMPLE_URLS.items():
        target = raw_dir / fname
        if target.exists():
            print(f"Already exists: {target}")
        else:
            try:
                download_file(url, target)
            except Exception as exc:
                target.unlink(missing_ok=True)
                print(f"Download failed ({exc}).")
    print_bulk_instructions()
