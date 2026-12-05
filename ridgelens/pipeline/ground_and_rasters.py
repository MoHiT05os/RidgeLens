"""Step 4: Ground classification + aligned DTM, DSM, CHM, and Slope generation.

Uses PDAL (CSF filter) if available, or falls back to a pure-Python progressive
grid-minimum ground filter + SciPy/Rasterio rasterization so it runs on any OS.
Guarantees identical grid dimensions across DTM, DSM, and CHM.
"""

import argparse
import json
import shutil
import subprocess
from pathlib import Path
import numpy as np
import laspy
import rasterio
from rasterio.transform import from_origin
from scipy.interpolate import griddata


def classify_ground_pdal(input_las: Path, ground_las: Path) -> bool:
    """Attempt ground classification via PDAL CLI if available."""
    if shutil.which("pdal") is None:
        return False

    pipeline_spec = {
        "pipeline": [
            {"type": "readers.las", "filename": str(input_las)},
            {"type": "filters.assign", "assignment": "Classification[:]=0"},
            {
                "type": "filters.csf",
                "resolution": 1.0,
                "threshold": 0.5,
                "time_step": 0.65,
                "iterations": 500,
                "cloth_resolution": 0.5,
            },
            {"type": "filters.range", "limits": "Classification[2:2]"},
            {"type": "writers.las", "filename": str(ground_las)},
        ]
    }
    tmp_json = ground_las.parent / "pdal_ground_tmp.json"
    tmp_json.write_text(json.dumps(pipeline_spec, indent=2), encoding="utf-8")
    try:
        subprocess.run(["pdal", "pipeline", str(tmp_json)], check=True)
        return True
    except subprocess.CalledProcessError:
        return False
    finally:
        tmp_json.unlink(missing_ok=True)


def classify_ground_python(points: np.ndarray, cell_size: float = 2.0, z_thresh: float = 0.35) -> np.ndarray:
    """Pure-Python progressive grid-minimum ground filter (fallback when PDAL is absent)."""
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    ix = np.floor((x - x.min()) / cell_size).astype(int)
    iy = np.floor((y - y.min()) / cell_size).astype(int)
    nx, ny = ix.max() + 1, iy.max() + 1

    # Minimum Z per coarse cell
    min_grid = np.full((nx, ny), np.inf)
    np.minimum.at(min_grid, (ix, iy), z)

    # Interpolate coarse ground surface back to every point
    valid_x, valid_y = np.where(np.isfinite(min_grid))
    gx = x.min() + (valid_x + 0.5) * cell_size
    gy = y.min() + (valid_y + 0.5) * cell_size
    gz = min_grid[valid_x, valid_y]

    est_ground = griddata((gx, gy), gz, (x, y), method="linear")
    nearest_ground = griddata((gx, gy), gz, (x, y), method="nearest")
    est_ground = np.where(np.isnan(est_ground), nearest_ground, est_ground)

    return (z - est_ground) <= z_thresh


def write_geotiff(path: Path, array: np.ndarray, x_min: float, y_max: float, res: float, crs: str = "EPSG:32644") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    transform = from_origin(x_min, y_max, res, res)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=array.shape[0],
        width=array.shape[1],
        count=1,
        dtype="float32",
        crs=crs,
        transform=transform,
        nodata=-9999.0,
    ) as dst:
        dst.write(array.astype(np.float32), 1)


def generate_rasters(input_las: Path, out_dir: Path, ground_las: Path, res: float = 0.5, crs: str = "EPSG:32644") -> None:
    las = laspy.read(input_las)
    points = np.vstack([las.x, las.y, las.z]).T

    # Ground classification
    used_pdal = classify_ground_pdal(input_las, ground_las)
    if used_pdal:
        print(f"PDAL CSF ground classification complete -> {ground_las}")
        g_las = laspy.read(ground_las)
        g_pts = np.vstack([g_las.x, g_las.y, g_las.z]).T
    else:
        print("PDAL not found; using pure-Python grid-minimum ground filter.")
        g_mask = classify_ground_python(points)
        g_pts = points[g_mask]
        ground_las.parent.mkdir(parents=True, exist_ok=True)
        header = laspy.LasHeader(point_format=3, version="1.4")
        header.offsets = las.header.offsets
        header.scales = las.header.scales
        g_out = laspy.LasData(header)
        g_out.x, g_out.y, g_out.z = g_pts[:, 0], g_pts[:, 1], g_pts[:, 2]
        g_out.classification = np.full(len(g_pts), 2, dtype=np.uint8)
        g_out.write(ground_las)
        print(f"Saved {len(g_pts):,} ground points -> {ground_las}")

    # Shared aligned grid bounds across DTM, DSM, CHM
    x_min, x_max = points[:, 0].min(), points[:, 0].max()
    y_min, y_max = points[:, 1].min(), points[:, 1].max()
    cols = int(np.ceil((x_max - x_min) / res))
    rows = int(np.ceil((y_max - y_min) / res))

    grid_x = x_min + (np.arange(cols) + 0.5) * res
    grid_y = y_max - (np.arange(rows) + 0.5) * res  # top-down for GeoTIFF
    gx, gy = np.meshgrid(grid_x, grid_y)

    # DTM (interpolated ground points)
    dtm = griddata(g_pts[:, :2], g_pts[:, 2], (gx, gy), method="linear")
    dtm_near = griddata(g_pts[:, :2], g_pts[:, 2], (gx, gy), method="nearest")
    dtm = np.where(np.isnan(dtm), dtm_near, dtm)

    # DSM (max Z per pixel, filled with DTM where empty)
    dsm = np.full((rows, cols), -np.inf, dtype=np.float32)
    c_idx = np.clip(np.floor((points[:, 0] - x_min) / res).astype(int), 0, cols - 1)
    r_idx = np.clip(np.floor((y_max - points[:, 1]) / res).astype(int), 0, rows - 1)
    np.maximum.at(dsm, (r_idx, c_idx), points[:, 2])
    dsm = np.where(np.isneginf(dsm), dtm, dsm)

    # CHM = DSM - DTM clipped >= 0
    chm = np.maximum(0.0, dsm - dtm)

    # Slope in degrees from DTM
    dy, dx = np.gradient(dtm, res, res)
    slope_deg = np.degrees(np.arctan(np.hypot(dx, dy)))

    write_geotiff(out_dir / "DTM_0.5m.tif", dtm, x_min, y_max, res, crs)
    write_geotiff(out_dir / "DSM_0.5m.tif", dsm, x_min, y_max, res, crs)
    write_geotiff(out_dir / "CHM_0.5m.tif", chm, x_min, y_max, res, crs)
    write_geotiff(out_dir / "Slope_deg.tif", slope_deg, x_min, y_max, res, crs)

    print(f"Rasters written ({rows}x{cols} px @ {res}m) -> {out_dir}")
    print(f"  CHM max height: {chm.max():.2f} m | Mean slope: {slope_deg.mean():.2f} deg")


if __name__ == "__main__":
    base = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="RidgeLens Ground Classification & Rasters")
    parser.add_argument("--input", type=Path, default=base / "data" / "processed" / "cloud_clean.las")
    parser.add_argument("--ground-las", type=Path, default=base / "data" / "processed" / "ground_only.las")
    parser.add_argument("--out-dir", type=Path, default=base / "data" / "rasters")
    parser.add_argument("--res", type=float, default=0.5)
    parser.add_argument("--crs", type=str, default="EPSG:32644")
    args = parser.parse_args()

    generate_rasters(args.input, args.out_dir, args.ground_las, args.res, args.crs)
