"""Step 3: Point cloud preprocessing (Open3D + laspy).

Cleans raw LAS/LAZ data via Statistical Outlier Removal, voxel downsampling
(0.10m), and consistent surface normal estimation. Exports both .npz (for ML)
and .las (for CloudCompare / PDAL).
"""

import argparse
from pathlib import Path
import numpy as np
import laspy
import open3d as o3d


def preprocess_point_cloud(
    input_path: Path,
    out_npz: Path,
    out_las: Path,
    voxel_size: float = 0.10,
    nb_neighbors: int = 20,
    std_ratio: float = 2.0,
    visualise: bool = False,
) -> None:
    las = laspy.read(input_path)
    points = np.vstack([las.x, las.y, las.z]).T
    print(f"Loaded {len(points):,} points from {input_path.name}")
    print(f"  X: {points[:, 0].min():.2f} .. {points[:, 0].max():.2f}")
    print(f"  Y: {points[:, 1].min():.2f} .. {points[:, 1].max():.2f}")
    print(f"  Z: {points[:, 2].min():.2f} .. {points[:, 2].max():.2f}")

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)

    # 1. Statistical Outlier Removal
    pcd_clean, _ = pcd.remove_statistical_outlier(
        nb_neighbors=nb_neighbors, std_ratio=std_ratio
    )
    print(f"After outlier removal: {len(pcd_clean.points):,} points")

    # 2. Voxel Downsampling
    pcd_down = pcd_clean.voxel_down_sample(voxel_size=voxel_size)
    print(f"After {voxel_size}m voxel downsampling: {len(pcd_down.points):,} points")

    # 3. Surface Normal Estimation
    pcd_down.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.5, max_nn=30)
    )
    pcd_down.orient_normals_consistent_tangent_plane(30)

    pts_arr = np.asarray(pcd_down.points)
    nrm_arr = np.asarray(pcd_down.normals)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_npz, points=pts_arr, normals=nrm_arr)
    print(f"Saved NPZ -> {out_npz}")

    # Export cleaned LAS so CloudCompare / QGIS / PDAL can open it directly
    header = laspy.LasHeader(point_format=3, version="1.4")
    header.offsets = np.array([pts_arr[:, 0].min(), pts_arr[:, 1].min(), pts_arr[:, 2].min()])
    header.scales = np.array([0.001, 0.001, 0.001])
    las_out = laspy.LasData(header)
    las_out.x = pts_arr[:, 0]
    las_out.y = pts_arr[:, 1]
    las_out.z = pts_arr[:, 2]
    las_out.write(out_las)
    print(f"Saved LAS -> {out_las}")

    if visualise:
        o3d.visualization.draw_geometries([pcd_down], window_name="RidgeLens Cleaned Cloud")


if __name__ == "__main__":
    base = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="RidgeLens Point Cloud Preprocessing")
    parser.add_argument("--input", type=Path, default=base / "data" / "raw" / "terrain_tile.las")
    parser.add_argument("--out-npz", type=Path, default=base / "data" / "processed" / "cloud_clean.npz")
    parser.add_argument("--out-las", type=Path, default=base / "data" / "processed" / "cloud_clean.las")
    parser.add_argument("--voxel", type=float, default=0.10)
    parser.add_argument("--visualise", action="store_true")
    args = parser.parse_args()

    preprocess_point_cloud(
        input_path=args.input,
        out_npz=args.out_npz,
        out_las=args.out_las,
        voxel_size=args.voxel,
        visualise=args.visualise,
    )
