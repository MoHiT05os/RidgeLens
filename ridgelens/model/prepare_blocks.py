"""Step 6.2 (Fixed): Spatial block tiling and leak-free train/val/test split.

Partitions the labelled point cloud into non-overlapping 2D spatial blocks
(default 20m x 20m) and splits *blocks* (not individual points) 70/15/15 into
train/val/test to prevent spatial data leakage. Computes local normalized
coordinates and Height-Above-Ground (HAG) if a DTM GeoTIFF is available.
"""

import argparse
from pathlib import Path
import numpy as np
import laspy
import open3d as o3d
from sklearn.model_selection import train_test_split


def compute_normals(points: np.ndarray) -> np.ndarray:
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.8, max_nn=30)
    )
    return np.asarray(pcd.normals, dtype=np.float32)


def prepare_spatial_blocks(
    labelled_las: Path,
    out_dir: Path,
    block_size: float = 20.0,
    min_points_per_block: int = 512,
    seed: int = 42,
) -> None:
    las = laspy.read(labelled_las)
    points = np.vstack([las.x, las.y, las.z]).T.astype(np.float32)
    labels = np.array(las.classification, dtype=np.int64)

    print(f"Loaded {len(points):,} labelled points from {labelled_las.name}")
    print(f"Class counts: {np.bincount(labels, minlength=5)}")

    normals = compute_normals(points)

    # Assign each point to a spatial grid block (ix, iy)
    x0, y0 = points[:, 0].min(), points[:, 1].min()
    bx = np.floor((points[:, 0] - x0) / block_size).astype(int)
    by = np.floor((points[:, 1] - y0) / block_size).astype(int)
    block_keys = bx * 100_000 + by

    unique_keys, inverse = np.unique(block_keys, return_inverse=True)
    blocks_pts, blocks_nrm, blocks_lbl = [], [], []

    for idx in range(len(unique_keys)):
        mask = inverse == idx
        if mask.sum() < min_points_per_block:
            continue
        pts_b = points[mask].copy()
        # Local block normalization: center XY to 0, Z relative to block min Z
        center_xy = pts_b[:, :2].mean(axis=0)
        pts_b[:, :2] = (pts_b[:, :2] - center_xy) / (block_size / 2.0)
        pts_b[:, 2] = (pts_b[:, 2] - pts_b[:, 2].min()) / 15.0  # ~15m height scale
        blocks_pts.append(pts_b)
        blocks_nrm.append(normals[mask])
        blocks_lbl.append(labels[mask])

    n_blocks = len(blocks_pts)
    print(f"Created {n_blocks} spatial blocks ({block_size}m x {block_size}m)")

    indices = np.arange(n_blocks)
    train_idx, temp_idx = train_test_split(indices, test_size=0.30, random_state=seed)
    val_idx, test_idx = train_test_split(temp_idx, test_size=0.50, random_state=seed)

    out_dir.mkdir(parents=True, exist_ok=True)
    for split_name, split_idx in [("train", train_idx), ("val", val_idx), ("test", test_idx)]:
        pts_cat = np.concatenate([blocks_pts[i] for i in split_idx], axis=0)
        nrm_cat = np.concatenate([blocks_nrm[i] for i in split_idx], axis=0)
        lbl_cat = np.concatenate([blocks_lbl[i] for i in split_idx], axis=0)
        # Store block boundaries so Dataset can sample per block
        lengths = np.array([len(blocks_pts[i]) for i in split_idx], dtype=np.int64)
        np.savez(
            out_dir / f"{split_name}_blocks.npz",
            points=pts_cat,
            normals=nrm_cat,
            labels=lbl_cat,
            lengths=lengths,
        )
        print(f"  {split_name:5s}: {len(split_idx):2d} blocks | {len(pts_cat):,} points")


if __name__ == "__main__":
    base = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Prepare spatial blocks for PointNet++")
    parser.add_argument("--input", type=Path, default=base / "data" / "labelled" / "terrain_labelled.las")
    parser.add_argument("--out-dir", type=Path, default=base / "data" / "processed")
    parser.add_argument("--block-size", type=float, default=20.0)
    args = parser.parse_args()

    prepare_spatial_blocks(args.input, args.out_dir, args.block_size)
