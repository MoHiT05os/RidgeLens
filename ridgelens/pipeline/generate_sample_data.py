"""Generate a realistic, spatially diverse hilly terrain LiDAR (.las) dataset.

Creates a 200m x 200m hilly terrain with multiple distributed patches of all
5 RidgeLens classes (Bare Ground, Low Vegetation, Dense Canopy, Rock Outcrop,
Agricultural Cover) so spatial train/val/test splits each contain all 5 classes.
"""

from pathlib import Path
import numpy as np
import laspy


CLASSES = {
    0: "Bare Ground",
    1: "Low Vegetation",
    2: "Dense Canopy",
    3: "Rock Outcrop",
    4: "Agricultural Cover",
}


def terrain_elevation(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Smooth hilly ridge-and-valley base elevation in meters."""
    return (
        500.0
        + 14.0 * np.sin(x / 30.0) * np.cos(y / 32.0)
        + 0.12 * x
        + 0.06 * y
    )


def generate_synthetic_lidar(
    out_raw: Path,
    out_labelled: Path,
    area_size: float = 200.0,
    seed: int = 42,
) -> None:
    rng = np.random.default_rng(seed)

    # 1. Base ground grid (~160,000 points across 200m x 200m)
    n_ground = 160_000
    gx = rng.uniform(0.0, area_size, n_ground)
    gy = rng.uniform(0.0, area_size, n_ground)
    gz = terrain_elevation(gx, gy) + rng.normal(0.0, 0.04, n_ground)
    g_labels = np.zeros(n_ground, dtype=np.uint8)  # 0: Bare Ground

    # 2. Multiple Agricultural terraced crop-row zones distributed across the map
    ag_zones = [
        (10.0, 65.0, 10.0, 65.0),
        (125.0, 185.0, 15.0, 65.0),
        (15.0, 70.0, 130.0, 185.0),
        (130.0, 185.0, 130.0, 185.0),
    ]
    ag_x_list, ag_y_list, ag_z_list = [], [], []
    for x0, x1, y0, y1 in ag_zones:
        ag_mask = (gx >= x0) & (gx <= x1) & (gy >= y0) & (gy <= y1)
        g_labels[ag_mask] = 4
        n_crops = 16_000
        cx = rng.uniform(x0, x1, n_crops)
        row_centers = np.arange(y0 + 1.0, y1 - 0.5, 1.5)
        cy = rng.choice(row_centers, n_crops) + rng.normal(0.0, 0.15, n_crops)
        cz = terrain_elevation(cx, cy) + rng.uniform(0.25, 0.80, n_crops)
        ag_x_list.append(cx)
        ag_y_list.append(cy)
        ag_z_list.append(cz)

    cx_all = np.concatenate(ag_x_list)
    cy_all = np.concatenate(ag_y_list)
    cz_all = np.concatenate(ag_z_list)
    c_labels = np.full(len(cx_all), 4, dtype=np.uint8)

    # 3. Multiple Rock Outcrop mounds distributed across the map
    rock_centers = [(95.0, 35.0), (40.0, 95.0), (160.0, 95.0), (100.0, 160.0), (95.0, 100.0)]
    rx_list, ry_list, rz_list = [], [], []
    for rcx, rcy in rock_centers:
        n_rock = 11_000
        rx = rng.normal(rcx, 6.5, n_rock).clip(rcx - 15.0, rcx + 15.0)
        ry = rng.normal(rcy, 6.5, n_rock).clip(rcy - 15.0, rcy + 15.0)
        bump = 3.0 * np.exp(-((rx - rcx) ** 2 + (ry - rcy) ** 2) / 50.0)
        rz = terrain_elevation(rx, ry) + bump + rng.normal(0.0, 0.25, n_rock)
        rx_list.append(rx)
        ry_list.append(ry)
        rz_list.append(rz)

    rx_all = np.concatenate(rx_list)
    ry_all = np.concatenate(ry_list)
    rz_all = np.concatenate(rz_list)
    r_labels = np.full(len(rx_all), 3, dtype=np.uint8)

    # 4. Low Vegetation (shrubs 0.2m - 0.9m) scattered in multiple belts
    n_low = 60_000
    lx = rng.uniform(5.0, 195.0, n_low)
    ly = rng.uniform(5.0, 195.0, n_low)
    lz = terrain_elevation(lx, ly) + rng.uniform(0.20, 0.90, n_low)
    l_labels = np.full(n_low, 1, dtype=np.uint8)

    # 5. Dense Canopy (trees 4m - 12m tall) distributed across 140 trees
    tree_pts_x, tree_pts_y, tree_pts_z = [], [], []
    n_trees = 140
    tree_centers_x = rng.uniform(8.0, 192.0, n_trees)
    tree_centers_y = rng.uniform(8.0, 192.0, n_trees)
    for tx, ty in zip(tree_centers_x, tree_centers_y):
        crown_r = rng.uniform(2.5, 4.5)
        tree_h = rng.uniform(4.5, 12.0)
        n_tree_pts = 550
        theta = rng.uniform(0, 2 * np.pi, n_tree_pts)
        rad = crown_r * np.sqrt(rng.uniform(0, 1, n_tree_pts))
        px = tx + rad * np.cos(theta)
        py = ty + rad * np.sin(theta)
        crown_z = tree_h * (0.45 + 0.55 * np.sqrt(np.maximum(0.0, 1.0 - (rad / crown_r) ** 2)))
        pz = terrain_elevation(px, py) + crown_z + rng.normal(0.0, 0.25, n_tree_pts)
        tree_pts_x.append(px)
        tree_pts_y.append(py)
        tree_pts_z.append(pz)

    tx_all = np.concatenate(tree_pts_x)
    ty_all = np.concatenate(tree_pts_y)
    tz_all = np.concatenate(tree_pts_z)
    t_labels = np.full(len(tx_all), 2, dtype=np.uint8)

    x = np.concatenate([gx, cx_all, rx_all, lx, tx_all])
    y = np.concatenate([gy, cy_all, ry_all, ly, ty_all])
    z = np.concatenate([gz, cz_all, rz_all, lz, tz_all])
    labels = np.concatenate([g_labels, c_labels, r_labels, l_labels, t_labels])

    # Write LAS 1.4
    header = laspy.LasHeader(point_format=3, version="1.4")
    header.offsets = np.array([0.0, 0.0, 0.0])
    header.scales = np.array([0.001, 0.001, 0.001])

    out_raw.parent.mkdir(parents=True, exist_ok=True)
    out_labelled.parent.mkdir(parents=True, exist_ok=True)

    las_raw = laspy.LasData(header)
    las_raw.x, las_raw.y, las_raw.z = x, y, z
    las_raw.classification = np.zeros(len(x), dtype=np.uint8)
    las_raw.write(out_raw)

    las_lbl = laspy.LasData(header)
    las_lbl.x, las_lbl.y, las_lbl.z = x, y, z
    las_lbl.classification = labels
    las_lbl.write(out_labelled)

    print(f"Generated {len(x):,} points -> {out_raw}")
    print(f"Labelled copy           -> {out_labelled}")
    for cid, cname in CLASSES.items():
        print(f"  Class {cid} ({cname}): {(labels == cid).sum():,} pts")


if __name__ == "__main__":
    base = Path(__file__).resolve().parent.parent
    generate_synthetic_lidar(
        out_raw=base / "data" / "raw" / "terrain_tile.las",
        out_labelled=base / "data" / "labelled" / "terrain_labelled.las",
    )
