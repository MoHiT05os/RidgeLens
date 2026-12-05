"""PyTorch Dataset for spatial LiDAR terrain blocks."""

from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset


class RidgeLensBlockDataset(Dataset):
    """Samples fixed-size point clouds (num_points) from each spatial terrain block."""

    def __init__(self, npz_path: Path, num_points: int = 4096, augment: bool = False):
        data = np.load(npz_path)
        points = data["points"]
        normals = data["normals"]
        labels = data["labels"]
        lengths = data["lengths"]

        self.num_points = num_points
        self.augment = augment
        self.blocks_feat = []
        self.blocks_lbl = []

        offset = 0
        for length in lengths:
            end = offset + int(length)
            feat = np.concatenate([points[offset:end], normals[offset:end]], axis=1)
            self.blocks_feat.append(feat.astype(np.float32))
            self.blocks_lbl.append(labels[offset:end].astype(np.int64))
            offset = end

        all_labels = np.concatenate(self.blocks_lbl)
        counts = np.bincount(all_labels, minlength=5)
        weights = 1.0 / (counts + 1e-6)
        self.class_weights = (weights / weights.sum()).astype(np.float32)

    def __len__(self) -> int:
        return len(self.blocks_feat)

    def __getitem__(self, idx: int):
        feat = self.blocks_feat[idx]
        lbl = self.blocks_lbl[idx]
        n = len(feat)

        replace = n < self.num_points
        choice = np.random.choice(n, self.num_points, replace=replace)
        sampled_feat = feat[choice].copy()
        sampled_lbl = lbl[choice].copy()

        if self.augment:
            # Random Z-axis rotation & small jitter
            theta = np.random.uniform(0, 2 * np.pi)
            c, s = np.cos(theta), np.sin(theta)
            rot = np.array([[c, -s], [s, c]], dtype=np.float32)
            sampled_feat[:, :2] = sampled_feat[:, :2] @ rot.T
            sampled_feat[:, 3:5] = sampled_feat[:, 3:5] @ rot.T
            sampled_feat[:, :3] += np.random.normal(0, 0.01, size=(self.num_points, 3)).astype(np.float32)

        # Transpose to (C, N) for PointNet++ / Conv1d
        return torch.from_numpy(sampled_feat.T), torch.from_numpy(sampled_lbl)
