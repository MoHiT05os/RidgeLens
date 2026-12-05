"""Step 6: PointNet++ / Point-based Semantic Segmentation Training for RidgeLens.

Supports CUDA GPU (recommended / Colab) and CPU fallback for local testing.
Uses inverse-frequency class weights, Adam optimizer, and Cosine Annealing LR.
"""

import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import RidgeLensBlockDataset


def square_distance(src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    B, N, _ = src.shape
    _, M, _ = dst.shape
    dist = -2 * torch.matmul(src, dst.permute(0, 2, 1))
    dist += torch.sum(src ** 2, -1).view(B, N, 1)
    dist += torch.sum(dst ** 2, -1).view(B, 1, M)
    return dist


def farthest_point_sample(xyz: torch.Tensor, npoint: int) -> torch.Tensor:
    device = xyz.device
    B, N, _ = xyz.shape
    centroids = torch.zeros(B, npoint, dtype=torch.long, device=device)
    distance = torch.ones(B, N, device=device) * 1e10
    farthest = torch.randint(0, N, (B,), dtype=torch.long, device=device)
    batch_indices = torch.arange(B, dtype=torch.long, device=device)
    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = xyz[batch_indices, farthest, :].view(B, 1, 3)
        dist = torch.sum((xyz - centroid) ** 2, -1)
        mask = dist < distance
        distance[mask] = dist[mask]
        farthest = torch.max(distance, -1)[1]
    return centroids


def index_points(points: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    device = points.device
    B = points.shape[0]
    view_shape = list(idx.shape)
    view_shape[1:] = [1] * (len(view_shape) - 1)
    repeat_shape = list(idx.shape)
    repeat_shape[0] = 1
    batch_indices = torch.arange(B, dtype=torch.long, device=device).view(view_shape).repeat(repeat_shape)
    return points[batch_indices, idx, :]


def query_ball_point(radius: float, nsample: int, xyz: torch.Tensor, new_xyz: torch.Tensor) -> torch.Tensor:
    device = xyz.device
    B, N, _ = xyz.shape
    _, S, _ = new_xyz.shape
    group_idx = torch.arange(N, dtype=torch.long, device=device).view(1, 1, N).repeat(B, S, 1)
    sqrdists = square_distance(new_xyz, xyz)
    group_idx[sqrdists > radius ** 2] = N
    group_idx = group_idx.sort(dim=-1)[0][:, :, :nsample]
    group_first = group_idx[:, :, 0].view(B, S, 1).repeat(1, 1, nsample)
    mask = group_idx == N
    group_idx[mask] = group_first[mask]
    return group_idx


class SetAbstraction(nn.Module):
    def __init__(self, npoint: int, radius: float, nsample: int, in_channel: int, mlp: list[int]):
        super().__init__()
        self.npoint = npoint
        self.radius = radius
        self.nsample = nsample
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        last_ch = in_channel
        for out_ch in mlp:
            self.convs.append(nn.Conv2d(last_ch, out_ch, 1))
            self.bns.append(nn.BatchNorm2d(out_ch))
            last_ch = out_ch

    def forward(self, xyz: torch.Tensor, points: torch.Tensor):
        xyz_t = xyz.permute(0, 2, 1)
        points_t = points.permute(0, 2, 1) if points is not None else None
        fps_idx = farthest_point_sample(xyz_t, self.npoint)
        new_xyz = index_points(xyz_t, fps_idx)
        idx = query_ball_point(self.radius, self.nsample, xyz_t, new_xyz)
        grouped_xyz = index_points(xyz_t, idx) - new_xyz.unsqueeze(2)
        if points_t is not None:
            grouped_pts = index_points(points_t, idx)
            new_pts = torch.cat([grouped_xyz, grouped_pts], dim=-1)
        else:
            new_pts = grouped_xyz
        new_pts = new_pts.permute(0, 3, 2, 1)
        for conv, bn in zip(self.convs, self.bns):
            new_pts = F.relu(bn(conv(new_pts)))
        new_pts = torch.max(new_pts, 2)[0]
        return new_xyz.permute(0, 2, 1), new_pts


class FeaturePropagation(nn.Module):
    def __init__(self, in_channel: int, mlp: list[int]):
        super().__init__()
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        last_ch = in_channel
        for out_ch in mlp:
            self.convs.append(nn.Conv1d(last_ch, out_ch, 1))
            self.bns.append(nn.BatchNorm1d(out_ch))
            last_ch = out_ch

    def forward(self, xyz1: torch.Tensor, xyz2: torch.Tensor, pts1: torch.Tensor, pts2: torch.Tensor):
        xyz1_t, xyz2_t = xyz1.permute(0, 2, 1), xyz2.permute(0, 2, 1)
        pts2_t = pts2.permute(0, 2, 1)
        B, N, _ = xyz1_t.shape
        dists = square_distance(xyz1_t, xyz2_t)
        dists, idx = dists.sort(dim=-1)
        dists, idx = dists[:, :, :3], idx[:, :, :3]
        dist_recip = 1.0 / (dists + 1e-8)
        norm = torch.sum(dist_recip, dim=2, keepdim=True)
        weight = dist_recip / norm
        interpolated = torch.sum(index_points(pts2_t, idx) * weight.view(B, N, 3, 1), dim=2)
        if pts1 is not None:
            new_pts = torch.cat([pts1.permute(0, 2, 1), interpolated], dim=-1)
        else:
            new_pts = interpolated
        new_pts = new_pts.permute(0, 2, 1)
        for conv, bn in zip(self.convs, self.bns):
            new_pts = F.relu(bn(conv(new_pts)))
        return new_pts


class PointNet2SemSeg(nn.Module):
    """PointNet++ Semantic Segmentation for 6-channel (XYZ + Normals) terrain blocks."""

    def __init__(self, num_classes: int = 5):
        super().__init__()
        self.sa1 = SetAbstraction(1024, 0.15, 32, 3 + 6, [32, 32, 64])
        self.sa2 = SetAbstraction(256, 0.30, 32, 3 + 64, [64, 64, 128])
        self.sa3 = SetAbstraction(64, 0.60, 32, 3 + 128, [128, 128, 256])

        self.fp3 = FeaturePropagation(128 + 256, [256, 128])
        self.fp2 = FeaturePropagation(64 + 128, [128, 128])
        self.fp1 = FeaturePropagation(6 + 128, [128, 128, 128])

        self.head = nn.Sequential(
            nn.Conv1d(128, 128, 1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Conv1d(128, num_classes, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xyz = x[:, :3, :]
        l1_xyz, l1_pts = self.sa1(xyz, x)
        l2_xyz, l2_pts = self.sa2(l1_xyz, l1_pts)
        l3_xyz, l3_pts = self.sa3(l2_xyz, l2_pts)

        l2_pts = self.fp3(l2_xyz, l3_xyz, l2_pts, l3_pts)
        l1_pts = self.fp2(l1_xyz, l2_xyz, l1_pts, l2_pts)
        l0_pts = self.fp1(xyz, l1_xyz, x, l1_pts)
        return self.head(l0_pts)


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training PointNet++ on device: {device}")

    train_ds = RidgeLensBlockDataset(args.data_dir / "train_blocks.npz", args.num_points, augment=True)
    val_ds = RidgeLensBlockDataset(args.data_dir / "val_blocks.npz", args.num_points, augment=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    model = PointNet2SemSeg(num_classes=5).to(device)
    weights = torch.tensor(train_ds.class_weights, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_acc = 0.0
    args.save_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for feat, lbl in train_loader:
            feat, lbl = feat.to(device), lbl.to(device)
            optimizer.zero_grad()
            logits = model(feat)
            loss = criterion(logits, lbl)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()

        # Validation
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for feat, lbl in val_loader:
                feat, lbl = feat.to(device), lbl.to(device)
                preds = model(feat).argmax(dim=1)
                correct += (preds == lbl).sum().item()
                total += lbl.numel()
        val_acc = correct / max(total, 1)

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), args.save_path)

        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(f"Epoch {epoch:03d}/{args.epochs} | Loss: {total_loss / len(train_loader):.4f} | Val OA: {val_acc * 100:.2f}%")

    print(f"Best Val OA: {best_val_acc * 100:.2f}% | Saved -> {args.save_path}")


if __name__ == "__main__":
    base = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Train PointNet++ on RidgeLens spatial blocks")
    parser.add_argument("--data-dir", type=Path, default=base / "data" / "processed")
    parser.add_argument("--save-path", type=Path, default=base / "model" / "best_model.pth")
    parser.add_argument("--num-points", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=0.001)
    args = parser.parse_args()
    train(args)
