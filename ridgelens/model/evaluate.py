"""Step 7: Evaluate trained PointNet++ model on held-out spatial test blocks."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, classification_report

from dataset import RidgeLensBlockDataset
from train import PointNet2SemSeg


CLASS_NAMES = ["Bare Ground", "Low Veg", "Dense Canopy", "Rock", "Agriculture"]


def evaluate(data_dir: Path, model_path: Path, out_dir: Path, num_points: int = 4096) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_ds = RidgeLensBlockDataset(data_dir / "test_blocks.npz", num_points=num_points, augment=False)
    test_loader = DataLoader(test_ds, batch_size=8, shuffle=False)

    model = PointNet2SemSeg(num_classes=5).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    all_true, all_pred = [], []
    with torch.no_grad():
        for feat, lbl in test_loader:
            feat = feat.to(device)
            preds = model(feat).argmax(dim=1).cpu().numpy()
            all_pred.append(preds.reshape(-1))
            all_true.append(lbl.numpy().reshape(-1))

    y_true = np.concatenate(all_true)
    y_pred = np.concatenate(all_pred)

    oa = float((y_true == y_pred).mean() * 100.0)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(5)))
    iou_per_class = {}
    for i, name in enumerate(CLASS_NAMES):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        iou_per_class[name] = float(tp / (tp + fp + fn + 1e-6))

    miou = float(np.mean(list(iou_per_class.values())))

    print(f"Overall Accuracy (OA): {oa:.2f}%")
    print(f"Mean IoU (mIoU):       {miou:.4f}")
    for name, iou in iou_per_class.items():
        print(f"  {name:14s} IoU: {iou:.4f}")
    print("\n" + classification_report(y_true, y_pred, labels=list(range(5)), target_names=CLASS_NAMES, zero_division=0))

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "predictions.npz", y_true=y_true, y_pred=y_pred)
    metrics = {
        "overall_accuracy": round(oa, 2),
        "mean_iou": round(miou, 4),
        "per_class_iou": {k: round(v, 4) for k, v in iou_per_class.items()},
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved predictions & metrics -> {out_dir}")


if __name__ == "__main__":
    base = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Evaluate PointNet++ on RidgeLens test blocks")
    parser.add_argument("--data-dir", type=Path, default=base / "data" / "processed")
    parser.add_argument("--model-path", type=Path, default=base / "model" / "best_model.pth")
    parser.add_argument("--out-dir", type=Path, default=base / "model")
    parser.add_argument("--num-points", type=int, default=4096)
    args = parser.parse_args()

    evaluate(args.data_dir, args.model_path, args.out_dir, args.num_points)
