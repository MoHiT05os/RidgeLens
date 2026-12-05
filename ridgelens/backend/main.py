"""Step 9: FastAPI backend serving RidgeLens stats and downsampled 3D point cloud."""

import json
from pathlib import Path
import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

BASE_DIR = Path(__file__).resolve().parent.parent
METRICS_PATH = BASE_DIR / "model" / "metrics.json"
LABELLED_LAS = BASE_DIR / "data" / "labelled" / "terrain_labelled.las"

CLASS_KEYS = {
    0: "bare_ground",
    1: "low_vegetation",
    2: "dense_canopy",
    3: "rock_outcrop",
    4: "agriculture",
}

app = FastAPI(title="RidgeLens Dashboard API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok", "project": "RidgeLens Sem 7"}


@app.get("/stats")
def get_stats():
    metrics = {}
    if METRICS_PATH.exists():
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

    counts = {name: 0 for name in CLASS_KEYS.values()}
    total_points = 0

    if LABELLED_LAS.exists():
        import laspy
        las = laspy.read(LABELLED_LAS)
        labels = np.array(las.classification, dtype=np.int64)
        total_points = int(len(labels))
        binc = np.bincount(labels, minlength=5)
        for cid, name in CLASS_KEYS.items():
            counts[name] = int(binc[cid])

    return {
        "total_points": total_points,
        "classes": counts,
        "overall_accuracy": metrics.get("overall_accuracy", None),
        "mean_iou": metrics.get("mean_iou", None),
        "per_class_iou": metrics.get("per_class_iou", {}),
    }


@app.get("/points")
def get_points(max_points: int = 25000):
    """Return a centered, downsampled point cloud + class labels for Three.js."""
    if not LABELLED_LAS.exists():
        return {"points": [], "labels": []}

    import laspy
    las = laspy.read(LABELLED_LAS)
    pts = np.vstack([las.x, las.y, las.z]).T
    lbl = np.array(las.classification, dtype=np.int32)

    if len(pts) > max_points:
        idx = np.random.default_rng(42).choice(len(pts), max_points, replace=False)
        pts = pts[idx]
        lbl = lbl[idx]

    pts = pts - pts.mean(axis=0)
    return {
        "count": int(len(pts)),
        "points": np.round(pts, 3).tolist(),
        "labels": lbl.tolist(),
    }
