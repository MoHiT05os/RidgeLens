# RidgeLens — Semester 7 Software Pipeline Bible
**Project:** RidgeLens — Autonomous LiDAR Drone for 3D Terrain Mapping  
**Team:** Mohit Kumar Yadav + Nyasa Shani | UPES Dehradun, B.Tech CSE AI/ML  
**Mentor:** Dr. Anil Kumar, Cluster Head AI, SOCS  
**Semester 7 Revised Scope:** Full software pipeline on open-source LiDAR data  
**Hardware Development:** Deferred to Semester 8 (funding pending)  
**Last Updated:** December 2026

---

## WHY THIS REVISION EXISTS

Hardware procurement could not be completed this semester due to funding delays. Rather than stall the project, Semester 7 is redirected to build and validate the complete AI/ML software pipeline using publicly available open-source LiDAR datasets. This is not a compromise — it is academically stronger. A trained, validated model ready before the drone is built means Semester 8 field data slots directly into a proven pipeline with no trial-and-error on the software side.

The deliverable this semester is a working terrain classification model with documented accuracy metrics, trained on real LiDAR data from hilly terrain, with five application outputs generated from it.

---

## SEMESTER 7 SCOPE AT A GLANCE

```
Open-Source LiDAR Data
        ↓
Point Cloud Preprocessing (Open3D + PDAL)
        ↓
Ground Classification → DTM + DSM Generation
        ↓
Manual Terrain Labelling (5 classes)
        ↓
PointNet++ Model Training (PyTorch)
        ↓
Model Evaluation (IoU, mIoU, OA)
        ↓
5 Application Output Maps
        ↓
React + FastAPI Dashboard
```

---

## STEP 1 — SOURCE OPEN-SOURCE LiDAR DATA

### What to look for
You need airborne LiDAR point cloud data of hilly or forested terrain — ideally with elevation variation, mixed vegetation, and some agricultural or bare ground patches. Resolution of 4–10 points per square metre is sufficient.

### Recommended Sources

| Source | Dataset | Format | Coverage |
|---|---|---|---|
| OpenTopography | Various USGS / NOAA surveys | LAS / LAZ | USA hilly terrain |
| USGS 3DEP | 3D Elevation Program | LAZ | Nationwide USA |
| USGS TNM | The National Map | LAZ | Full USA |
| GeoBasis-DE | German state surveys | LAS | Hilly German terrain |
| NZ LINZ | New Zealand LiDAR | LAZ | Hilly NZ terrain ✓ |
| Cartosat DEM | ISRO (request-based) | GeoTIFF | India — limited LiDAR |

### Recommended Dataset for This Project
**New Zealand LINZ Open LiDAR** — freely available, hilly terrain, dense canopy, agricultural patches. Very similar ecological profile to Uttarakhand lower foothills.  
Download portal: https://data.linz.govt.nz/

Alternatively: **USGS 3DEP** via OpenTopography — select any hilly forested tile in Appalachians or Pacific Northwest.

### Download Instructions
1. Go to https://portal.opentopography.org/
2. Select "Point Cloud Data" → draw bounding box over hilly area
3. Select LAZ format, download 1–3 tiles (~500MB–2GB total)
4. Record the CRS (coordinate reference system) of the downloaded data

### Target Data Volume
Minimum 1 km² coverage. Aim for 3–5 km² if file sizes permit. More area = more diverse terrain samples for training.

---

## STEP 2 — ENVIRONMENT SETUP

### System Requirements
- Ubuntu 20.04 / 22.04 (or WSL2 on Windows)
- Python 3.8–3.10
- GPU: NVIDIA with CUDA 11.x (for PointNet++ training) — use Google Colab Pro if no local GPU
- RAM: minimum 16GB recommended

### Install Core Stack

```bash
# System packages
sudo apt update
sudo apt install -y libgdal-dev gdal-bin python3-pip git

# Python environment
python3 -m venv ridgelens_env
source ridgelens_env/bin/activate

# Core libraries
pip install open3d
pip install pdal python-pdal
pip install numpy scipy matplotlib
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install laspy lazrs-python
pip install geopandas rasterio shapely
pip install fastapi uvicorn
```

### Directory Structure
```
ridgelens/
├── data/
│   ├── raw/          ← downloaded LAZ files go here
│   ├── processed/    ← cleaned LAS/NPZ outputs
│   ├── labelled/     ← CloudCompare labelled outputs
│   └── rasters/      ← GeoTIFF DTM/DSM outputs
├── pipeline/
│   ├── preprocess.py
│   ├── ground_classify.py
│   ├── dtm_dsm.py
│   └── visualise.py
├── model/
│   ├── train.py
│   ├── evaluate.py
│   └── pointnet2/    ← PointNet++ source
├── outputs/
│   ├── maps/         ← application output maps
│   └── dashboard/    ← React frontend
└── requirements.txt
```

---

## STEP 3 — POINT CLOUD PREPROCESSING

### 3.1 Read and Inspect the Data

```python
import laspy
import numpy as np
import open3d as o3d

# Read LAZ file
las = laspy.read("data/raw/terrain_tile.laz")

# Extract XYZ
points = np.vstack([las.x, las.y, las.z]).T
print(f"Total points: {len(points):,}")
print(f"X range: {points[:,0].min():.1f} – {points[:,0].max():.1f}")
print(f"Z range: {points[:,2].min():.1f} – {points[:,2].max():.1f}")

# Visualise
pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(points)
o3d.visualization.draw_geometries([pcd])
```

### 3.2 Statistical Outlier Removal

```python
# Remove noise points
pcd_clean, ind = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
print(f"Points after cleaning: {len(pcd_clean.points):,}")
```

### 3.3 Voxel Downsampling

```python
# Downsample to 10cm voxel grid (balance between detail and training speed)
pcd_down = pcd_clean.voxel_down_sample(voxel_size=0.10)
print(f"Points after downsampling: {len(pcd_down.points):,}")
```

### 3.4 Surface Normal Estimation

```python
pcd_down.estimate_normals(
    search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.5, max_nn=30)
)
pcd_down.orient_normals_consistent_tangent_plane(30)
```

### 3.5 Save Processed Cloud

```python
# Save as NPZ for ML pipeline
points_array = np.asarray(pcd_down.points)
normals_array = np.asarray(pcd_down.normals)
np.savez("data/processed/cloud_clean.npz", points=points_array, normals=normals_array)
```

---

## STEP 4 — GROUND CLASSIFICATION AND RASTER GENERATION

### 4.1 PDAL Ground Classification Pipeline

Create file `pipeline/ground_classify.json`:

```json
{
  "pipeline": [
    {
      "type": "readers.las",
      "filename": "data/raw/terrain_tile.laz"
    },
    {
      "type": "filters.assign",
      "assignment": "Classification[:]=0"
    },
    {
      "type": "filters.csf",
      "resolution": 1.0,
      "threshold": 0.5,
      "time_step": 0.65,
      "iterations": 500,
      "cloth_resolution": 0.5
    },
    {
      "type": "filters.range",
      "limits": "Classification[2:2]"
    },
    {
      "type": "writers.las",
      "filename": "data/processed/ground_only.las"
    }
  ]
}
```

Run:
```bash
pdal pipeline pipeline/ground_classify.json
```

### 4.2 DTM Generation (ground points only)

```json
{
  "pipeline": [
    {
      "type": "readers.las",
      "filename": "data/processed/ground_only.las"
    },
    {
      "type": "writers.gdal",
      "filename": "data/rasters/DTM_0.5m.tif",
      "resolution": 0.5,
      "output_type": "idw",
      "window_size": 6
    }
  ]
}
```

### 4.3 DSM Generation (all returns)

```json
{
  "pipeline": [
    {
      "type": "readers.las",
      "filename": "data/raw/terrain_tile.laz"
    },
    {
      "type": "writers.gdal",
      "filename": "data/rasters/DSM_0.5m.tif",
      "resolution": 0.5,
      "output_type": "max"
    }
  ]
}
```

### 4.4 Canopy Height Model (DSM minus DTM)

```python
import rasterio
import numpy as np

with rasterio.open("data/rasters/DSM_0.5m.tif") as dsm_f:
    dsm = dsm_f.read(1)
    profile = dsm_f.profile

with rasterio.open("data/rasters/DTM_0.5m.tif") as dtm_f:
    dtm = dtm_f.read(1)

chm = dsm - dtm
chm[chm < 0] = 0  # clip negatives

with rasterio.open("data/rasters/CHM_0.5m.tif", 'w', **profile) as dst:
    dst.write(chm, 1)
```

---

## STEP 5 — TERRAIN LABELLING

### Five Terrain Classes

| Class ID | Label | Description |
|---|---|---|
| 0 | Bare Ground | Exposed soil, paths, dry riverbeds |
| 1 | Low Vegetation | Grass, shrubs below 1m height |
| 2 | Dense Canopy | Tree crowns above 1m |
| 3 | Rock Outcrop | Exposed rock, boulders |
| 4 | Agricultural Cover | Cultivated fields, crop rows |

### Labelling Tool: CloudCompare (Free)
Download: https://cloudcompare.org/

### Labelling Workflow
1. Open `data/processed/cloud_clean.npz` or the original LAZ in CloudCompare
2. Use **Segment** tool to isolate regions by class
3. Assign scalar field value (0–4) per segment using **Edit → Scalar Fields**
4. Export each labelled cloud as LAS with scalar field preserved
5. Merge all classes into one labelled LAS file

### Target Point Counts
- Minimum 100,000 labelled points per class
- Aim for 300,000 per class for balanced training
- If a class is rare in the data (rock outcrop), oversample it during training

### Export for Training

```python
import laspy
import numpy as np

las = laspy.read("data/labelled/terrain_labelled.las")
points = np.vstack([las.x, las.y, las.z]).T
labels = np.array(las.classification)

np.savez("data/labelled/training_data.npz", points=points, labels=labels)
print(f"Labelled points: {len(points):,}")
print(f"Class distribution: {np.bincount(labels.astype(int))}")
```

---

## STEP 6 — POINTNET++ MODEL TRAINING

### 6.1 Get PointNet++ Source

```bash
git clone https://github.com/yanx27/Pointnet_Pointnet2_pytorch.git model/pointnet2
cd model/pointnet2
pip install -r requirements.txt
```

### 6.2 Prepare Dataset

Split labelled data into train/val/test (70/15/15):

```python
import numpy as np
from sklearn.model_selection import train_test_split

data = np.load("data/labelled/training_data.npz")
points = data["points"]
labels = data["labels"]

# Normalise XYZ to unit sphere
centroid = points.mean(axis=0)
points -= centroid
scale = np.max(np.linalg.norm(points, axis=1))
points /= scale

X_train, X_test, y_train, y_test = train_test_split(
    points, labels, test_size=0.3, stratify=labels, random_state=42
)
X_val, X_test, y_val, y_test = train_test_split(
    X_test, y_test, test_size=0.5, stratify=y_test, random_state=42
)

np.savez("data/processed/train.npz", points=X_train, labels=y_train)
np.savez("data/processed/val.npz",   points=X_val,   labels=y_val)
np.savez("data/processed/test.npz",  points=X_test,  labels=y_test)
```

### 6.3 Training Configuration

Key hyperparameters to set in the PointNet++ config:

```
num_classes: 5
num_points: 4096          # points per sample block
batch_size: 16
learning_rate: 0.001
optimizer: Adam
lr_scheduler: cosine decay
epochs: 200
loss: CrossEntropyLoss with inverse-frequency class weights
```

### 6.4 Class Weights (handle imbalance)

```python
import torch
import numpy as np

labels = np.load("data/processed/train.npz")["labels"]
counts = np.bincount(labels.astype(int), minlength=5)
weights = 1.0 / (counts + 1e-6)
weights = weights / weights.sum()
class_weights = torch.FloatTensor(weights).cuda()

criterion = torch.nn.CrossEntropyLoss(weight=class_weights)
```

### 6.5 Run Training

```bash
cd model/pointnet2
python train_semseg.py \
  --model pointnet2_sem_seg \
  --dataset custom \
  --data_path ../../data/processed/ \
  --num_classes 5 \
  --epoch 200 \
  --batch_size 16 \
  --learning_rate 0.001 \
  --log_dir ridgelens_run1
```

Use Google Colab Pro with A100 if no local GPU. Training 200 epochs takes ~3–6 hours on a mid-range GPU.

---

## STEP 7 — MODEL EVALUATION

### 7.1 Metrics to Report

| Metric | Description |
|---|---|
| Overall Accuracy (OA) | % of all points correctly classified |
| Mean IoU (mIoU) | Average IoU across all 5 classes |
| Per-class IoU | IoU for each individual class |
| Precision / Recall | Per class |

### 7.2 Evaluation Script

```python
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report

# Load predictions and ground truth
y_true = np.load("data/processed/test.npz")["labels"]
y_pred = np.load("model/predictions.npz")["preds"]  # saved during inference

# Overall accuracy
oa = (y_true == y_pred).mean() * 100
print(f"Overall Accuracy: {oa:.2f}%")

# Per-class IoU
cm = confusion_matrix(y_true, y_pred)
iou_per_class = []
for i in range(5):
    tp = cm[i, i]
    fp = cm[:, i].sum() - tp
    fn = cm[i, :].sum() - tp
    iou = tp / (tp + fp + fn + 1e-6)
    iou_per_class.append(iou)
    print(f"Class {i} IoU: {iou:.4f}")

print(f"Mean IoU: {np.mean(iou_per_class):.4f}")
print(classification_report(y_true, y_pred,
    target_names=["Bare Ground","Low Veg","Dense Canopy","Rock","Agriculture"]))
```

### 7.3 Target Accuracy Benchmarks

| Metric | Minimum Acceptable | Target |
|---|---|---|
| Overall Accuracy | > 80% | > 88% |
| Mean IoU | > 0.60 | > 0.72 |
| Bare Ground IoU | > 0.75 | > 0.85 |
| Dense Canopy IoU | > 0.70 | > 0.80 |

---

## STEP 8 — APPLICATION OUTPUTS

Generate five map outputs from the classified point cloud and rasters using QGIS and Python.

### Output 1 — Terrain Survey Map
- Classified 3D point cloud rendered by class colour
- Contour lines at 1m intervals from DTM
- Slope raster (degrees) from DTM
- Tool: QGIS → Raster → Terrain Analysis → Slope

### Output 2 — Agriculture Map
- Mask agricultural cover class (class 4) from classified cloud
- Extract plot boundaries as polygons
- Estimate crop-covered area in hectares
- Tool: GDAL polygonize on classified raster

### Output 3 — Forest Mapping
- Canopy Height Model (CHM = DSM − DTM)
- Vegetation density map from point density of class 2
- Colour-code by canopy height bands: 1–3m, 3–10m, >10m

### Output 4 — Surveillance / Line-of-Sight
- Load DTM into QGIS
- Use QGIS Viewshed tool: place observer point, compute visible area
- Output: visibility raster showing terrain occlusion

### Output 5 — Water Resource Management
- Load DTM into QGIS
- Run: Raster → Analysis → Fill Sinks (Wang & Liu)
- Then: Raster → Analysis → Flow Direction (D8)
- Then: Raster → Analysis → Flow Accumulation
- Output: drainage network + catchment area map

---

## STEP 9 — DASHBOARD

### Stack
- **Backend:** FastAPI (Python) — serves point cloud, raster files, model predictions
- **Frontend:** React — 3D viewer + map layers + classification results

### Minimum Dashboard Features
1. 3D point cloud viewer (use Potree.js or Three.js)
2. DTM/DSM layer toggle on 2D map
3. Classification result overlay
4. Per-class statistics panel (point counts, area estimates)
5. Flight log placeholder (ready for Sem 8 real data)

### Quick FastAPI Setup

```python
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="RidgeLens Dashboard API")
app.add_middleware(CORSMiddleware, allow_origins=["*"])

@app.get("/stats")
def get_stats():
    return {
        "total_points": 1_450_000,
        "classes": {
            "bare_ground": 320000,
            "low_vegetation": 410000,
            "dense_canopy": 390000,
            "rock_outcrop": 180000,
            "agriculture": 150000
        },
        "model_miou": 0.74,
        "overall_accuracy": 0.89
    }
```

---

## SEMESTER 7 DELIVERABLES CHECKLIST

- [ ] Open-source LiDAR dataset downloaded and documented (source, CRS, area)
- [ ] Point cloud cleaned: outliers removed, downsampled, normals estimated
- [ ] Ground classification complete: ground/non-ground separated
- [ ] DTM generated at ≤0.5m resolution as GeoTIFF
- [ ] DSM generated at ≤0.5m resolution as GeoTIFF
- [ ] Canopy Height Model generated
- [ ] Manual labelling complete: 5 classes, minimum 100K points per class
- [ ] PointNet++ model trained: 200 epochs, logged loss curves
- [ ] Model evaluated: OA, mIoU, per-class IoU reported
- [ ] Five application output maps generated in QGIS
- [ ] FastAPI backend running locally
- [ ] React dashboard rendering point cloud and stats
- [ ] Research paper draft started (methodology + results sections)

---

## SEMESTER 8 HANDOFF (WHAT SEM 7 ENABLES)

When hardware is procured and the drone flies in Sem 8, the following plug directly into the already-built pipeline:

| Sem 7 (Software, Open Data) | Sem 8 (Hardware, Real Data) |
|---|---|
| Open-source LiDAR LAZ files | Drone-collected rosbag2 → LAZ |
| Simulated survey area | Bidholi region, Dehradun |
| Pre-trained model on similar terrain | Fine-tune on Bidholi field data |
| Dashboard with placeholder flight logs | Live flight data fed into dashboard |
| Validated pipeline metrics | Re-validated on real Himalayan data |

The model trained this semester will serve as the **baseline model** in the final paper, with the Bidholi-fine-tuned version as the **proposed model**. This gives a clean experimental comparison — a research contribution in itself.

---

## NOVELTY CLAIMS (UNCHANGED)

1. First PointNet++ terrain segmentation model trained and validated specifically for lower Himalayan terrain profiles
2. Full open-source, low-cost pipeline from raw LiDAR to classified application outputs — replicable by any Indian research team
3. Direct comparison: pre-trained on open data vs. fine-tuned on field data — quantified transfer learning benefit on Indian terrain

---

## TOOLS REFERENCE

| Tool | Purpose | Link |
|---|---|---|
| OpenTopography | LiDAR data download | portal.opentopography.org |
| PDAL | Point cloud processing + ground filter | pdal.io |
| Open3D | Preprocessing + visualisation | open3d.org |
| CloudCompare | Manual labelling | cloudcompare.org |
| PointNet++ (PyTorch) | Model training | github.com/yanx27/Pointnet_Pointnet2_pytorch |
| QGIS | Raster analysis + application maps | qgis.org |
| Rasterio | GeoTIFF read/write in Python | rasterio.readthedocs.io |
| FastAPI | Dashboard backend | fastapi.tiangolo.com |
| React + Potree.js | 3D point cloud viewer | potree.org |

---

*RidgeLens — Building terrain intelligence, one point at a time.*  
*Dhruva Systems · UPES Dehradun · 2026–27*
