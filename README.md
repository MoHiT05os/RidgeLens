<div align="center">

<img src="docs/images/ridgelens_banner.png" alt="RidgeLens — Digital Lens over Himalayan Ridges" width="100%"/>

<br/><br/>

[![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch PointNet++](https://img.shields.io/badge/PyTorch-PointNet%2B%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Open3D](https://img.shields.io/badge/Open3D-0.20-0EA5E9?style=for-the-badge)](https://www.open3d.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![ROS 2 + PX4](https://img.shields.io/badge/ROS%202%20%7C%20PX4-FAST--LIO2-1B365D?style=for-the-badge)](https://docs.px4.io/)
[![Overall Accuracy](https://img.shields.io/badge/Test%20OA-86.29%25-16A34A?style=for-the-badge)](#results)
[![Mean IoU](https://img.shields.io/badge/Mean%20IoU-0.7229-15803D?style=for-the-badge)](#results)
[![License: MIT](https://img.shields.io/badge/License-MIT-F59E0B?style=for-the-badge)](LICENSE)

<h3>Autonomous LiDAR-Equipped UAV Design, Terrain-Aware Navigation &amp; Deep-Learning 3D Point Cloud Mapping Pipeline for the Lower Himalayan Region</h3>

[Overview](#-overview) •
[Architecture](#-system-architecture) •
[Results & Visuals](#-experimental-results--visuals) •
[Datasets](#-dual-dataset-validation) •
[Drone & Navigation](#-uav-fabrication--lower-himalayan-navigation) •
[Quick Start](#-quick-start) •
[API](#-fastapi-dashboard-api) •
[Team](#-team--acknowledgments)

</div>

---

## 🏔️ Overview

**RidgeLens** (*Digital Lens over Himalayan Ridges*) is an end-to-end, low-cost **Autonomous LiDAR-UAV and Deep-Learning 3D Terrain Intelligence** platform engineered for steep, vegetated, and landslide-prone terrains of the **Lower Himalayan foothills (Uttarakhand, India)**.

Because hardware procurement is scheduled for **Semester 8**, **Semester 7** strategically engineered, debugged, and quantitatively validated the entire **software, AI/ML, and geospatial pipeline** on both synthetic Lower-Himalayan profiles (`416,000` points) and real open-source airborne LiDAR (`autzen_trim.laz` `110,000` points; `vegetation_1_3.las` `10,683` points).

> 📄 **Full Updated Report:** Download or view [RidgeLens_Synopsis_Report_Updated.docx](RidgeLens_Synopsis_Report_Updated.docx) and [RidgeLens-Sem7-SoftwareBible.md](RidgeLens-Sem7-SoftwareBible.md).

<div align="center">
  <img src="docs/images/pointcloud_3d_preview.png" alt="RidgeLens 3D Point Cloud Elevation & 5-Class Semantic Map" width="96%"/>
  <br/>
  <sub><b>3D LiDAR Terrain Preview:</b> Elevation relief (left) and 5-class semantic terrain targets across the 200 m × 200 m Lower-Himalayan profile (<code>EPSG:32644</code>).</sub>
</div>

---

## 🧩 System Architecture

RidgeLens connects an offline-validated AI & GIS intelligence core (**Track A — Completed in Semester 7**) with custom UAV fabrication, `FAST-LIO2` SLAM, and terrain-following Himalayan flight operations (**Track B — Semester 8**).

```mermaid
flowchart LR
    subgraph S7["Track A: Validated Software & AI Core (Semester 7 Complete)"]
        A1["Raw LiDAR (.las / .laz)\n416K Synthetic + 110K Real"] --> A2["Open3D Preprocessing\nSOR + 0.10m Voxel + Normals"]
        A2 --> A3["Ground Filter & Aligned Rasters\nDTM / DSM / CHM / Slope (0.5m)"]
        A2 --> A4["20m x 20m Spatial Tiling\n100 Blocks (70/15/15 Split)"]
        A4 --> A5["PointNet++ (6-Channel)\n200 Epochs CUDA GPU (86.29% OA)"]
        A3 --> A6["5 QGIS Domain Maps\nSurvey, Agri, Forest, LoS, Water"]
        A5 --> A7["FastAPI Backend\n/stats & /points JSON"]
    end

    subgraph S8["Track B: Custom UAV & Himalayan Flight (Semester 8)"]
        B1["Custom 650-800mm UAV\nPixhawk 6X + RTK-GNSS + LiDAR"] --> B2["Jetson Orin + ROS 2 Humble\nFAST-LIO2 SLAM (>100 Hz)"]
        B2 --> B3["Lower Himalayan Navigation\nTerrain-Follow + Octomap Avoidance"]
        B3 --> B4["Field rosbag2 -> LAZ\nBidholi & Foothill Corridors"]
    end

    A5 -.->|"Pre-trained Baseline\n(Transfer Learning)"| B4
    B4 -.->|"Fine-Tune PointNet++"| A5
```

<details>
<summary><b>📐 View Master 3-Phase Engineering Flowchart &amp; Key Architectural Fixes</b></summary>
<br/>

<div align="center">
  <img src="docs/images/system_architecture.png" alt="RidgeLens Master Three-Phase Flowchart" width="95%"/>
</div>

<br/>

| Engineering Defect Identified | Root Cause / Risk | Fix Implemented in RidgeLens |
|---|---|---|
| **Random Point-Level Split Leakage** | Splitting individual points places neighbors 10 cm apart in both train & test, inflating accuracy. | Partitioned into **100 non-overlapping 20 m × 20 m spatial blocks** in [`prepare_blocks.py`](ridgelens/model/prepare_blocks.py). |
| **Global Unit-Sphere Scale Collapse** | Normalizing an entire 200 m tile into `[-1, 1]` crushes 10 m trees to `~0.05` units. | Applied **local per-block normalization** (XY centered per block, Z relative to local block ground). |
| **DTM / DSM Grid Misalignment** | Independent GDAL grids caused shape mismatches in `CHM = DSM - DTM`. | Pinned unified bounds, origin, and `0.5 m` pixel grid in [`ground_and_rasters.py`](ridgelens/pipeline/ground_and_rasters.py). |
| **PointNet++ Dataset Schema Mismatch** | Upstream repos hardcode indoor S3DIS 9-channel `.npy` room files. | Built custom 6-channel `(X, Y, Z, nx, ny, nz)` PyTorch `Dataset` + `PointNet2SemSeg` in [`dataset.py`](ridgelens/model/dataset.py) & [`train.py`](ridgelens/model/train.py). |
| **Portal Blockers & Windows GDAL Errors** | OpenTopography/NZ UI friction and Windows `pip` GDAL wheel failures. | Configured Miniforge `conda-forge` stack, pure-Python ground-filter fallback, offline generator + direct HTTPS USGS/PDAL fetcher. |

</details>

---

## 📊 Experimental Results & Visuals

Evaluated on **61,440 held-out test points** across **15 completely unseen spatial blocks** after 200 epochs of CUDA GPU training on Kaggle (`Adam`, `lr=0.001`, Cosine Annealing LR, inverse-frequency weighted `CrossEntropyLoss`):

| Benchmark Metric | Min. Acceptable | Target Goal | **RidgeLens Achieved** | Status |
| :--- | :---: | :---: | :---: | :---: |
| **Overall Accuracy (OA)** | `> 80.0%` | `> 88.0%` | **`86.29%`** *(Best Val: 84.06%)* | ✅ Passed |
| **Mean IoU (mIoU)** | `> 0.60` | `> 0.72` | **`0.7229`** | 🏆 Target Exceeded |
| **Bare Ground IoU** | `> 0.75` | `> 0.85` | **`0.8209`** | ✅ Passed |
| **Dense Canopy IoU** | `> 0.70` | `> 0.80` | **`0.9613`** | 🏆 Target Exceeded |
| **Macro F1-Score** | — | — | **`0.8278`** | ✅ Strong Balance |

<div align="center">
  <img src="docs/images/model_performance_chart.png" alt="PointNet++ Confusion Matrix & Per-Class IoU" width="98%"/>
  <br/>
  <sub><b>Figure 1:</b> Normalized 5-class confusion matrix across 61,440 spatial test samples (left) and per-class IoU vs. Semester 7 target benchmark (right).</sub>
</div>

<details>
<summary><b>🔍 Expand Detailed Per-Class Precision, Recall, F1 &amp; Confusion Matrix</b></summary>
<br/>

| Class ID & Terrain Category | IoU | Precision | Recall | F1-Score | Test Support (pts) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **0 — Bare Ground** | `0.8209` | `0.8835` | `0.9205` | `0.9016` | `23,121` |
| **1 — Low Vegetation** | `0.4719` | `0.7386` | `0.5666` | `0.6413` | `9,473` |
| **2 — Dense Canopy** | `0.9613` | `0.9714` | `0.9893` | `0.9803` | `12,327` |
| **3 — Rock Outcrop** | `0.6157` | `0.7411` | `0.7844` | `0.7621` | `3,850` |
| **4 — Agricultural Cover** | `0.7448` | `0.8288` | `0.8803` | `0.8537` | `12,669` |
| **Macro / Overall** | **mIoU: `0.7229`** | **Macro: `0.8327`** | **Macro: `0.8282`** | **Macro: `0.8278`** | **OA: `86.29%` (`61,440`)** |

Source metrics stored in [`ridgelens/model/metrics.json`](ridgelens/model/metrics.json) and [`ridgelens/model/predictions.npz`](ridgelens/model/predictions.npz).

</details>

### 🗺️ Geospatial Raster Products (Synthetic Himalayan + Real Open-Source LiDAR)

<div align="center">
  <img src="docs/images/rasters_overview.png" alt="Aligned 0.5m DTM, DSM, CHM, Slope GeoTIFFs" width="92%"/>
  <br/>
  <sub><b>Figure 2:</b> Aligned <code>0.5 m</code> GeoTIFF products (<code>DTM_0.5m.tif</code>, <code>DSM_0.5m.tif</code>, <code>CHM_0.5m.tif</code>, <code>Slope_deg.tif</code>) ready for QGIS analysis (<code>EPSG:32644</code>).</sub>
</div>

<br/>

<div align="center">
  <img src="docs/images/autzen_real_lidar_rasters.png" alt="Real Open-Source Airborne LiDAR DTM & CHM" width="95%"/>
  <br/>
  <sub><b>Figure 3:</b> Real open-source airborne LiDAR validation on <code>autzen_trim.laz</code> (110,000 pts, 114.25 m vertical relief) producing ground-filtered DTM and CHM.</sub>
</div>

---

## 📦 Dual-Dataset Validation

| Dataset | Type / Source | Raw Points | Processed Output | Relief (Z) | Role in RidgeLens |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `terrain_tile.las` / `terrain_labelled.las` | Synthetic Himalayan Profile (`EPSG:32644`, `200×200 m`) | `416,000` | `100` spatial blocks (`70/15/15`) | `52.25 m` (`496.98–549.23 m`) | 5-class PointNet++ training, spatial generalization & raster benchmarking |
| `autzen_trim.laz` | Real Open-Source Airborne LiDAR (PDAL / USGS) | `110,000` | `106,139` cleaned / `86,910` ground | `114.25 m` (`406.26–520.51 m`) | Real LAZ decompression (`lazrs`), ground filter & DTM/CHM validation |
| `vegetation_1_3.las` | Real Open-Source LiDAR Vegetation Sample | `10,683` | Verified LAS 1.3 ingestion | `4.89 m` | ASPRS Class 11 vegetation return parsing validation |

---

## 🚁 UAV Fabrication & Lower Himalayan Navigation (Semester 8)

When hardware procurement lands in **Semester 8**, the pre-trained `best_model.pth` baseline integrates directly with the physical UAV platform for **Bidholi** and broader **Lower Himalayan corridor** surveys (600–2,500 m ASL):

| Subsystem | Selected Stack & Engineering Spec | Himalayan Operational Role |
| :--- | :--- | :--- |
| **Airframe & Propulsion** | 650–800 mm Carbon-Fiber Frame, 6S LiPo, ≥ 2.2:1 Sea-Level Thrust Margin | Sustains ≥ 1.8:1 payload margin in thinner high-altitude air & 15–20 kt ridge winds |
| **Autopilot & Positioning** | Pixhawk 6X (`PX4`), Dual IMU, Dual-Band `RTK-GNSS` + Laser AGL Rangefinder | Centimeter trajectory & real-time Above-Ground-Level (AGL) terrain following |
| **LiDAR + Onboard Compute** | Multi-Return 3D LiDAR (vibration-damped) + Jetson Orin (`ROS 2 Humble`) | Synchronized `rosbag2` capture & `>100 Hz` `FAST-LIO2` SLAM in GPS-degraded canyons |
| **Regional Navigation** | `QGroundControl` Terrain-Following + Onboard Octomap / ESDF Avoidance | Handles 20°–55° steep slopes, emergent >20 m canopy obstacles & multi-corridor stitching |

```mermaid
flowchart TD
    M["QGroundControl 3D Mission\n(SRTM / DTM Envelope + 30% Sidelap)"] --> P["PX4 EKF2 Flight Controller"]
    L["3D LiDAR + 9-DOF IMU\n(Hardware PPS Sync)"] --> F["FAST-LIO2 SLAM\n(>100 Hz Odometry on Jetson)"]
    L --> O["Onboard Octomap / ESDF\nObstacle & Canopy Avoidance"]
    F -->|"/mavros/odometry/out"| P
    O -->|"Dynamic Climb / Reroute"| P
    P --> R["Synchronized rosbag2 -> LAZ\nTransfer-Learn on Sem 7 PointNet++"]
```

<details>
<summary><b>📅 View Semester 7–8 Project Gantt Timeline &amp; QGIS 5-Map Workflow</b></summary>
<br/>

<div align="center">
  <img src="docs/images/project_gantt.png" alt="RidgeLens Project Gantt Chart" width="95%"/>
</div>

### 5 QGIS Engineering Application Maps
1. **Terrain Survey:** `Slope_deg.tif` (`YlOrRd`) + `1.0 m` Contours extracted from `DTM_0.5m.tif`
2. **Agriculture Inventory:** Class 4 crop boundary polygonization + hectare calculation (`$area / 10000`)
3. **Forest Mapping:** Stratified `CHM_0.5m.tif` height bands (`1–3 m`, `3–10 m`, `>10 m`)
4. **Surveillance / Line-of-Sight:** `Visibility Analysis -> Viewshed` over `DTM_0.5m.tif`
5. **Water Resource Management:** `GRASS r.watershed` / `Fill Sinks -> Flow Direction (D8) -> Flow Accumulation`

</details>

---

## ⚡ Quick Start

### 1. Environment Setup (Windows / WSL2 via Miniforge)
```bash
cd ridgelens
conda env create -f environment.yml
conda activate ridgelens
pip install open3d "laspy[lazrs]" torch
```

### 2. Run Full LiDAR & Raster Pipeline
```bash
# Option A: Generate 416,000-point Lower-Himalayan profile dataset (offline)
python pipeline/generate_sample_data.py

# Option B: Download real open-source airborne LiDAR (autzen_trim.laz & vegetation_1_3.las)
python pipeline/download_dataset.py

# Preprocess point cloud (SOR + 0.10m voxel + consistent surface normals)
python pipeline/preprocess.py

# Ground classification + pixel-aligned 0.5m DTM, DSM, CHM, Slope GeoTIFFs
python pipeline/ground_and_rasters.py

# Create leak-free 20m x 20m spatial blocks (70/15/15 train/val/test)
python model/prepare_blocks.py
```

<details>
<summary><b>🚀 Train &amp; Evaluate PointNet++ on Kaggle / Colab GPU</b></summary>

```bash
# 200-epoch GPU training with inverse-frequency class weights
python model/train.py --data-dir data/processed --save-path model/best_model.pth --epochs 200 --batch-size 16

# Evaluate OA, mIoU, per-class IoU, and save metrics.json + predictions.npz
python model/evaluate.py --data-dir data/processed --model-path model/best_model.pth --out-dir model
```

</details>

---

## 🌐 FastAPI Dashboard API

Start the backend server from `ridgelens/`:
```bash
uvicorn backend.main:app --reload --port 8000
```

| Endpoint | Method | Description |
| :--- | :---: | :--- |
| `/health` | `GET` | Service health check (`{"status": "ok"}`) |
| `/stats` | `GET` | Live point counts per class + `overall_accuracy`, `mean_iou`, `per_class_iou` from `metrics.json` |
| `/points?max_points=25000` | `GET` | Centered, downsampled 3D XYZ + class labels JSON buffer for React / Three.js rendering |

---

## 📁 Project Structure

<details>
<summary><b>📂 Expand Full Repository Tree</b></summary>

```text
RidgeLens/
├── README.md
├── LICENSE
├── RidgeLens-Sem7-SoftwareBible.md          # Complete Sem 7 engineering blueprint
├── RidgeLens_Synopsis_Report_Updated.docx   # Full 14-page UPES Major Project Synopsis Report
├── docs/images/                             # Architecture, 3D renders, confusion matrix & raster plots
└── ridgelens/
    ├── environment.yml                      # Conda-Forge environment (Python 3.10, GDAL, Rasterio)
    ├── requirements.txt                     # Core pip dependencies
    ├── SETUP_AND_WALKTHROUGH.md             # Step-by-step laptop + Colab/Kaggle + QGIS guide
    ├── pipeline/
    │   ├── generate_sample_data.py          # 416K-pt synthetic Lower-Himalayan LiDAR generator
    │   ├── download_dataset.py              # Open-source airborne LAZ downloader (PDAL/USGS/LINZ)
    │   ├── preprocess.py                    # Open3D SOR + 0.10m voxel + tangent-plane normals
    │   └── ground_and_rasters.py            # PDAL CSF / Python fallback + aligned DTM/DSM/CHM/Slope
    ├── model/
    │   ├── prepare_blocks.py                # 20m x 20m leak-free spatial block splitter
    │   ├── dataset.py                       # 6-channel PyTorch Dataset + class-weight computation
    │   ├── train.py                         # PointNet2SemSeg (SA + FP) training loop
    │   ├── evaluate.py                      # OA, mIoU & per-class IoU evaluation script
    │   ├── best_model.pth                   # Trained 200-epoch Kaggle GPU checkpoint (86.29% OA)
    │   ├── metrics.json                     # Observed test metrics summary
    │   └── predictions.npz                  # Saved test predictions & ground truth (61,440 pts)
    ├── backend/
    │   └── main.py                          # FastAPI server (/health, /stats, /points)
    └── data/
        ├── raw/                             # Real open-source sample LAZ/LAS files
        ├── rasters/                         # Aligned 0.5m GeoTIFFs (Himalayan profile)
        └── rasters_autzen/                  # Aligned 2.0m GeoTIFFs (Real Autzen validation)
```

</details>

---

## 👥 Team & Acknowledgments

| Role | Name | Details |
| :--- | :--- | :--- |
| **Author** | **Mohit Kumar Yadav** | B.Tech CSE (AI & ML — B2) · SAP ID: `500122588` |
| **Author** | **Nysaa Sahni** | B.Tech CSE (AI & ML — B15) · SAP ID: `500124374` |
| **Mentor** | **Dr. Anil Kumar** | Associate Professor & Cluster Head (AI), School of Computer Science, UPES Dehradun |

<div align="center">
  <sub><b>School of Computer Science · University of Petroleum &amp; Energy Studies (UPES), Dehradun – 248007, Uttarakhand</b></sub>
</div>
