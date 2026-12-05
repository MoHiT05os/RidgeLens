# RidgeLens — Laptop Setup, LiDAR Processing & AI/ML Walkthrough

## 1. What to Install on Your Laptop

### A. Python Environment (Required)
Your laptop currently has **Python 3.14.2**, **Node.js v24.13.0**, and **WSL2** enabled (no NVIDIA GPU detected).
Because `open3d`, `pdal`, `gdal`, and `torch` have best wheel support on **Python 3.10**, install **Miniforge** (lightweight Conda):
1. Download Miniforge for Windows (or inside WSL2 Ubuntu 22.04): https://conda-forge.org/download/
2. Create the environment from the included `environment.yml`:
   ```bash
   conda env create -f environment.yml
   conda activate ridgelens
   ```
   *(If using pip only on Python 3.10/3.11: `pip install -r requirements.txt`)*

### B. Desktop Representation & GIS Tools (Free)
- **CloudCompare** (https://cloudcompare.org/) — 3D point cloud inspection and manual/refined 5-class labelling.
- **QGIS** (https://qgis.org/) — 2D/3D GIS mapping for Slope, Contours, Agriculture polygons, Viewshed (Line-of-Sight), and Hydrology (Fill Sinks → Flow Direction → Flow Accumulation).
- **Google Colab** (free/Pro GPU) — Recommended for running `model/train.py` for 200 epochs on a T4/A100 GPU (your laptop can run 5–20 epoch smoke tests on CPU).

---

## 2. Dataset Strategy (No Portal Blockers)
If OpenTopography / NZ LINZ portals are giving you trouble:
1. **Immediate Offline Start:** Run `python pipeline/generate_sample_data.py` to generate a realistic 100m × 100m hilly LiDAR `.las` file with all 5 classes (`data/raw/terrain_tile.las` and `data/labelled/terrain_labelled.las`).
2. **Real Open-Source LiDAR:** Run `python pipeline/download_dataset.py` to fetch a public `.laz` sample directly via HTTPS, or use **AWS CLI (`--no-sign-request`)** to pull NZ LINZ hilly terrain `.laz` tiles without any account/login.

---

## 3. LiDAR & Data Processing Pipeline
1. **Ingestion (`laspy[lazrs]`):** Reads compressed `.laz` / `.las` XYZ + Classification + CRS metadata.
2. **Outlier Removal (`open3d`):** Statistical Outlier Removal (`nb_neighbors=20, std_ratio=2.0`) strips airborne sensor/bird noise.
3. **Voxel Downsampling (`open3d`):** 10 cm (`0.10m`) voxel grid normalizes point density for consistent ML input.
4. **Surface Normal Estimation (`open3d`):** Hybrid KD-Tree (`radius=0.5m, max_nn=30`) + consistent tangent plane orientation gives local surface geometry (`nx, ny, nz`).
5. **Ground Classification (`PDAL filters.csf` / Grid-Minimum Fallback):** Separates bare earth (`Class 2`) from above-ground vegetation/structures.
6. **Raster Generation (`rasterio` + `scipy`):** Produces pixel-aligned `DTM_0.5m.tif`, `DSM_0.5m.tif`, `CHM_0.5m.tif` (`DSM - DTM`), and `Slope_deg.tif`.

---

## 4. AI / ML Algorithms & Approaches Used
1. **Cloth Simulation Filter (CSF) [PDAL]:** Unsupervised physical simulation that inverts the point cloud and drapes a rigid cloth over it to separate Ground vs. Non-Ground points.
2. **PointNet++ (`PointNet2SemSeg`) [PyTorch]:** Hierarchical 3D deep learning architecture for per-point semantic segmentation across 5 terrain classes:
   - **Set Abstraction (SA) layers:** Farthest Point Sampling (FPS) + Ball Query grouping + shared MLPs to capture multi-scale local 3D geometry (ground vs. rock vs. shrubs vs. tree crowns).
   - **Feature Propagation (FP) layers:** Inverse-distance weighted interpolation + skip connections to restore per-point class logits.
   - **Spatial Block Tiling:** Splits 20m × 20m geographic blocks 70/15/15 (train/val/test) to prevent spatial data leakage.
   - **Inverse-Frequency Class-Weighted CrossEntropyLoss + CosineAnnealingLR:** Handles class imbalance (e.g., rare Rock Outcrop vs. abundant Bare Ground).
3. **Transfer Learning (Semester 8 Handoff):** Pre-train on open-source hilly LiDAR (Sem 7 baseline) → fine-tune on Bidholi drone LiDAR (Sem 8 proposed model).

---

## 5. Run Order (End-to-End)
```bash
# 1. Generate synthetic hilly terrain (or download real .laz)
python pipeline/generate_sample_data.py

# 2. Preprocess point cloud (clean, downsample, normals)
python pipeline/preprocess.py

# 3. Ground classification + DTM / DSM / CHM / Slope GeoTIFFs
python pipeline/ground_and_rasters.py

# 4. Tile into leak-free spatial blocks (train/val/test)
python model/prepare_blocks.py

# 5. Train PointNet++ (use --epochs 200 on GPU/Colab; 10-20 for CPU test)
python model/train.py --epochs 20

# 6. Evaluate OA, mIoU, per-class IoU
python model/evaluate.py

# 7. Start FastAPI dashboard backend
uvicorn backend.main:app --reload --port 8000
```
