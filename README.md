# Stereo Biomechanical Joint 3D Reconstruction

Desktop application for reconstructing 3D Cartesian joint coordinates `(X, Y, Z)` and analyzing 3D joint kinematics from calibrated two-camera stereo views using classical image processing, Direct Linear Transformation (DLT), epipolar geometry, and linear SVD triangulation.

## Overview

Single-view 2D video loses metric depth along each camera ray. This project implements a calibrated two-view photogrammetric motion-capture pipeline without deep-learning pose models:

1. **2D Marker Segmentation (`src/image_processing.py`):** Applies Gaussian smoothing, BGR-to-HSV conversion, multi-band color thresholding (`right`, `left`, `center` anatomical groups), elliptical morphological opening/closing, contour circularity filtering, and first-order spatial moments (`M10/M00`, `M01/M00`) for sub-pixel 2D centroid estimation.
2. **Camera Calibration & Epipolar Geometry (`src/calibration.py`):** Supports pinhole intrinsic/extrinsic projection matrices `P = K[R | t]`, Hartley-normalized 11-parameter 3D Direct Linear Transformation (DLT), fundamental matrix `F` estimation, and symmetric epipolar distance evaluation.
3. **3D Linear SVD Triangulation (`src/triangulation.py`):** Pairs unordered 2D detections across stereo views via minimum-cost bipartite matching under epipolar and capture-volume constraints, then solves the row-normalized `4 x 4` homogeneous system `A X = 0` via Singular Value Decomposition to recover metric 3D coordinates `(X, Y, Z)` and 2D reprojection error.
4. **Biomechanical Modeling (`src/biomechanics.py`):** Reconstructs a 15-joint anatomical skeleton, applies zero-phase binomial trajectory smoothing, computes viewpoint-invariant 3D interior joint angles (`Knee`, `Hip`, `Elbow`, `Shoulder`), estimates whole-body 3D Center of Mass (CoM) using Winter anthropometric segment weights, and exports per-frame coordinates to CSV.
5. **Interactive Desktop GUI (`src/gui.py`):** Built with `tkinter` and `matplotlib` (`Axes3D`), providing synchronized dual-camera stage inspection, built-in calibrated motion sequences (`Athletic Squat`, `Vertical Jump`, `Running Stride`), custom stereo image pair loading, interactive manual click-to-digitize mode with epipolar guide lines, and CSV export.

## Project Structure

```text
.
├── main.py                      # Application entry point
├── build_exe.py                 # PyInstaller single-file packaging script
├── requirements.txt             # Python dependencies
├── sample_data/                 # Sample stereo pair and JSON camera calibration
├── src/
│   ├── calibration.py           # Pinhole camera model, 3D DLT, fundamental matrix
│   ├── image_processing.py      # HSV segmentation, morphology, contour moments
│   ├── triangulation.py         # SVD triangulation and stereo correspondence solver
│   ├── biomechanics.py          # 15-joint skeleton, 3D angles, CoM, smoothing, CSV
│   ├── synthetic_dataset.py     # Forward-kinematic stereo motion generator
│   └── gui.py                   # Tkinter + Matplotlib 3D desktop interface
└── tests/
    ├── test_triangulation.py    # Calibration, epipolar, and SVD triangulation tests
    ├── test_image_processing.py # Marker segmentation and kinematic unit tests
    └── test_biomechanics.py     # End-to-end stereo reconstruction accuracy tests
```

## Setup and Usage

Create a virtual environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate      # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Launch the desktop application:

```bash
python main.py
```

Run the automated test suite:

```bash
pytest -v
```

## Building a Standalone Executable

To package the application into a standalone single-file executable (`dist/BiomechanicalJoint3D` or `dist/BiomechanicalJoint3D.exe` on Windows):

```bash
python build_exe.py
```

A GitHub Actions workflow (`.github/workflows/build.yml`) automatically runs the test suite and compiles a native `x64` Windows executable (`BiomechanicalJoint3D.exe`) on every push to `main`.
