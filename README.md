<p align="center">
  <img src="images/NucleiDetect_logo.png" alt="NucleiNet logo" width="300"/>
</p>

**NucleiNet** is a web-based application for **cell nucleus segmentation and quantitative analysis** of microscopy images. Built with **Python** and **Streamlit**, it supports both **single images** and **multi-frame stacks**, combines classical image processing with **U-Net–based deep learning**, and enables interactive exploration, batch processing, and metric export.

## Features

- Upload a microscopy image **or a stack** (multi-page TIFF, GIF)
- Interactive **cropping** and **pre-processing**, including CLAHE, bilateral filtering, non-local means denoising, unsharp masking, and adaptive thresholding
- Multiple segmentation methods:
  - **Otsu (binary)**
  - **Adaptive (binary)**
  - **Watershed**
  - **U-Net** (Keras `.keras/.h5`or **TFLite `.tflite`**)
- Post-processing to improve separation of touching nuclei:
  - morphological operations
  - hole filling
  - small object removal
  - watershed splitting on binary masks
  - opening by reconstruction
  - skeletonization
- Quantitative metrics:
  - number of detected nuclei
  - mask coverage percentage
  - per-frame metrics for image stacks
- Export options:
  - segmented images (PNG)
  - processed stacks (TIFF)
  - metrics tables (CSV)

## Installation

It is recommended to use a **clean virtual environment** (venv or conda).

Clone the repository:
```bash
git lfs install
git clone https://github.com/AlicjaStasczak/NucleiNet.git
cd NucleiNet
```

## Install dependencies:

Core dependencies:
```bash
pip install -r requirements.txt
```

## Running the application
Standard run:
```bash
streamlit run app.py
```

The application will open in your browser at the local URL printed in the terminal.

## Running with large images or stacks
When working with large microscopy images or large multi-frame TIFF stacks, Streamlit’s default upload and message size limits may be insufficient. Use the following command to increase these limits:
```bash
streamlit run app.py --server.maxUploadSize=2000 --server.maxMessageSize=2000
```
Values are specified in megabytes (MB). Adjust them according to available system memory.

## Notes on large files
Uploaded images and stacks are written to a temporary file on disk.

Multi-frame TIFF stacks are processed frame by frame to reduce memory usage.

Ensure sufficient free disk space in your system temporary directory.

## U-Net model support
The application supports the following model formats:

TFLite (.tflite)

Keras (.keras or .h5)

Models can be manually selected in the sidebar.

## Metrics
Coverage is computed exclusively from the binary segmentation mask (values 0/255).

Cell counting is performed using connected components with optional hole filling, area filtering, and border exclusion.

In stack mode, metrics are exported per frame as a CSV file.

## Limitations and recommendations
Segmentation quality depends strongly on image quality and preprocessing choices.

For very large images, consider downsampling or tiling before segmentation.

## This work was supported by: 

The “Innovative system for testing chemical compounds (especially drugs) on human and animal cells based on microfluidics” project is carried out within the Proof of Concept (PoC FENG) programme of the Foundation for Polish Science co-financed by the European Union under the European Funds for Smart Economy 2021-2027 (FENG).  

## Study models (instance segmentation and counting)

The mode **"Deep learning – study models (instances)"** runs the ten pipelines compared in the accompanying
manuscript (U-Net / U-Net++ / DeepLabV3+ with a boundary class, HoVer-style U-Net, StarDist, the novel Marker U-Net,
SDF U-Net, count-consistent U-Net and two ensembles). Input is only the microscopy image. Each nucleus is returned as
a separate instance; the Metrics tab shows the number of nuclei, the inference scale chosen by the scale-adaptive
inference and a per-nucleus table (area, centroid, equivalent diameter, eccentricity, solidity) with CSV export.

* Code: `study_models/engine.py`; weights: `study_models/weights/` (~95 MB per network, ~660 MB in total,
  stored with Git LFS); tuned parameters: `study_models/configs/`.
* Install: `pip install -r requirements.txt -r requirements-study-models.txt`.
* Recommended: **Marker U-Net** for nucleus delineation (best IoU), **U-Net (3-class)** for counting (lowest count error).
* Runs on CPU (≈4–5 s per 512 × 512 image for a single network, ≈50 s for the ensembles) or GPU.
