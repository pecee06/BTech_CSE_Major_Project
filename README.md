# Wall Crack Segmentation & Stitching Pipeline

A Python-based computer vision system for automated detection, segmentation, and stitching of cracks in wall images. This project uses YOLO for segmentation, SIFT keypoint detection for image alignment, and advanced image processing techniques to create comprehensive crack maps.

## Project Overview

This pipeline chains together multiple image processing modules to:

1. **Generate binary masks** - Detect and segment cracks using a pre-trained YOLO model
2. **Extract keypoints** - Identify SIFT features in images for alignment
3. **Match keypoints** - Find corresponding features between image pairs
4. **Warp and stitch masks** - Align and combine masks from multiple images into a unified representation
5. **Compute metrics** - Calculate IoU and SSIM metrics for quality assessment

## Prerequisites

- **Python 3.10 or higher**
- **pip** (Python package manager)
- **Git** (for cloning the repository)

## Setup Instructions

### Step 1: Clone the Repository

```bash
git clone <repository-url>
cd BTech_CSE_Major_Project
```

### Step 2: Create a Virtual Environment

```bash
# On Windows
python -m venv .venv
.venv\Scripts\activate

# On macOS/Linux
python3 -m venv .venv
source .venv/bin/activate
```

### Step 3: Download the Dataset

Download the crack segmentation dataset and extract it into the project root:

```bash
# You can download the dataset from:
# https://github.com/ultralytics/assets/releases/download/v0.0.0/crack-seg.zip

# After downloading, extract it so that the following structure exists:
# BTech_CSE_Major_Project/
#   ├── data/
#   │   ├── crack-seg.yaml
#   │   ├── images/
#   │   │   ├── train/
#   │   │   ├── val/
#   │   │   └── test/
#   │   └── labels/
#   │       ├── train/
#   │       ├── val/
#   │       └── test/
```

**Manual Steps:**

1. Visit: https://github.com/ultralytics/assets/releases/download/v0.0.0/crack-seg.zip
2. Download the ZIP file
3. Extract it to the project root directory
4. Ensure the `data/` folder contains `crack-seg.yaml` and subdirectories with images and labels

#### Dataset Configuration (crack-seg.yaml)

The `crack-seg.yaml` file contains the dataset configuration:

```yaml
path: # dataset root dir
train: images/train # train images (relative to 'path') 3717 images
val: images/val # val images (relative to 'path') 112 images
test: images/test # test images (relative to 'path') 200 images

# Classes
names:
  0: crack
```

**Configuration Details:**

- **path**: Root directory of the dataset (absolute path to the `data/` folder)
- **train**: Path to training images directory relative to `path` (contains ~3,717 images)
- **val**: Path to validation images directory relative to `path` (contains ~112 images)
- **test**: Path to test images directory relative to `path` (contains ~200 images)
- **names**: Class definitions, where class ID `0` corresponds to `crack`

Each image in these directories has a corresponding label file in the `labels/` directory with the same filename but `.txt` extension, containing segmentation mask annotations.

### Step 4: Install Dependencies

```bash
pip install -e .
```

This installs the project in editable mode with all required dependencies, including:

- `ultralytics` (YOLO)
- OpenCV
- NumPy
- And other supporting libraries

### Step 5: Verify Installation

```bash
python -c "from ultralytics import YOLO; print('Installation successful!')"
```

## Usage Guide

### Preparing Input Images

Place your images in the `test_program/input/` directory:

```bash
test_program/
├── input/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── image3.jpg
```

Supported image formats: `.jpg`, `.jpeg`, `.png`, `.bmp`

### Running the Pipeline

1. **Activate the virtual environment** (if not already active):

   ```bash
   # On Windows
   .venv\Scripts\activate

   # On macOS/Linux
   source .venv/bin/activate
   ```

2. **Run the main pipeline**:

   ```bash
   python main.py
   ```

3. **Choose an option** when prompted:
   - **[P] Process** - Runs the full pipeline on all images in `test_program/input/`
   - **[C] Clear** - Deletes all contents from `test_program/input/`, `test_program/output/`, and `test_program/binary_masks/`

### Understanding the Output

After processing, the following directories will contain results:

- **`test_program/binary_masks/`** - Binary segmentation masks for individual images
- **`test_program/output/`** - Final stitched masks and combined results
- **`test_program/sift_features.pkl`** - Extracted SIFT keypoints and descriptors
- **`test_program/adjacency_graph.pkl`** - Image alignment and adjacency information

### Pipeline Stages Explained

#### Stage 1: Binary Mask Generation

- Uses the pre-trained YOLO model (`model/best.onnx`)
- Detects cracks in input images
- Outputs binary masks where cracks are highlighted

#### Stage 2: Keypoint Extraction

- Extracts SIFT features from each image
- Stores keypoints and descriptors for later matching
- File: `src/detect_keypoint.py`

#### Stage 3: Keypoint Matching

- Matches corresponding keypoints between image pairs
- Establishes geometric relationships between images
- File: `src/match_keypoints.py`

#### Stage 4: Mask Stitching

- Warps and aligns masks based on matched keypoints
- Combines multiple masks into a unified segmentation
- File: `src/warp_masks.py`

#### Stage 5: Quality Metrics

- Computes Intersection over Union (IoU)
- Computes Structural Similarity Index (SSIM)
- Location: `src/metrics/`

## Project Structure

```
BTech_CSE_Major_Project/
├── main.py                      # Main pipeline orchestrator
├── pyproject.toml              # Project configuration and dependencies
├── README.md                   # This file
├── data/                       # Dataset directory (after extraction)
│   ├── crack-seg.yaml
│   ├── images/
│   └── labels/
├── src/                        # Source code modules
│   ├── generate_binary_mask.py # YOLO-based mask generation
│   ├── detect_keypoint.py      # SIFT keypoint extraction
│   ├── match_keypoints.py      # Keypoint matching
│   ├── warp_masks.py           # Mask alignment and stitching
│   ├── train_model.ipynb       # Model training notebook
│   ├── metrics/                # Quality metrics
│   │   ├── iou.py            # Intersection over Union
│   │   └── ssim.py           # Structural Similarity
│   └── yolo26l-seg.pt         # Pre-trained YOLO weights
├── model/
│   └── best.onnx              # Optimized YOLO model (ONNX format)
└── test_program/              # Testing directory
    ├── input/                 # Place input images here
    ├── output/                # Generated output files
    └── binary_masks/          # Intermediate binary masks
```

## Example Workflow

```bash
# 1. Activate environment
.venv\Scripts\activate

# 2. Place images in test_program/input/

# 3. Run the pipeline
python main.py
# Select [P] for Process

# 4. Check results
# - Binary masks: test_program/binary_masks/
# - Final output: test_program/output/

# 5. Optional: Clear and start fresh
python main.py
# Select [C] for Clear
```

## Troubleshooting

### Import Errors

```
ModuleNotFoundError: No module named 'ultralytics'
```

**Solution:** Ensure you've run `pip install -e .` with the virtual environment activated.

### Model Not Found

```
FileNotFoundError: model/best.onnx
```

**Solution:** Verify that the `model/best.onnx` file exists in the project directory.

### Dataset Not Found

```
FileNotFoundError: data/ directory not found
```

**Solution:** Download and extract the dataset from https://github.com/ultralytics/assets/releases/download/v0.0.0/crack-seg.zip

### No Input Images

```
No images found in test_program/input/
```

**Solution:** Place your image files (`.jpg`, `.png`, `.bmp`, etc.) in the `test_program/input/` directory.

## System Requirements

- **RAM:** Minimum 4GB (8GB+ recommended)
- **Storage:** At least 5GB for the dataset and models
- **GPU:** Optional but recommended for faster processing (CUDA-compatible GPU)

## Dependencies

- `ultralytics>=8.4.41` - YOLO object detection and segmentation
- `opencv-python` - Computer vision operations
- `numpy` - Numerical computing
- `scikit-image` - Image processing utilities
- `scipy` - Scientific computing

See `pyproject.toml` for the complete list.

## Notes

- The model is optimized in ONNX format for faster inference
- SIFT keypoint matching provides robust image alignment
- The stitching algorithm handles overlapping regions intelligently
- Quality metrics help assess segmentation accuracy

## Support

For issues or questions, refer to the source modules in the `src/` directory for detailed documentation.

---

**Last Updated:** May 2026  
**Python Version:** 3.10+  
**Project Version:** 0.1.0
