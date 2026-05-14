"# Weed Vision - Crop and Weed Detection

A YOLOv8-based computer vision system for detecting and distinguishing between crops and weeds in agricultural images. This project fine-tunes YOLOv8 on the MFWD (Merged Field Weed Dataset) containing 90,000+ images to create the Weed Vision model.

## Overview

This project automates the process of:
- Downloading multiple weed and crop detection datasets from Roboflow
- Merging them into the MFWD (Merged Field Weed Dataset) with 90,000+ images
- Fine-tuning a YOLOv8 object detection model on Param Ganga supercomputer at IIT Roorkee
- Creating the Weed Vision model for accurate weed detection in crop fields
- Evaluating model performance with comprehensive metrics

## Features

- Multi-dataset aggregation from 12+ Roboflow sources
- Automated dataset merging and organization
- YOLOv8 model training pipeline
- Binary classification: Crop vs Weed
- Training visualization and performance metrics

## Requirements

```bash
pip install roboflow ultralytics
```

## Project Structure

```
.
├── model.py                    # Main script for dataset download, merge, and training
├── weed_detection/            # Training results and metrics
│   ├── weights/               # Trained model weights
│   ├── results.csv            # Training metrics
│   ├── confusion_matrix.png   # Model performance visualization
│   └── *.jpg                  # Training/validation batch samples
├── merged_dataset/            # Combined dataset (gitignored)
│   ├── train/
│   ├── valid/
│   └── test/
└── project files/             # Documentation and setup guides
```

## Usage

### 1. Configure Paths

Edit `model.py` to set your base directory:

```python
BASE_DIR = r"D:\crop\iit-r\pre_model"  # Change to your path
```

### 2. Run Dataset Preparation

```bash
python model.py
```

This will:
- Download datasets from Roboflow (skips if already downloaded)
- Merge all datasets into `merged_dataset/`
- Generate `data.yaml` configuration file

### 3. Train the Model

After dataset preparation, run the training command printed by the script:

```bash
python -m ultralytics yolo detect train model=yolov8s.pt data="path/to/data.yaml" epochs=200 imgsz=640 batch=16 project="path" name="weed_detection"
```

### 4. View Results

Training results will be saved in the `weed_detection/` directory:
- `weights/best.pt` - Best model checkpoint
- `results.csv` - Training metrics
- `confusion_matrix.png` - Performance visualization
- Precision/Recall curves

## MFWD Dataset

The Merged Field Weed Dataset (MFWD) aggregates data from 12 Roboflow datasets, containing 90,000+ images:
- weed-and-crop
- weed-detection (multiple variants)
- maize-and-weed-detection
- soyabean-and-weed
- peanut-and-weed
- crop datasets

This comprehensive dataset enables robust weed detection across various crop types and field conditions.

## Weed Vision Model Configuration

- **Model Name**: Weed Vision
- **Base Architecture**: YOLOv8s (fine-tuned)
- **Training Infrastructure**: Param Ganga Supercomputer, IIT Roorkee
- **Dataset**: MFWD (90,000+ images)
- **Classes**: 2 (crop, weed)
- **Image Size**: 640x640
- **Epochs**: 200
- **Batch Size**: 16

## API Key

The project uses Roboflow API. Replace the API key in `model.py`:

```python
API_KEY = "your_api_key_here"
```

## Output

The Weed Vision model produces:
- Detection bounding boxes for crops and weeds in field images
- Confidence scores for each detection
- Performance metrics (mAP, precision, recall)
- Real-time weed identification for precision agriculture applications

## License

This project aggregates datasets from Roboflow. Please check individual dataset licenses for usage restrictions.

## Training Infrastructure

This model was fine-tuned on the Param Ganga supercomputer at IIT Roorkee, leveraging high-performance computing resources for efficient training on the large-scale MFWD dataset.

## Notes

- Ensure sufficient disk space for the MFWD dataset (90,000+ images)
- GPU recommended for training (CUDA-compatible)
- Training on supercomputer infrastructure significantly reduces training time
- Model designed for deployment in precision agriculture systems" 
