# Low-Light Object Detection and Classification of Mosquitos

Detecting and classifying mosquitos in mobile phone photos with YOLOv8.

## Overview

Mosquitos transmit diseases such as Zika, Dengue and Chikungunya, so controlling their populations is vital. Traditional surveillance is expensive and slow. Citizen science lets the public report specimens, and deep learning can automate the labor-intensive work of validating their images.

## Dataset

The data comes from a citizen science project and contains 8,025 real-world images of mosquitos taken on mobile phones.

| Split | Images | Share |
|---|---|---|
| Train | 7,500 | 93.5% |
| Test | 525 | 6.5% |

```
final_dlp_data/
├── train/
│   ├── images/
│   └── labels/      # one .txt file per image
└── test/
    └── images/
sample_submission.csv
```

Each label file contains:

```
class_label bbx_xcenter bbx_ycenter bbx_width bbx_height
```

### Classes

| ID | Name |
|---|---|
| 0 | aegypti |
| 1 | albopictus |
| 2 | anopheles |
| 3 | culex |
| 4 | culiseta |
| 5 | japonicus/koreicus |

## Approach

- **Model:** Ultralytics YOLOv8 with about 3.0M parameters (8.1 GFLOPs), loaded from pre-trained custom weights (`best (1).pt`).
- **Inference:** The highest-confidence box is kept for each image.
- **Coordinates:** Boxes are converted to center, width and height, normalized by image size.
- **Fallback:** If nothing is detected, a random class, box and confidence are written so the image still has a row. This happened for 11 of the 525 test images in the saved run.

## Requirements

- Python 3.10
- A GPU is recommended (the code falls back to CPU)
- `ultralytics` (8.3.43 in the saved run), `torch`, `opencv-python`, `numpy`, `pandas`, `pillow`, `matplotlib`

```bash
pip install ultralytics==8.3.43 pandas
```

## Usage

The notebook (`final__1_.ipynb`) is written for Kaggle.

1. Attach the competition dataset and the trained weights to the notebook.
2. Enable a GPU.
3. Run all cells.

To run it elsewhere, update the dataset, weights and output paths, which are hardcoded to `/kaggle/...`.

### Training

The training command is commented out in the notebook. It is set up as follows:

```bash
yolo task=detect mode=train model=yolov8n.pt imgsz=640 \
     data=Mosquito_v8.yaml epochs=20 batch=8 augment=True name=yolov8n_v8_50e
```

The run name says `50e`, but the configured value is 20 epochs.

## Output

The notebook writes `submission.csv` with one row per test image:

| Column | Description |
|---|---|
| `id` | Row index |
| `ImageID` | Image filename without extension |
| `LabelName` | Predicted class |
| `Conf` | Confidence score |
| `xcenter`, `ycenter` | Normalized box center |
| `bbx_width`, `bbx_height` | Normalized box size |

## Limitations and Future Work

- The notebook reports no validation metrics (mAP, precision or recall). The `val` path in `Mosquito_v8.yaml` points to the unlabeled test images, so hold out part of the training set for validation.
- There is no low-light enhancement step. Options to try include CLAHE, gamma correction and brightness augmentation.
- The random fallback adds noise and makes results non-reproducible. A lower confidence threshold would be a better first fallback.
- Only one mosquito is reported per image.
- Only files ending in `.jpeg` are processed.
