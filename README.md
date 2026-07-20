# Building Damage Classification Using Segment Anything Model (SAM) and CNNs

## Overview

This repository contains the implementation of a building damage classification framework for post-disaster satellite imagery. The project investigates how different image representations affect classification performance by comparing three preprocessing strategies:

- Raw post-disaster satellite images
- Ground-truth bounding-box crops
- SAM-generated building segmentation masks

The processed images are classified into four damage categories using deep learning models.

## Damage Classes

- No Damage
- Minor Damage
- Major Damage
- Destroyed

---

## Project Pipeline

```
Post-disaster Image
        │
        ▼
  Building Extraction
        │
        ├── Raw Image
        ├── Bounding Box Crop
        └── SAM Segmentation
                │
                ▼
        CNN Classifier
(MobileNetV3 / EfficientNet-B0)
                │
                ▼
        Damage Prediction
```

---

## Repository Structure

```
SEGMENTATION/
│
├── outputs/
│   ├── sam_arm_fixed/
│   │   └── best_model.pth
│   │
│   └── sam_arm_efficientnet_fixed/
│       └── best_model.pth
│
├── train_images_labels_targets/
├── test_images_labels_targets/
├── sam_crops_split/
│
├── config.py
├── polygon_utils.py
├── sam_segment.py
├── train.py
├── test.py
├── requirements.txt
└── README.md
```

---

## Trained Models

This repository includes the best-performing trained weights for:

- MobileNetV3 (SAM arm)
- EfficientNet-B0 (SAM arm)

The weights are stored as:

```
outputs/sam_arm_fixed/best_model.pth

outputs/sam_arm_efficientnet_fixed/best_model.pth
```

---

## Installation

Clone the repository

```bash
git clone https://github.com/<your-username>/<repository-name>.git
cd <repository-name>
```

Create a virtual environment

```bash
python -m venv venv
```

Activate it

Windows

```bash
venv\Scripts\activate
```

Linux/macOS

```bash
source venv/bin/activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

## Dataset

The project uses the xBD (xView2) building damage assessment dataset.

The dataset should be arranged as:

```
train_images_labels_targets/
    images/
    labels/

test_images_labels_targets/
    images/
    labels/
```

---

## Training

Train the MobileNetV3 model

```bash
python train.py
```

---

## Evaluation

Evaluate the trained model

```bash
python test.py
```

The evaluation reports:

- Test Accuracy
- Precision
- Recall
- Macro-F1 Score
- Confusion Matrix

---

## Loading the Pretrained Model

```python
import torch

checkpoint = torch.load(
    "outputs/sam_arm_fixed/best_model.pth",
    map_location="cpu"
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()
```

If your checkpoint stores only the model weights instead of a checkpoint dictionary, use:

```python
model.load_state_dict(torch.load("outputs/sam_arm_fixed/best_model.pth"))
model.eval()
```

---

## Experimental Results

The study compares three preprocessing strategies:

| Preprocessing | MobileNetV3 | EfficientNet-B0 |
|---------------|------------:|----------------:|
| Raw Images | 84.87% | 83.53% |
| Bounding Boxes | **88.37%** | **88.76%** |
| SAM Masks | 77.57% | 77.29% |

Bounding-box crops achieved the best overall performance, while SAM-generated segmentation masks produced lower classification accuracy, indicating that removing contextual information can negatively impact damage recognition.

---

## Citation

If you use this repository in your research, please cite the corresponding report or publication.

---

## License

This project is released under the MIT License.

---

## Author

Kunal Sharma

Department of Computer Science and Engineering
