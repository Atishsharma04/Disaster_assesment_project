"""
config.py
---------
All paths and settings for the SAM building-segmentation pipeline.
Edit ROOT_DIR to match your project folder, everything else is derived from it.
"""

import os
import torch

# ---------------------------------------------------------------------------
# 1. ROOT PROJECT FOLDER  (change this to your actual path)
# ---------------------------------------------------------------------------
# Example based on your screenshot: D:\SEGMENTATION
ROOT_DIR = r"D:\SEGMENTATION"


# ---------------------------------------------------------------------------
# 2. SPLIT FOLDERS  (matches your file structure exactly)
# ---------------------------------------------------------------------------
SPLITS = {
    "train": {
        "images": os.path.join(ROOT_DIR, "train_images_labels_targets", "train", "images"),
        "labels": os.path.join(ROOT_DIR, "train_images_labels_targets", "train", "labels"),
        "targets": os.path.join(ROOT_DIR, "train_images_labels_targets", "train", "targets"),
        # New output folders the script will create automatically:
        "sam_crops": os.path.join(ROOT_DIR, "train_images_labels_targets", "train", "sam_crops"),
        "sam_masks": os.path.join(ROOT_DIR, "train_images_labels_targets", "train", "sam_masks"),
        "manifest_csv": os.path.join(ROOT_DIR, "train_images_labels_targets", "train", "sam_manifest_train.csv"),
    },
    "test": {
        "images": os.path.join(ROOT_DIR, "test_images_labels_targets", "test", "images"),
        "labels": os.path.join(ROOT_DIR, "test_images_labels_targets", "test", "labels"),
        "targets": os.path.join(ROOT_DIR, "test_images_labels_targets", "test", "targets"),
        "sam_crops": os.path.join(ROOT_DIR, "test_images_labels_targets", "test", "sam_crops"),
        "sam_masks": os.path.join(ROOT_DIR, "test_images_labels_targets", "test", "sam_masks"),
        "manifest_csv": os.path.join(ROOT_DIR, "test_images_labels_targets", "test", "sam_manifest_test.csv"),
    },
}

# ---------------------------------------------------------------------------
# 3. SAM MODEL SETTINGS
# ---------------------------------------------------------------------------
# vit_b is the smallest/fastest checkpoint -- best for a 6GB laptop GPU (RTX 4050).
# Download it from: https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth
# Put the .pth file anywhere and point to it below.
SAM_CHECKPOINT_PATH = r"D:\segmentation\sam_vit_b_01ec64.pth"
SAM_MODEL_TYPE = "vit_b"   # options: vit_b, vit_l, vit_h  (vit_b recommended for 6GB VRAM)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------------------------------------------------------------------
# 4. FILE FILTERING
# ---------------------------------------------------------------------------
# We only process "post_disaster" images since that's where the real damage
# labels (no-damage / minor-damage / major-damage / destroyed) live.
# "pre_disaster" labels only have "un-classified" tags, so they're skipped here.
POST_DISASTER_KEYWORD = "post_disaster"

# Valid xBD damage classes (used to create output subfolders)
DAMAGE_CLASSES = ["no-damage", "minor-damage", "major-damage", "destroyed", "un-classified"]

# ---------------------------------------------------------------------------
# 5. IMAGE FILE EXTENSION
# ---------------------------------------------------------------------------
IMAGE_EXT = ".png" 



