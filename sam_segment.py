"""
sam_segment.py
---------------
Main pipeline: runs SAM on every post_disaster image in a split (train/test),
segments each building using its known polygon as a hint, and saves:

  1. A cropped, background-removed image of each building
     -> sam_crops/<damage_class>/<image_name>_<uid>.png
  2. The raw SAM mask for that building (useful later for IoU comparison
     against the official xBD target masks)
     -> sam_masks/<damage_class>/<image_name>_<uid>_mask.png
  3. A manifest CSV listing every crop + its damage label
     -> sam_manifest_<split>.csv   (this is what you'll feed into your
        MobileNetV3 / EfficientNet classifier training script later)

USAGE (run inside your activated venv):
    python sam_segment.py --split train
    python sam_segment.py --split test
"""

import os
import csv
import argparse
import time

import cv2
import numpy as np
import torch
from tqdm import tqdm
from segment_anything import sam_model_registry, SamPredictor

import config
from polygon_utils import load_buildings_from_label


def load_sam_model():
    print(f"Loading SAM ({config.SAM_MODEL_TYPE}) on device: {config.DEVICE}")
    if not os.path.exists(config.SAM_CHECKPOINT_PATH):
        raise FileNotFoundError(
            f"SAM checkpoint not found at {config.SAM_CHECKPOINT_PATH}\n"
            f"Download it from: https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"
        )
    sam = sam_model_registry[config.SAM_MODEL_TYPE](checkpoint=config.SAM_CHECKPOINT_PATH)
    sam.to(device=config.DEVICE)
    predictor = SamPredictor(sam) 
    return predictor


def ensure_output_dirs(split_cfg):
    for damage_class in config.DAMAGE_CLASSES:
        os.makedirs(os.path.join(split_cfg["sam_crops"], damage_class), exist_ok=True)
        os.makedirs(os.path.join(split_cfg["sam_masks"], damage_class), exist_ok=True)
        

def get_post_disaster_images(images_dir):
    """Returns a sorted list of post_disaster image filenames in the folder."""
    all_files = os.listdir(images_dir)
    post_images = [
        f for f in all_files
        if f.lower().endswith(config.IMAGE_EXT) and config.POST_DISASTER_KEYWORD in f
    ]
    return sorted(post_images)
     

def process_split(split_name):
    split_cfg = config.SPLITS[split_name]
    ensure_output_dirs(split_cfg)

    predictor = load_sam_model()

    image_files = get_post_disaster_images(split_cfg["images"])
    print(f"[{split_name}] Found {len(image_files)} post_disaster images.") 

    manifest_rows = []
    total_buildings = 0
    skipped_buildings = 0
    t_start = time.time()

    for image_filename in tqdm(image_files, desc=f"Processing {split_name}"):
        image_path = os.path.join(split_cfg["images"], image_filename)

        # Corresponding label file has the same basename, .json extension
        label_filename = os.path.splitext(image_filename)[0] + ".json" 
        label_path = os.path.join(split_cfg["labels"], label_filename)
        
        if not os.path.exists(label_path):
            # No label for this image -- skip it
            continue

        buildings = load_buildings_from_label(label_path)
        if not buildings:
            continue


        # Load image once, set it in SAM once -- reused for every building in this image
        image_bgr = cv2.imread(image_path)
        if image_bgr is None:
            continue
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        h, w = image_rgb.shape[:2]

        predictor.set_image(image_rgb)

        base_name = os.path.splitext(image_filename)[0]

        for building in buildings:
            total_buildings += 1
            damage_class = building["damage_class"]
            if damage_class not in config.DAMAGE_CLASSES:
                damage_class = "un-classified"

            cx, cy = building["centroid"]
            x_min, y_min, x_max, y_max = building["bbox"]

            # Clip coordinates to image bounds (safety check)
            x_min, x_max = max(0, x_min), min(w, x_max)
            y_min, y_max = max(0, y_min), min(h, y_max)
            if x_max <= x_min or y_max <= y_min:
                skipped_buildings += 1
                continue

            point_coords = np.array([[cx, cy]])
            point_labels = np.array([1])  # 1 = foreground hint
            box = np.array([x_min, y_min, x_max, y_max])

            try:
                masks, scores, _ = predictor.predict(
                    point_coords=point_coords,
                    point_labels=point_labels,
                    box=box,
                    multimask_output=False,
                )
            except Exception:
                skipped_buildings += 1
                continue

            mask = masks[0]  # boolean array, shape (H, W)

            # --- Save cropped, background-removed building image ---
            masked_img = image_rgb.copy()
            masked_img[~mask] = 0
            crop = masked_img[int(y_min):int(y_max), int(x_min):int(x_max)]

            if crop.size == 0:
                skipped_buildings += 1
                continue

            uid = building["uid"]
            crop_filename = f"{base_name}_{uid}.png"
            crop_path = os.path.join(split_cfg["sam_crops"], damage_class, crop_filename)
            cv2.imwrite(crop_path, cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))

            # --- Save the raw mask (cropped to same bbox) for later IoU comparison ---
            mask_crop = (mask[int(y_min):int(y_max), int(x_min):int(x_max)] * 255).astype(np.uint8)
            mask_filename = f"{base_name}_{uid}_mask.png"
            mask_path = os.path.join(split_cfg["sam_masks"], damage_class, mask_filename)
            cv2.imwrite(mask_path, mask_crop)

            manifest_rows.append({
                "source_image": image_filename,
                "building_uid": uid,
                "damage_class": damage_class,
                "crop_path": crop_path,
                "mask_path": mask_path,
                "bbox_x_min": x_min,
                "bbox_y_min": y_min,
                "bbox_x_max": x_max,
                "bbox_y_max": y_max,
                "sam_confidence_score": float(scores[0]),
            })

    # --- Write manifest CSV ---
    if manifest_rows:
        with open(split_cfg["manifest_csv"], "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=manifest_rows[0].keys())
            writer.writeheader()
            writer.writerows(manifest_rows)

    elapsed = time.time() - t_start
    print(f"\n[{split_name}] Done in {elapsed/60:.1f} min")
    print(f"[{split_name}] Images processed : {len(image_files)}")
    print(f"[{split_name}] Buildings found  : {total_buildings}")
    print(f"[{split_name}] Buildings skipped: {skipped_buildings}")
    print(f"[{split_name}] Manifest saved to: {split_cfg['manifest_csv']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["train", "test"], required=True,
                         help="Which split to process")
    args = parser.parse_args()

    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    process_split(args.split)


