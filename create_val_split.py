r"""
create_val_split.py
--------------------
Creates a REAL, physical validation folder (not an in-memory split) from your
sam_crops training data -- while still preventing leakage, by making sure all
buildings from the same source satellite image go entirely into either
train or val, never split across both.

Reads:  sam_manifest_train.csv  (has crop_path, damage_class, source_image)
Writes: a new folder structure:

    sam_crops_split/
        train/
            no-damage/...png
            minor-damage/...png
            major-damage/...png
            destroyed/...png
        val/
            no-damage/...png
            minor-damage/...png
            major-damage/...png
            destroyed/...png

USAGE:
    python create_val_split.py --manifest train_images_labels_targets\train\sam_manifest_train.csv --output_dir sam_crops_split --val_split 0.15
"""

import os
import csv
import shutil
import argparse
from pathlib import Path

from sklearn.model_selection import GroupShuffleSplit

DEFAULT_CLASSES = ["no-damage", "minor-damage", "major-damage", "destroyed"]


def get_args():
    parser = argparse.ArgumentParser(description="Create a physical, leakage-free train/val split folder")
    parser.add_argument("--manifest", type=str, required=True,
                         help="Path to sam_manifest_train.csv")
    parser.add_argument("--output_dir", type=str, default="sam_crops_split",
                         help="Where to create the new train/ and val/ folders")
    parser.add_argument("--classes", type=str, nargs="+", default=DEFAULT_CLASSES,
                         help="Which damage classes to include (excludes un-classified by default)")
    parser.add_argument("--val_split", type=float, default=0.15,
                         help="Fraction of TRAIN IMAGES (not crops) to put in validation")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--copy_mode", type=str, default="copy", choices=["copy", "move"],
                         help="'copy' keeps original sam_crops folder intact (uses more disk space). "
                              "'move' relocates files instead (saves disk space, but empties sam_crops).")
    return parser.parse_args()


def main():
    args = get_args()

    # --- Step 1: read the manifest ---
    rows = []
    with open(args.manifest, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["damage_class"] not in args.classes:
                continue  # skip un-classified / anything not requested
            rows.append(row)

    if len(rows) == 0:
        raise RuntimeError(f"No rows found in {args.manifest} matching classes {args.classes}")

    print(f"[info] Loaded {len(rows)} building crops from manifest.")

    labels = [row["damage_class"] for row in rows]
    groups = [row["source_image"] for row in rows]
    indices = list(range(len(rows)))

    # --- Step 2: group-level split (leakage-free) ---
    gss = GroupShuffleSplit(n_splits=1, test_size=args.val_split, random_state=args.seed)
    train_idx, val_idx = next(gss.split(indices, labels, groups=groups))

    train_groups = set(groups[i] for i in train_idx)
    val_groups = set(groups[i] for i in val_idx)
    overlap = train_groups & val_groups
    assert len(overlap) == 0, f"LEAKAGE DETECTED: {len(overlap)} source images appear in both splits!"

    print(f"[info] Split verified clean: {len(train_groups)} train source images, "
          f"{len(val_groups)} val source images, 0 overlap.")
    print(f"[info] Train crops: {len(train_idx)} | Val crops: {len(val_idx)}")

    # --- Step 3: create output folder structure ---
    output_dir = Path(args.output_dir)
    for split_name in ["train", "val"]:
        for cls in args.classes:
            (output_dir / split_name / cls).mkdir(parents=True, exist_ok=True)

    # --- Step 4: copy (or move) files into their split folder ---
    op = shutil.copy2 if args.copy_mode == "copy" else shutil.move

    def transfer(idx_list, split_name):
        count = 0
        skipped = 0
        for i in idx_list:
            row = rows[i]
            src_path = row["crop_path"]
            damage_class = row["damage_class"]

            if not os.path.exists(src_path):
                skipped += 1
                continue

            dst_path = output_dir / split_name / damage_class / os.path.basename(src_path)
            op(src_path, dst_path)
            count += 1
        return count, skipped

    print(f"[info] {args.copy_mode.title()}ing files into '{output_dir}/train/'...")
    train_count, train_skipped = transfer(train_idx, "train")

    print(f"[info] {args.copy_mode.title()}ing files into '{output_dir}/val/'...")
    val_count, val_skipped = transfer(val_idx, "val")

    print("\n" + "=" * 50)
    print(f"[done] Train: {train_count} files copied ({train_skipped} missing/skipped)")
    print(f"[done] Val  : {val_count} files copied ({val_skipped} missing/skipped)")
    print(f"[done] Output folder: {output_dir.resolve()}")
    print("=" * 50)

    # Per-class counts, for a quick sanity check
    for split_name, idx_list in [("train", train_idx), ("val", val_idx)]:
        print(f"\n[{split_name}] Per-class counts:")
        for cls in args.classes:
            count = sum(1 for i in idx_list if rows[i]["damage_class"] == cls)
            print(f"    {cls:15s}: {count}")


if __name__ == "__main__":
    main()
