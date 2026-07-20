import os
import csv
import json
import time
import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")  # no GUI backend needed, just saving PNGs
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image

from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report,
)
from tqdm import tqdm

DEFAULT_CLASSES = ["no-damage", "minor-damage", "major-damage", "destroyed"]


# --------------------------------------------------------------------------
# Arguments
# --------------------------------------------------------------------------
def get_args():
    parser = argparse.ArgumentParser(description="Train + evaluate EfficientNet-B0 for building damage "
                                                   "classification (image-level grouped split -- no leakage)")

    # --- Two ways to provide data: physical folders OR manifest CSVs ---
    parser.add_argument("--train_dir", type=str, default=None,
                         help="Path to a physical train/ folder (class subfolders), "
                              "e.g. sam_crops_split/train. Use with --val_dir and --test_dir.")
    parser.add_argument("--val_dir", type=str, default=None,
                         help="Path to a physical val/ folder (class subfolders)")
    parser.add_argument("--test_dir", type=str, default=None,
                         help="Path to a physical test/ folder (class subfolders)")
    parser.add_argument("--train_manifest", type=str, default=None,
                         help="Path to sam_manifest_train.csv (alternative to --train_dir/--val_dir: "
                              "does an in-memory grouped split instead of using pre-made physical folders)")
    parser.add_argument("--test_manifest", type=str, default=None,
                         help="Path to sam_manifest_test.csv (used with --train_manifest mode)")

    parser.add_argument("--run_name", type=str, default="efficientnet_run")
    parser.add_argument("--output_dir", type=str, default="./outputs")
    parser.add_argument("--classes", type=str, nargs="+", default=DEFAULT_CLASSES,
                         help="Which damage classes to use (excludes un-classified by default)")
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--val_split", type=float, default=0.15,
                         help="Fraction of TRAIN IMAGES (not crops) carved out for validation "
                              "(only used in --train_manifest mode)")
    parser.add_argument("--num_workers", type=int, default=0,
                         help="0 is recommended on Windows to avoid DataLoader worker/page-file crashes")
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--use_class_weights", action="store_true", default=True)
    parser.add_argument("--freeze_backbone", action="store_true", default=False,
                         help="If set, only the new final layer trains (feature extraction). "
                              "If NOT set (default), the whole network fine-tunes.")
    parser.add_argument("--resume", type=str, default=None,
                         help="Path to last_checkpoint.pth to resume an interrupted run from")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


# --------------------------------------------------------------------------
# Datasets
# --------------------------------------------------------------------------
IMG_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


class FolderDamageCropDataset(Dataset):
    """Scans a physical folder with class subfolders (e.g. sam_crops_split/train)."""

    def __init__(self, root_dir, classes, transform=None):
        self.root_dir = Path(root_dir)
        self.classes = classes
        self.class_to_idx = {c: i for i, c in enumerate(classes)}
        self.transform = transform
        self.samples = []

        for cls in classes:
            cls_dir = self.root_dir / cls
            if not cls_dir.exists():
                print(f"[warn] Class folder not found, skipping: {cls_dir}")
                continue
            for fname in os.listdir(cls_dir):
                if fname.lower().endswith(IMG_EXTS):
                    self.samples.append((str(cls_dir / fname), self.class_to_idx[cls]))

        if len(self.samples) == 0:
            raise RuntimeError(f"No images found under {root_dir} for classes {classes}")

        print(f"[data] {root_dir} -> {len(self.samples)} images across {len(classes)} classes")
        for cls in classes:
            count = sum(1 for _, label in self.samples if label == self.class_to_idx[cls])
            print(f"        {cls:15s}: {count}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label

    def get_labels(self):
        return [label for _, label in self.samples]


class ManifestDamageCropDataset(Dataset):
    """Reads crop_path / damage_class / source_image directly from a manifest CSV
    (sam_manifest_train.csv or sam_manifest_test.csv), keeping source_image
    available so we can group-split by image and avoid leakage."""

    def __init__(self, manifest_csv, classes, transform=None, indices=None):
        self.transform = transform
        self.class_to_idx = {c: i for i, c in enumerate(classes)}

        all_rows = []
        with open(manifest_csv, "r", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row["damage_class"] not in self.class_to_idx:
                    continue
                all_rows.append({
                    "path": row["crop_path"],
                    "label": self.class_to_idx[row["damage_class"]],
                    "group": row["source_image"],
                })

        if len(all_rows) == 0:
            raise RuntimeError(f"No rows found in {manifest_csv} matching classes {classes}")

        self.samples = all_rows if indices is None else [all_rows[i] for i in indices]

        print(f"[data] {manifest_csv} -> {len(self.samples)} images "
              f"(from {len(all_rows)} total rows matching requested classes)")
        for cls, idx in self.class_to_idx.items():
            count = sum(1 for s in self.samples if s["label"] == idx)
            print(f"        {cls:15s}: {count}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        image = Image.open(sample["path"]).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, sample["label"]

    def get_labels(self):
        return [s["label"] for s in self.samples]

    def get_groups(self):
        return [s["group"] for s in self.samples]


def build_transforms(img_size):
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    train_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.2),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    eval_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    return train_tf, eval_tf


def build_dataloaders(args):
    train_tf, eval_tf = build_transforms(args.img_size)

    use_physical_folders = args.train_dir is not None and args.val_dir is not None

    if use_physical_folders:
        print("[data] Using physical train/val/test folders (pre-split, e.g. via create_val_split.py)")
        train_ds = FolderDamageCropDataset(args.train_dir, args.classes, transform=train_tf)
        val_ds = FolderDamageCropDataset(args.val_dir, args.classes, transform=eval_tf)
        test_ds = FolderDamageCropDataset(args.test_dir, args.classes, transform=eval_tf)
        train_labels = train_ds.get_labels()

        print(f"[data] Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")

    else:
        if args.train_manifest is None or args.test_manifest is None:
            raise ValueError("Must provide either (--train_dir AND --val_dir AND --test_dir) "
                              "OR (--train_manifest AND --test_manifest)")

        print("[data] Using manifest-based in-memory grouped split (no physical val folder)")
        full_train_ds = ManifestDamageCropDataset(args.train_manifest, args.classes, transform=None)
        labels = full_train_ds.get_labels()
        groups = full_train_ds.get_groups()
        indices = list(range(len(full_train_ds)))

        gss = GroupShuffleSplit(n_splits=1, test_size=args.val_split, random_state=args.seed)
        train_idx, val_idx = next(gss.split(indices, labels, groups=groups))

        train_groups = set(groups[i] for i in train_idx)
        val_groups = set(groups[i] for i in val_idx)
        overlap = train_groups & val_groups
        assert len(overlap) == 0, f"LEAKAGE DETECTED: {len(overlap)} source images appear in both train and val!"
        print(f"[data] Group split verified clean: {len(train_groups)} train images, "
              f"{len(val_groups)} val images, 0 overlapping images.")

        train_ds = ManifestDamageCropDataset(args.train_manifest, args.classes, transform=train_tf, indices=train_idx)
        val_ds = ManifestDamageCropDataset(args.train_manifest, args.classes, transform=eval_tf, indices=val_idx)
        test_ds = ManifestDamageCropDataset(args.test_manifest, args.classes, transform=eval_tf)
        train_labels = [labels[i] for i in train_idx]

        print(f"[data] Train/Val split (image-grouped): {len(train_ds)} / {len(val_ds)} crops "
              f"(val_split={args.val_split} of source images)")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                               num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers, pin_memory=True)

    return train_loader, val_loader, test_loader, train_labels


def compute_class_weights(train_labels, num_classes, device):
    counts = torch.zeros(num_classes)
    for label in train_labels:
        counts[label] += 1
    counts = torch.clamp(counts, min=1)
    weights = counts.sum() / (num_classes * counts)
    return weights.to(device)


# --------------------------------------------------------------------------
# Model -- EfficientNet-B0, pretrained on ImageNet (fine-tuning by default)
# --------------------------------------------------------------------------
def build_model(num_classes, freeze_backbone, device):
    weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
    model = models.efficientnet_b0(weights=weights)

    # EfficientNet-B0's final classification layer lives at classifier[1]
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)

    if freeze_backbone:
        # Freeze everything except the new final layer -- feature extraction only
        for name, param in model.named_parameters():
            if "classifier" not in name:
                param.requires_grad = False

    return model.to(device)


# --------------------------------------------------------------------------
# Train / Eval loops
# --------------------------------------------------------------------------
def run_epoch(model, loader, criterion, optimizer, device, train=True, desc=""):
    model.train() if train else model.eval()
    total_loss = 0.0
    all_preds, all_labels = [], []

    torch.set_grad_enabled(train)
    pbar = tqdm(loader, desc=desc, leave=False)
    for images, labels in pbar:
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)

        if train:
            optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        if train:
            loss.backward()
            optimizer.step()

        total_loss += loss.item() * images.size(0)
        preds = torch.argmax(outputs, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

        pbar.set_postfix(loss=f"{loss.item():.4f}")

    avg_loss = total_loss / len(loader.dataset)
    acc = accuracy_score(all_labels, all_preds)
    f1_macro = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    return avg_loss, acc, f1_macro, all_preds, all_labels


def evaluate_full(model, loader, criterion, device, class_names):
    loss, acc, f1_macro, preds, labels = run_epoch(model, loader, criterion, None, device, train=False)

    precision = precision_score(labels, preds, average="macro", zero_division=0)
    recall = recall_score(labels, preds, average="macro", zero_division=0)
    per_class_precision = precision_score(labels, preds, average=None, zero_division=0)
    per_class_recall = recall_score(labels, preds, average=None, zero_division=0)
    per_class_f1 = f1_score(labels, preds, average=None, zero_division=0)
    cm = confusion_matrix(labels, preds, labels=list(range(len(class_names))))
    report = classification_report(labels, preds, target_names=class_names, zero_division=0)

    metrics = {
        "loss": loss,
        "accuracy": acc,
        "f1_macro": f1_macro,
        "precision_macro": precision,
        "recall_macro": recall,
        "per_class_precision": {class_names[i]: float(per_class_precision[i]) for i in range(len(class_names))},
        "per_class_recall": {class_names[i]: float(per_class_recall[i]) for i in range(len(class_names))},
        "per_class_f1": {class_names[i]: float(per_class_f1[i]) for i in range(len(class_names))},
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }
    return metrics


# --------------------------------------------------------------------------
# Plotting
# --------------------------------------------------------------------------
def plot_history_curves(history, out_path, run_name):
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    axes[0].plot(epochs, [h["train_loss"] for h in history], label="Train Loss")
    axes[0].plot(epochs, [h["val_loss"] for h in history], label="Val Loss")
    axes[0].set_title(f"{run_name} - Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, [h["train_acc"] for h in history], label="Train Acc")
    axes[1].plot(epochs, [h["val_acc"] for h in history], label="Val Acc")
    axes[1].set_title(f"{run_name} - Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    axes[2].plot(epochs, [h["train_f1"] for h in history], label="Train F1 (macro)")
    axes[2].plot(epochs, [h["val_f1"] for h in history], label="Val F1 (macro)")
    axes[2].set_title(f"{run_name} - F1 Score")
    axes[2].set_xlabel("Epoch")
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_confusion_matrix(cm, class_names, out_path, run_name):
    cm = np.array(cm)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"{run_name} - Confusion Matrix (row-normalized)")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]}\n({cm_norm[i, j]:.2f})",
                     ha="center", va="center",
                     color="white" if cm_norm[i, j] > 0.5 else "black", fontsize=9)

    fig.colorbar(im, ax=ax, label="Row-normalized fraction")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_per_class_bar(metrics, class_names, out_path, run_name):
    x = np.arange(len(class_names))
    width = 0.25

    precision = [metrics["per_class_precision"][c] for c in class_names]
    recall = [metrics["per_class_recall"][c] for c in class_names]
    f1 = [metrics["per_class_f1"][c] for c in class_names]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - width, precision, width, label="Precision")
    ax.bar(x, recall, width, label="Recall")
    ax.bar(x + width, f1, width, label="F1")

    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=20, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title(f"{run_name} - Per-Class Test Metrics")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def save_results_table(metrics, class_names, out_path, run_name):
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["run_name", "class", "precision", "recall", "f1"])
        for c in class_names:
            writer.writerow([run_name, c,
                              round(metrics["per_class_precision"][c], 4),
                              round(metrics["per_class_recall"][c], 4),
                              round(metrics["per_class_f1"][c], 4)])
        writer.writerow([run_name, "MACRO_AVG",
                          round(metrics["precision_macro"], 4),
                          round(metrics["recall_macro"], 4),
                          round(metrics["f1_macro"], 4)])
        writer.writerow([run_name, "ACCURACY", "", "", round(metrics["accuracy"], 4)])


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    args = get_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[setup] Using device: {device}")
    if device.type == "cuda":
        print(f"[setup] GPU: {torch.cuda.get_device_name(0)}")

    out_dir = Path(args.output_dir) / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    class_names = args.classes
    print(f"[data] Using classes: {class_names}")

    train_loader, val_loader, test_loader, train_labels = build_dataloaders(args)
    num_classes = len(class_names)

    print(f"[model] Building EfficientNet-B0 (pretrained ImageNet, "
          f"{'frozen backbone' if args.freeze_backbone else 'full fine-tuning'})...")
    model = build_model(num_classes, args.freeze_backbone, device)

    if args.use_class_weights:
        print("[data] Computing class weights (inverse frequency)...")
        class_weights = compute_class_weights(train_labels, num_classes, device)
        print(f"[data] Class weights: {dict(zip(class_names, class_weights.cpu().numpy().round(3)))}")
        criterion = nn.CrossEntropyLoss(weight=class_weights)
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                             lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

    best_val_f1 = -1.0
    epochs_no_improve = 0
    history = []
    start_epoch = 1

    # --- Resume support, so a crash mid-training doesn't cost you a full restart ---
    if args.resume is not None and Path(args.resume).exists():
        print(f"[resume] Loading checkpoint: {args.resume}")
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        best_val_f1 = ckpt["best_val_f1"]
        epochs_no_improve = ckpt["epochs_no_improve"]
        history = ckpt["history"]
        print(f"[resume] Resuming from epoch {start_epoch}, best_val_f1={best_val_f1:.4f}")

    print(f"[train] Starting training for up to {args.epochs} epochs (from epoch {start_epoch})...")
    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()

        train_loss, train_acc, train_f1, _, _ = run_epoch(
            model, train_loader, criterion, optimizer, device, train=True,
            desc=f"Epoch {epoch}/{args.epochs} [train]"
        )
        val_loss, val_acc, val_f1, _, _ = run_epoch(
            model, val_loader, criterion, None, device, train=False,
            desc=f"Epoch {epoch}/{args.epochs} [val]"
        )

        scheduler.step(val_f1)
        elapsed = time.time() - t0

        print(f"[epoch {epoch:03d}/{args.epochs}] "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} train_f1={train_f1:.4f} | "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} val_f1={val_f1:.4f} | "
              f"{elapsed:.1f}s")

        history.append({
            "epoch": epoch, "train_loss": train_loss, "train_acc": train_acc, "train_f1": train_f1,
            "val_loss": val_loss, "val_acc": val_acc, "val_f1": val_f1,
        })

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            epochs_no_improve = 0
            ckpt_path = out_dir / "best_model.pth"
            torch.save({
                "model_state_dict": model.state_dict(),
                "class_names": class_names,
                "epoch": epoch,
                "val_f1": val_f1,
                "args": vars(args),
            }, ckpt_path)
            print(f"[checkpoint] New best model saved (val_f1={val_f1:.4f}) -> {ckpt_path}")
        else:
            epochs_no_improve += 1

        # Always save a resumable checkpoint after every epoch
        last_ckpt_path = out_dir / "last_checkpoint.pth"
        torch.save({
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "class_names": class_names,
            "epoch": epoch,
            "best_val_f1": best_val_f1,
            "epochs_no_improve": epochs_no_improve,
            "history": history,
            "args": vars(args),
        }, last_ckpt_path)

        if epochs_no_improve >= args.patience:
            print(f"[early stop] No val_f1 improvement for {args.patience} epochs. Stopping.")
            break

    with open(out_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    plot_history_curves(history, out_dir / "history_curves.png", args.run_name)

    # -----------------------------------------------------------------
    # Final test evaluation using best checkpoint
    # -----------------------------------------------------------------
    print("[test] Loading best checkpoint for final test evaluation...")
    ckpt = torch.load(out_dir / "best_model.pth", map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])

    test_metrics = evaluate_full(model, test_loader, criterion, device, class_names)

    print("\n" + "=" * 60)
    print(f"TEST RESULTS ({args.run_name})")
    print("=" * 60)
    print(f"Accuracy      : {test_metrics['accuracy']:.4f}")
    print(f"F1 (macro)    : {test_metrics['f1_macro']:.4f}")
    print(f"Precision     : {test_metrics['precision_macro']:.4f}")
    print(f"Recall        : {test_metrics['recall_macro']:.4f}")
    print("\nPer-class F1:")
    for cls, f1 in test_metrics["per_class_f1"].items():
        print(f"  {cls:20s}: {f1:.4f}")
    print("\nFull classification report:")
    print(test_metrics["classification_report"])

    with open(out_dir / "test_metrics.json", "w") as f:
        json.dump(test_metrics, f, indent=2)

    plot_confusion_matrix(test_metrics["confusion_matrix"], class_names,
                           out_dir / "confusion_matrix.png", args.run_name)
    plot_per_class_bar(test_metrics, class_names,
                        out_dir / "per_class_f1_bar.png", args.run_name)
    save_results_table(test_metrics, class_names,
                        out_dir / "results_table.csv", args.run_name)

    print(f"\n[done] All results, graphs, and tables saved to: {out_dir}")
    print("  - best_model.pth / last_checkpoint.pth")
    print("  - history.json / history_curves.png")
    print("  - test_metrics.json")
    print("  - confusion_matrix.png")
    print("  - per_class_f1_bar.png")
    print("  - results_table.csv")


if __name__ == "__main__":
    main()
