from pathlib import Path
import json
import time

import cv2
from tqdm import tqdm

# -------------------------------------------------------
# Dataset Configuration
# -------------------------------------------------------

DATASET_ROOT = Path("dataset/raw/Enemy detection.v5i.yolov11")

SPLITS = ["train", "valid", "test"]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

REPORTS_DIR = Path("reports")
REPORTS_DIR.mkdir(exist_ok=True)

# -------------------------------------------------------
# Report Dictionary
# -------------------------------------------------------

report = {
    "splits": {},
    "total_images": 0,
    "total_labels": 0,
    "total_objects": 0,
    "missing_labels": 0,
    "empty_labels": 0,
    "corrupted_images": 0,
}

# -------------------------------------------------------
# Start Timer
# -------------------------------------------------------

start_time = time.time()

print("=" * 70)
print(" BGMI Vision AI - Dataset Analyzer ")
print("=" * 70)

# -------------------------------------------------------
# Analyze Each Dataset Split
# -------------------------------------------------------

for split in SPLITS:

    print(f"\nAnalyzing {split.upper()} Dataset...")

    image_dir = DATASET_ROOT / split / "images"
    label_dir = DATASET_ROOT / split / "labels"

    images = [
        img
        for img in image_dir.iterdir()
        if img.suffix.lower() in IMAGE_EXTENSIONS
    ]

    split_images = len(images)
    split_labels = 0
    split_objects = 0
    split_missing = 0
    split_empty = 0
    split_corrupted = 0

    # --------------------------------------------
    # Process every image
    # --------------------------------------------

    for image_path in tqdm(images, desc=f"{split}"):

        # -----------------------------
        # Check if image is readable
        # -----------------------------

        image = cv2.imread(str(image_path))

        if image is None:
            split_corrupted += 1
            continue

        # -----------------------------
        # Check corresponding label
        # -----------------------------

        label_path = label_dir / f"{image_path.stem}.txt"

        if not label_path.exists():
            split_missing += 1
            continue

        split_labels += 1

        # -----------------------------
        # Read labels
        # -----------------------------

        with open(label_path, "r") as f:
            lines = f.readlines()

        # Empty label file
        if len(lines) == 0:
            split_empty += 1

        split_objects += len(lines)

    # --------------------------------------------
    # Average objects/image
    # --------------------------------------------

    avg_objects = (
        split_objects / split_images
        if split_images > 0
        else 0
    )

    # --------------------------------------------
    # Store Split Report
    # --------------------------------------------

    report["splits"][split] = {
        "images": split_images,
        "labels": split_labels,
        "objects": split_objects,
        "average_objects_per_image": round(avg_objects, 2),
        "missing_labels": split_missing,
        "empty_labels": split_empty,
        "corrupted_images": split_corrupted,
    }

    # --------------------------------------------
    # Update Overall Report
    # --------------------------------------------

    report["total_images"] += split_images
    report["total_labels"] += split_labels
    report["total_objects"] += split_objects
    report["missing_labels"] += split_missing
    report["empty_labels"] += split_empty
    report["corrupted_images"] += split_corrupted

    # --------------------------------------------
    # Print Split Summary
    # --------------------------------------------

    print("\n" + "-" * 50)

    print(f"Split                : {split.upper()}")
    print(f"Images               : {split_images}")
    print(f"Labels               : {split_labels}")
    print(f"Objects              : {split_objects}")
    print(f"Avg Objects/Image    : {avg_objects:.2f}")
    print(f"Missing Labels       : {split_missing}")
    print(f"Empty Labels         : {split_empty}")
    print(f"Corrupted Images     : {split_corrupted}")

    print("-" * 50)

# -------------------------------------------------------
# Save Report
# -------------------------------------------------------

with open(REPORTS_DIR / "dataset_report.json", "w") as f:
    json.dump(report, f, indent=4)

# -------------------------------------------------------
# End Timer
# -------------------------------------------------------

end_time = time.time()

# -------------------------------------------------------
# Final Summary
# -------------------------------------------------------

print("\n")
print("=" * 70)
print(" DATASET SUMMARY ")
print("=" * 70)

print(f"Total Images         : {report['total_images']}")
print(f"Total Labels         : {report['total_labels']}")
print(f"Total Objects        : {report['total_objects']}")
print(f"Missing Labels       : {report['missing_labels']}")
print(f"Empty Labels         : {report['empty_labels']}")
print(f"Corrupted Images     : {report['corrupted_images']}")

print("=" * 70)

print(
    f"Report saved to : "
    f"{REPORTS_DIR / 'dataset_report.json'}"
)

print(f"Execution Time : {end_time - start_time:.2f} seconds")

print("=" * 70)