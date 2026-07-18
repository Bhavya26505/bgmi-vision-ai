from pathlib import Path
import random
import cv2

# Dataset path
DATASET_ROOT = Path("dataset/raw/Enemy detection.v5i.yolov11")

IMAGE_DIR = DATASET_ROOT / "train" / "images"
LABEL_DIR = DATASET_ROOT / "train" / "labels"

# Supported image extensions
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

# Get all images
images = [
    img for img in IMAGE_DIR.iterdir()
    if img.suffix.lower() in IMAGE_EXTENSIONS
]

# Select a random image
image_path = random.choice(images)

label_path = LABEL_DIR / f"{image_path.stem}.txt"

image = cv2.imread(str(image_path))

if image is None:
    raise ValueError(f"Could not load image: {image_path}")

height, width = image.shape[:2]

# Draw bounding boxes
if label_path.exists():

    with open(label_path, "r") as file:
        labels = file.readlines()

    for label in labels:

        cls, x, y, w, h = map(float, label.split())

        # Convert normalized coordinates
        x *= width
        y *= height
        w *= width
        h *= height

        x1 = int(x - w / 2)
        y1 = int(y - h / 2)

        x2 = int(x + w / 2)
        y2 = int(y + h / 2)

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2,
        )

        cv2.putText(
            image,
            f"Enemy ({cls:.0f})",
            (x1, max(20, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )

print(f"Image : {image_path.name}")
print(f"Label : {label_path.name}")

cv2.imshow("BGMI Vision AI - Label Visualization", image)
cv2.waitKey(0)
cv2.destroyAllWindows()