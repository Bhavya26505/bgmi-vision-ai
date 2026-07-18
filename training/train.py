"""
==========================================================
BGMI Vision AI
Training Pipeline
==========================================================

Author : Bhavya Shah
"""

import time
from pathlib import Path

from ultralytics import YOLO

from training.config import (
    DATASET_PATH,
    MODEL_NAME,
    IMAGE_SIZE,
    EPOCHS,
    BATCH_SIZE,
    WORKERS,
    DEVICE,
    PATIENCE,
    PROJECT_NAME,
    EXPERIMENT_NAME,
)

# --------------------------------------------------------
# Main Training Function
# --------------------------------------------------------

def train_model():

    print("=" * 70)
    print("BGMI Vision AI - YOLO11 Training")
    print("=" * 70)

    print(f"Dataset : {DATASET_PATH}")
    print(f"Model   : {MODEL_NAME}")
    print(f"Device  : {DEVICE}")
    print(f"Epochs  : {EPOCHS}")
    print(f"Batch   : {BATCH_SIZE}")
    print("=" * 70)

    start = time.time()

    # Load pretrained model
    model = YOLO(MODEL_NAME)

    # Start training
    results = model.train(
        data=str(DATASET_PATH),
        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        workers=WORKERS,
        device=DEVICE,
        patience=PATIENCE,
        project=PROJECT_NAME,
        name=EXPERIMENT_NAME,
        verbose=True,
        pretrained=True,
        save=True,
    )

    end = time.time()

    print("\nTraining Completed Successfully!")
    print(f"Training Time : {(end-start)/60:.2f} minutes")

    return results


if __name__ == "__main__":
    train_model()