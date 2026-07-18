"""
==========================================================
BGMI Vision AI
Training Configuration
==========================================================
"""

from pathlib import Path

# --------------------------------------------------------
# Project Paths
# --------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = PROJECT_ROOT / "dataset" / "raw" / "Enemy detection.v5i.yolov11" / "data.yaml"

MODEL_DIR = PROJECT_ROOT / "models"

WEIGHTS_DIR = PROJECT_ROOT / "weights"

RUNS_DIR = PROJECT_ROOT / "runs"

# --------------------------------------------------------
# Model Configuration
# --------------------------------------------------------

MODEL_NAME = "yolo11n.pt"

# --------------------------------------------------------
# Training Parameters
# --------------------------------------------------------

IMAGE_SIZE = 512

EPOCHS = 25

BATCH_SIZE = 16

WORKERS = 4

DEVICE = "cpu"

PATIENCE = 8

SAVE = True

VERBOSE = True

PRETRAINED = True

PROJECT_NAME = "BGMI_Vision_AI"

EXPERIMENT_NAME = "Enemy_Detection"

# --------------------------------------------------------
# Create Required Directories
# --------------------------------------------------------

MODEL_DIR.mkdir(exist_ok=True)

WEIGHTS_DIR.mkdir(exist_ok=True)

RUNS_DIR.mkdir(exist_ok=True)