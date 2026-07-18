from pathlib import Path
import yaml

DATASET_ROOT = Path("dataset/raw/Enemy detection.v5i.yolov11")

yaml_path = DATASET_ROOT / "data.yaml"

with open(yaml_path, "r") as file:
    data = yaml.safe_load(file)

print("=" * 50)
print("Dataset Information")
print("=" * 50)

for key, value in data.items():
    print(f"{key}: {value}")