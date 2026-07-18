import torch
import cv2
import numpy as np

print("=" * 50)
print("BGMI Vision AI")
print("=" * 50)

print(f"PyTorch Version : {torch.__version__}")
print(f"OpenCV Version  : {cv2.__version__}")
print(f"NumPy Version   : {np.__version__}")

print(f"CUDA Available  : {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"GPU             : {torch.cuda.get_device_name(0)}")
else:
    print("Running on CPU")

print("=" * 50)
print("Environment setup successful!")
print("=" * 50)