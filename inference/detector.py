from pathlib import Path
from ultralytics import YOLO


class BGMIDetector:

    def __init__(self):

        model_path = Path("weights/bgmi_best.pt")

        self.model = YOLO(model_path)

    def predict(
        self,
        source,
        conf=0.35,
        imgsz=512
    ):

        results = self.model.predict(
            source=source,
            conf=0.01,
            imgsz=512,
            save=False,
            verbose=True
        )
        return results