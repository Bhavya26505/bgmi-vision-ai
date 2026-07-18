from dataclasses import dataclass
from typing import List


@dataclass
class Detection:

    class_name: str
    confidence: float
    bbox: list


class DetectionAnalyzer:

    def analyze(self, results):

        boxes = results[0].boxes

        detections: List[Detection] = []

        enemy_count = 0
        teammate_count = 0

        confidences = []

        for box in boxes:

            cls = int(box.cls.item())

            name = results[0].names[cls]

            confidence = float(box.conf.item())

            bbox = box.xyxy[0].tolist()

            confidences.append(confidence)

            if name == "Enemy":
                enemy_count += 1
            elif name == "Teammate":
                teammate_count += 1

            detections.append(
                Detection(
                    class_name=name,
                    confidence=round(confidence, 3),
                    bbox=[round(x, 1) for x in bbox]
                )
            )

        average_confidence = (
            sum(confidences) / len(confidences)
            if confidences else 0
        )

        summary = {

            "enemy_count": enemy_count,

            "teammate_count": teammate_count,

            "total_detections": len(detections),

            "highest_confidence":
                round(max(confidences), 3) if confidences else 0,

            "average_confidence":
                round(average_confidence, 3),

            "detections": detections
        }

        return summary