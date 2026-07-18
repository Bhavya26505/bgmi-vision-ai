import json
from pathlib import Path


class JSONExporter:

    def __init__(self, output_dir="outputs/analysis"):

        self.output_dir = Path(output_dir)

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

    def _serialize_enemy(self, enemy):

        return {

            "enemy_id": enemy.enemy_id,

            "confidence": round(enemy.confidence, 4),

            "bounding_box": enemy.bbox,

            "width": enemy.width,

            "height": enemy.height,

            "area": enemy.area,

            "distance": enemy.distance,

            "distance_score": enemy.distance_score,

            "confidence_score": enemy.confidence_score,

            "priority_score": enemy.priority_score
        }

    def _serialize_detection(self, detection):

        return {

            "class_name": detection.class_name,

            "confidence": round(detection.confidence, 4),

            "bounding_box": detection.bbox
        }

    def export(
        self,
        image_name,
        summary,
        threat
    ):

        data = {

            "image_name": image_name,

            "detection_summary": {

                "enemy_count":
                    summary["enemy_count"],

                "teammate_count":
                    summary["teammate_count"],

                "total_detections":
                    summary["total_detections"],

                "highest_confidence":
                    summary["highest_confidence"],

                "average_confidence":
                    summary["average_confidence"]
            },

            "detections": [

                self._serialize_detection(det)

                for det in summary["detections"]

            ],

            "enemy_analysis": [

                self._serialize_enemy(enemy)

                for enemy in threat["enemies"]

            ],

            "threat_report": {

                "priority_target":
                    threat["priority_target"],

                "estimated_distance":
                    threat["estimated_distance"],

                "priority_score":
                    threat["priority_score"],

                "threat_score":
                    threat["threat_score"],

                "threat_level":
                    threat["threat_level"],

                "recommended_actions":
                    threat["recommended_actions"]

            }

        }

        output_file = self.output_dir / f"{Path(image_name).stem}.json"

        with open(output_file, "w", encoding="utf-8") as file:

            json.dump(
                data,
                file,
                indent=4
            )

        return output_file