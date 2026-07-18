import argparse
from pathlib import Path

import cv2

from inference.detector import BGMIDetector
from inference.analyzer import DetectionAnalyzer
from inference.threat_analyzer import ThreatAnalyzer
from inference.utils import get_image_files

from utils.json_export import JSONExporter


def print_separator():
    print("=" * 80)


def print_enemy_analysis(threat):

    enemies = threat["enemies"]

    if not enemies:
        print("\nNo enemies detected.")
        return

    print("\nEnemy Analysis")
    print("-" * 80)

    for enemy in enemies:

        print(f"\nEnemy #{enemy.enemy_id}")

        print(f"Confidence        : {enemy.confidence:.3f}")
        print(f"Bounding Box      : {enemy.bbox}")
        print(f"Width             : {enemy.width:.2f}")
        print(f"Height            : {enemy.height:.2f}")
        print(f"Area              : {enemy.area:.2f}")
        print(f"Distance          : {enemy.distance}")
        print(f"Distance Score    : {enemy.distance_score}")
        print(f"Confidence Score  : {enemy.confidence_score}")
        print(f"Priority Score    : {enemy.priority_score}")

        if (
            threat["priority_enemy"] is not None
            and
            enemy.enemy_id == threat["priority_enemy"].enemy_id
        ):
            print("⭐ PRIORITY TARGET")


def print_threat_report(threat):

    print("\n")
    print("=" * 80)
    print("TACTICAL THREAT REPORT")
    print("=" * 80)

    print(f"Enemies Detected      : {threat['enemy_count']}")
    print(f"Teammates Detected    : {threat['teammate_count']}")
    print(f"Priority Target       : {threat['priority_target']}")
    print(f"Estimated Distance    : {threat['estimated_distance']}")
    print(f"Priority Score        : {threat['priority_score']:.2f}")
    print(f"Threat Score          : {threat['threat_score']:.2f}/100")
    print(f"Threat Level          : {threat['threat_level']}")

    print("\nRecommended Actions")

    for action in threat["recommended_actions"]:
        print(f"  • {action}")

    print("=" * 80)


def main():

    parser = argparse.ArgumentParser(
        description="BGMI Vision AI"
    )

    parser.add_argument(
        "input",
        help="Input image or folder"
    )

    parser.add_argument(
        "--conf",
        type=float,
        default=0.35,
        help="Confidence threshold"
    )

    parser.add_argument(
        "--output",
        default="outputs/images",
        help="Output folder"
    )

    args = parser.parse_args()

    detector = BGMIDetector()

    analyzer = DetectionAnalyzer()

    threat_analyzer = ThreatAnalyzer()

    json_exporter = JSONExporter()

    images = get_image_files(Path(args.input))

    output_dir = Path(args.output)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print_separator()
    print("BGMI VISION AI")
    print_separator()

    print(f"\nTotal Images : {len(images)}\n")

    for image in images:

        print_separator()

        print(f"Processing : {image.name}")

        results = detector.predict(
            image,
            conf=args.conf
        )

        summary = analyzer.analyze(results)

        threat = threat_analyzer.analyze(summary)

        print("\nDetection Summary")
        print("-" * 80)

        print(f"Enemies            : {summary['enemy_count']}")
        print(f"Teammates          : {summary['teammate_count']}")
        print(f"Total Detections   : {summary['total_detections']}")
        print(f"Highest Confidence : {summary['highest_confidence']:.3f}")
        print(f"Average Confidence : {summary['average_confidence']:.3f}")

        print("\nDetected Objects")
        print("-" * 80)

        if summary["detections"]:

            for idx, det in enumerate(summary["detections"], start=1):

                print(f"\nObject #{idx}")

                print(f"Class       : {det.class_name}")
                print(f"Confidence  : {det.confidence:.3f}")
                print(f"BoundingBox : {det.bbox}")

        else:

            print("No detections.")

        print_enemy_analysis(threat)

        print_threat_report(threat)

        # ---------------------------------------
        # Save Annotated Image
        # ---------------------------------------

        annotated = results[0].plot()

        output_image = output_dir / f"{image.stem}_detected.png"

        cv2.imwrite(
            str(output_image),
            annotated
        )

        # ---------------------------------------
        # Save JSON Report
        # ---------------------------------------

        output_json = json_exporter.export(
            image_name=image.name,
            summary=summary,
            threat=threat
        )

        print(f"\nAnnotated Image : {output_image}")
        print(f"JSON Report     : {output_json}")

    print("\n")
    print_separator()
    print("Inference Completed Successfully")
    print_separator()


if __name__ == "__main__":
    main()