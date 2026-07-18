from pathlib import Path

import cv2

from inference.detector import BGMIDetector


def main():

    detector = BGMIDetector()

    image = "dataset/samples/image1.png"

    results = detector.predict(image)

    annotated = results[0].plot()

    output_dir = Path("outputs/images")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "prediction.jpg"

    cv2.imwrite(str(output_path), annotated)

    print(f"Prediction saved to: {output_path}")


if __name__ == "__main__":
    main()