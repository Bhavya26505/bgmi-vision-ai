from pathlib import Path

from config.paths import (
    TRAIN_IMAGES,
    TRAIN_LABELS,
    VALID_IMAGES,
    VALID_LABELS,
    TEST_IMAGES,
    TEST_LABELS,
)


def count_files(folder: Path, extensions: tuple[str, ...]) -> int:
    """
    Count files with specific extensions inside a folder.
    """
    return sum(1 for file in folder.iterdir() if file.suffix.lower() in extensions)


def explore_dataset() -> None:
    print("=" * 60)
    print("BGMI Vision AI - Dataset Explorer")
    print("=" * 60)

    train_images = count_files(TRAIN_IMAGES, (".jpg", ".jpeg", ".png"))
    train_labels = count_files(TRAIN_LABELS, (".txt",))

    valid_images = count_files(VALID_IMAGES, (".jpg", ".jpeg", ".png"))
    valid_labels = count_files(VALID_LABELS, (".txt",))

    test_images = count_files(TEST_IMAGES, (".jpg", ".jpeg", ".png"))
    test_labels = count_files(TEST_LABELS, (".txt",))

    print(f"Train Images : {train_images}")
    print(f"Train Labels : {train_labels}\n")

    print(f"Valid Images : {valid_images}")
    print(f"Valid Labels : {valid_labels}\n")

    print(f"Test Images  : {test_images}")
    print(f"Test Labels  : {test_labels}\n")

    total_images = train_images + valid_images + test_images
    total_labels = train_labels + valid_labels + test_labels

    print("-" * 60)
    print(f"Total Images : {total_images}")
    print(f"Total Labels : {total_labels}")
    print("=" * 60)


if __name__ == "__main__":
    explore_dataset()