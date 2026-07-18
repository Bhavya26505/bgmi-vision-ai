from pathlib import Path

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}


def is_image(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTENSIONS


def get_image_files(path: Path):

    if path.is_file():

        if not is_image(path):
            raise ValueError(f"{path} is not a supported image.")

        return [path]

    if path.is_dir():

        images = []

        for file in sorted(path.iterdir()):

            if file.is_file() and is_image(file):
                images.append(file)

        return images

    raise FileNotFoundError(path)