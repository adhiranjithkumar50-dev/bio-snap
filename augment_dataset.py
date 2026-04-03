from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import numpy as np


CLASS_NAMES = ["EOSINOPHIL", "LYMPHOCYTE", "MONOCYTE", "NEUTROPHIL"]
DEFAULT_SOURCE = Path(__file__).resolve().parent.parent / "bio snape" / "dataset"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create an augmented dataset for Bio Snap.")
    parser.add_argument("--source", default=str(DEFAULT_SOURCE), help="Source dataset path.")
    parser.add_argument("--output", default="augmented_dataset", help="Output dataset path.")
    parser.add_argument(
        "--target-per-class",
        type=int,
        default=7500,
        help="Target image count per class. 7500 x 4 classes = 30000 images.",
    )
    parser.add_argument("--image-size", type=int, default=128, help="Output image size.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def load_images(class_dir: Path, image_size: int) -> list[np.ndarray]:
    images: list[np.ndarray] = []
    for image_path in sorted(class_dir.iterdir()):
        if not image_path.is_file():
            continue

        image = cv2.imread(str(image_path))
        if image is None:
            continue

        image = cv2.resize(image, (image_size, image_size))
        images.append(image)
    return images


def augment_image(image: np.ndarray, rng: random.Random) -> np.ndarray:
    result = image.copy()

    if rng.random() > 0.5:
        result = cv2.flip(result, 1)

    if rng.random() > 0.5:
        result = cv2.flip(result, 0)

    angle = rng.uniform(-18, 18)
    height, width = result.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    result = cv2.warpAffine(
        result,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )

    alpha = rng.uniform(0.88, 1.12)
    beta = rng.uniform(-12, 12)
    result = cv2.convertScaleAbs(result, alpha=alpha, beta=beta)

    noise = np.random.normal(0, rng.uniform(2, 8), result.shape).astype(np.int16)
    result = np.clip(result.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    return result


def save_image(image: np.ndarray, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), image)


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    np.random.seed(args.seed)

    source_dir = Path(args.source)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    total_created = 0

    for class_name in CLASS_NAMES:
        class_source = source_dir / class_name
        class_output = output_dir / class_name
        class_output.mkdir(parents=True, exist_ok=True)

        if not class_source.exists():
            raise FileNotFoundError(f"Missing class folder: {class_source}")

        images = load_images(class_source, args.image_size)
        if not images:
            raise ValueError(f"No images found for class {class_name}")

        original_count = len(images)

        for index, image in enumerate(images):
            save_image(image, class_output / f"orig_{index:05d}.jpg")

        for index in range(original_count, args.target_per_class):
            base_image = images[rng.randrange(original_count)]
            augmented = augment_image(base_image, rng)
            save_image(augmented, class_output / f"aug_{index:05d}.jpg")

        print(
            f"{class_name}: source={original_count}, output={args.target_per_class}"
        )
        total_created += args.target_per_class

    print(f"Augmented dataset ready at: {output_dir.resolve()}")
    print(f"Total images prepared: {total_created}")


if __name__ == "__main__":
    main()

