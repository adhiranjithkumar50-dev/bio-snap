from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import numpy as np
from tensorflow.keras import Sequential
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.layers import BatchNormalization, Conv2D, Dense, Dropout, Flatten, MaxPooling2D
from tensorflow.keras.utils import to_categorical


CLASS_NAMES = ["EOSINOPHIL", "LYMPHOCYTE", "MONOCYTE", "NEUTROPHIL"]
DEFAULT_DATASET = Path(__file__).resolve().parent / "augmented_dataset"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Bio Snap with a larger dataset.")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET), help="Dataset folder path.")
    parser.add_argument("--model", default="model.h5", help="Output model path.")
    parser.add_argument("--epochs", type=int, default=20, help="Training epochs.")
    parser.add_argument("--image-size", type=int, default=128, help="Image size.")
    parser.add_argument("--validation-split", type=float, default=0.2, help="Validation split.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def load_dataset(dataset_dir: Path, image_size: int) -> tuple[np.ndarray, np.ndarray]:
    data: list[np.ndarray] = []
    labels: list[int] = []

    for label_index, class_name in enumerate(CLASS_NAMES):
        class_dir = dataset_dir / class_name
        if not class_dir.exists():
            raise FileNotFoundError(f"Missing class folder: {class_dir}")

        for image_path in sorted(class_dir.iterdir()):
            if not image_path.is_file():
                continue

            image = cv2.imread(str(image_path))
            if image is None:
                continue

            image = cv2.resize(image, (image_size, image_size))
            data.append(image.astype("float32") / 255.0)
            labels.append(label_index)

    if not data:
        raise ValueError("No images were loaded from the dataset.")

    return np.array(data), np.array(labels)


def train_validation_split(
    features: np.ndarray, labels: np.ndarray, validation_split: float, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    indices = list(range(len(features)))
    random.Random(seed).shuffle(indices)

    split_at = int(len(indices) * (1 - validation_split))
    train_indices = indices[:split_at]
    val_indices = indices[split_at:]

    x_train = features[train_indices]
    x_val = features[val_indices]
    y_train = labels[train_indices]
    y_val = labels[val_indices]
    return x_train, x_val, y_train, y_val


def build_model(image_size: int) -> Sequential:
    model = Sequential(
        [
            Conv2D(32, (3, 3), activation="relu", input_shape=(image_size, image_size, 3)),
            BatchNormalization(),
            MaxPooling2D((2, 2)),
            Conv2D(64, (3, 3), activation="relu"),
            BatchNormalization(),
            MaxPooling2D((2, 2)),
            Conv2D(128, (3, 3), activation="relu"),
            BatchNormalization(),
            MaxPooling2D((2, 2)),
            Conv2D(256, (3, 3), activation="relu"),
            MaxPooling2D((2, 2)),
            Flatten(),
            Dense(256, activation="relu"),
            Dropout(0.4),
            Dense(128, activation="relu"),
            Dropout(0.3),
            Dense(len(CLASS_NAMES), activation="softmax"),
        ]
    )
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return model


def main() -> None:
    args = parse_args()
    dataset_dir = Path(args.dataset)

    features, labels = load_dataset(dataset_dir, args.image_size)
    one_hot_labels = to_categorical(labels, num_classes=len(CLASS_NAMES))
    x_train, x_val, y_train, y_val = train_validation_split(
        features, one_hot_labels, args.validation_split, args.seed
    )

    model = build_model(args.image_size)
    callbacks = [
        EarlyStopping(monitor="val_accuracy", patience=4, restore_best_weights=True),
        ModelCheckpoint(args.model, monitor="val_accuracy", save_best_only=True),
    ]

    model.fit(
        x_train,
        y_train,
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_data=(x_val, y_val),
        callbacks=callbacks,
        verbose=1,
    )

    validation_loss, validation_accuracy = model.evaluate(x_val, y_val, verbose=0)
    model.save(args.model)

    print(f"Saved trained model to {Path(args.model).resolve()}")
    print(f"Validation accuracy: {validation_accuracy:.4f}")
    print(f"Validation loss: {validation_loss:.4f}")
    print(f"Training images: {len(x_train)}")
    print(f"Validation images: {len(x_val)}")


if __name__ == "__main__":
    main()

