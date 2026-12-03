
import hashlib
import os
import random
from pathlib import Path
from collections import Counter

import cv2 as cv
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelBinarizer

from object_augmentation import random_augmentation


PROJECT_ROOT = Path(__file__).resolve().parent
IMAGE_WIDTH = 64
IMAGE_HEIGHT = 64
RANDOM_SEED = 42


def extract_label(file_path: Path) -> str:
    return file_path.parents[1].name


def file_hash(file_path: Path) -> str:
    digest = hashlib.sha256()
    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_data(dataset: str = "data set") -> tuple[np.ndarray, np.ndarray, list[str]]:
    dataset_path = PROJECT_ROOT / dataset
    images = []
    labels = []
    image_paths = []

    for file_path in sorted(dataset_path.glob("*/*/*")):
        if not file_path.is_file():
            continue

        image = cv.imread(str(file_path))
        if image is None:
            continue

        image = cv.resize(
            image,
            (IMAGE_WIDTH, IMAGE_HEIGHT),
            interpolation=cv.INTER_AREA,
        )
        images.append(image)
        labels.append(extract_label(file_path))
        image_paths.append(str(file_path))

    if not images:
        raise ValueError("No readable images found in the dataset.")

    return np.array(images, dtype=np.uint8), np.array(labels), image_paths


def encode_labels(labels: np.ndarray):
    encoder = LabelBinarizer()
    encoded_labels = encoder.fit_transform(labels)
    return encoded_labels, encoder


def remove_exact_duplicate_representatives(
    images: np.ndarray,
    labels: np.ndarray,
    image_paths: list[str],
) -> tuple[np.ndarray, np.ndarray, list[str], dict]:
    groups = {}
    for index, path in enumerate(image_paths):
        digest = file_hash(Path(path))
        groups.setdefault(digest, []).append(index)

    kept_indexes = []
    duplicate_group_count = 0
    duplicate_file_count = 0
    cross_class_duplicates = 0

    for indexes in groups.values():
        if len(indexes) > 1:
            duplicate_group_count += 1
            duplicate_file_count += len(indexes) - 1
            if len(set(labels[indexes].tolist())) > 1:
                cross_class_duplicates += 1
        kept_indexes.append(indexes[0])

    kept_indexes.sort()
    report = {
        "exact_duplicate_groups": duplicate_group_count,
        "exact_duplicate_exclusions": duplicate_file_count,
        "cross_class_duplicate_groups": cross_class_duplicates,
        "representative_images": len(kept_indexes),
    }
    return (
        images[kept_indexes],
        labels[kept_indexes],
        [image_paths[index] for index in kept_indexes],
        report,
    )


def split_dataset(
    images: np.ndarray,
    labels: np.ndarray,
    random_state: int = RANDOM_SEED,
):
    X_train, X_temp, y_train, y_temp = train_test_split(
        images,
        labels,
        test_size=0.30,
        random_state=random_state,
        stratify=labels,
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=random_state,
        stratify=y_temp,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def balance_training_dataset(
    X_train: np.ndarray,
    y_train: np.ndarray,
    encoder: LabelBinarizer,
    random_state: int = RANDOM_SEED,
) -> tuple[np.ndarray, np.ndarray, dict[str, int], np.ndarray]:
    random.seed(random_state)
    np.random.seed(random_state)

    original_size = len(X_train)
    original_distribution = Counter(y_train.tolist())
    target = max(original_distribution.values())

    augmented_images = []
    augmented_labels = []
    generated_per_class = {}

    protected_flip_classes = {"cellphone", "labtop", "perfume"}

    for class_name in encoder.classes_.tolist():
        source_indexes = np.where(y_train == class_name)[0].tolist()
        needed = target - len(source_indexes)
        generated = 0

        if needed <= 0:
            generated_per_class[class_name] = 0
            continue

        allow_flip = class_name not in protected_flip_classes
        for _ in range(needed):
            source_index = random.choice(source_indexes)
            augmented = random_augmentation(
                X_train[source_index],
                allow_flip=allow_flip,
            )
            augmented_images.append(augmented)
            augmented_labels.append(class_name)
            generated += 1

        generated_per_class[class_name] = generated

    if augmented_images:
        X_train = np.concatenate(
            [X_train, np.array(augmented_images, dtype=np.uint8)],
            axis=0,
        )
        y_train = np.concatenate(
            [y_train, np.array(augmented_labels)],
            axis=0,
        )

    shuffle_indexes = np.random.RandomState(random_state).permutation(len(X_train))
    X_train = X_train[shuffle_indexes]
    y_train = y_train[shuffle_indexes]

    return (
        X_train,
        y_train,
        generated_per_class,
        np.array([original_size, target]),
    )


def normalize_images(X_train, X_val, X_test):
    X_train = X_train.astype("float32") / 255.0
    X_val = X_val.astype("float32") / 255.0
    X_test = X_test.astype("float32") / 255.0
    return X_train, X_val, X_test


def print_dataset_summary(
    X_train,
    X_val,
    X_test,
    y_train,
    y_val,
    y_test,
    original_distribution=None,
    generated_per_class=None,
):
    print("Training shape:", X_train.shape)
    print("Validation shape:", X_val.shape)
    print("Test shape:", X_test.shape)
    print("Training distribution:", dict(sorted(Counter(y_train.tolist()).items())))
    print("Validation distribution:", dict(sorted(Counter(y_val.tolist()).items())))
    print("Test distribution:", dict(sorted(Counter(y_test.tolist()).items())))
    if original_distribution:
        print("Training distribution before augmentation:", original_distribution)
    if generated_per_class:
        print("Generated images per class:", generated_per_class)


if __name__ == "__main__":
    X, y, paths = load_data()
    X, y, paths, duplicate_report = remove_exact_duplicate_representatives(X, y, paths)
    y_encoded, encoder = encode_labels(y)
    print("Images shape:", X.shape)
    print("Encoded labels shape:", y_encoded.shape)
    print("Duplicate report:", duplicate_report)
    print("Encoder classes:", encoder.classes_.tolist())
