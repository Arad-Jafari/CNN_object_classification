import argparse
import json
import random
from collections import Counter
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

from data_preprocessing import (
    RANDOM_SEED,
    balance_training_dataset,
    encode_labels,
    load_data,
    normalize_images,
    remove_exact_duplicate_representatives,
    split_dataset,
)
from model.cnn_model import cnn_model


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "model" / "trained_model"
RESULTS_DIR = PROJECT_ROOT / "results"
DISPLAY_NAMES = {
    "206": "Peugeot 206",
    "bird": "Bird",
    "carpet": "Carpet",
    "cat": "Cat",
    "cellphone": "Cellphone",
    "dog": "Dog",
    "fish": "Fish",
    "horse": "Horse",
    "labtop": "Laptop",
    "perfume": "Perfume",
    "sheap": "Sheep",
}


def set_reproducible_seed(seed=RANDOM_SEED):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def compile_model(number_of_classes):
    model = cnn_model(number_of_classes=number_of_classes)
    model.compile(
        loss="categorical_crossentropy",
        optimizer="adam",
        metrics=["accuracy"],
    )
    return model


def save_distribution_plots(before, after):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(12, 6))
    plt.bar(list(before.keys()), list(before.values()), color="steelblue")
    plt.title("Training Class Distribution Before Augmentation")
    plt.xlabel("Classes")
    plt.ylabel("Number of Images")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "training_distribution_before.png")
    plt.close()

    plt.figure(figsize=(12, 6))
    plt.bar(list(after.keys()), list(after.values()), color="seagreen")
    plt.title("Training Class Distribution After Augmentation")
    plt.xlabel("Classes")
    plt.ylabel("Number of Images")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "training_distribution_after.png")
    plt.close()


def save_training_plots(history):
    history_frame = pd.DataFrame(history.history)
    history_frame.to_csv(RESULTS_DIR / "training_history.csv", index=False)

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history_frame["accuracy"], label="Training Accuracy")
    plt.plot(history_frame["val_accuracy"], label="Validation Accuracy")
    plt.title("Training and Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history_frame["loss"], label="Training Loss")
    plt.plot(history_frame["val_loss"], label="Validation Loss")
    plt.title("Training and Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "training_history.png")
    plt.close()


def train(epochs=30, batch_size=32, smoke_test=False):
    set_reproducible_seed()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    X, y, paths = load_data()
    X, y, paths, duplicate_report = remove_exact_duplicate_representatives(X, y, paths)

    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(X, y)
    original_distribution = Counter(y_train.tolist())

    _, encoder = encode_labels(y)
    X_train, y_train, generated_per_class, _ = balance_training_dataset(
        X_train,
        y_train,
        encoder,
    )

    y_train_encoded = encoder.transform(y_train)
    y_val_encoded = encoder.transform(y_val)
    y_test_encoded = encoder.transform(y_test)

    X_train, X_val, X_test = normalize_images(X_train, X_val, X_test)

    save_distribution_plots(
        original_distribution,
        Counter(y_train.tolist()),
    )

    print("Duplicate report:", duplicate_report)
    print("Original training size:", sum(original_distribution.values()))
    print("Training distribution before augmentation:", dict(sorted(original_distribution.items())))
    print("Generated images per class:", generated_per_class)
    print("Final training shape:", X_train.shape)
    print("Validation shape:", X_val.shape)
    print("Test shape:", X_test.shape)
    print("Pixel ranges:",
          float(X_train.min()), float(X_train.max()),
          float(X_val.min()), float(X_val.max()),
          float(X_test.min()), float(X_test.max()))

    np.savez_compressed(
        MODEL_DIR / "preprocessed_splits.npz",
        X_val=X_val,
        X_test=X_test,
        y_val=y_val_encoded,
        y_test=y_test_encoded,
    )

    model = compile_model(len(encoder.classes_))
    model.summary()

    if smoke_test:
        epochs = 1
        batch_size = min(batch_size, 32)

    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=7,
            restore_best_weights=True,
        ),
        ModelCheckpoint(
            str(MODEL_DIR / "ImageClassificationModel.keras"),
            monitor="val_loss",
            save_best_only=True,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
        ),
    ]

    history = model.fit(
        X_train,
        y_train_encoded,
        validation_data=(X_val, y_val_encoded),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
    )

    save_training_plots(history)
    joblib.dump(encoder, MODEL_DIR / "LabelEncoder.pkl")

    class_names = encoder.classes_.tolist()
    (MODEL_DIR / "classes.json").write_text(
        json.dumps({
            "classes": class_names,
            "display_names": {
                name: DISPLAY_NAMES.get(name, name.title())
                for name in class_names
            },
        }, indent=2),
        encoding="utf-8",
    )
    (MODEL_DIR / "preprocessing.json").write_text(
        json.dumps({
            "image_width": 64,
            "image_height": 64,
            "number_of_channels": 3,
            "color_channel_order": "BGR",
            "normalization": "divide_by_255",
            "number_of_classes": len(class_names),
            "class_names": class_names,
            "display_names": DISPLAY_NAMES,
            "model_version": "1.0",
        }, indent=2),
        encoding="utf-8",
    )
    (MODEL_DIR / "dataset_report.json").write_text(
        json.dumps({
            "duplicate_report": duplicate_report,
            "original_training_distribution": dict(original_distribution),
            "generated_per_class": generated_per_class,
            "final_training_distribution": dict(Counter(y_train.tolist())),
        }, indent=2),
        encoding="utf-8",
    )

    print("Saved model artifacts in:", MODEL_DIR)
    return model, history


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    train(args.epochs, args.batch_size, args.smoke_test)
