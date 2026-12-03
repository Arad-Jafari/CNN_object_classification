import json
from collections import Counter
from pathlib import Path

import cv2 as cv
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from keras.models import load_model
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "model" / "trained_model"
RESULTS_DIR = PROJECT_ROOT / "results"


def evaluate():
    model_path = MODEL_DIR / "ImageClassificationModel.keras"
    if not model_path.is_file():
        raise FileNotFoundError("Train the model before evaluation.")

    split_path = MODEL_DIR / "preprocessed_splits.npz"
    if not split_path.is_file():
        raise FileNotFoundError("Preprocessed evaluation splits were not found.")

    model = load_model(model_path)
    splits = np.load(split_path)
    X_test = splits["X_test"]
    y_test_encoded = splits["y_test"]

    test_loss, test_accuracy = model.evaluate(X_test, y_test_encoded, verbose=0)
    probabilities = model.predict(X_test, verbose=0)
    predicted_indexes = np.argmax(probabilities, axis=1)
    actual_indexes = np.argmax(y_test_encoded, axis=1)

    class_mapping = json.loads(
        (MODEL_DIR / "classes.json").read_text(encoding="utf-8")
    )
    class_names = class_mapping["classes"]

    metrics = {
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
        "macro_precision": float(precision_score(actual_indexes, predicted_indexes, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(actual_indexes, predicted_indexes, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(actual_indexes, predicted_indexes, average="macro", zero_division=0)),
        "weighted_precision": float(precision_score(actual_indexes, predicted_indexes, average="weighted", zero_division=0)),
        "weighted_recall": float(recall_score(actual_indexes, predicted_indexes, average="weighted", zero_division=0)),
        "weighted_f1": float(f1_score(actual_indexes, predicted_indexes, average="weighted", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(actual_indexes, predicted_indexes)),
    }

    report = classification_report(
        actual_indexes,
        predicted_indexes,
        target_names=class_names,
        zero_division=0,
    )
    cm = confusion_matrix(actual_indexes, predicted_indexes)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "evaluation_metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )
    (RESULTS_DIR / "classification_report.txt").write_text(report, encoding="utf-8")

    plt.figure(figsize=(12, 10))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.title("Test Confusion Matrix")
    plt.xlabel("Predicted Class")
    plt.ylabel("Actual Class")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "confusion_matrix.png")
    plt.close()

    print(json.dumps(metrics, indent=2))
    print(report)
    return metrics


if __name__ == "__main__":
    evaluate()
