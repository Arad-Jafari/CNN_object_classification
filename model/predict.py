import json
from pathlib import Path

import cv2 as cv
import numpy as np
from keras.models import load_model


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "model" / "trained_model"


class PredictionError(Exception):
    pass


def load_prediction_assets():
    model_path = MODEL_DIR / "ImageClassificationModel.keras"
    classes_path = MODEL_DIR / "classes.json"
    preprocessing_path = MODEL_DIR / "preprocessing.json"

    if not model_path.is_file():
        raise PredictionError("Trained model was not found. Train the model first.")
    if not classes_path.is_file():
        raise PredictionError("Class mapping was not found.")
    if not preprocessing_path.is_file():
        raise PredictionError("Preprocessing metadata was not found.")

    model = load_model(model_path)
    class_mapping = json.loads(classes_path.read_text(encoding="utf-8"))
    preprocessing = json.loads(preprocessing_path.read_text(encoding="utf-8"))
    return model, class_mapping, preprocessing


def load_image(image_source):
    image = cv.imread(str(image_source))
    if image is None:
        raise PredictionError("The selected file is not a readable image.")
    return image


def preprocess_image(image, preprocessing):
    width = preprocessing["image_width"]
    height = preprocessing["image_height"]
    image = cv.resize(
        image,
        (width, height),
        interpolation=cv.INTER_AREA,
    )
    image = image.astype("float32") / 255.0
    image = np.expand_dims(image, axis=0)
    return image


def predict_image(image_source, model=None, class_mapping=None, preprocessing=None):
    if model is None or class_mapping is None or preprocessing is None:
        model, class_mapping, preprocessing = load_prediction_assets()

    image = load_image(image_source)
    processed_image = preprocess_image(image, preprocessing)
    probabilities = model.predict(processed_image, verbose=0)[0]
    predicted_index = int(np.argmax(probabilities))

    class_names = class_mapping["classes"]
    display_names = class_mapping["display_names"]
    predicted_class = class_names[predicted_index]

    top_indexes = np.argsort(probabilities)[::-1][:3]
    top_predictions = [
        {
            "class": class_names[index],
            "display_name": display_names[class_names[index]],
            "probability": float(probabilities[index]),
        }
        for index in top_indexes
    ]

    all_probabilities = {
        class_names[index]: float(probabilities[index])
        for index in range(len(class_names))
    }

    return {
        "predicted_class": predicted_class,
        "display_name": display_names[predicted_class],
        "probability": float(probabilities[predicted_index]),
        "top_predictions": top_predictions,
        "all_probabilities": all_probabilities,
    }
