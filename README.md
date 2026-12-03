# Image Classification Project

This educational project trains a custom TensorFlow/Keras CNN to classify
images from 11 classes. It does not use pretrained models or object detection.

## Supported Classes

The internal folder names are preserved:

| Internal label | Display name |
|---|---|
| 206 | Peugeot 206 |
| bird | Bird |
| carpet | Carpet |
| cat | Cat |
| cellphone | Cellphone |
| dog | Dog |
| fish | Fish |
| horse | Horse |
| labtop | Laptop |
| perfume | Perfume |
| sheap | Sheep |

## Setup

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

## Main Commands

Inspect data loading and label encoding:

```powershell
.\.venv\Scripts\python.exe data_preprocessing.py
```

Run a one-epoch training smoke test:

```powershell
.\.venv\Scripts\python.exe -m model.train_model --smoke-test
```

Complete training:

```powershell
.\.venv\Scripts\python.exe -m model.train_model --epochs 30 --batch-size 32
```

Evaluate the saved model:

```powershell
.\.venv\Scripts\python.exe -m model.evaluate_model
```

Start the local web application:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Run tests:

```powershell
.\.venv\Scripts\python.exe -m pytest tests -v
```

## Pipeline

1. Load all readable images from `data set`.
2. Resize images to 64 x 64 and preserve BGR channel ordering.
3. Detect exact duplicates and keep only representative copies for splitting.
4. Split representative images 70% training, 15% validation, and 15% test.
5. Balance only the training split with existing OpenCV augmentation functions.
6. Normalize training and evaluation data by dividing pixels by 255.
7. Compile and train a custom CNN.
8. Evaluate with the independent test split.
9. Save the model and metadata for inference.

The original dataset is not modified. Exact duplicate detection cannot guarantee
the identification of every visually similar or near-duplicate image.
