import numpy as np

from data_preprocessing import (
    encode_labels,
    normalize_images,
)


def test_label_encoding_and_normalization():
    labels = np.array(["cat", "dog", "bird"])
    encoded, encoder = encode_labels(labels)

    assert encoded.shape == (3, 3)
    assert encoder.classes_.tolist() == ["bird", "cat", "dog"]

    images = np.full((3, 64, 64, 3), 255, dtype=np.uint8)
    train, val, test = normalize_images(images, images, images)

    assert train.dtype == np.float32
    assert float(train.min()) == 1.0
    assert float(val.max()) == 1.0
    assert float(test.max()) == 1.0
