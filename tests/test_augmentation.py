import cv2 as cv
import numpy as np

from object_augmentation import (
    brightness,
    contrast,
    horizontal_flip,
    noise,
    rotation,
    zoom,
)


def test_augmentation_images_preserve_shape_and_type():
    image = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
    functions = [
        horizontal_flip,
        rotation,
        brightness,
        contrast,
        zoom,
        noise,
    ]

    for function in functions:
        output = function(image)
        assert output.shape == image.shape
        assert output.dtype == np.uint8
        assert 0 <= int(output.min()) <= 255
        assert 0 <= int(output.max()) <= 255
