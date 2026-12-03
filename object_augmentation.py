
import cv2 as cv
import glob
import numpy as np
import matplotlib.pyplot as plt
import random


# Horizontal Flipping

def horizontal_flip(img):

    flipped = cv.flip(img, 1)

    return flipped


# Image Rotation

def rotation(img):

    h, w = img.shape[:2]

    center = (w // 2, h // 2)

    angle = random.uniform(-20, 20)

    matrix = cv.getRotationMatrix2D(center, angle, 1.0)

    rotated = cv.warpAffine(
        img, matrix, (w, h),
        borderMode=cv.BORDER_REFLECT_101
    )

    return rotated


# Brightness Adjustment

def brightness(img):

    beta = random.randint(-40, 40)

    bright = np.clip(
        img.astype(np.float32) + beta, 0, 255
    ).astype(np.uint8)

    return bright


# Contrast Adjustment

def contrast(img):

    alpha = random.uniform(0.7, 1.3)

    contrasted = cv.convertScaleAbs(
        img, alpha=alpha, beta=0
    )

    return contrasted


# Image Zooming

def zoom(img):

    h, w = img.shape[:2]

    factor = random.uniform(1.05, 1.2)

    new_h = int(h / factor)
    new_w = int(w / factor)

    y = (h - new_h) // 2
    x = (w - new_w) // 2

    cropped = img[y:y + new_h, x:x + new_w]

    zoomed = cv.resize(cropped, (w, h))

    return zoomed


# Image Translation

def translation(img):

    h, w = img.shape[:2]

    tx = random.uniform(-0.1, 0.1) * w
    ty = random.uniform(-0.1, 0.1) * h

    matrix = np.float32([
        [1, 0, tx],
        [0, 1, ty]
    ])

    translated = cv.warpAffine(
        img, matrix, (w, h),
        borderMode=cv.BORDER_REFLECT_101
    )

    return translated


# Gaussian Blur

def blur(img):

    blurred = cv.GaussianBlur(img, (3, 3), 0)

    return blurred


# Gaussian Noise

def noise(img):

    gaussian = np.random.normal(
        0, 8, img.shape
    )

    noisy = img.astype(np.float32) + gaussian

    noisy = np.clip(noisy, 0, 255)

    return noisy.astype(np.uint8)


# Random Augmentation

def random_augmentation(img, allow_flip=True):

    functions = [
        rotation,
        brightness,
        contrast,
        zoom,
        translation,
        blur,
        noise
    ]

    if allow_flip:
        functions.append(horizontal_flip)

    function = random.choice(functions)

    augmented = function(img)

    return augmented


# Testing Augmentation Functions

if __name__ == "__main__":

    dataset = "data set\\cat\\*\\*"

    files = glob.glob(dataset)

    img = None

    for item in files:

        img = cv.imread(item)

        if img is not None:
            break

    if img is None:
        raise ValueError("No valid image found!")

    images = [
        img,
        horizontal_flip(img),
        rotation(img),
        brightness(img),
        contrast(img),
        zoom(img),
        translation(img),
        blur(img),
        noise(img),
        random_augmentation(img)
    ]

    titles = [
        "Original Image",
        "Horizontal Flip",
        "Rotation",
        "Brightness",
        "Contrast",
        "Zoom",
        "Translation",
        "Gaussian Blur",
        "Gaussian Noise",
        "Random Augmentation"
    ]

    plt.figure(figsize=(16, 8))

    for i in range(len(images)):

        plt.subplot(2, 5, i + 1)

        plt.imshow(
            cv.cvtColor(images[i], cv.COLOR_BGR2RGB)
        )

        plt.title(titles[i])

        plt.axis("off")

    plt.tight_layout()
    plt.show()
    plt.close("all")
