import cv2 as cv
import glob
import numpy as np
import matplotlib.pyplot as plt
import os

dataset = "data set\\*\\*\\*"

files = glob.glob(dataset)

labels = []
unreadable = 0

print("Total Files:", len(files))

for item in files:

    if not os.path.isfile(item):
        continue

    img = cv.imread(item)

    if img is None:
        unreadable += 1
        continue

    label = item.split("\\")[-3]

    labels.append(label)

classes, counts = np.unique(labels, return_counts=True)

print("Number of Classes:", len(classes))
print("Total Valid Images:", len(labels))
print("Unreadable Files:", unreadable)

for i in range(len(classes)):
    print(classes[i], ":", counts[i])


# Dataset Class Distribution

plt.figure(figsize=(12, 6))

plt.bar(classes, counts, color="steelblue")

plt.title("Dataset Class Distribution")
plt.xlabel("Classes")
plt.ylabel("Number of Images")

plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
plt.close("all")


# Sample Images

plt.figure(figsize=(12, 8))

for i in range(len(classes)):

    class_files = glob.glob(
        "data set\\" + classes[i] + "\\*\\*"
    )

    img = cv.imread(class_files[0])

    img = cv.cvtColor(img, cv.COLOR_BGR2RGB)

    plt.subplot(3, 4, i + 1)

    plt.imshow(img)
    plt.title(classes[i])
    plt.axis("off")

plt.tight_layout()
plt.show()
plt.close("all")