import os
import cv2
import numpy as np
from tqdm import tqdm

from config import DATASET_PATH, IMAGE_SIZE
from data_loader import load_dataset


def preprocess_images(label="gender"):

    df = load_dataset()

    images = []
    labels = []

    print("Loading images...\n")

    for _, row in tqdm(df.iterrows(), total=len(df)):

        image_path = os.path.join(DATASET_PATH, row["image"])

        image = cv2.imread(image_path)

        if image is None:
            continue

        image = cv2.resize(image, IMAGE_SIZE)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = image.astype(np.float32) / 255.0

        images.append(image)
        labels.append(row[label])

    X = np.array(images)
    y = np.array(labels)

    return X, y


if __name__ == "__main__":

    X, y = preprocess_images("gender")

    print(X.shape)
    print(y.shape)