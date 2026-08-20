import os
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from sklearn.model_selection import train_test_split

from src.data_loader import load_dataset
from src.config import (
    DATASET_PATH,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    BATCH_SIZE,
    TEST_SIZE,
    RANDOM_STATE,
)

AUTOTUNE = tf.data.AUTOTUNE


def load_image(image_path, label):
    """
    Reads an image from disk and preprocesses it for MobileNetV2.
    """

    image = tf.io.read_file(image_path)

    image = tf.image.decode_jpeg(image, channels=3)

    image = tf.image.resize(image, (IMAGE_HEIGHT, IMAGE_WIDTH))

    image = tf.cast(image, tf.float32)

    # MobileNetV2 preprocessing (-1 to 1)
    image = preprocess_input(image)

    return image, label


def create_datasets(label_column="gender"):

    df = load_dataset()

    image_paths = [
        os.path.join(DATASET_PATH, filename)
        for filename in df["image"]
    ]

    labels = df[label_column].values

    # Only stratify for gender classification
    stratify = labels if label_column == "gender" else None

    X_train, X_test, y_train, y_test = train_test_split(
        image_paths,
        labels,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=stratify,
    )

    stratify = y_train if label_column == "gender" else None

    X_train, X_val, y_train, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=stratify,
    )

    train_ds = tf.data.Dataset.from_tensor_slices((X_train, y_train))
    val_ds = tf.data.Dataset.from_tensor_slices((X_val, y_val))
    test_ds = tf.data.Dataset.from_tensor_slices((X_test, y_test))

    train_ds = train_ds.map(load_image, num_parallel_calls=AUTOTUNE)
    val_ds = val_ds.map(load_image, num_parallel_calls=AUTOTUNE)
    test_ds = test_ds.map(load_image, num_parallel_calls=AUTOTUNE)

    train_ds = train_ds.shuffle(1000)

    train_ds = train_ds.batch(BATCH_SIZE)
    val_ds = val_ds.batch(BATCH_SIZE)
    test_ds = test_ds.batch(BATCH_SIZE)

    train_ds = train_ds.prefetch(AUTOTUNE)
    val_ds = val_ds.prefetch(AUTOTUNE)
    test_ds = test_ds.prefetch(AUTOTUNE)

    return train_ds, val_ds, test_ds


if __name__ == "__main__":

    train_ds, val_ds, test_ds = create_datasets()

    print(train_ds)
    print(val_ds)
    print(test_ds)