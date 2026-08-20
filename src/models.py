import tensorflow as tf

from tensorflow.keras import Model
from tensorflow.keras.layers import (
    Input,
    Dense,
    Dropout,
    GlobalAveragePooling2D,
)
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import RandomFlip, RandomRotation, RandomZoom


# ==========================================================
# Data Augmentation
# ==========================================================

augmentation = Sequential(
    [
        RandomFlip("horizontal"),
        RandomRotation(0.10),
        RandomZoom(0.10),
    ],
    name="augmentation",
)


# ==========================================================
# Shared MobileNetV2 Backbone
# ==========================================================

def build_backbone(trainable=False):

    base_model = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(128, 128, 3),
    )

    base_model.trainable = trainable

    return base_model


# ==========================================================
# Gender Model (Binary Classification)
# ==========================================================

def build_gender_model(trainable=True):

    base_model = build_backbone(trainable=trainable)

    inputs = Input(shape=(128, 128, 3))

    x = augmentation(inputs)

    x = base_model(x, training=False)

    x = GlobalAveragePooling2D()(x)

    x = Dropout(0.4)(x)

    x = Dense(128, activation="relu")(x)

    x = Dropout(0.3)(x)

    outputs = Dense(1, activation="sigmoid")(x)

    model = Model(inputs, outputs, name="GenderModel")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-5),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    return model


# ==========================================================
# Age Model (Regression)
# ==========================================================

def build_age_model(trainable=True):

    base_model = build_backbone(trainable=trainable)

    inputs = Input(shape=(128, 128, 3))

    x = augmentation(inputs)

    x = base_model(x, training=False)

    x = GlobalAveragePooling2D()(x)

    x = Dropout(0.4)(x)

    x = Dense(256, activation="relu")(x)

    x = Dropout(0.3)(x)

    x = Dense(128, activation="relu")(x)

    outputs = Dense(1, activation="linear")(x)

    model = Model(inputs, outputs, name="AgeModel")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-4),
        loss="mse",
        metrics=["mae"],
    )

    return model


# ==========================================================
# Test
# ==========================================================

if __name__ == "__main__":

    print("=" * 60)
    print("Gender Model")
    print("=" * 60)

    gender_model = build_gender_model()
    gender_model.summary()

    print("\n")

    print("=" * 60)
    print("Age Model")
    print("=" * 60)

    age_model = build_age_model()
    age_model.summary()