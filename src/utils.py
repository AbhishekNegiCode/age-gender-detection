import os
import cv2
import numpy as np

from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

from src.config import (
    GENDER_MODEL_PATH,
    ACTIVE_AGE_MODEL_PATH,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    MAX_AGE,
)


# ==========================================================
# Load Models
# ==========================================================

print("Loading Models...")


# ==========================================================
# Gender Model
# ==========================================================

if not os.path.exists(GENDER_MODEL_PATH):
    raise FileNotFoundError(
        f"Gender model not found:\n{GENDER_MODEL_PATH}"
    )

gender_model = load_model(GENDER_MODEL_PATH)

print("✓ Gender Model Loaded")


# ==========================================================
# Age Model
# ==========================================================

if not os.path.exists(ACTIVE_AGE_MODEL_PATH):
    raise FileNotFoundError(
        f"Age model not found:\n{ACTIVE_AGE_MODEL_PATH}"
    )

age_model = load_model(ACTIVE_AGE_MODEL_PATH)

print("✓ Age Model Loaded")


# ==========================================================
# Preprocess Face
# ==========================================================

def preprocess_face(face):
    """
    Prepares a detected face for MobileNetV2.

    Steps:
    1. Resize to 128x128
    2. Convert BGR -> RGB
    3. Convert to float32
    4. Add batch dimension
    5. Apply MobileNetV2 preprocessing
    """

    # Resize
    face = cv2.resize(
        face,
        (IMAGE_WIDTH, IMAGE_HEIGHT)
    )

    # Convert BGR -> RGB
    face = cv2.cvtColor(
        face,
        cv2.COLOR_BGR2RGB
    )

    # Convert to float32
    face = face.astype(np.float32)

    # Add batch dimension
    face = np.expand_dims(
        face,
        axis=0
    )

    # MobileNetV2 preprocessing
    face = preprocess_input(face)

    return face


# ==========================================================
# Predict Gender
# ==========================================================

def predict_gender(face):
    """
    Predicts gender from a face image.

    Returns:
        gender: "Male" or "Female"
        confidence: confidence between 0 and 1
    """

    # Preprocess face
    face = preprocess_face(face)

    # Make prediction
    prediction = gender_model.predict(
        face,
        verbose=0
    )[0][0]

    # Convert probability into gender
    if prediction >= 0.5:
        gender = "Male"
        confidence = prediction
    else:
        gender = "Female"
        confidence = 1 - prediction

    return gender, float(confidence)


# ==========================================================
# Predict Age
# ==========================================================

def predict_age(face):
    """
    Predicts age from a face image.

    The model was trained using normalized age:

        normalized_age = age / MAX_AGE

    Therefore, we multiply the prediction
    by MAX_AGE to convert it back to years.
    """

    # Preprocess face
    face = preprocess_face(face)

    # Make prediction
    prediction = age_model.predict(
        face,
        verbose=0
    )[0][0]

    # Convert normalized prediction -> actual age
    age = prediction * MAX_AGE

    # Keep age within valid range
    age = max(
        0,
        min(MAX_AGE, age)
    )

    return int(round(age))


# ==========================================================
# Test
# ==========================================================

if __name__ == "__main__":

    print()
    print("=" * 60)
    print("Age-Gender Detection Utils")
    print("=" * 60)

    print()
    print("Gender Model:")
    print(GENDER_MODEL_PATH)

    print()
    print("Active Age Model:")
    print(ACTIVE_AGE_MODEL_PATH)

    print()
    print("✓ Utils loaded successfully")
    print("✓ Gender prediction ready")
    print("✓ Age prediction ready")

    print("=" * 60)