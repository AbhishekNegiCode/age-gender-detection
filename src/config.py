import os

# ==========================================================
# Base Directory
# ==========================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)


# ==========================================================
# Paths
# ==========================================================

DATASET_PATH = os.path.join(
    BASE_DIR,
    "dataset",
    "UTKFace"
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "outputs"
)


# ==========================================================
# Image
# ==========================================================

IMAGE_HEIGHT = 128
IMAGE_WIDTH = 128


# ==========================================================
# Training
# ==========================================================

BATCH_SIZE = 32

EPOCHS = 15

LEARNING_RATE = 1e-5


# ==========================================================
# Dataset Split
# ==========================================================

TEST_SIZE = 0.20

RANDOM_STATE = 42


# ==========================================================
# Gender Model
# ==========================================================

GENDER_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "gender_model.keras"
)


# ==========================================================
# Age Models
# ==========================================================

# Original age model
AGE_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "age_model.keras"
)

# Weighted age model
WEIGHTED_AGE_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "age_model_weighted.keras"
)

# Balanced age model
BALANCED_AGE_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "age_model_balanced.keras"
)


# ==========================================================
# Active Age Model
# ==========================================================

# This is the model we currently want to use
# for predictions.

ACTIVE_AGE_MODEL_PATH = WEIGHTED_AGE_MODEL_PATH


# ==========================================================
# Face Detector
# ==========================================================

CASCADE_PATH = os.path.join(
    BASE_DIR,
    "assets",
    "haarcascade_frontalface_default.xml"
)


# ==========================================================
# Age
# ==========================================================

MAX_AGE = 116