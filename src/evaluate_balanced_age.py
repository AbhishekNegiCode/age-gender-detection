import os
import numpy as np
import tensorflow as tf

from sklearn.metrics import mean_absolute_error

from src.dataset import create_datasets
from src.config import MODEL_DIR

# ==========================================================
# Settings
# ==========================================================

MAX_AGE = 116

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "age_model_balanced.keras"
)

print("=" * 60)
print("Loading Balanced Age Model...")
print("=" * 60)

model = tf.keras.models.load_model(MODEL_PATH)

print("✓ Model Loaded")

# ==========================================================
# Load Test Dataset
# ==========================================================

print("\nLoading Test Dataset...")

_, _, test_ds = create_datasets(
    label_column="age"
)

print("✓ Test Dataset Loaded")

# ==========================================================
# Normalize Age
# ==========================================================

test_ds = test_ds.map(
    lambda x, y: (
        x,
        tf.cast(y, tf.float32) / MAX_AGE
    )
)

# ==========================================================
# Predictions
# ==========================================================

print("\nMaking Predictions...\n")

predictions = []
actual_ages = []

for images, labels in test_ds:

    preds = model.predict(
        images,
        verbose=0
    )

    predictions.extend(
        preds.flatten()
    )

    actual_ages.extend(
        labels.numpy()
    )

# ==========================================================
# Convert Back To Years
# ==========================================================

predictions = np.array(predictions) * MAX_AGE
actual_ages = np.array(actual_ages) * MAX_AGE

# Keep predictions inside valid range

predictions = np.clip(
    predictions,
    0,
    MAX_AGE
)

# ==========================================================
# MAE
# ==========================================================

mae = mean_absolute_error(
    actual_ages,
    predictions
)

print("=" * 60)
print(
    f"Mean Absolute Error : {mae:.2f} years"
)
print("=" * 60)

# ==========================================================
# Median Error
# ==========================================================

errors = np.abs(
    actual_ages - predictions
)

median_error = np.median(errors)

print(
    f"Median Error        : {median_error:.2f} years"
)

# ==========================================================
# Best / Worst
# ==========================================================

best_index = np.argmin(errors)
worst_index = np.argmax(errors)

print(
    f"Best Prediction     : {errors[best_index]:.2f} years"
)

print(
    f"Worst Prediction    : {errors[worst_index]:.2f} years"
)

# ==========================================================
# Sample Predictions
# ==========================================================

print("\nSample Predictions\n")

for i in range(min(20, len(actual_ages))):

    print(
        f"Actual: {actual_ages[i]:5.1f} | "
        f"Predicted: {predictions[i]:5.1f} | "
        f"Error: {errors[i]:5.1f}"
    )

print("\nDone!")