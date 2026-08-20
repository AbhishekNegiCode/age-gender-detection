import os
import numpy as np
import tensorflow as tf

from src.config import MODEL_DIR
from src.dataset import create_datasets

MAX_AGE = 116

print("=" * 60)
print("Loading Age Model...")
print("=" * 60)

model_path = os.path.join(MODEL_DIR, "age_model.keras")

model = tf.keras.models.load_model(model_path)

print("✓ Age Model Loaded")

# Load test dataset
_, _, test_ds = create_datasets(label_column="age")

# Normalize labels exactly like training
test_ds = test_ds.map(
    lambda x, y: (
        x,
        tf.cast(y, tf.float32) / MAX_AGE
    )
)

print("\nTesting predictions...\n")

actual_ages = []
predicted_ages = []

for images, labels in test_ds:

    predictions = model.predict(images, verbose=0)

    predictions = predictions.flatten()
    labels = labels.numpy()

    predicted_ages.extend(predictions * MAX_AGE)
    actual_ages.extend(labels * MAX_AGE)


actual_ages = np.array(actual_ages)
predicted_ages = np.array(predicted_ages)

errors = np.abs(actual_ages - predicted_ages)

print("=" * 60)
print("Age Prediction Results")
print("=" * 60)

print(f"Mean Absolute Error : {np.mean(errors):.2f} years")
print(f"Median Error        : {np.median(errors):.2f} years")
print(f"Best Prediction     : {np.min(errors):.2f} years")
print(f"Worst Prediction    : {np.max(errors):.2f} years")

print("\n")
print("Sample Predictions")
print("-" * 60)

for i in range(min(20, len(actual_ages))):

    actual = actual_ages[i]
    predicted = predicted_ages[i]
    error = abs(actual - predicted)

    print(
        f"Actual: {actual:5.1f} | "
        f"Predicted: {predicted:5.1f} | "
        f"Error: {error:5.1f}"
    )