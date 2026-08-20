import os
import numpy as np
import tensorflow as tf
from sklearn.metrics import mean_absolute_error

from src.config import MODEL_DIR
from src.dataset import create_datasets

# ============================================================
# Settings
# ============================================================

MAX_AGE = 116

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "age_model_weighted.keras"
)

# ============================================================
# Age Groups
# ============================================================

AGE_GROUPS = {
    "0-9": (0, 9),
    "10-19": (10, 19),
    "20-29": (20, 29),
    "30-39": (30, 39),
    "40-49": (40, 49),
    "50-59": (50, 59),
    "60-69": (60, 69),
    "70-79": (70, 79),
    "80-89": (80, 89),
    "90+": (90, 116),
}

# ============================================================
# Load Model
# ============================================================

print("=" * 60)
print("Loading Weighted Age Model...")
print("=" * 60)

model = tf.keras.models.load_model(MODEL_PATH)

print("✓ Age Model Loaded")

# ============================================================
# Load Test Dataset
# ============================================================

print("\nLoading Test Dataset...")

_, _, test_ds = create_datasets(label_column="age")

# Age labels were normalized during training
test_ds = test_ds.map(
    lambda x, y: (
        x,
        tf.cast(y, tf.float32) / MAX_AGE
    )
)

print("✓ Test Dataset Loaded")

# ============================================================
# Make Predictions
# ============================================================

print("\nMaking Predictions...\n")

predictions = []
actuals = []

for images, labels in test_ds:

    preds = model.predict(images, verbose=0)

    predictions.extend(preds.flatten())
    actuals.extend(labels.numpy())

# Convert normalized values back to real ages

predictions = np.array(predictions) * MAX_AGE
actuals = np.array(actuals) * MAX_AGE

# Keep ages within valid range

predictions = np.clip(predictions, 0, MAX_AGE)

# ============================================================
# Overall MAE
# ============================================================

overall_mae = mean_absolute_error(
    actuals,
    predictions
)

print("=" * 60)
print("Overall Results")
print("=" * 60)

print(f"Mean Absolute Error : {overall_mae:.2f} years")

# ============================================================
# Age Group Evaluation
# ============================================================

print("\n" + "=" * 60)
print("Age Group Performance")
print("=" * 60)

for group_name, (min_age, max_age) in AGE_GROUPS.items():

    # Find samples belonging to this age group

    mask = (
        (actuals >= min_age) &
        (actuals <= max_age)
    )

    group_actuals = actuals[mask]
    group_predictions = predictions[mask]

    # If no samples exist

    if len(group_actuals) == 0:
        print(f"\n{group_name}")
        print("No samples found.")
        continue

    # Calculate MAE

    group_mae = mean_absolute_error(
        group_actuals,
        group_predictions
    )

    print(f"\n{group_name}")
    print(f"Samples : {len(group_actuals)}")
    print(f"MAE     : {group_mae:.2f} years")

# ============================================================
# Best and Worst Predictions
# ============================================================

errors = np.abs(actuals - predictions)

best_index = np.argmin(errors)
worst_index = np.argmax(errors)

print("\n" + "=" * 60)
print("Best Prediction")
print("=" * 60)

print(
    f"Actual: {actuals[best_index]:.1f} | "
    f"Predicted: {predictions[best_index]:.1f} | "
    f"Error: {errors[best_index]:.1f}"
)

print("\n" + "=" * 60)
print("Worst Prediction")
print("=" * 60)

print(
    f"Actual: {actuals[worst_index]:.1f} | "
    f"Predicted: {predictions[worst_index]:.1f} | "
    f"Error: {errors[worst_index]:.1f}"
)

print("\n" + "=" * 60)
print("Evaluation Complete")
print("=" * 60)