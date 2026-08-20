import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from src.config import MODEL_DIR
from src.dataset import create_datasets

# ============================================================
# Settings
# ============================================================

MAX_AGE = 116
NUM_WORST = 20

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "age_model_weighted.keras"
)

# ============================================================
# Load Model
# ============================================================

print("=" * 60)
print("Loading Age Model...")
print("=" * 60)

model = tf.keras.models.load_model(MODEL_PATH)

print("✓ Model Loaded")

# ============================================================
# Load Test Dataset
# ============================================================

print("\nLoading Test Dataset...")

_, _, test_ds = create_datasets(label_column="age")

# IMPORTANT:
# Age was normalized during training

test_ds = test_ds.map(
    lambda x, y: (
        x,
        tf.cast(y, tf.float32) / MAX_AGE
    )
)

print("✓ Test Dataset Loaded")

# ============================================================
# Collect Predictions
# ============================================================

print("\nMaking predictions...")

predictions = []
actuals = []
images = []

for batch_images, batch_labels in test_ds:

    batch_predictions = model.predict(
        batch_images,
        verbose=0
    )

    predictions.extend(
        batch_predictions.flatten()
    )

    actuals.extend(
        batch_labels.numpy()
    )

    images.extend(
        batch_images.numpy()
    )

# ============================================================
# Convert Ages Back
# ============================================================

predictions = np.array(predictions) * MAX_AGE
actuals = np.array(actuals) * MAX_AGE
images = np.array(images)

predictions = np.clip(
    predictions,
    0,
    MAX_AGE
)

# ============================================================
# Calculate Errors
# ============================================================

errors = np.abs(
    actuals - predictions
)

# Sort from WORST → BEST

worst_indices = np.argsort(errors)[::-1]

worst_indices = worst_indices[:NUM_WORST]

# ============================================================
# Print Worst Predictions
# ============================================================

print("\n" + "=" * 60)
print("20 WORST PREDICTIONS")
print("=" * 60)

for rank, index in enumerate(worst_indices, start=1):

    print(
        f"{rank:2}. "
        f"Actual: {actuals[index]:6.1f} | "
        f"Predicted: {predictions[index]:6.1f} | "
        f"Error: {errors[index]:6.1f} years"
    )

# ============================================================
# Create Visualization
# ============================================================

print("\nCreating visualization...")

fig, axes = plt.subplots(
    4,
    5,
    figsize=(15, 12)
)

axes = axes.flatten()

for i, index in enumerate(worst_indices):

    # MobileNet preprocessing converts images
    # approximately to [-1, 1].
    # Convert back to [0, 1] for display.

    image = (images[index] + 1) / 2

    image = np.clip(
        image,
        0,
        1
    )

    axes[i].imshow(image)

    axes[i].set_title(
        f"Actual: {actuals[index]:.0f}\n"
        f"Pred: {predictions[index]:.1f}\n"
        f"Error: {errors[index]:.1f}"
    )

    axes[i].axis("off")

plt.suptitle(
    "20 Worst Age Predictions",
    fontsize=18
)

plt.tight_layout()

# ============================================================
# Save
# ============================================================

output_path = os.path.join(
    "outputs",
    "worst_age_predictions.png"
)

plt.savefig(
    output_path,
    dpi=150,
    bbox_inches="tight"
)

plt.close()

print("\n✓ Visualization Saved!")

print(
    f"File: {output_path}"
)

print("\nDone!")