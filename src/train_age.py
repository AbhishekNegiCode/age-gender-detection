import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import mean_absolute_error

from src.dataset import create_datasets
from src.models import build_age_model
from src.config import MODEL_DIR, OUTPUT_DIR


# ==========================================================
# Settings
# ==========================================================

MAX_AGE = 116

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==========================================================
# Age Sample Weight
# ==========================================================

def get_age_weight(age):
    """
    Gives more importance to underrepresented
    and difficult age groups.
    """

    if age < 10:
        return 2.5

    elif age < 20:
        return 1.8

    elif age < 40:
        return 1.0

    elif age < 60:
        return 1.2

    elif age < 70:
        return 1.6

    elif age < 80:
        return 2.0

    elif age < 90:
        return 2.5

    else:
        return 3.0


# ==========================================================
# Add Sample Weights
# ==========================================================

def add_sample_weights(images, labels):

    ages = labels * MAX_AGE

    weights = tf.numpy_function(
        func=lambda x: np.array(
            [get_age_weight(age) for age in x],
            dtype=np.float32
        ),
        inp=[ages],
        Tout=tf.float32,
    )

    weights.set_shape(labels.shape)

    return images, labels, weights


# ==========================================================
# Load Dataset
# ==========================================================

print("=" * 60)
print("Loading Age Dataset...")
print("=" * 60)

train_ds, val_ds, test_ds = create_datasets(
    label_column="age"
)


# ==========================================================
# Normalize Age
# ==========================================================

train_ds = train_ds.map(
    lambda x, y: (
        x,
        tf.cast(y, tf.float32) / MAX_AGE
    )
)

val_ds = val_ds.map(
    lambda x, y: (
        x,
        tf.cast(y, tf.float32) / MAX_AGE
    )
)

test_ds = test_ds.map(
    lambda x, y: (
        x,
        tf.cast(y, tf.float32) / MAX_AGE
    )
)

print("Dataset Loaded!")


# ==========================================================
# Add Sample Weights
# ==========================================================

train_ds = train_ds.map(
    add_sample_weights
)

val_ds = val_ds.map(
    add_sample_weights
)


# ==========================================================
# Model
# ==========================================================

print("\nBuilding Age Model...")

model = build_age_model(trainable=True)

print("Age Model Ready!")


# ==========================================================
# Callbacks
# ==========================================================

callbacks = [

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True,
        verbose=1,
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.2,
        patience=2,
        min_lr=1e-6,
        verbose=1,
    ),

]


# ==========================================================
# Training
# ==========================================================

print("\n")
print("=" * 60)
print("Starting Balanced Age Training...")
print("=" * 60)
print()

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=15,
    callbacks=callbacks,
)


# ==========================================================
# Evaluation
# ==========================================================

print("\n")
print("=" * 60)
print("Evaluating...")
print("=" * 60)
print()

predictions = []
targets = []

for images, labels in test_ds:

    pred = model.predict(
        images,
        verbose=0
    )

    predictions.extend(
        pred.flatten()
    )

    targets.extend(
        labels.numpy()
    )


# ==========================================================
# Convert normalized values back to years
# ==========================================================

predictions = np.array(predictions) * MAX_AGE
targets = np.array(targets) * MAX_AGE


# ==========================================================
# Calculate MAE
# ==========================================================

mae = mean_absolute_error(
    targets,
    predictions
)

print("=" * 60)
print(
    f"Balanced Model MAE : {mae:.2f} years"
)
print("=" * 60)


# ==========================================================
# Save Model
# ==========================================================

model_path = os.path.join(
    MODEL_DIR,
    "age_model_balanced.keras"
)

model.save(model_path)


# ==========================================================
# Save Training Graph
# ==========================================================

plt.figure(figsize=(6, 4))

plt.plot(
    history.history["loss"],
    label="Train"
)

plt.plot(
    history.history["val_loss"],
    label="Validation"
)

plt.title(
    "Balanced Age Model Loss"
)

plt.xlabel("Epoch")
plt.ylabel("MSE")

plt.legend()

plt.tight_layout()

graph_path = os.path.join(
    OUTPUT_DIR,
    "age_balanced_loss.png"
)

plt.savefig(graph_path)

plt.close()


# ==========================================================
# Done
# ==========================================================

print("\nEverything Saved Successfully!")

print(
    "Model :",
    model_path
)

print(
    "Graph :",
    graph_path
)

print(
    "\nPrevious weighted model is still safe:"
)

print(
    os.path.join(
        MODEL_DIR,
        "age_model_weighted.keras"
    )
)