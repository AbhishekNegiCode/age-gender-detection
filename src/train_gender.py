import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
)

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
)

from dataset import create_datasets
from models import build_gender_model
from config import (
    MODEL_DIR,
    OUTPUT_DIR,
    EPOCHS,
)

# ==================================
# Create folders
# ==================================

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==================================
# Load Dataset
# ==================================

print("=" * 60)
print("Creating TensorFlow Datasets...")
print("=" * 60)

train_ds, val_ds, test_ds = create_datasets("gender")

print("Datasets Created Successfully!")

# ==================================
# Build Model
# ==================================

print("=" * 60)
print("Building Model...")
print("=" * 60)

model = build_gender_model()

callbacks = [

    EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True,
        verbose=1,
    ),

    ModelCheckpoint(
        filepath=os.path.join(
            MODEL_DIR,
            "gender_model.keras"
        ),
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1,
    ),

    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.2,
        patience=2,
        verbose=1,
    ),
]

# ==================================
# Train
# ==================================

history = model.fit(

    train_ds,

    validation_data=val_ds,

    epochs=EPOCHS,

    callbacks=callbacks

)

# ==================================
# Evaluate
# ==================================

print("\nEvaluating...")

loss, accuracy = model.evaluate(test_ds)

print(f"\nTest Accuracy : {accuracy:.4f}")
print(f"Test Loss     : {loss:.4f}")

# ==================================
# Accuracy Plot
# ==================================

plt.figure(figsize=(8,5))

plt.plot(history.history["accuracy"], label="Training")

plt.plot(history.history["val_accuracy"], label="Validation")

plt.title("Accuracy")

plt.xlabel("Epoch")

plt.ylabel("Accuracy")

plt.grid(True)

plt.legend()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "accuracy.png"
    )
)

plt.close()

# ==================================
# Loss Plot
# ==================================

plt.figure(figsize=(8,5))

plt.plot(history.history["loss"], label="Training")

plt.plot(history.history["val_loss"], label="Validation")

plt.title("Loss")

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.grid(True)

plt.legend()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "loss.png"
    )
)

plt.close()

# ==================================
# Predictions
# ==================================

print("\nGenerating predictions...")

y_true = []

y_pred = []

for images, labels in test_ds:

    predictions = model.predict(images, verbose=0)

    predictions = (predictions > 0.5).astype(int)

    y_true.extend(labels.numpy())

    y_pred.extend(predictions.flatten())

# ==================================
# Confusion Matrix
# ==================================

cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(6,6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Male", "Female"],
    yticklabels=["Male", "Female"]
)

plt.xlabel("Predicted")

plt.ylabel("Actual")

plt.title("Confusion Matrix")

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "confusion_matrix.png"
    )
)

plt.close()

# ==================================
# Classification Report
# ==================================

report = classification_report(
    y_true,
    y_pred,
    target_names=["Male", "Female"]
)

print("\nClassification Report\n")

print(report)

with open(
    os.path.join(
        OUTPUT_DIR,
        "classification_report.txt"
    ),
    "w"
) as f:

    f.write(report)

print("\nEverything Saved Successfully!")

print(f"\nModel : {MODEL_DIR}")
print(f"Outputs : {OUTPUT_DIR}")