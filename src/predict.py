import cv2
import numpy as np
import tensorflow as tf

from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from config import IMAGE_HEIGHT, IMAGE_WIDTH

# Load model
model = tf.keras.models.load_model("models/gender_model.keras")

# Read image path
image_path = input("Enter image path: ")

image = cv2.imread(image_path)

if image is None:
    print("❌ Image not found!")
    exit()

# Keep a copy for display
display_image = image.copy()

# Resize for prediction
image = cv2.resize(image, (IMAGE_WIDTH, IMAGE_HEIGHT))
image = image.astype(np.float32)
image = preprocess_input(image)
image = np.expand_dims(image, axis=0)

# Predict
prediction = model.predict(image, verbose=0)[0][0]

if prediction >= 0.5:
    gender = "Female"
    confidence = prediction
else:
    gender = "Male"
    confidence = 1 - prediction

print(f"\nPrediction : {gender}")
print(f"Confidence : {confidence * 100:.2f}%")

label = f"{gender} ({confidence * 100:.2f}%)"

cv2.putText(
    display_image,
    label,
    (10, 30),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.8,
    (0, 255, 0),
    2,
)

cv2.imshow("Prediction", display_image)
cv2.waitKey(0)
cv2.destroyAllWindows()