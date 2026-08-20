import cv2

from src.config import CASCADE_PATH
from src.utils import predict_gender, predict_age


# ==========================================================
# Load Face Detector
# ==========================================================

face_cascade = cv2.CascadeClassifier(CASCADE_PATH)

if face_cascade.empty():
    raise FileNotFoundError(
        f"Could not load face detector:\n{CASCADE_PATH}"
    )


# ==========================================================
# Start Webcam
# ==========================================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Could not open webcam")


print("=" * 60)
print("Age-Gender Detection Webcam")
print("=" * 60)
print("Press 'q' to quit")
print()


# ==========================================================
# Webcam Loop
# ==========================================================

while True:

    ret, frame = cap.read()

    if not ret:
        print("Failed to read frame")
        break

    # Convert frame to grayscale
    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    # Detect faces
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(60, 60)
    )

    # Process every detected face
    for (x, y, w, h) in faces:

        # Extract face
        face = frame[
            y:y + h,
            x:x + w
        ]

        # Skip invalid faces
        if face.size == 0:
            continue

        # ==================================================
        # Gender Prediction
        # ==================================================

        gender, gender_confidence = predict_gender(face)

        # ==================================================
        # Age Prediction
        # ==================================================

        age = predict_age(face)

        # ==================================================
        # Draw Rectangle
        # ==================================================

        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        # ==================================================
        # Display Information
        # ==================================================

        label = (
            f"{gender} ({gender_confidence * 100:.1f}%) | "
            f"Age: {age}"
        )

        cv2.putText(
            frame,
            label,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    # ======================================================
    # Show Webcam
    # ======================================================

    cv2.imshow(
        "Age-Gender Detection",
        frame
    )

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# ==========================================================
# Cleanup
# ==========================================================

cap.release()
cv2.destroyAllWindows()