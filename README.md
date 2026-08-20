# 🧠 Age & Gender Detection using Deep Learning

A deep learning-based computer vision project that predicts **age and gender from facial images** using **TensorFlow, Keras, MobileNetV2, and OpenCV**.

The project was trained on the **UTKFace dataset** and includes training, evaluation, prediction, and real-time webcam inference pipelines.

---

## 📌 Project Overview

This project uses transfer learning with **MobileNetV2** to perform facial attribute prediction.

Given an input face, the system can:

- 👤 Detect faces in an image or webcam stream
- 🎂 Predict the person's age
- 🚻 Predict the person's gender
- 📊 Evaluate model performance
- 📈 Generate training and evaluation visualizations
- 🎥 Perform real-time webcam predictions

---

## 🚀 Features

- Face detection using OpenCV Haar Cascade
- Age prediction using a CNN based on MobileNetV2
- Gender classification using MobileNetV2
- Image preprocessing and augmentation
- Dataset preparation and analysis
- Age-group evaluation
- Worst-prediction analysis
- Confusion matrix generation
- Training/validation performance visualization
- Real-time webcam inference

---

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Programming language |
| TensorFlow | Deep learning framework |
| Keras | Model development and training |
| MobileNetV2 | Transfer-learning backbone |
| OpenCV | Face detection and image processing |
| NumPy | Numerical computation |
| Matplotlib | Visualization |
| scikit-learn | Dataset splitting and evaluation |

---

## 📂 Project Structure

```text
Age-Gender-Detection/
│
├── assets/
│   └── haarcascade_frontalface_default.xml
│
├── models/
│   ├── age_model_balanced.keras
│   └── gender_model.keras
│
├── outputs/
│   ├── accuracy.png
│   ├── loss.png
│   ├── confusion_matrix.png
│   ├── age_balanced_loss.png
│   ├── age_distribution.png
│   ├── age_loss.png
│   ├── age_weighted_loss.png
│   ├── worst_age_predictions.png
│   └── classification_report.txt
│
├── src/
│   ├── analyze_age_distribution.py
│   ├── analyze_worst_predictions.py
│   ├── config.py
│   ├── data_loader.py
│   ├── dataset.py
│   ├── evaluate_age_groups.py
│   ├── evaluate_balanced_age.py
│   ├── models.py
│   ├── predict.py
│   ├── prepare_dataset.py
│   ├── preprocess.py
│   ├── test.py
│   ├── test_age_predictions.py
│   ├── train_age.py
│   ├── train_gender.py
│   ├── utils.py
│   └── webcam.py
│
├── .gitignore
├── requirements.txt
└── README.md
