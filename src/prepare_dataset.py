import os
import pandas as pd
import cv2
import matplotlib.pyplot as plt
import random

dataset_path = "dataset/UTKFace"

files = os.listdir(dataset_path)

print(f"Total images: {len(files)}")

data = []

for file in files:
    try:
        age, gender, race = file.split("_")[:3]

        data.append({
            "image": file,
            "age": int(age),
            "gender": int(gender)
        })

    except Exception:
        continue

df = pd.DataFrame(data)

print(df.head())
print(df.info())
print(df.describe())
print(df["gender"].value_counts())

sample_images = random.sample(files, 9)

plt.figure(figsize=(10, 10))

for i, image_name in enumerate(sample_images):

    image_path = os.path.join(dataset_path, image_name)

    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    age = image_name.split("_")[0]
    gender = "Male" if image_name.split("_")[1] == "0" else "Female"

    plt.subplot(3, 3, i + 1)
    plt.imshow(image)
    plt.title(f"{gender}\nAge: {age}")
    plt.axis("off")

plt.tight_layout()
plt.show()