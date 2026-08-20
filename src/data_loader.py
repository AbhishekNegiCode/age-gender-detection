import os
import pandas as pd

from src.config import DATASET_PATH


def load_dataset():

    files = os.listdir(DATASET_PATH)

    data = []

    for file in files:

        try:
            age = int(file.split("_")[0])
            gender = int(file.split("_")[1])

            data.append({
                "image": file,
                "age": age,
                "gender": gender
            })

        except Exception:
            continue

    df = pd.DataFrame(data)

    return df