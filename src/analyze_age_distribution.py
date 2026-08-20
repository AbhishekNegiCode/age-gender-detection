import pandas as pd
import matplotlib.pyplot as plt

from src.data_loader import load_dataset


print("=" * 60)
print("Analyzing Age Distribution")
print("=" * 60)

df = load_dataset()

ages = df["age"]

print("\nAge Statistics")
print("-" * 40)

print(f"Minimum Age : {ages.min()}")
print(f"Maximum Age : {ages.max()}")
print(f"Mean Age    : {ages.mean():.2f}")
print(f"Median Age  : {ages.median():.2f}")

print("\nAge Groups")
print("-" * 40)

bins = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 117]

labels = [
    "0-9",
    "10-19",
    "20-29",
    "30-39",
    "40-49",
    "50-59",
    "60-69",
    "70-79",
    "80-89",
    "90+",
]

age_groups = df["age"].groupby(
    pd.cut(df["age"], bins=bins, labels=labels, right=False)
).count()

print(age_groups)

# Plot
plt.figure(figsize=(10, 5))

plt.hist(
    ages,
    bins=30,
)

plt.title("UTKFace Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of Images")

plt.tight_layout()

plt.savefig("outputs/age_distribution.png")

print("\nGraph saved:")
print("outputs/age_distribution.png")