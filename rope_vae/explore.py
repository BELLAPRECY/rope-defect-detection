import pandas as pd

train = pd.read_csv("data/train/labels.csv")
val = pd.read_csv("data/val/labels.csv")

print("Training patches:", len(train))
print("Validation patches:", len(val))

print("\nTraining label distribution:")
print(train["label"].value_counts())

print("\nValidation label distribution:")
print(val["label"].value_counts())