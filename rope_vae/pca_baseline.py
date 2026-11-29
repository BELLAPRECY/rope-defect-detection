
import numpy as np
import pandas as pd
import joblib
import time

from pathlib import Path
from torch.utils.data import DataLoader
from sklearn.decomposition import IncrementalPCA
from sklearn.metrics import roc_auc_score

from .dataset import RopeDataset


# Configuration
COMPONENTS = [8, 16, 32, 64, 128]
MAX_COMPONENTS = max(COMPONENTS)
BATCH_SIZE = 256

Path("results").mkdir(exist_ok=True)
Path("checkpoints").mkdir(exist_ok=True)


# Load datasets
train = RopeDataset("data/train")
val = RopeDataset("data/val")

train_loader = DataLoader(
    train,
    batch_size=BATCH_SIZE,
    shuffle=False
)

val_loader = DataLoader(
    val,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# Fit PCA on training data only
pca = IncrementalPCA(
    n_components=MAX_COMPONENTS
)

start = time.perf_counter()

print("Fitting PCA on training patches...")

pending = None

for images, _ in train_loader:

    x = images.flatten(start_dim=1).numpy()

    if pending is None:
        pending = x
    else:
        pending = np.concatenate(
            [pending, x], axis=0
        )

    # Retain enough samples for the final batch
    if len(pending) >= BATCH_SIZE + MAX_COMPONENTS:

        pca.partial_fit(pending[:BATCH_SIZE])

        pending = pending[BATCH_SIZE:]

if pending is not None:
    pca.partial_fit(pending)

elapsed = time.perf_counter() - start

print(f"PCA training time: {elapsed:.2f} seconds")


# Validation metadata
df = val.labels.copy()

healthy = (
    (df["label"] == 0)
    & (df["group"] == "normal")
)

clean = (
    (df["label"] == 0)
    & (df["group"] != "normal")
)

defect = df["label"] == 1


# Evaluate PCA component counts
results = []

for k in COMPONENTS:

    print(f"\nEvaluating PCA with {k} components")

    scores = []

    components = pca.components_[:k]

    for images, _ in val_loader:

        x = images.flatten(start_dim=1).numpy()

        # Encode
        z = (x - pca.mean_) @ components.T

        # Reconstruct
        reconstructed = z @ components + pca.mean_

        # L1 reconstruction error per patch
        error = np.abs(
            x - reconstructed
        ).sum(axis=1)

        scores.extend(error.tolist())

    column = f"pca_{k}_score"

    df[column] = scores

    auc_all = roc_auc_score(
        df["label"],
        df[column]
    )

    subset = df[defect | healthy]

    auc_healthy = roc_auc_score(
        subset["label"],
        subset[column]
    )

    subset = df[defect | clean]

    auc_clean = roc_auc_score(
        subset["label"],
        subset[column]
    )

    results.append({
        "Components": k,
        "Defect vs All": auc_all,
        "Defect vs Healthy": auc_healthy,
        "Defect vs Clean": auc_clean
    })


# Summarise validation performance
results_df = pd.DataFrame(results)

print("\nPCA validation AUROC results:")

print(results_df.to_string(
    index=False,
    float_format=lambda x: f"{x:.4f}"
))


# Select best PCA configuration
best_index = results_df["Defect vs Clean"].idxmax()

best_k = int(
    results_df.loc[best_index, "Components"]
)

print(f"\nSelected PCA components: {best_k}")


# Save fitted model and selected configuration
joblib.dump(
    {
        "pca": pca,
        "n_components": best_k
    },
    "checkpoints/pca_baseline.joblib"
)


# Save validation results
df.to_csv(
    "results/pca_validation_scores.csv",
    index=False
)

results_df.to_csv(
    "results/pca_validation_auroc.csv",
    index=False
)

Path("results/pca_training_time.txt").write_text(
    f"{elapsed:.2f} seconds"
)

print("\nPCA baseline evaluation complete!")
