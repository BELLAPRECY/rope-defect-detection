
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from pathlib import Path
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, roc_curve

from .dataset import RopeDataset
from .model import VAE


# Configuration
LATENT_DIM = 32
BATCH_SIZE = 32
DEVICE = torch.device("cpu")

torch.manual_seed(42)

Path("results").mkdir(exist_ok=True)


# =====================================
# 1. Load trained VAE
# =====================================

print("Loading trained VAE...")

model = VAE(latent_dim=LATENT_DIM).to(DEVICE)

model.load_state_dict(
    torch.load(
        "checkpoints/best_vae.pt",
        map_location=DEVICE
    )
)

model.eval()

print("VAE loaded successfully.")


# =====================================
# 2. Load fitted PCA
# =====================================

print("Loading PCA baseline...")

pca_checkpoint = joblib.load(
    "checkpoints/pca_baseline.joblib"
)

pca = pca_checkpoint["pca"]
k = pca_checkpoint["n_components"]

components = pca.components_[:k]

print(f"PCA loaded with {k} components.")


# =====================================
# 3. Load test dataset
# =====================================

dataset = RopeDataset("data/test")

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

print(f"Test patches: {len(dataset)}")


# =====================================
# 4. Calculate anomaly scores
# =====================================

vae_scores = []
pca_scores = []

with torch.no_grad():

    for batch_idx, (images, labels) in enumerate(loader):

        images = images.to(DEVICE)

        # VAE reconstruction
        mu, logvar = model.encoder(images)

        reconstructed = model.decoder(mu)

        vae_error = (
            (images - reconstructed)
            .abs()
            .flatten(start_dim=1)
            .sum(dim=1)
        )

        vae_scores.extend(
            vae_error.cpu().tolist()
        )

        # PCA reconstruction
        x = images.cpu().flatten(start_dim=1).numpy()

        z = (x - pca.mean_) @ components.T

        pca_reconstructed = (
            z @ components + pca.mean_
        )

        pca_error = np.abs(
            x - pca_reconstructed
        ).sum(axis=1)

        pca_scores.extend(pca_error.tolist())

        # Display progress
        if (batch_idx + 1) % 10 == 0 or (
            batch_idx + 1 == len(loader)
        ):
            print(
                f"Scoring batch "
                f"{batch_idx + 1}/{len(loader)}"
            )


# =====================================
# 5. Combine metadata and scores
# =====================================

df = dataset.labels.copy()

df["vae_score"] = vae_scores
df["pca_score"] = pca_scores

healthy = (
    (df["label"] == 0)
    & (df["group"] == "normal")
)

clean = (
    (df["label"] == 0)
    & (df["group"] != "normal")
)

defect = df["label"] == 1

df["category"] = np.select(
    [healthy, clean, defect],
    ["Healthy", "Clean", "Defect"],
    default="Unknown"
)

print("\nTest patch distribution:")
print(df["category"].value_counts())


# =====================================
# 6. Calculate AUROC
# =====================================

comparisons = {
    "Defect vs All": df,
    "Defect vs Healthy": df[defect | healthy],
    "Defect vs Clean": df[defect | clean]
}

results = []

for name, subset in comparisons.items():

    vae_auc = roc_auc_score(
        subset["label"],
        subset["vae_score"]
    )

    pca_auc = roc_auc_score(
        subset["label"],
        subset["pca_score"]
    )

    results.append({
        "Comparison": name,
        "VAE": vae_auc,
        "PCA": pca_auc,
        "Difference": vae_auc - pca_auc
    })

results_df = pd.DataFrame(results)

print("\nFinal test AUROC results:")

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# =====================================
# 7. Save numerical results
# =====================================

df.to_csv(
    "results/test_scores.csv",
    index=False
)

results_df.to_csv(
    "results/test_auroc.csv",
    index=False
)


# =====================================
# 8. Generate ROC curves
# =====================================

fig, axes = plt.subplots(
    1, 3, figsize=(15, 4.5)
)

for ax, (name, subset) in zip(
    axes, comparisons.items()
):

    for score_column, model_name in [
        ("vae_score", "VAE"),
        ("pca_score", "PCA")
    ]:

        fpr, tpr, _ = roc_curve(
            subset["label"],
            subset[score_column]
        )

        auc = roc_auc_score(
            subset["label"],
            subset[score_column]
        )

        ax.plot(
            fpr,
            tpr,
            linewidth=2,
            label=f"{model_name} (AUC={auc:.4f})"
        )

    # Random ranking reference
    ax.plot(
        [0, 1],
        [0, 1],
        "--",
        color="gray",
        label="Random"
    )

    ax.set_title(name)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)

    ax.legend(loc="lower right")
    ax.grid(alpha=0.25)

plt.suptitle("Test Set: VAE vs PCA")

plt.tight_layout()

plt.savefig(
    "results/test_roc_curves.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nFinal test evaluation complete!")
