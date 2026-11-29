
import torch
import pandas as pd
import numpy as np

from pathlib import Path
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score

from .dataset import RopeDataset
from .model import VAE


# Configuration
torch.manual_seed(42)

LATENT_DIM = 32
BATCH_SIZE = 32
NUM_SAMPLES = 16

DEVICE = torch.device("cpu")


# Load trained VAE
model = VAE(latent_dim=LATENT_DIM).to(DEVICE)

model.load_state_dict(
    torch.load(
        "checkpoints/best_vae.pt",
        map_location=DEVICE
    )
)

model.eval()


# Load the complete validation dataset
dataset = RopeDataset("data/val")

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# Store anomaly scores
recon_scores = []
kl_scores = []
elbo_scores = []


# Calculate anomaly scores
with torch.no_grad():

    for images, labels in loader:

        images = images.to(DEVICE)

        mu, logvar = model.encoder(images)

        # Score A: L1 reconstruction error
        reconstruction = model.decoder(mu)

        recon_error = (
            (images - reconstruction)
            .abs()
            .flatten(start_dim=1)
            .sum(dim=1)
        )

        # Score B: KL divergence
        kl = -0.5 * torch.sum(
            1 + logvar
            - mu.pow(2)
            - logvar.exp(),
            dim=1
        )

        # Score C: Negative ELBO estimate
        expected_recon = torch.zeros_like(kl)

        for _ in range(NUM_SAMPLES):

            z = model.reparameterize(mu, logvar)

            sampled_reconstruction = model.decoder(z)

            sampled_error = (
                (images - sampled_reconstruction)
                .abs()
                .flatten(start_dim=1)
                .sum(dim=1)
            )

            expected_recon += sampled_error

        expected_recon /= NUM_SAMPLES

        negative_elbo = expected_recon + kl

        # Save individual patch scores
        recon_scores.extend(
            recon_error.cpu().tolist()
        )

        kl_scores.extend(
            kl.cpu().tolist()
        )

        elbo_scores.extend(
            negative_elbo.cpu().tolist()
        )


# Combine metadata and scores
df = dataset.labels.copy()

df["recon_score"] = recon_scores
df["kl_score"] = kl_scores
df["elbo_score"] = elbo_scores


# Identify patch categories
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


# Calculate the three AUROC comparisons
def calculate_aurocs(score_column):

    # Defect vs all other patches
    auc_all = roc_auc_score(
        df["label"],
        df[score_column]
    )

    # Defect vs healthy
    subset = df[defect | healthy]

    auc_healthy = roc_auc_score(
        subset["label"],
        subset[score_column]
    )

    # Defect vs clean
    subset = df[defect | clean]

    auc_clean = roc_auc_score(
        subset["label"],
        subset[score_column]
    )

    return {
        "Defect vs All": auc_all,
        "Defect vs Healthy": auc_healthy,
        "Defect vs Clean": auc_clean
    }


# Evaluate each scoring method
results = []

for method in [
    "recon_score",
    "kl_score",
    "elbo_score"
]:

    aucs = calculate_aurocs(method)

    results.append({
        "Method": method,
        **aucs
    })


results_df = pd.DataFrame(results)


# Display results
print("\nValidation patch distribution:")
print(df["category"].value_counts())

print("\nValidation AUROC results:")
print(results_df.to_string(
    index=False,
    float_format=lambda x: f"{x:.4f}"
))


# Save results
Path("results").mkdir(exist_ok=True)

df.to_csv(
    "results/validation_scores.csv",
    index=False
)

results_df.to_csv(
    "results/validation_auroc.csv",
    index=False
)

print("\nValidation evaluation complete!")
