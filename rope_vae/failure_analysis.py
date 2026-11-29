
from pathlib import Path

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image
from torchvision import transforms
from matplotlib.colors import Normalize

from .model import VAE


# =====================================
# 1. Configuration
# =====================================

root = Path("data/test")
output = Path("results/failure_analysis")

output.mkdir(parents=True, exist_ok=True)

LATENT_DIM = 32
DEVICE = torch.device("cpu")

transform = transforms.ToTensor()


# =====================================
# 2. Load trained VAE
# =====================================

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
# 3. Load existing test scores
# =====================================

scores = pd.read_csv("results/test_scores.csv")


# Defective patches with lowest scores
false_negatives = scores[
    scores["label"] == 1
].nsmallest(3, "vae_score").copy()

false_negatives["error_type"] = (
    "Potential false negative"
)


# Non-defective patches with highest scores
false_positives = scores[
    scores["label"] == 0
].nlargest(2, "vae_score").copy()

false_positives["error_type"] = (
    "Potential false positive"
)


# Combine five challenging examples
selected = pd.concat(
    [false_negatives, false_positives],
    ignore_index=True
)

print("\nSelected failure cases:")

print(
    selected[
        [
            "file",
            "category",
            "vae_score",
            "pca_score",
            "error_type"
        ]
    ].to_string(index=False)
)


# =====================================
# 4. Reconstruct selected patches
# =====================================

examples = []

with torch.no_grad():

    for _, row in selected.iterrows():

        image = Image.open(
            root / row["file"]
        ).convert("RGB")

        x = transform(image).unsqueeze(0).to(DEVICE)

        mu, logvar = model.encoder(x)

        reconstructed = model.decoder(mu)

        # Pixel-level mean absolute error
        error_map = (
            (x - reconstructed)
            .abs()
            .mean(dim=1)
            .squeeze(0)
            .cpu()
            .numpy()
        )

        original = np.array(image)

        reconstruction = (
            reconstructed.squeeze(0)
            .permute(1, 2, 0)
            .cpu()
            .numpy()
        )

        # Ground-truth defect mask
        mask = np.zeros(
            original.shape[:2],
            dtype=bool
        )

        if (
            row["label"] == 1
            and pd.notna(row["mask"])
        ):

            mask = np.array(
                Image.open(
                    root / row["mask"]
                ).convert("L")
            ) > 0

        examples.append({
            "row": row,
            "original": original,
            "reconstruction": reconstruction,
            "error_map": error_map,
            "mask": mask
        })


# =====================================
# 5. Shared error colour scale
# =====================================

norm = Normalize(
    vmin=0,
    vmax=max(
        example["error_map"].max()
        for example in examples
    )
)


# =====================================
# 6. Visualise failure cases
# =====================================

fig, axes = plt.subplots(
    5, 4,
    figsize=(14, 12),
    constrained_layout=True
)

for i, example in enumerate(examples):

    row = example["row"]

    original = example["original"]
    reconstruction = example["reconstruction"]
    error_map = example["error_map"]
    mask = example["mask"]

    # Original
    axes[i, 0].imshow(original)

    axes[i, 0].set_title(
        f"Case {i + 1}: {row['category']}\n"
        f"VAE score: {row['vae_score']:.2f}"
    )

    # Reconstruction
    axes[i, 1].imshow(reconstruction)

    axes[i, 1].set_title(
        "VAE reconstruction"
    )

    # Pixel-level reconstruction error
    overlay = axes[i, 2].imshow(
        error_map,
        cmap="inferno",
        norm=norm
    )

    axes[i, 2].set_title(
        "Reconstruction error"
    )

    # Ground-truth annotation
    axes[i, 3].imshow(original)

    if mask.any():

        axes[i, 3].contour(
            mask,
            levels=[0.5],
            colors="red",
            linewidths=1.5
        )

    axes[i, 3].set_title(
        row["error_type"],
        fontsize=10
    )

    for ax in axes[i]:
        ax.axis("off")


fig.colorbar(
    overlay,
    ax=axes.ravel().tolist(),
    label="Mean absolute pixel error",
    shrink=0.7
)

fig.suptitle(
    "VAE Failure Analysis: Five Challenging Test Patches",
    fontsize=16
)

fig.savefig(
    output / "worst_five_patches.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# =====================================
# 7. Save selected patch information
# =====================================

selected.to_csv(
    output / "worst_five_patches.csv",
    index=False
)

print("\nFailure analysis complete!")
