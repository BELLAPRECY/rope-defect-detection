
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

PATCH_WIDTH = 128
PATCH_HEIGHT = 64

STRIDE_X = 32
STRIDE_Y = 16

BATCH_SIZE = 32
LATENT_DIM = 32

DEVICE = torch.device("cpu")

root = Path("data/test_full_images")
output = Path("results/dense_heatmaps")

output.mkdir(parents=True, exist_ok=True)

transform = transforms.ToTensor()


# =====================================
# 2. Load trained VAE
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
# 3. Select full images
# =====================================

full_images = pd.read_csv(root / "labels.csv")

damaged = full_images[
    full_images["has_defect"] == 1
].sample(4, random_state=42)

healthy = full_images[
    full_images["has_defect"] == 0
].sample(2, random_state=42)

selected = pd.concat([damaged, healthy])


# =====================================
# 4. Generate sliding-window positions
# =====================================

def window_positions(length, patch_size, stride):

    if length < patch_size:
        raise ValueError(
            "Image is smaller than patch size."
        )

    positions = list(
        range(0, length - patch_size + 1, stride)
    )

    # Include final boundary window
    last_position = length - patch_size

    if positions[-1] != last_position:
        positions.append(last_position)

    return positions


# =====================================
# 5. Calculate dense anomaly heatmap
# =====================================

def generate_heatmap(image):

    width, height = image.size

    x_positions = window_positions(
        width, PATCH_WIDTH, STRIDE_X
    )

    y_positions = window_positions(
        height, PATCH_HEIGHT, STRIDE_Y
    )

    coordinates = [
        (x, y)
        for y in y_positions
        for x in x_positions
    ]

    score_map = np.zeros(
        (height, width), dtype=np.float32
    )

    count_map = np.zeros(
        (height, width), dtype=np.float32
    )

    with torch.no_grad():

        for start in range(
            0, len(coordinates), BATCH_SIZE
        ):

            batch_coords = coordinates[
                start:start + BATCH_SIZE
            ]

            patches = []

            for x, y in batch_coords:

                patch = image.crop((
                    x,
                    y,
                    x + PATCH_WIDTH,
                    y + PATCH_HEIGHT
                ))

                patches.append(transform(patch))

            batch = torch.stack(patches).to(DEVICE)

            # Deterministic VAE reconstruction
            mu, logvar = model.encoder(batch)

            reconstructed = model.decoder(mu)

            # Same L1 anomaly score as test evaluation
            errors = (
                (batch - reconstructed)
                .abs()
                .flatten(start_dim=1)
                .sum(dim=1)
                .cpu()
                .numpy()
            )

            # Map patch scores onto full image
            for (x, y), error in zip(
                batch_coords, errors
            ):

                score_map[
                    y:y + PATCH_HEIGHT,
                    x:x + PATCH_WIDTH
                ] += error

                count_map[
                    y:y + PATCH_HEIGHT,
                    x:x + PATCH_WIDTH
                ] += 1

    covered = count_map > 0

    heatmap = np.full(
        (height, width), np.nan,
        dtype=np.float32
    )

    heatmap[covered] = (
        score_map[covered] / count_map[covered]
    )

    coverage = covered.mean() * 100

    return heatmap, coverage, len(coordinates)


# =====================================
# 6. Generate heatmaps
# =====================================

results = []

for _, row in selected.iterrows():

    source = row["source_image"]

    print(f"\nProcessing {source}...")

    image = Image.open(
        root / row["file"]
    ).convert("RGB")

    mask = np.array(
        Image.open(root / row["mask"]).convert("L")
    ) > 0

    if mask.shape != (image.height, image.width):
        raise ValueError(f"Mask size mismatch: {source}")

    heatmap, coverage, n_patches = generate_heatmap(
        image
    )

    results.append({
        "source": source,
        "image": np.array(image),
        "mask": mask,
        "heatmap": heatmap,
        "coverage": coverage,
        "n_patches": n_patches
    })

    print(f"Sliding windows: {n_patches}")
    print(f"Image coverage: {coverage:.1f}%")
    print(f"Mean score: {np.nanmean(heatmap):.2f}")
    print(f"Maximum score: {np.nanmax(heatmap):.2f}")


# =====================================
# 7. Shared colour scale
# =====================================

# Include original test scores so that the scale
# accommodates both sampled and dense scores.

test_scores = pd.read_csv("results/test_scores.csv")

vmin = min(
    test_scores["vae_score"].min(),
    min(np.nanmin(r["heatmap"]) for r in results)
)

vmax = max(
    test_scores["vae_score"].max(),
    max(np.nanmax(r["heatmap"]) for r in results)
)

norm = Normalize(vmin=vmin, vmax=vmax)


# =====================================
# 8. Visualise results
# =====================================

summary = []

for result in results:

    image = result["image"]
    mask = result["mask"]
    heatmap = result["heatmap"]
    source = result["source"]

    fig, axes = plt.subplots(
        3, 1,
        figsize=(9, 10),
        constrained_layout=True
    )

    # Original image
    axes[0].imshow(image)

    axes[0].set_title(
        "Original rectified rope image"
    )

    # Ground truth
    axes[1].imshow(image)

    if mask.any():

        axes[1].contour(
            mask,
            levels=[0.5],
            colors="red",
            linewidths=1.5
        )

    axes[1].set_title(
        "Ground-truth defect annotation"
    )

    # Dense anomaly heatmap
    axes[2].imshow(image)

    overlay = axes[2].imshow(
        np.ma.masked_invalid(heatmap),
        cmap="inferno",
        norm=norm,
        alpha=0.65
    )

    if mask.any():

        axes[2].contour(
            mask,
            levels=[0.5],
            colors="cyan",
            linewidths=1.5
        )

    axes[2].set_title(
        f"Dense VAE anomaly heatmap | "
        f"Coverage: {result['coverage']:.1f}%"
    )

    for ax in axes:
        ax.axis("off")

    # Shared colour bar keeps all images aligned
    fig.colorbar(
        overlay,
        ax=axes.tolist(),
        label="L1 reconstruction error",
        shrink=0.8
    )

    fig.suptitle(source, fontsize=15)

    filename = Path(source).stem

    fig.savefig(
        output / f"{filename}_dense_heatmap.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    # Save numerical heatmap for further analysis
    np.save(
        output / f"{filename}_scores.npy",
        heatmap
    )

    summary.append({
        "source_image": source,
        "windows": result["n_patches"],
        "coverage": result["coverage"],
        "mean_score": np.nanmean(heatmap),
        "max_score": np.nanmax(heatmap)
    })


# =====================================
# 9. Save summary
# =====================================

pd.DataFrame(summary).to_csv(
    output / "heatmap_summary.csv",
    index=False
)

print("\nDense heatmap generation complete!")
