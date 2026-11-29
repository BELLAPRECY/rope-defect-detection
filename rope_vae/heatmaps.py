
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image
from matplotlib.colors import Normalize


# Paths
root = Path("data/test_full_images")
output = Path("results/heatmaps")
output.mkdir(parents=True, exist_ok=True)

PATCH_WIDTH = 128
PATCH_HEIGHT = 64


# Load metadata and existing anomaly scores
full_images = pd.read_csv(root / "labels.csv")

scores = pd.read_csv("results/test_scores.csv")


# Select four damaged and two healthy images
damaged = full_images[
    full_images["has_defect"] == 1
].sample(4, random_state=42)

healthy = full_images[
    full_images["has_defect"] == 0
].sample(2, random_state=42)

selected = pd.concat([damaged, healthy])


# Consistent colour scale across all images
norm = Normalize(
    vmin=scores["vae_score"].min(),
    vmax=scores["vae_score"].max()
)


for _, row in selected.iterrows():

    source = row["source_image"]

    print(f"Processing {source}...")

    # Load full rope image
    image = np.array(
        Image.open(root / row["file"]).convert("RGB")
    )

    height, width = image.shape[:2]

    # Load ground-truth defect mask
    mask = np.array(
        Image.open(root / row["mask"]).convert("L")
    ) > 0

    if mask.shape != (height, width):
        raise ValueError(f"Mask size mismatch: {source}")

    # Find corresponding test patches
    patches = scores[
        scores["source_image"] == source
    ]

    if patches.empty:
        print("No corresponding patches. Skipping.")
        continue

    # Accumulate overlapping patch scores
    score_map = np.zeros(
        (height, width), dtype=np.float32
    )

    count_map = np.zeros(
        (height, width), dtype=np.float32
    )

    for _, patch in patches.iterrows():

        x = int(patch["x"])
        y = int(patch["y"])

        x_end = x + PATCH_WIDTH
        y_end = y + PATCH_HEIGHT

        if (
            x < 0 or y < 0
            or x_end > width
            or y_end > height
        ):
            raise ValueError(
                f"Patch outside image: {source}, {x}, {y}"
            )

        score_map[y:y_end, x:x_end] += patch["vae_score"]

        count_map[y:y_end, x:x_end] += 1


    # Calculate average anomaly score
    covered = count_map > 0

    heatmap = np.full(
        (height, width), np.nan, dtype=np.float32
    )

    heatmap[covered] = (
        score_map[covered] / count_map[covered]
    )

    coverage = covered.mean() * 100

    # Create visualisation
    fig, axes = plt.subplots(
        3, 1, figsize=(10, 8),
        constrained_layout=True
    )

    # Original image
    axes[0].imshow(image)
    axes[0].set_title("Original rectified rope image")

    # Ground-truth annotation
    axes[1].imshow(image)

    if mask.any():
        axes[1].contour(
            mask,
            levels=[0.5],
            colors="red",
            linewidths=1.5
        )

    axes[1].set_title("Ground-truth defect annotation")

    # Anomaly heatmap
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
        f"VAE anomaly heatmap | Coverage: {coverage:.1f}%"
    )

    for ax in axes:
        ax.axis("off")

    fig.colorbar(
        overlay,
        ax=axes[2],
        label="L1 reconstruction error"
    )

    fig.suptitle(source)

    filename = Path(source).stem

    fig.savefig(
        output / f"{filename}_heatmap.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Patches: {len(patches)}")
    print(f"Image coverage: {coverage:.1f}%")


print("\nHeatmap generation complete!")
