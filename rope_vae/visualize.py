
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path

root = Path("data/val")
val = pd.read_csv(root / "labels.csv")

# Separate the three categories
healthy = val[
    (val["label"] == 0) & (val["group"] == "normal")
]

clean = val[
    (val["label"] == 0) & (val["group"] != "normal")
]

defect = val[val["label"] == 1]

print("Healthy patches:", len(healthy))
print("Clean patches:", len(clean))
print("Defect patches:", len(defect))

# Create the figure
fig, axes = plt.subplots(3, 5, figsize=(15, 7))

categories = [
    ("Healthy", healthy),
    ("Clean", clean),
    ("Defect", defect)
]

for i, (name, category) in enumerate(categories):
    samples = category.sample(5, random_state=42)

    for j, (_, row) in enumerate(samples.iterrows()):
        image = Image.open(root / row["file"])

        axes[i, j].imshow(image)

        # Outline the annotated defect in red
        if name == "Defect":
            mask = Image.open(root / row["mask"]).convert("L")
            mask = np.array(mask) > 0

            axes[i, j].contour(
                mask,
                levels=[0.5],
                colors="red",
                linewidths=1
            )

        axes[i, j].set_title(name)
        axes[i, j].axis("off")

plt.suptitle("Rope Dataset: Sample Patches")
plt.tight_layout()

# Save the figure
Path("results").mkdir(exist_ok=True)

plt.savefig(
    "results/sample_patches.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
