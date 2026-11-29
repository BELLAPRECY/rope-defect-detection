
import torch
import matplotlib.pyplot as plt
from pathlib import Path
from .model import VAE

# Reproducibility
torch.manual_seed(42)

# Model settings
latent_dim = 32
num_samples = 16

# Load trained model
model = VAE(latent_dim=latent_dim)

model.load_state_dict(
    torch.load(
        "checkpoints/best_vae.pt",
        map_location="cpu"
    )
)

model.eval()

# Sample from the standard normal prior
with torch.no_grad():

    z = torch.randn(num_samples, latent_dim)

    samples = model.decoder(z)

# Display generated patches
fig, axes = plt.subplots(4, 4, figsize=(12, 7))

for i, ax in enumerate(axes.flat):

    image = samples[i].permute(1, 2, 0)

    ax.imshow(image)
    ax.set_title(f"Sample {i + 1}")
    ax.axis("off")

plt.suptitle("VAE: Samples from the Prior")
plt.tight_layout()

# Save figure
Path("results").mkdir(exist_ok=True)

plt.savefig(
    "results/prior_samples.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
