import torch
import matplotlib.pyplot as plt
torch.manual_seed(42)
from torch.utils.data import DataLoader

from .dataset import RopeDataset
from .model import VAE


# Load trained model
model = VAE(latent_dim=64)
model.load_state_dict(torch.load("checkpoints/best_vae.pt"))
model.eval()

# Load validation images
dataset = RopeDataset("data/val")
loader = DataLoader(dataset, batch_size=8, shuffle=True)

images, labels = next(iter(loader))

# Reconstruct images
with torch.no_grad():
    mu, logvar = model.encoder(images)
    reconstructed = model.decoder(mu)

# Display images
fig, ax = plt.subplots(2, 8, figsize=(16, 4))

for i in range(8):
    ax[0, i].imshow(images[i].permute(1, 2, 0))
    ax[1, i].imshow(reconstructed[i].permute(1, 2, 0))

    ax[0, i].axis("off")
    ax[1, i].axis("off")

plt.suptitle("Original vs Reconstructed Patches")
plt.tight_layout()
plt.savefig("results/reconstructions.png")
plt.show()