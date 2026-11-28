
import torch
import time
import pandas as pd
from pathlib import Path
from torch.utils.data import DataLoader

from .dataset import RopeDataset
from .model import VAE
from .loss import vae_loss

torch.manual_seed(42)

# Load datasets
train = RopeDataset("data/train")
val = RopeDataset("data/val")

# Use only normal patches for validation loss
val.labels = val.labels[val.labels["label"] == 0].reset_index(drop=True)

train_loader = DataLoader(train, batch_size=64, shuffle=True)
val_loader = DataLoader(val, batch_size=64, shuffle=False)

# Model and optimizer
model = VAE(latent_dim=64)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Training and validation function
def run_epoch(loader, training):
    model.train(training)
    totals = torch.zeros(3)

    with torch.set_grad_enabled(training):
        for images, labels in loader:
            reconstruction, mu, logvar = model(images)
            loss, recon, kl = vae_loss(
                reconstruction, images, mu, logvar
            )

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            totals += torch.tensor([
                loss.item(), recon.item(), kl.item()
            ]) * images.size(0)

    return (totals / len(loader.dataset)).tolist()


# Output folders
Path("checkpoints").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)

epochs = 25
history = []
best_loss = float("inf")
start = time.perf_counter()

for epoch in range(1, epochs + 1):

    train_losses = run_epoch(train_loader, True)
    val_losses = run_epoch(val_loader, False)

    print(f"\nEpoch {epoch}/{epochs}")
    print("Train (Total, Recon, KL):", train_losses)
    print("Val   (Total, Recon, KL):", val_losses)

    history.append([epoch] + train_losses + val_losses)

    if val_losses[0] < best_loss:
        best_loss = val_losses[0]
        torch.save(model.state_dict(), "checkpoints/best_vae.pt")

    pd.DataFrame(history, columns=[
        "epoch", "train_loss", "train_recon", "train_kl",
        "val_loss", "val_recon", "val_kl"
    ]).to_csv("results/training_history.csv", index=False)

elapsed = time.perf_counter() - start
print(f"\nTraining time: {elapsed / 60:.2f} minutes")

Path("results/training_time.txt").write_text(
    f"{elapsed:.2f} seconds"
)
