
import torch
import torch.nn as nn
import torch.nn.functional as F
from rope_vae.model import VAE

def vae_loss(reconstruction, x, mu, logvar):

    # Reconstruction loss
    recon_loss = F.mse_loss(
        reconstruction,
        x,
        reduction="sum"
    ) / x.size(0)

    # KL divergence
    kl_loss = -0.5 * torch.sum(
        1 + logvar - mu.pow(2) - logvar.exp()
    ) 

    # Average losses over the batch
    batch_size = x.size(0)

    recon_loss = recon_loss / batch_size
    kl_loss = kl_loss / batch_size

    # Negative ELBO
    total_loss = recon_loss + 0.5 * kl_loss

    return total_loss, recon_loss, kl_loss

if __name__ == "__main__":

    from model import VAE

    model = VAE(latent_dim=64)

    x = torch.rand(32, 3, 64, 128)

    reconstruction, mu, logvar = model(x)

    loss, recon_loss, kl_loss = vae_loss(
        reconstruction,
        x,
        mu,
        logvar
    )

    print("Total loss:", loss.item())
    print("Reconstruction loss:", recon_loss.item())
    print("KL divergence:", kl_loss.item())

    # Check that the losses are finite
    assert torch.isfinite(loss)
    assert kl_loss.item() >= -1e-6

    # Test gradient calculation
    loss.backward()

    print("Backward pass successful!")
    print("VAE loss test passed!")
