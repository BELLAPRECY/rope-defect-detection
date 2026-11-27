
import torch
import torch.nn as nn


class Encoder(nn.Module):

    def __init__(self, latent_dim=32):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, 4, 2, 1),
            nn.ReLU(),

            nn.Conv2d(16, 32, 4, 2, 1),
            nn.ReLU(),

            nn.Conv2d(32, 64, 4, 2, 1),
            nn.ReLU(),

            nn.Conv2d(64, 128, 4, 2, 1),
            nn.ReLU()
        )

        self.fc_mu = nn.Linear(4096, latent_dim)
        self.fc_logvar = nn.Linear(4096, latent_dim)

    def forward(self, x):
        h = self.conv(x)
        h = torch.flatten(h, start_dim=1)

        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)

        return mu, logvar


def reparameterize(mu, logvar):
    std = torch.exp(0.5 * logvar)
    eps = torch.randn_like(std)
    z = mu + eps * std

    return z


class VAE(nn.Module):

    def __init__(self, latent_dim=32):
        super().__init__()

        self.encoder = Encoder(latent_dim)
        self.decoder = Decoder(latent_dim)

    def forward(self, x):

        mu, logvar = self.encoder(x)

        z = reparameterize(mu, logvar)

        reconstruction = self.decoder(z)

        return reconstruction, mu, logvar

class Decoder(nn.Module):

    def __init__(self, latent_dim=32):
        super().__init__()

        self.fc = nn.Linear(latent_dim, 4096)

        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.ReLU(),

            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.ReLU(),

            nn.ConvTranspose2d(32, 16, 4, 2, 1),
            nn.ReLU(),

            nn.ConvTranspose2d(16, 3, 4, 2, 1),
            nn.Sigmoid()
        )

    def forward(self, z):
        h = self.fc(z)
        h = h.reshape(-1, 128, 4, 8)

        reconstruction = self.deconv(h)

        return reconstruction


if __name__ == "__main__":

    model = VAE(latent_dim=32)

    x = torch.rand(32, 3, 64, 128)

    reconstruction, mu, logvar = model(x)

    print("Input shape:", x.shape)
    print("Reconstruction shape:", reconstruction.shape)
    print("Mean shape:", mu.shape)
    print("Log variance shape:", logvar.shape)

    print("Minimum output:", reconstruction.min().item())
    print("Maximum output:", reconstruction.max().item())

    assert reconstruction.shape == x.shape

    

