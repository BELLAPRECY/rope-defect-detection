import torch
import torch.nn as nn

#configure-----------------
PATCH_SIZE = 32
CHANNELS = 3
LATENT_DIM = 32
BATCH_SIZE = 32

class Encoder(nn.Module):

    def __init__(self, latent_dim=LATENT_DIM):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(CHANNELS, 16, 4, 2, 1),
            nn.ReLU(),

            nn.Conv2d(16, 32, 4, 2, 1),
            nn.ReLU(),

            nn.Conv2d(32, 64, 4, 2, 1),
            nn.ReLU(),

            nn.Conv2d(64, 128, 4, 2, 1),
            nn.ReLU(),
        )

        # Fixed: 128 channels * 4 height * 8 width = 4096
        # Input 64x128 -> 32x64 -> 16x32 -> 8x16 -> 4x8
        self.fc_mu = nn.Linear(128*4*8, latent_dim)
        self.fc_logvar = nn.Linear(128*4*8, latent_dim)

    def forward(self, x):
        h = self.conv(x)
        h = torch.flatten(h, start_dim=1)

        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)

        return mu, logvar

class VAE(nn.Module):

    def __init__(self, latent_dim=LATENT_DIM):
        super().__init__()

        self.encoder = Encoder(latent_dim)
        self.decoder = Decoder(latent_dim)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std
        return z 

    def forward(self, x):

        mu, logvar = self.encoder(x)

        z = self.reparameterize(mu, logvar)

        reconstruction = self.decoder(z)

        return reconstruction, mu, logvar

class Decoder(nn.Module):

    def __init__(self, latent_dim=LATENT_DIM):
        super().__init__()

        # Fixed: must match view below: 128*4*8 = 4096
        self.fc_decode = nn.Linear(latent_dim, 128*4*8)

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.ReLU(),

            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.ReLU(),

            nn.ConvTranspose2d(32, 16, 4, 2, 1),
            nn.ReLU(),

            nn.ConvTranspose2d(16, CHANNELS, 4, 2, 1),
            nn.Sigmoid()
        )

    def forward(self, z):
        h = self.fc_decode(z)
        # Fixed: must match fc_decode output: 128, 4, 8
        h = h.view(-1, 128, 4, 8)
        reconstruction = self.decoder(h)
        return reconstruction

if __name__ == "__main__":

    model = VAE(latent_dim=LATENT_DIM)

    x = torch.rand(32, 3, 64, 128)

    reconstruction, mu, logvar = model(x)

    print("Input shape:", x.shape)
    print("Reconstruction shape:", reconstruction.shape)
    print("Mean shape:", mu.shape)
    print("Log variance shape:", logvar.shape)

    print("Minimum output:", reconstruction.min().item())
    print("Maximum output:", reconstruction.max().item())

    assert reconstruction.shape == x.shape
    

