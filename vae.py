import torch
import torch.nn as nn

class Encoder(nn.Module):
    def __init__(self, z_dim=2):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(1, 32, 3, 2, 1), nn.ReLU(True),   # 128 -> 64
            nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(True),  # 64 -> 32
            nn.Conv2d(64,128, 3, 2, 1), nn.ReLU(True),  # 32 -> 16
            nn.Conv2d(128,256,3, 2, 1), nn.ReLU(True),  # 16 -> 8
        )
        self.mu     = nn.Linear(256*8*8, z_dim)
        self.logvar = nn.Linear(256*8*8, z_dim)

    def forward(self, x):
        h = self.body(x).flatten(1)
        return self.mu(h), self.logvar(h)

class Decoder(nn.Module):
    def __init__(self, z_dim=2):
        super().__init__()
        self.fc = nn.Linear(z_dim, 256*8*8)
        self.body = nn.Sequential(
            nn.ConvTranspose2d(256,128,4,2,1), nn.ReLU(True),  # 8 -> 16
            nn.ConvTranspose2d(128,64, 4,2,1), nn.ReLU(True),  # 16 -> 32
            nn.ConvTranspose2d(64, 32, 4,2,1), nn.ReLU(True),  # 32 -> 64
            nn.ConvTranspose2d(32, 16, 4,2,1), nn.ReLU(True),  # 64 -> 128
            nn.Conv2d(16,1,3,1,1), nn.Sigmoid()
        )

    def forward(self, z):
        h = self.fc(z).view(-1,256,8,8)
        return self.body(h)

class VAE(nn.Module):
    def __init__(self, z_dim=2):
        super().__init__()
        self.enc, self.dec = Encoder(z_dim), Decoder(z_dim)

    def reparam(self, mu, logvar):
        std = (0.5*logvar).exp()
        eps = torch.randn_like(std)
        return mu + eps*std

    def forward(self, x):
        mu, logvar = self.enc(x)
        z = self.reparam(mu, logvar)
        xhat = self.dec(z)
        return xhat, mu, logvar