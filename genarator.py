"""Gerador PSLG: LEM (z -> w) e CDC (coordenada + w -> pixel)."""
import math

import torch
import torch.nn as nn

from .bnn import BinarizedLinear, binarize


class LatentExpansionModule(nn.Module):
    def __init__(self, z_dim=16, w_dim=96):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim, 64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(64, w_dim),
            nn.Tanh(),  # amplitude pura (-1 a 1)
        )

    def forward(self, z):
        return self.net(z)


class BNN_CoordinateDecoderCore(nn.Module):
    def __init__(self, w_dim=96, num_frequencies=4, hidden_dim=192):
        super().__init__()
        self.num_freqs = num_frequencies
        fourier_dim = self.num_freqs * 4
        self.hidden_dim = hidden_dim

        self.layer1 = nn.Linear(w_dim + fourier_dim, hidden_dim, bias=True)
        self.bn1 = nn.BatchNorm1d(hidden_dim)

        self.layer2 = BinarizedLinear(hidden_dim + w_dim, hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim)

        self.layer3 = BinarizedLinear(hidden_dim + w_dim, hidden_dim)
        self.bn3 = nn.BatchNorm1d(hidden_dim)

        self.layer_out = nn.Linear(hidden_dim, 1)

    def generate_fourier_features(self, coords):
        freqs = 2 ** torch.arange(self.num_freqs, dtype=torch.float32, device=coords.device) * math.pi
        x = coords[..., 0:1]
        y = coords[..., 1:2]

        features = []
        for freq in freqs:
            features.append(torch.sin(x * freq))
            features.append(torch.cos(x * freq))
            features.append(torch.sin(y * freq))
            features.append(torch.cos(y * freq))
        return torch.cat(features, dim=-1)

    def fourier_band_weights(self, alpha, device):
        weights = []
        for k in range(self.num_freqs):
            band_progress = alpha * self.num_freqs - k
            band_progress = min(max(band_progress, 0.0), 1.0)
            band_weight = 0.5 * (1 - math.cos(math.pi * band_progress))
            weights.extend([band_weight] * 4)
        return torch.tensor(weights, dtype=torch.float32, device=device)

    def forward(self, fourier_feats, w):
        batch_size, num_pixels, _ = fourier_feats.shape

        w_expanded = w.unsqueeze(1).expand(-1, num_pixels, -1).reshape(-1, w.shape[-1])
        f_feats = fourier_feats.reshape(-1, fourier_feats.shape[-1])

        x = torch.cat([f_feats, w_expanded], dim=-1)
        x = self.layer1(x)
        x = self.bn1(x)
        x = binarize(x)

        x = torch.cat([x, w_expanded], dim=-1)
        x = self.layer2(x)
        x = self.bn2(x)
        x = binarize(x)

        x = torch.cat([x, w_expanded], dim=-1)
        x = self.layer3(x)
        x = self.bn3(x)
        x = binarize(x)

        x = self.layer_out(x)
        return x.view(batch_size, num_pixels, 1)


class PSLG_Generator(nn.Module):
    def __init__(self, z_dim=16, w_dim=96, num_frequencies=4, hidden_dim=192):
        super().__init__()
        self.lem = LatentExpansionModule(z_dim, w_dim)
        self.cdc = BNN_CoordinateDecoderCore(w_dim, num_frequencies, hidden_dim)

    def forward(self, z, fourier_feats):
        w = self.lem(z)
        pixels = self.cdc(fourier_feats, w)
        return pixels


def get_grid_coords(resolution):
    """Grade (resolution*resolution, 2) com coordenadas (x, y) em [-1, 1]."""
    x = torch.linspace(-1, 1, steps=resolution)
    y = torch.linspace(-1, 1, steps=resolution)
    grid_y, grid_x = torch.meshgrid(y, x, indexing='ij')
    coords = torch.stack([grid_x, grid_y], dim=-1)
    return coords.reshape(-1, 2)