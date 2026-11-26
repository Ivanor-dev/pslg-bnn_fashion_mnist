"""Discriminador convolucional com spectral norm e minibatch stddev."""
import torch
import torch.nn as nn
from torch.nn.utils.parametrizations import spectral_norm


class MinibatchStdDev(nn.Module):
    def __init__(self, eps=1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, x):
        std = x.std(dim=0, unbiased=False)
        mean_std = std.mean()
        feat = mean_std.expand(x.size(0), 1, x.size(2), x.size(3))
        return torch.cat([x, feat], dim=1)


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            spectral_norm(nn.Conv2d(1, 16, 4, 2, 1)),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout2d(0.3),

            spectral_norm(nn.Conv2d(16, 32, 4, 2, 1)),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout2d(0.3),

            spectral_norm(nn.Conv2d(32, 64, 4, 2, 1)),
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.minibatch_stddev = MinibatchStdDev()

        self.spatial_conv = nn.Sequential(
            spectral_norm(nn.Conv2d(65, 64, 3, 1, 1)),
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            spectral_norm(nn.Linear(64 * 4 * 4, 1)),
        )

    def forward(self, x):
        feats = self.features(x)
        feats = self.minibatch_stddev(feats)
        spatial_feats = self.spatial_conv(feats)
        return self.classifier(spatial_feats)

    def forward_features(self, x):
        return self.features(x)