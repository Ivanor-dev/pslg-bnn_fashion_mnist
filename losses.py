"""Termos de estabilização da GAN: instance noise e feature matching."""
import torch
import torch.nn.functional as F


def instance_noise_std(step, initial_std, decay_steps):
    if step >= decay_steps:
        return 0.0
    return initial_std * (1.0 - step / decay_steps)


def add_instance_noise(x, sigma):
    if sigma <= 0.0:
        return x
    return x + torch.randn_like(x) * sigma


def feature_matching_loss(D, real_imgs, fake_imgs):
    with torch.no_grad():
        real_feats_mean = D.forward_features(real_imgs).mean(dim=0)
    fake_feats_mean = D.forward_features(fake_imgs).mean(dim=0)
    return F.mse_loss(fake_feats_mean, real_feats_mean)