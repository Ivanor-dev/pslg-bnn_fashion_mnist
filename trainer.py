"""Loop de treinamento da GAN (classe Trainer)."""
import itertools
import os

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.utils as vutils
from tqdm import tqdm

from .checkpoint import load_checkpoint, save_checkpoint, save_deploy_snapshot
from .config import ModelConfig, TrainConfig
from .data import random_hflip_batch
from .discriminator import Discriminator
from .generator import PSLG_Generator, get_grid_coords
from .history import append_history, init_history
from .losses import add_instance_noise, feature_matching_loss, instance_noise_std


class Trainer:
    def __init__(self, cfg: TrainConfig, model_cfg: ModelConfig, device):
        self.cfg = cfg
        self.device = device

        self.G = PSLG_Generator(
            z_dim=model_cfg.z_dim, w_dim=model_cfg.w_dim,
            num_frequencies=model_cfg.num_frequencies, hidden_dim=model_cfg.hidden_dim,
        ).to(device)
        self.D = Discriminator().to(device)
        self.z_dim = model_cfg.z_dim

        self.opt_G = optim.Adam(self.G.parameters(), lr=cfg.lr_g, betas=cfg.betas)
        self.opt_D = optim.Adam(self.D.parameters(), lr=cfg.lr_d, betas=cfg.betas)
        self.criterion = nn.BCEWithLogitsLoss()

        base_coords = get_grid_coords(cfg.resolution).to(device)
        fourier = self.G.cdc.generate_fourier_features(base_coords)
        self.fourier_cache_base = fourier.unsqueeze(0).expand(cfg.batch_size, -1, -1).to(device)

        self.start_epoch, self.start_batch_idx, self.global_step = 0, 0, 0
        self.epoch, self.batch_idx = 0, 0

    # ---------- checkpoint ----------

    def _save(self, path, epoch, batch_idx):
        save_checkpoint(path, epoch, batch_idx, self.global_step,
                        self.G, self.D, self.opt_G, self.opt_D)

    def maybe_resume(self):
        path = self.cfg.checkpoint_latest
        if not os.path.exists(path):
            return False
        try:
            self.start_epoch, self.start_batch_idx, self.global_step = load_checkpoint(
                path, self.G, self.D, self.opt_G, self.opt_D, self.device)
        except RuntimeError:
            print(f"\n[ERRO] Falha ao carregar {path}\n")
            raise SystemExit(1)
        print(f"[CHECKPOINT] Retomando Fashion-BNN de: época {self.start_epoch + 1}, "
              f"batch {self.start_batch_idx}")
        return True

    # ---------- passos de treino ----------

    def _fourier_cache_for_epoch(self, epoch):
        cfg = self.cfg
        alpha = min(1.0, epoch / cfg.fourier_anneal_epochs) if cfg.fourier_anneal_epochs > 0 else 1.0
        band_weights = self.G.cdc.fourier_band_weights(alpha, self.device)
        if epoch == self.start_epoch or epoch % 5 == 0:
            print(f"[FOURIER] Época {epoch+1}: alpha={alpha:.3f}")
        return self.fourier_cache_base * band_weights

    def _train_step(self, real_imgs, fourier_cache):
        cfg = self.cfg
        real_imgs = real_imgs.to(self.device).float()
        real_imgs = random_hflip_batch(real_imgs)
        bs = real_imgs.size(0)

        real_labels = torch.ones(bs, 1).to(self.device) * cfg.label_real
        fake_labels = torch.ones(bs, 1).to(self.device) * cfg.label_fake

        sigma = instance_noise_std(self.global_step, cfg.instance_noise_initial_std,
                                   cfg.instance_noise_decay_steps)

        z = torch.randn(bs, self.z_dim).to(self.device)
        fake_pixels = self.G(z, fourier_cache[:bs])
        fake_imgs = fake_pixels.view(bs, cfg.resolution, cfg.resolution,
                                     cfg.channels).permute(0, 3, 1, 2)

        real_noisy = add_instance_noise(real_imgs, sigma)
        fake_noisy_detached = add_instance_noise(fake_imgs.detach(), sigma)
        combined_imgs = torch.cat([real_noisy, fake_noisy_detached], dim=0)
        combined_labels = torch.cat([real_labels, fake_labels], dim=0)

        # 1. Discriminador
        if self.global_step % cfg.d_update_every == 0:
            self.opt_D.zero_grad()
            out_combined = self.D(combined_imgs)
            loss_D = self.criterion(out_combined, combined_labels)
            loss_D.backward()
            self.opt_D.step()
            loss_D_value = loss_D.item()
        else:
            with torch.no_grad():
                out_combined = self.D(combined_imgs)
                loss_D_value = self.criterion(out_combined, combined_labels).item()

        # 2. Gerador
        self.opt_G.zero_grad()
        fake_noisy = add_instance_noise(fake_imgs, sigma)
        out_fake_for_G = self.D(fake_noisy)

        loss_adv = self.criterion(out_fake_for_G, real_labels)
        loss_fm = feature_matching_loss(self.D, real_noisy, fake_noisy)
        loss_G = loss_adv + cfg.feature_match_weight * loss_fm

        loss_G.backward()
        self.opt_G.step()

        # Pesos latentes das camadas binárias ficam em [-1, 1] (par do STE)
        for module in (self.G.cdc.layer2, self.G.cdc.layer3):
            module.weight.data.clamp_(-1.0, 1.0)

        self.global_step += 1
        return loss_D_value, loss_adv, loss_fm, loss_G

    def _train_epoch(self, epoch, dataloader, fourier_cache):
        cfg = self.cfg
        epoch_start_batch = self.start_batch_idx if epoch == self.start_epoch else 0

        loader_iter = enumerate(dataloader)
        if epoch_start_batch > 0:
            loader_iter = itertools.islice(loader_iter, epoch_start_batch, None)

        pbar = tqdm(total=len(dataloader), initial=epoch_start_batch,
                    desc=f"Epoch [{epoch+1:03d}/{cfg.epochs}]", dynamic_ncols=True)

        loss_G = None
        for batch_idx, (real_imgs, _) in loader_iter:
            self.batch_idx = batch_idx
            loss_D_value, loss_adv, loss_fm, loss_G = self._train_step(real_imgs, fourier_cache)

            pbar.set_postfix({'D': f"{loss_D_value:.4f}", 'G_adv': f"{loss_adv.item():.4f}",
                              'G_fm': f"{loss_fm.item():.4f}"})
            pbar.update(1)

            append_history(cfg.history_path, [epoch + 1, batch_idx, self.global_step,
                                              loss_D_value, loss_adv.item(), loss_fm.item()])

            if self.global_step % cfg.save_every_steps == 0:
                self._save(cfg.checkpoint_latest, epoch, batch_idx + 1)

        pbar.close()
        return loss_G

    def _save_preview(self, epoch, fourier_cache):
        cfg = self.cfg
        with torch.no_grad():
            bs = cfg.batch_size
            sample_z = torch.randn(bs, self.z_dim).to(self.device)
            sample_pixels = self.G(sample_z, fourier_cache[:bs])
            sample_imgs = torch.sigmoid(
                sample_pixels.view(bs, cfg.resolution, cfg.resolution,
                                   cfg.channels).permute(0, 3, 1, 2))
            vutils.save_image(
                sample_imgs,
                os.path.join(cfg.previews_dir, f"bnn_fashion_epoch_{epoch+1:03d}.png"),
                normalize=True)

    # ---------- orquestração ----------

    def fit(self, dataloader):
        cfg = self.cfg
        os.makedirs(cfg.previews_dir, exist_ok=True)

        resumed = self.maybe_resume()
        init_history(cfg.history_path, resumed)

        print("\n[TRAIN] Iniciando Treinamento BNN GAN Otimizado (Fashion-MNIST)...")

        self.epoch = self.start_epoch
        self.batch_idx = self.start_batch_idx
        try:
            for epoch in range(self.start_epoch, cfg.epochs):
                self.epoch = epoch
                fourier_cache = self._fourier_cache_for_epoch(epoch)

                loss_G = self._train_epoch(epoch, dataloader, fourier_cache)

                self._save_preview(epoch, fourier_cache)

                # Checkpoint de resume e snapshot de deploy (só o gerador)
                self._save(cfg.checkpoint_latest, epoch + 1, 0)
                if cfg.keep_epoch_snapshots:
                    save_deploy_snapshot(self.G, cfg.checkpoint_dir, epoch + 1, loss_G.item())
                    print(f"[*] Snapshot da Época {epoch+1} otimizado e guardado (~530 KB).")

        except KeyboardInterrupt:
            print("\n[INTERROMPIDO] A guardar checkpoint Fashion-MNIST...")
            self._save(cfg.checkpoint_latest, self.epoch, self.batch_idx)
            raise SystemExit(0)