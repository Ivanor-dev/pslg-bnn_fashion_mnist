"""Hiperparâmetros e caminhos, reunidos em dataclasses."""
import os
from dataclasses import dataclass
from typing import Optional, Tuple

from ._env import NUM_THREADS


@dataclass
class ModelConfig:
    # Ponto de equilíbrio: w_dim=96, hidden_dim=192
    z_dim: int = 16
    w_dim: int = 96
    num_frequencies: int = 4
    hidden_dim: int = 192


@dataclass
class TrainConfig:
    # Imagem
    resolution: int = 32
    channels: int = 1

    # Treino
    epochs: int = 50
    batch_size: int = 64
    seed: int = 42
    num_threads: int = NUM_THREADS
    lr_g: float = 1e-3
    lr_d: float = 1e-4
    betas: Tuple[float, float] = (0.5, 0.999)

    # Estabilização da GAN
    label_real: float = 0.9          # label smoothing
    label_fake: float = 0.1
    feature_match_weight: float = 15.0
    instance_noise_initial_std: float = 0.1
    instance_noise_decay_steps: int = 5000
    d_update_every: int = 2
    fourier_anneal_epochs: int = 15

    # Dados
    data_root: str = "./data"
    preload_batch_size: int = 256
    preload_workers: Optional[int] = None

    # Saídas
    checkpoint_dir: str = "checkpoints_fashion_bnn_v2"
    save_every_steps: int = 500
    keep_epoch_snapshots: bool = True
    previews_dir: str = "previews_fashion"
    history_path: str = "training_history_fashion.csv"
    export_path: str = "pslg_bnn_fashion_packed.h"

    @property
    def checkpoint_latest(self) -> str:
        return os.path.join(self.checkpoint_dir, "latest.pt")