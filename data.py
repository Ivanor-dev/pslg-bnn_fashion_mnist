"""Fashion-MNIST: transformação, pré-carregamento em RAM e dataloader."""
import os
import time

import torch
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, TensorDataset

from ._env import NUM_THREADS


def build_transform(resolution):
    return transforms.Compose([
        transforms.Resize((resolution, resolution)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),  # pixels em [-1, 1]
    ])


def preload_dataset_to_ram(transform_pipeline, preload_batch_size=256,
                           preload_workers=None, root="./data"):
    print("[*] Verificando/Descarregando Fashion-MNIST...")
    full_dataset = datasets.FashionMNIST(root=root, train=True, download=True,
                                         transform=transform_pipeline)

    n_total = len(full_dataset)
    print(f"[*] Pré-carregando {n_total} imagens (Fashion-MNIST) para a RAM (paralelo, "
          f"{preload_workers or 'auto'} workers). Aguarde...")
    start_time = time.time()

    if preload_workers is None:
        cpu_count = os.cpu_count() or 1
        preload_workers = max(1, min(NUM_THREADS, cpu_count - 1))

    preload_loader = DataLoader(
        full_dataset, batch_size=preload_batch_size, shuffle=False,
        num_workers=preload_workers, pin_memory=False,
    )

    img_chunks = []
    label_chunks = []
    for imgs, labels in preload_loader:
        img_chunks.append(imgs.half())
        label_chunks.append(labels)

    ram_imgs = torch.cat(img_chunks, dim=0)
    ram_labels = torch.cat(label_chunks, dim=0)

    elapsed = time.time() - start_time
    ram_mb = ram_imgs.element_size() * ram_imgs.nelement() / (1024 ** 2)
    print(f"[*] Dataset carregado na RAM em {elapsed:.2f}s | "
          f"~{ram_mb:.1f} MB (float16) | {n_total} imagens")

    return TensorDataset(ram_imgs, ram_labels)


def build_dataloader(dataset, batch_size, device):
    return DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0,
                      drop_last=True, pin_memory=(device.type == "cuda"))


def random_hflip_batch(imgs):
    flip_mask = torch.rand(imgs.size(0), device=imgs.device) < 0.5
    if flip_mask.any():
        imgs = imgs.clone()
        imgs[flip_mask] = torch.flip(imgs[flip_mask], dims=[3])
    return imgs