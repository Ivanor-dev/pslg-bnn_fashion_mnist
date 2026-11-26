"""Ponto de entrada: treina o PSLG-BNN no Fashion-MNIST e exporta o header C.

Uso:
    python train.py

Hiperparâmetros e caminhos ficam em pslg_bnn/config.py.
"""
from pslg_bnn.config import ModelConfig, TrainConfig
from pslg_bnn.data import build_dataloader, build_transform, preload_dataset_to_ram
from pslg_bnn.export import export_bnn_to_c
from pslg_bnn.runtime import pick_device, setup_runtime
from pslg_bnn.trainer import Trainer


def main():
    cfg = TrainConfig()
    model_cfg = ModelConfig()

    setup_runtime(cfg.seed, cfg.num_threads)
    device = pick_device()

    dataset = preload_dataset_to_ram(
        build_transform(cfg.resolution),
        preload_batch_size=cfg.preload_batch_size,
        preload_workers=cfg.preload_workers,
        root=cfg.data_root,
    )
    dataloader = build_dataloader(dataset, cfg.batch_size, device)

    trainer = Trainer(cfg, model_cfg, device)
    trainer.fit(dataloader)

    export_bnn_to_c(trainer.G, cfg.export_path)


if __name__ == "__main__":
    main()