"""Preparação do ambiente de execução (semente, threads, dispositivo)."""
import torch


def setup_runtime(seed, num_threads):
    torch.manual_seed(seed)
    torch.set_num_threads(num_threads)
    torch.set_num_interop_threads(1)


def pick_device():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[SETUP] Dispositivo: {device} | Threads: {torch.get_num_threads()}")
    if device.type != "cpu":
        torch.backends.cudnn.benchmark = True
    return device