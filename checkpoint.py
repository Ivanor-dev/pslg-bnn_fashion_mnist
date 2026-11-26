"""Checkpoints: estado completo (resume) e snapshot só do gerador (deploy)."""
import os

import torch


def save_checkpoint(path, epoch, batch_idx, global_step, G, D, opt_G, opt_D):
    """Estado completo (~8 MB), usado só para retomar o treino (latest.pt)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ckpt = {
        'epoch': epoch,
        'batch_idx': batch_idx,
        'global_step': global_step,
        'G_state': G.state_dict(),
        'D_state': D.state_dict(),
        'opt_G_state': opt_G.state_dict(),
        'opt_D_state': opt_D.state_dict(),
        'rng_state': torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        ckpt['cuda_rng_state'] = torch.cuda.get_rng_state_all()
    tmp_path = path + '.tmp'
    torch.save(ckpt, tmp_path)
    os.replace(tmp_path, path)


def load_checkpoint(path, G, D, opt_G, opt_D, device):
    ckpt = torch.load(path, map_location=device)
    G.load_state_dict(ckpt['G_state'])
    D.load_state_dict(ckpt['D_state'])
    opt_G.load_state_dict(ckpt['opt_G_state'])
    opt_D.load_state_dict(ckpt['opt_D_state'])
    torch.set_rng_state(ckpt['rng_state'])
    if 'cuda_rng_state' in ckpt and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(ckpt['cuda_rng_state'])
    return ckpt['epoch'], ckpt['batch_idx'], ckpt['global_step']


def save_deploy_snapshot(G, checkpoint_dir, epoch, loss_G_value):
    """Snapshot de época só com os pesos do gerador (~530 KB)."""
    name = f"epoch_{epoch:03d}_DEPLOY_lossG_{loss_G_value:.2f}.pt"
    path = os.path.join(checkpoint_dir, name)
    torch.save(G.state_dict(), path)
    return path