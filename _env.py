"""Configuração de threads (MKL/OpenMP). Não importa torch.

Precisa ser executado ANTES do primeiro `import torch`; por isso é importado
logo na primeira linha de `pslg_bnn/__init__.py`.
"""
import os

NUM_THREADS = 8

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_var] = str(NUM_THREADS)