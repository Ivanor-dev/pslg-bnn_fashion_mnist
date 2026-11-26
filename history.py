"""Log de perdas em CSV."""
import csv
import os

HEADER = ["epoch", "batch", "global_step", "loss_D", "loss_adv", "loss_fm"]


def init_history(path, resumed):
    if not resumed or not os.path.exists(path):
        with open(path, "w", newline="") as hf:
            csv.writer(hf).writerow(HEADER)


def append_history(path, row):
    with open(path, "a", newline="") as hf:
        csv.writer(hf).writerow(row)