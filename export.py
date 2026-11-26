"""Exportação do gerador para um header C (pesos binários empacotados)."""
import numpy as np

BINARY_LAYERS = ('layer2.weight', 'layer3.weight')


def _is_binary_layer(name):
    return any(key in name for key in BINARY_LAYERS)


def _pack_bits_u32(flattened):
    """Pesos (>= 0 vira 1) -> bits -> uint32, com padding até múltiplo de 32.

    np.packbits empacota do bit mais significativo para o menos significativo;
    o `pack_array` do firmware depende dessa ordem.
    """
    binary_array = np.where(flattened >= 0, 1, 0).astype(np.uint8)

    pad_len = (32 - (len(binary_array) % 32)) % 32
    if pad_len > 0:
        binary_array = np.pad(binary_array, (0, pad_len), 'constant', constant_values=0)

    packed_8 = np.packbits(binary_array)
    return packed_8.view(np.uint32)


def _write_array(f, ctype, c_name, values, fmt):
    """Escreve `const <ctype> nome[N] = { ... };` com 8 valores por linha."""
    n = len(values)
    f.write(f"const {ctype} {c_name}[{n}] = {{\n    ")
    for i, val in enumerate(values):
        f.write(fmt(val))
        if i < n - 1:
            f.write(", ")
        if (i + 1) % 8 == 0 and i < n - 1:
            f.write("\n    ")
    f.write("\n};\n\n")


def export_bnn_to_c(model, filename="pslg_bnn_packed.h"):
    print(f"\n[EXPORT] Empacotando pesos e gerando {filename}...")
    with open(filename, "w") as f:
        f.write("#pragma once\n#include <stdint.h>\n\n")
        f.write("// Pesos BNN compactados (32 pesos por uint32_t)\n")

        for name, tensor in model.state_dict().items():
            flattened = tensor.detach().cpu().numpy().flatten()
            c_name = name.replace('.', '_')

            if _is_binary_layer(name):
                _write_array(f, "uint32_t", c_name, _pack_bits_u32(flattened),
                             lambda v: f"0x{v:08X}")
            else:
                _write_array(f, "float", c_name, flattened,
                             lambda v: f"{v:.6f}f")

    print("[EXPORT] Exportação e empacotamento concluídos com sucesso.")