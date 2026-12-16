import argparse
import struct
import time
import zlib
from collections import deque

import matplotlib.pyplot as plt
import numpy as np
import serial

MAGIC = b"PSLG"
IMG_SIZE = 32
PAYLOAD_BYTES = IMG_SIZE * IMG_SIZE


def read_exact(ser: serial.Serial, n: int, timeout_s: float = 5.0) -> bytes:
    buf = bytearray()
    deadline = time.monotonic() + timeout_s
    while len(buf) < n:
        if time.monotonic() > deadline:
            raise TimeoutError(f"Timeout lendo {n} bytes (recebidos {len(buf)}).")
        chunk = ser.read(n - len(buf))
        if chunk:
            buf.extend(chunk)
    return bytes(buf)


def sync_magic(ser: serial.Serial, timeout_s: float = 5.0) -> None:
    window = bytearray()
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        b = ser.read(1)
        if not b:
            continue
        window.extend(b)
        if len(window) > 4:
            del window[0]
        if bytes(window) == MAGIC:
            return
    raise TimeoutError("Cabeçalho 'PSLG' não recebido do FTDI. Verifique TX/RX e porta COM.")


def request_frame(ser: serial.Serial, cmd: bytes = b"G"):
    ser.reset_input_buffer()
    ser.write(cmd)
    ser.flush()

    sync_magic(ser, timeout_s=5.0)
    meta = read_exact(ser, 12, timeout_s=3.0)
    frame_id, s1_us, s2_us = struct.unpack("<III", meta)

    payload = read_exact(ser, PAYLOAD_BYTES, timeout_s=3.0)
    (crc_rx,) = struct.unpack("<I", read_exact(ser, 4, timeout_s=3.0))

    crc_calc = zlib.crc32(payload) & 0xFFFFFFFF
    crc_ok = (crc_calc == crc_rx)
    img = np.frombuffer(payload, dtype=np.uint8).reshape(IMG_SIZE, IMG_SIZE)
    return frame_id, s1_us / 1000.0, s2_us / 1000.0, img, crc_ok


def main():
    parser = argparse.ArgumentParser(description="Visualizador ao vivo ESP32-S3 PSLG-INT8 via FTDI")
    parser.add_argument("--port", required=True, help="Porta serial do FTDI (ex: COM5 ou /dev/ttyUSB0)")
    parser.add_argument("--baud", type=int, default=460800, help="Baud rate (padrão: 460800)")
    parser.add_argument("--auto_ms", type=int, default=600, help="Intervalo do modo contínuo em ms (tecla A)")
    args = parser.parse_args()

    ser = serial.Serial(args.port, args.baud, timeout=0.1)
    time.sleep(0.2)
    print(f"[FTDI] Conectado em {args.port} @ {args.baud} bps")
    print("Controles: [ESPAÇO]=Próxima imagem | [A]=Auto-stream | [0/1/2]=Golden Test | [S]=Salvar PNG | [Q]=Sair")

    # Layout escuro pronto para gravação de vídeo
    plt.rcParams["toolbar"] = "None"
    fig = plt.figure(figsize=(11.5, 6.2), facecolor="#111318")
    try:
        fig.canvas.manager.set_window_title("ESP32-S3 PSLG-INT8 — Live Silicon Synthesis (FTDI)")
    except Exception:
        pass

    gs = fig.add_gridspec(3, 5, wspace=0.14, hspace=0.18, left=0.04, right=0.96, top=0.84, bottom=0.12)

    # Painel principal (esquerda, 3x2 colunas)
    ax_main = fig.add_subplot(gs[:, 0:2])
    ax_main.set_facecolor("#000000")
    ax_main.set_xticks([])
    ax_main.set_yticks([])
    for sp in ax_main.spines.values():
        sp.set_edgecolor("#38BDF8")
        sp.set_linewidth(2.0)
    im_main = ax_main.imshow(np.zeros((32, 32), dtype=np.uint8), cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    main_title = ax_main.set_title("Aguardando ESP32-S3...", color="#F8FAFC", fontsize=12, fontweight="bold", pad=10)

    # Galeria 3x3 das últimas 9 imagens (direita)
    hist_axes = []
    hist_ims = []
    for r in range(3):
        for c in range(3):
            ax = fig.add_subplot(gs[r, 2 + c])
            ax.set_facecolor("#000000")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#334155")
                sp.set_linewidth(1.2)
            im = ax.imshow(np.zeros((32, 32), dtype=np.uint8), cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            hist_axes.append(ax)
            hist_ims.append(im)

    fig.text(
        0.5, 0.94,
        "ESP32-S3 Bare-Metal Image Synthesis — PSLG-INT8 (Fashion-MNIST 32×32)",
        ha="center", va="center", color="#F8FAFC", fontsize=14, fontweight="bold",
    )
    info_text = fig.text(
        0.5, 0.885,
        "225 KB Flash  |  10.9 KB Internal SRAM  |  0 B PSRAM  |  Dual-Core 240 MHz",
        ha="center", va="center", color="#94A3B8", fontsize=10.5,
    )
    status_text = fig.text(
        0.5, 0.045,
        "[ESPAÇO] Gerar 1 imagem   •   [A] Auto-stream: OFF   •   [0/1/2] Golden Test   •   [S] Salvar PNG   •   [Q] Sair",
        ha="center", va="center", color="#CBD5E1", fontsize=10,
    )

    state = {
        "history": deque(maxlen=9),
        "auto": False,
        "busy": False,
        "last_id": 0,
    }

    def update_status_bar():
        mode = "ON" if state["auto"] else "OFF"
        status_text.set_text(
            f"[ESPAÇO] Gerar 1 imagem   •   [A] Auto-stream: {mode}   •   "
            f"[0/1/2] Golden Test   •   [S] Salvar PNG   •   [Q] Sair"
        )

    def fetch_and_render(cmd: bytes = b"G"):
        if state["busy"]:
            return
        state["busy"] = True
        try:
            fid, s1_ms, s2_ms, img, crc_ok = request_frame(ser, cmd)
            tot_ms = s1_ms + s2_ms
            fps = 1000.0 / tot_ms if tot_ms > 0 else 0.0
            state["last_id"] = fid
            state["history"].appendleft((fid, img))

            im_main.set_data(img)
            tag = "CRC32 OK" if crc_ok else "CRC32 ERR"
            main_title.set_text(f"Frame #{fid:03d}  |  {tot_ms:.1f} ms ({fps:.2f} FPS)  |  {tag}")
            main_title.set_color("#4ADE80" if crc_ok else "#F87171")
            info_text.set_text(
                f"Stage I: {s1_ms:.2f} ms   |   Stage II (Dual-Core): {s2_ms:.2f} ms   |   "
                f"225 KB Flash   |   10.9 KB SRAM   |   0 B PSRAM"
            )

            for i, (h_ax, h_im) in enumerate(zip(hist_axes, hist_ims)):
                if i < len(state["history"]):
                    h_fid, h_img = state["history"][i]
                    h_im.set_data(h_img)
                    h_ax.set_title(f"#{h_fid:03d}", color="#94A3B8", fontsize=8.5, pad=3)
                else:
                    h_ax.set_title("", fontsize=8.5)

            fig.canvas.draw_idle()
            print(f"[RX] Frame #{fid:04d} | S1={s1_ms:.2f} ms | S2={s2_ms:.2f} ms | Total={tot_ms:.2f} ms | {tag}")
        except Exception as exc:
            main_title.set_text(f"Erro FTDI: {exc}")
            main_title.set_color("#F87171")
            fig.canvas.draw_idle()
            print(f"[ERRO] {exc}")
        finally:
            state["busy"] = False

    timer = fig.canvas.new_timer(interval=args.auto_ms)
    timer.add_callback(lambda: fetch_and_render(b"G") if state["auto"] else None)

    def on_key(event):
        if event.key in (" ", "enter", "right"):
            fetch_and_render(b"G")
        elif event.key in ("0", "1", "2"):
            fetch_and_render(event.key.encode("ascii"))
        elif event.key in ("a", "A"):
            state["auto"] = not state["auto"]
            if state["auto"]:
                timer.start()
            else:
                timer.stop()
            update_status_bar()
            fig.canvas.draw_idle()
        elif event.key in ("s", "S"):
            fname = f"esp32s3_live_frame_{state['last_id']:04d}.png"
            fig.savefig(fname, dpi=200, facecolor=fig.get_facecolor())
            print(f"[SALVO] {fname}")
        elif event.key in ("q", "Q", "escape"):
            timer.stop()
            plt.close(fig)

    fig.canvas.mpl_connect("key_press_event", on_key)

    # Dispara a primeira imagem assim que a janela abre
    init_timer = fig.canvas.new_timer(interval=250)
    init_timer.single_shot = True
    init_timer.add_callback(lambda: fetch_and_render(b"G"))
    init_timer.start()

    try:
        plt.show()
    finally:
        timer.stop()
        ser.close()


if __name__ == "__main__":
    main()