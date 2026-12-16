# PSLG-BNN / PSLG-INT8 — Síntese Generativa Pixel a Pixel no ESP32-S3 (Fashion-MNIST)

Implementação completa (treino em PyTorch/Colab, exportação C, firmware *bare-metal* em ESP-IDF e visualizador ao vivo via FTDI) de um gerador neural implícito baseado em coordenadas (**Pixel-Streaming Latent Generator**) capaz de sintetizar imagens $32 \times 32$ do **Fashion-MNIST** diretamente na SRAM interna do **ESP32-S3**, sem uso de PSRAM externa.

> **Projeto Acadêmico — Deep Learning (UFPB • 2026.2)**  
> **Grupo:** Ivanor Meira • João Victor Dantas • Rafael Henrique

> **Slide:** https://docs.google.com/presentation/d/1ViGdyn-WYiyDkz4GeYys_wIC9fG0JwqfxXNVCBbWuq0/edit?usp=sharing

> **Colab:** https://colab.research.google.com/drive/14_yPCixaTR-q3seqYs_L70l-IzDYe2zs?usp=sharing
---

## 1. Motivação: Por que Pixel-Streaming em vez de Convolução?

Em microcontroladores como o ESP32-S3 (512 KB de SRAM interna total), o gargalo de uma GAN convolucional (DCGAN) não está nos pesos em Flash, mas no **pico de SRAM exigido pelos mapas de ativações intermediários**.

Em uma camada convolucional $32 \times 32$ com 64 canais em FP32 (4 bytes):

$$M_{\text{SRAM}} = 32 \times 32 \times 64 \times 4\text{ bytes} = 262.144\text{ bytes} = 256\text{ KB}$$

Um único tensor consome metade da memória do chip, e dobrar a resolução quadruplica o consumo ($\mathcal{O}(C \cdot R^2)$).

O **Pixel-Streaming** resolve esse limite modelando a imagem como uma função contínua avaliada um pixel por vez:

$$I(x, y) = f(x, y; \mathbf{w})$$

| Critério | DCGAN Convolucional | PSLG-BNN / PSLG-INT8 (Pixel-Streaming) |
| :--- | :--- | :--- |
| **Unidade de geração** | Imagem inteira (mapas 2D) | 1 pixel $(x, y)$ por vez |
| **Complexidade de SRAM** | $\mathcal{O}(C \cdot R^2)$ (256 KB em $32 \times 32$) | $\mathcal{O}(D_{\max})$ (~2,5 KB a 10,9 KB constante) |
| **Escala com resolução $R$** | Quadrática em RAM | Constante em RAM (cresce apenas o tempo) |
| **Paralelismo Dual-Core** | Exige sobreposição de bordas (*halo*) | Trivial (Core 0: linhas 0–15; Core 1: linhas 16–31) |
| **PSRAM externa** | Necessária | **0 bytes utilizados** |

---

## 2. Arquitetura e Caminho da Inferência

O gerador opera em **dois estágios** com frequências de execução distintas:

### Stage I — Expansão Latente e Desacoplamento de Estilo ($1\times$ por imagem)
1. **Semente Latente ($\mathbf{z} \in \mathbb{R}^{16}$):** amostrada de $\mathcal{N}(\mathbf{0}, \mathbf{I})$ (`torch.randn` no treino; `esp_random()` + Box-Muller no ESP32-S3).
2. **Módulo LEM (*Latent Expansion Module*, FP32):** MLP $16 \to 64 \text{ (LeakyReLU } 0.2) \to 96 \text{ (tanh)}$ que desemaranha o ruído no **vetor de estilo global** $\mathbf{w} \in (-1, 1)^{96}$.
3. **Técnica 10.1 (Desacoplamento de Estilo):** como $\mathbf{w}$ é constante para todos os $1.024$ pixels, a parcela dependente de $\mathbf{w}$ na Camada 1 ($\mathbf{b}_{\text{style}} = W_{1,w}\mathbf{w} + \mathbf{b}_1$) é pré-calculada uma única vez no Stage I — reduzindo em **85,7%** o número de MACs em FP32 dessa camada com erro numérico zero. Na versão INT8, o mesmo desacoplamento é aplicado às camadas ocultas 2 e 3.

### Stage II — Decodificador por Coordenadas ($1.024\times$ por imagem)
1. **Fourier Features ($L = 4$):** cada coordenada normalizada $(x, y) \in [-1, 1]^2$ é expandida em 4 oitavas ($\pi, 2\pi, 4\pi, 8\pi$) de senos e cossenos (16 features por pixel), mitigando o *viés espectral* de MLPs. No treino, aplica-se **Annealing** (rampa de cosseno nas épocas 0 a 15) para aprender silhuetas antes das bordas finas.
2. **Camada 1 (FP32):** combina as 16 Fourier Features com $\mathbf{b}_{\text{style}}$ preservando a fase das ondas harmônicas.
3. **Núcleo Oculto — Camadas 2 e 3 ($192$ neurônios):**
   * **Variante 1-Bit (PSLG-BNN):** pesos e ativações em $\{-1, +1\}$ empacotados $32\times$ em `uint32_t` (13,8 KB). O produto escalar vira `XNOR + popcount` ($2c - n$) e o `BatchNorm` é fundido em um limiar inteiro (`c >= tau`).
   * **Variante INT8 (PSLG-INT8 W8A8 QAT):** pesos INT8 *per-channel* e ativações INT8 com `LeakyReLU(0.2)`, conexões residuais ($\times 0.7071$) e `BatchNorm` fundido offline em escala/offset.
4. **Camada de Saída (FP32):** projeta para 1 canal escalar e aplica `tanh`/`sigmoid` para gerar a intensidade do pixel em $[0, 255]$.

---

## 3. Estabilização do Treinamento Adversarial

Para treinar o gerador quantizado (via *Straight-Through Estimator* — STE) em 50 épocas (lote 64, Adam) sem colapso, o pipeline combina seis defesas:

* **TTUR:** taxas de aprendizado assimétricas ($lr_G > lr_D$) para evitar domínio precoce do discriminador.
* **Label Smoothing Bilateral:** rótulos suavizados em $0.9$ (real) e $0.1$ (falso), preservando o atrator teórico de equilíbrio em $\ln(2) \approx 0.693$.
* **Instance Noise (5.000 passos):** ruído gaussiano aditivo nas entradas do discriminador que decai linearmente até zero nos primeiros 5.000 passos (~5,3 épocas), garantindo sobreposição inicial entre $p_{\text{data}}$ e $p_g$.
* **Feature Matching ($\lambda_{FM} = 15$):** alinha a média das ativações internas do discriminador entre lotes reais e sintéticos.
* **Spectral Normalization:** impõe restrição 1-Lipschitz nas camadas do discriminador.
* **Minibatch StdDev + Horizontal Flip:** penaliza amostras repetitivas (*mode collapse*) e dobra a variedade efetiva do dataset.
* **EMA ($\alpha = 0.995$, versão INT8):** suavização exponencial dos pesos do gerador + recalibração de `BatchNorm` antes da exportação.

---

## 4. Benchmark Quantitativo (Fashion-MNIST $32 \times 32$)

Avaliação realizada no conjunto de teste do Fashion-MNIST ($N = 2.000$ amostras geradas, `kid_subset_size = 500`, `LPIPS` com AlexNet em 500 pares):

| Variante | Núcleo Oculto | Flash Total | SRAM Interna | PSRAM | FID ($\downarrow$) | KID $\times 10^3$ ($\downarrow$) | IS ($\uparrow$) | LPIPS ($\uparrow$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PSLG-BNN v2.1.1** (1-bit, sem atalhos) | 13,8 KB | ~140 KB | ~2,5 KB | 0 B | 167,02 | 89,47 $\pm$ 2,89 | 3,43 $\pm$ 0,11 | 0,120 $\pm$ 0,070 |
| **PSLG-INT8** (W8A8 QAT + Res. + EMA) | 108,0 KB | 232,6 KB* | 10,9 KB** | 0 B | **47,34** | **17,14 $\pm$ 1,75** | **3,71 $\pm$ 0,17** | **0,153 $\pm$ 0,072** |

*\*225 KB em `.rodata` após fusão offline do BatchNorm. \*\*Workspace total dual-core incluindo LUT de Fourier e buffer de saída.*

**Destaques:**
* A transição do núcleo 1-bit para **INT8 W8A8** reduziu o **FID em 71,7%** ($-119,68$ pontos) e o **KID em 80,8%** ($5,2\times$ menor), mantendo o modelo inteiro abaixo de 235 KB de Flash e sem PSRAM.

---

## 5. Estrutura do Projeto

```text
.
├── colab/
│   ├── train_pslg_bnn_bireal.py      # Treino 1-bit + Bi-Real + métricas (Colab T4)
│   ├── train_pslg_int8_fashion.py    # Treino INT8 W8A8 QAT + EMA + métricas (Colab T4)
│   ├── grid_5x10_int8.py             # Gera grid 5x10 por classe (INT8, 300 DPI)
│   ├── grid_5x10_bnn.py              # Gera grid 5x10 por classe (1-bit, 300 DPI)
│   └── export_fashion_esp32.py       # Funde BN, calibra INT8 e gera o header .h + 3 golden tests
├── esp32_firmware/
│   └── main/
│       ├── CMakeLists.txt            # Habilita -O3 no Xtensa LX7
│       ├── main.c                    # Engine dual-core, auto-teste e servidor UART1 (FTDI)
│       └── pslg_int8_fashion_esp32.h # Pesos fundidos + 3 vetores golden de referência
└── pc_viewer/
    └── viewer_ftdi_fashion.py        # Visualizador ao vivo (FTDI + CRC32 + galeria 3x3)
```

---

## 6. Hardware e Protocolo FTDI (UART1)

A **USB nativa** da ESP32-S3 fica dedicada aos logs do `idf.py monitor`, enquanto os quadros binários trafegam pela **UART1** via adaptador FTDI externo.

### Ligação Física

| Pino ESP32-S3 | Pino FTDI | Função |
| :--- | :--- | :--- |
| **GPIO 17** (`UART1 TX`) | **RX / RXD** | Envio dos frames `32×32` + telemetria + CRC32 |
| **GPIO 18** (`UART1 RX`) | **TX / TXD** | Recepção de comandos (`G`, `0`, `1`, `2`) |
| **GND** | **GND** | Referência comum |

> **Atenção:** configure o jumper do adaptador FTDI para **3.3 V** antes de conectar aos pinos da ESP32-S3.

### Protocolo Binário (`460800 bps`, 8N1)

* **Comandos (PC $\to$ ESP32-S3):**
  * `'G'`: sorteia novo vetor $\mathbf{z}$ via `esp_random()`, gera o frame e transmite.
  * `'0'`, `'1'`, `'2'`: gera e transmite um dos 3 vetores *Golden Test* embutidos.
* **Pacote de resposta (ESP32-S3 $\to$ PC — 1.044 bytes):**
  ```text
  [4 B: "PSLG"] [4 B: frame_id] [4 B: stage1_us] [4 B: stage2_us] [1024 B: pixels uint8] [4 B: CRC32]
  ```

---

## 7. Como Executar

### Passo 1 — Treino e Exportação no Google Colab (GPU T4)
1. Ative a GPU no Colab (*Ambiente de execução $\to$ T4 GPU*).
2. Execute `train_pslg_int8_fashion.py` (ou `train_pslg_bnn_bireal.py`) para treinar por 50 épocas e calcular FID, KID, IS e LPIPS.
3. Execute `export_fashion_esp32.py` para gerar `pslg_int8_fashion_esp32.h` no Google Drive com `BatchNorm` fundido e os 3 testes de paridade.

### Passo 2 — Compilação e Gravação na ESP32-S3 (ESP-IDF)
1. Copie `pslg_int8_fashion_esp32.h` para `esp32_firmware/main/`.
2. Garanta `-O3` em `main/CMakeLists.txt` e clock de **240 MHz** no `menuconfig`.
3. Compile, grave e abra o monitor serial:
   ```bash
   idf.py set-target esp32s3
   idf.py flash monitor
   ```
   No boot, o firmware executa automaticamente o **Self-Test #0** validando `MAE`, `Max LSB` e latência contra a referência do PyTorch.

### Passo 3 — Visualizador ao Vivo no PC (via FTDI)
1. Instale as dependências e descubra a porta COM do FTDI:
   ```bash
   pip install pyserial matplotlib numpy
   python -m serial.tools.list_ports -v
   ```
2. Inicie o visualizador apontando para a porta do FTDI:
   ```bash
   python viewer_ftdi_fashion.py --port COMX
   ```
   **Controles na janela:** `[Espaço]` gera 1 imagem • `[A]` alterna auto-stream contínuo • `[0/1/2]` dispara Golden Tests • `[S]` salva PNG • `[Q]` encerra.

---

## 8. Referências Principais

1. Goodfellow et al., *Generative Adversarial Nets*, NeurIPS 2014.
2. Courbariaux et al., *Binarized Neural Networks: Training Deep Neural Networks with Weights and Activations Constrained to +1 or -1*, 2016.
3. Tancik et al., *Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains*, NeurIPS 2020.
4. Miyato et al., *Spectral Normalization for Generative Adversarial Networks*, ICLR 2018.
5. Xiao et al., *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms*, 2017.