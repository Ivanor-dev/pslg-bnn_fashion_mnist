# PSLG-BNN Fashion-MNIST — Documentação dos Módulos Python

Documentação técnica detalhada de cada módulo `.py` presente no pacote `pslg-bnn_fashion_mnist`, descrevendo suas responsabilidades arquiteturais, hiperparâmetros, fluxo de treinamento adversarial e exportação de pesos empacotados em 1 bit para sistemas embarcados (ESP32 / ESP-IDF).

---

## Visão Geral do Pipeline

O repositório modulariza o treinamento e a exportação da **PSLG-BNN** (*Pixel-Streaming Latent Generative Binary Neural Network*) em quatro etapas principais:

1. **Configuração e Ambiente (`config.py`, `_env.py`, `runtime.py`, `__init__.py`):** Define os hiperparâmetros arquiteturais, detecta o hardware disponível (CPU/CUDA) e organiza as exportações públicas do pacote.
2. **Dados e Arquitetura (`data.py`, `bnn.py`, `genarator.py`, `discriminator.py`):** Carrega o Fashion-MNIST redimensionado para $32 \times 32$, implementa camadas binárias com *Straight-Through Estimator* (STE), constrói o gerador baseado em coordenadas (LEM + CDC) e o discriminador convolucional.
3. **Treinamento e Persistência (`losses.py`, `trainer.py`, `checkpoint.py`, `history.py`, `train.py`):** Executa o loop adversarial com estabilizações (annealing de frequências, *instance noise*, *label smoothing*, *feature matching*), salva checkpoints e registra o histórico de perdas.
4. **Exportação Embarcada (`export.py`):** Converte os tensores treinados para arrays constantes em C (`pslg_bnn_fashion_packed.h`), empacotando os pesos binários de $\{-1, +1\}$ em palavras de 32 bits (`uint32_t`).

---

## Catálogo Detalhado dos Arquivos `.py`

### 1. Ponto de Entrada e Interface do Pacote

#### `__init__.py` (156 bytes)
* **Papel:** Inicializador do pacote Python.
* **Responsabilidades:** Expõe os símbolos, classes ou funções principais no *namespace* raiz do projeto para facilitar importações diretas entre scripts e notebooks.

#### `_env.py` (349 bytes)
* **Papel:** Módulo interno de preparação de ambiente.
* **Responsabilidades:** Configura variáveis de ambiente, caminhos de diretório ou restrições de execução antes da inicialização do PyTorch e das bibliotecas numéricas.

#### `train.py` (1.057 bytes)
* **Papel:** Script principal de execução (*entry point* via linha de comando).
* **Responsabilidades:** Orquestra a inicialização do projeto instanciando as configurações (`config.py`), o dispositivo de computação (`runtime.py`), o *DataLoader* (`data.py`), os modelos (`genarator.py` e `discriminator.py`) e disparando o ciclo completo de treinamento através do `trainer.py` seguido da exportação final.

---

### 2. Configuração e Infraestrutura de Execução

#### `config.py` (1.531 bytes)
* **Papel:** Centralizador de hiperparâmetros e constantes globais.
* **Responsabilidades:** Define todas as dimensões e parâmetros que precisam ser consistentes entre o treino em PyTorch e o firmware em C no ESP32:
  * **Dimensões do modelo:** tamanho da imagem ($R = 32$), dimensão do ruído latente ($Z_{\text{dim}} = 16$), dimensão do vetor de estilo ($W_{\text{dim}} = 96$), largura das camadas ocultas ($192$) e número de oitavas de *Fourier features* ($4 \implies 16$ features).
  * **Parâmetros de treino:** número de épocas ($50$), tamanho do lote (*batch size* $= 64$), taxas de aprendizado do gerador ($10^{-3}$) e do discriminador ($10^{-4}$), pesos das funções de perda e caminhos de saída para checkpoints e cabeçalhos C.

#### `runtime.py` (518 bytes)
* **Papel:** Gerenciamento de dispositivo de hardware e reprodutibilidade.
* **Responsabilidades:** Seleciona automaticamente o acelerador de execução (`cuda` quando disponível ou `cpu`), configura sementes aleatórias (*seeds*) para operações determinísticas e fornece utilitários de inspeção do ambiente de execução.

---

### 3. Pipeline de Dados

#### `data.py` (2.414 bytes)
* **Papel:** Preparação e carregamento do dataset Fashion-MNIST.
* **Responsabilidades:**
  * Realiza o download automático das $60.000$ imagens de treino em escala de cinza ($28 \times 28$).
  * Redimensiona as imagens para $32 \times 32$ pixels para alinhamento com a grade espacial de coordenadas e a arquitetura do discriminador.
  * Aplica *data augmentation* (como espelhamento horizontal aleatório) e normaliza os pixels para o intervalo $[-1, 1]$ (ou $[0, 1]$ conforme a ativação final do gerador).
  * Encapsula o dataset em um `DataLoader` configurado com *shuffle* e carregamento em lotes.

---

### 4. Arquitetura Neural (BNN, Gerador e Discriminador)

#### `bnn.py` (976 bytes)
* **Papel:** Blocos fundamentais de Redes Neurais Binárias (BNN).
* **Responsabilidades:**
  * Implementa a função de quantização a 1 bit $\operatorname{sign}(x) \in \{-1, +1\}$ acompanhada do **STE (*Straight-Through Estimator*)**, permitindo que o gradiente passe como identidade durante a retropropagação no intervalo $[-1, 1]$ e seja zerado fora dele.
  * Define as camadas lineares binarizadas (`BinaryLinear`), mantendo pesos latentes em precisão total (`float32`) durante o treino e binarizando pesos e/ou ativações na passagem direta.

#### `genarator.py` (3.697 bytes)
> **Nota sobre a grafia:** O arquivo está nomeado como `genarator.py` (com "a" após "gen") no repositório original — mantenha essa grafia nas instruções `import` para evitar `ModuleNotFoundError`.
* **Papel:** Implementação do gerador baseado em coordenadas (`PSLG_Generator`).
* **Responsabilidades:**
  * **Stage I — LEM (*Latent Expansion Module*):** MLP em ponto flutuante (`Linear(16, 64) -> LeakyReLU(0.2) -> Linear(64, 96) -> tanh`) que projeta o ruído aleatório $z$ no vetor de estilo global $w$, executado uma única vez por imagem.
  * **Codificação Posicional (*Fourier Features*):** Mapeia a grade normalizada $(x, y) \in [-1, 1]^2$ em harmônicos $[\sin(2^k\pi x), \cos(2^k\pi x), \sin(2^k\pi y), \cos(2^k\pi y)]$ ($16$ valores), suportando *annealing* progressivo de frequências nas épocas iniciais.
  * **Stage II — CDC (*Coordinate Decoder Core*):** Decodificador pontual que combina as *Fourier features* e o vetor $w$ na `layer1` (`float32` + `BatchNorm1d` + `sign`), processa duas camadas ocultas binárias (`layer2` e `layer3` com reinjeção de $w$ formando $288$ entradas e `BatchNorm1d` pré-sinal) e projeta a saída escalar de cada pixel na `layer_out`.

#### `discriminator.py` (1.648 bytes)
* **Papel:** Rede crítica utilizada exclusivamente durante o treinamento adversarial.
* **Responsabilidades:**
  * Implementa um discriminador convolucional estilo DCGAN que reduz espacialmente imagens $32 \times 32 \to 16 \times 16 \to 8 \times 8 \to 4 \times 4$ usando convoluções com `stride = 2` e ativações `LeakyReLU`.
  * Incorpora técnicas de estabilização de GANs, como **Spectral Normalization** nos pesos convolucionais e camada **Minibatch Standard Deviation** próxima à saída para mitigar colapso de modos (*mode collapse*), além de expor ativações intermediárias para cálculo de *Feature Matching*.

---

### 5. Funções de Perda, Treinamento e Persistência

#### `losses.py` (682 bytes)
* **Papel:** Definição das funções objetivo adversariais e de regularização.
* **Responsabilidades:**
  * Calcula a perda adversarial padrão (BCE com *logits* e suporte a *label smoothing*, ex.: $0{,}9$ para amostras reais e $0{,}1$ para geradas).
  * Implementa o termo de **Feature Matching**, penalizando a distância $L_1$/$L_2$ entre as estatísticas médias das ativações intermediárias do discriminador para imagens reais e sintetizadas.

#### `trainer.py` (8.490 bytes)
* **Papel:** Motor principal do treinamento adversarial (maior módulo do repositório).
* **Responsabilidades:**
  * Coordena o passo alternado de otimização entre o discriminador e o gerador usando otimizadores `Adam`.
  * Gerencia as dinâmicas temporais do treino: decaimento linear de *instance noise* aplicado às entradas do discriminador e *annealing* gradual das bandas de alta frequência das *Fourier features* no gerador.
  * Aplica o *clamping* (`clamp_(-1.0, 1.0)`) sobre os pesos latentes das camadas binárias após cada atualização de gradiente.
  * Aciona o registro de métricas (`history.py`), o salvamento periódico de pesos (`checkpoint.py`) e a geração de amostras visuais de diagnóstico.

#### `checkpoint.py` (1.672 bytes)
* **Papel:** Serialização e recuperação de estado do treinamento.
* **Responsabilidades:** Salva e carrega dicionários contendo os `state_dict` do gerador e do discriminador, os estados dos otimizadores e o número da época atual, permitindo retomar treinos interrompidos ou carregar o melhor modelo para exportação.

#### `history.py` (429 bytes)
* **Papel:** Rastreamento e armazenamento de métricas ao longo das épocas.
* **Responsabilidades:** Acumula e persiste séries temporais das perdas do gerador, perdas do discriminador e termos auxiliares (como *feature matching*) por época para análise posterior de convergência.

---

### 6. Exportação para Firmware Embarcado (ESP32)

#### `export.py` (2.091 bytes)
* **Papel:** Ponte entre o modelo treinado em PyTorch e o código C embarcado no ESP32.
* **Responsabilidades:**
  * Extrai os parâmetros do `PSLG_Generator` treinado: pesos e vieses em `float32` do LEM, da `layer1` e da `layer_out`, além dos parâmetros de inferência das camadas `BatchNorm1d` (`weight`, `bias`, `running_mean`, `running_var`).
  * Binariza os pesos das camadas ocultas do CDC (`layer2` e `layer3`) mapeando $\ge 0 \to 1$ e $< 0 \to 0$, e realiza o **empacotamento de bits** via `np.packbits` (ordem *MSB-first*), agrupando cada conjunto de $32$ pesos de 1 bit em palavras inteiras de 32 bits (`uint32_t`).
  * Gera o arquivo de cabeçalho C (`pslg_bnn_fashion_packed.h`) pronto para ser compilado pelo ESP-IDF junto ao `main.c`.

---

## Mapa Resumido de Dependências entre Arquivos

| Arquivo | Depende de | Consumido por |
| :--- | :--- | :--- |
| `config.py` | Biblioteca padrão | `train.py`, `data.py`, `genarator.py`, `trainer.py`, `export.py` |
| `_env.py` / `runtime.py` | `os`, `torch` | `train.py`, `trainer.py` |
| `bnn.py` | `torch` | `genarator.py`, `trainer.py` |
| `genarator.py` | `bnn.py`, `config.py`, `torch` | `train.py`, `trainer.py`, `export.py` |
| `discriminator.py` | `config.py`, `torch` | `train.py`, `trainer.py` |
| `data.py` | `config.py`, `torchvision` | `train.py`, `trainer.py` |
| `losses.py` | `torch` | `trainer.py` |
| `checkpoint.py` / `history.py` | `torch`, `json` / `os` | `trainer.py`, `export.py` |
| `trainer.py` | Todos os módulos de modelo/dados/perda | `train.py` |
| `export.py` | `genarator.py`, `checkpoint.py`, `numpy` | `train.py` / execução pós-treino |