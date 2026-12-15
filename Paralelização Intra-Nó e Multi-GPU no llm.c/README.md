# Paralelização Intra-Nó e Multi-GPU no `karpathy/llm.c`

Estudo prático e implementação de técnicas de **Programação Paralela e Distribuída (PPD)** aplicadas ao treinamento do modelo **GPT-2 124M** em C e CUDA puros sobre o repositório [`karpathy/llm.c`](https://github.com/karpathy/llm.c).

O projeto conecta toda a hierarquia de paralelismo em um único código-base real — da paralelização autoral de `layernorm_forward()` na CPU (OpenMP) e em 1 GPU (CUDA com memória compartilhada e redução em árvore) até a implementação própria de comunicação direta entre VRAMs em múltiplas GPUs via **MPI-3 RMA GPU-Direct**.

---

## Visão Geral: As Duas Frentes do Projeto

| Frente | Nível de Paralelismo | Foco Técnico | Status |
| :--- | :--- | :--- | :--- |
| **Frente 1 — Intra-Nó (Computação)** | **CPU (OpenMP)** & **1 GPU (CUDA)** | Paralelização inédita da função originalmente sequencial `layernorm_forward()` de `train_gpt2.c`: OpenMP (`collapse(2)` + `schedule(static)`) na CPU e evolução em GPU da **CUDA V1** (1 thread/token, acesso não coalescido) para a **CUDA V2** (1 bloco de 128 threads/token, acessos coalescidos, `__shared__` e redução paralela em árvore). | **Concluída e validada no Google Colab (NVIDIA Tesla T4)** |
| **Frente 2 — Multi-GPU (Comunicação)** | **2 GPUs (MPI-3 RMA GPU-Direct)** | Implementação de backend plugável (`src/rma_backend.cuh`) integrado ao `llmc/zero.cuh`, abrindo o `AllReduce` de gradientes com *Ring AllReduce* próprio (`MPI_Put` em janela persistente `MPI_Win` na VRAM + kernels CUDA de redução) e comparando 5 modos em hardware real. | **Concluída e validada no Kaggle (2× NVIDIA Tesla T4)** |

> **Nota sobre o recorte da Frente 1:** na revisão do `karpathy/llm.c` utilizada, as funções de multiplicação de matrizes em `train_gpt2.c` já continham diretivas OpenMP, enquanto `layernorm_forward()` era inteiramente sequencial. Por isso, a Frente 1 concentrou a implementação autoral e os experimentos em `layernorm_forward()`.

---

## Frente 1 — Paralelização Intra-Nó (`layernorm_forward`)

### Estratégias Implementadas (`ambiente-fase-1/Fase_1/codigos/`)

1. **OpenMP (`layernorm_openmp.c`):** aplica `#pragma omp parallel for collapse(2) schedule(static)` sobre os laços $(B, T)$, gerando 512 tarefas independentes sem necessidade de `atomic`/`critical`, mantendo os laços de canais $C$ sequenciais para preservar a ordem das somas em ponto flutuante.
2. **CUDA V1 (`layernorm_cuda_v1.cu`):** 1 thread por token (`row = blockIdx.x * blockDim.x + threadIdx.x`), lançando 4 blocos de 128 threads; cada thread percorre todos os 768 canais com *stride* de 3.072 bytes (acesso não coalescido e baixa ocupação de SMs).
3. **CUDA V2 (`layernorm_cuda_v2.cu`):** 1 bloco de 128 threads por token (512 blocos no total), leituras coalescidas (`i = tid; i < C; i += blockDim.x`), memória compartilhada (`__shared__ float parcial[128]`, 520 bytes/bloco) e redução paralela em árvore de 7 etapas (`stride = 64, 32, ..., 1`) com `__syncthreads()`.

### Ambiente e Resultados da Frente 1 (Google Colab — Tesla T4)

* **Ambiente:** Intel Xeon @ 2,00 GHz (2 processadores lógicos / 1 núcleo KVM), GCC 13.3.0, NVIDIA Tesla T4, CUDA 13.0 (`NVCC 13.0.88`).
* **Configuração:** `B = 4`, `T = 128`, `C = 768` (512 tokens; 393.216 elementos), 30 repetições em CPU e 5 rodadas alternadas (20 *warmups* + 1.000 execuções/rodada via `cudaEventRecord`) em GPU.

| Implementação | Tempo (ms) | Speedup | Erro Máx. (`out`) | Validação |
| :--- | :---: | :---: | :---: | :---: |
| C Original (Sequencial) | 1,330000 | 1,000× (CPU) | Referência | — |
| OpenMP (1 thread) | 1,360000 | 0,978× (CPU) | 0,0 | OK |
| **OpenMP (2 threads)** | **0,841000** | **1,581× (CPU)** | **0,0** | **OK** |
| OpenMP (4 threads — *oversubscription*) | 0,842000 | 1,580× (CPU) | 0,0 | OK |
| CUDA V1 (1 thread/token) | 0,323922 | 1,00× (GPU) | 0,0 | OK |
| **CUDA V2 (1 bloco/token, `__shared__`)** | **0,011519** | **28,12× (GPU)** | **1,43e-6** | **OK** |

*Todas as 15 comparações numéricas (`out`, `mean`, `rstd`) foram aprovadas; na CUDA V2, os desvios residuais (`out`: `1,43e-6`, `mean`: `2,83e-7`, `rstd`: `9,54e-7`) decorrem da alteração na ordem das somas em ponto flutuante na redução em árvore.*

![Comparação CUDA V1 vs V2](ambiente-fase-1/Fase_1/resultados/comparacao_cuda.png)

---

## Frente 2 — Arquitetura Multi-GPU (`src/rma_backend.cuh`)

No `llm.c`, o treinamento distribuído via *Data Parallelism* (SPMD) sincroniza os **148 tensores de gradiente por iteração** ao final do *backward pass* dentro de `llmc/zero.cuh`. Nosso módulo intercepta o `AllReduce` (`zero_stage == 0`) em 4 pontos cirúrgicos, permitindo alternar em tempo de execução pela variável `LLMC_COMM_BACKEND`:

1. **`HOST_STAGED` (Piso de referência):** copia gradientes da VRAM para buffer *pinned* na RAM (`DtoH`), reduz na CPU com `MPI_Allreduce` e devolve para a GPU (`HtoD`).
2. **`MPI_RMA` (Ativo — `MPI_Win_fence`):** nossa implementação principal de *Ring AllReduce* (*Reduce-Scatter* + *AllGather*) sobre **CUDA-Aware MPI-3 RMA**, expondo uma janela persistente de **80 MB** direto na VRAM (`MPI_Win_create`), transferindo fatias unilateralmente via `MPI_Put` e reduzindo em paralelo na própria GPU com `rma_add_kernel` e `rma_scale_kernel`.
3. **`MPI_RMA_PASSIVE` (Passivo — `MPI_Win_lock_all` + `MPI_Win_flush`):** mesma lógica de anel, porém usando sincronização passiva com barreiras explícitas (`MPI_Barrier`) para comparar o custo de sincronização do padrão MPI-3.
4. **`NCCL` (Teto de referência):** coletivo nativo da NVIDIA usado originalmente pelo `llm.c` dentro de `ncclGroupStart/End`.
5. **`HYBRID` (Roteador por limiar):** separa chamadas NCCL (dentro de `ncclGroup`) das chamadas RMA (fora do grupo, evitando *deadlock*), despachando tensores `<= 64 KiB` via `MPI_RMA` e maiores via `NCCL`.

### Ambiente Experimental Validado (Frente 2)

* **Hardware:** Kaggle Notebooks com **2× NVIDIA Tesla T4** (`15.360 MiB` VRAM cada, arquitetura Turing `sm_75`, afinidade CPU `0–3`, nó NUMA `0`).
* **Interconexão:** **PCIe Gen3 x16** (pico teórico unidirecional de `15,75 GB/s`), topologia `PHB` (*PCIe Host Bridge*) verificada com `nvidia-smi topo -m` e acesso P2P direto confirmado via `cudaDeviceCanAccessPeer(GPU0 -> GPU1) = 1`.
* **Pilha de Software:** **CUDA 13.0** (`V13.0.88`), **OpenMPI 5.0.11** (CUDA-Aware com `opal_built_with_cuda_support=true` e `mca:osc:ucx`), **UCX 1.22.0**, **NCCL 2.32.7.1** (via `micromamba`) e **NVIDIA Nsight Systems** (`nsys`).
* **Workload:** GPT-2 124M (`124.475.904` parâmetros, `474 MiB` em `FP32`), dataset `tinyshakespeare`, `B = 4`, `T = 512`, lote global fixo `D = 4096` tokens (`grad_accum=2` em 1 GPU; `grad_accum=1` em 2 GPUs), 20 passos (`2.960` chamadas `AllReduce`).

---

## Resultados Experimentais da Frente 2 (2× NVIDIA Tesla T4)

### 1. Corretude Numérica (Zero *Race Condition*)

Em todos os 20 passos do treinamento real do GPT-2 124M, os cinco backends produziram exatamente a mesma curva de *loss* até a sexta casa decimal (**`max |Loss - Loss_NCCL| = 0,000000e+00`**; ex.: Passo 1 = `4,459328`, Passo 10 = `3,653716`, Passo 20 = `3,853645`), comprovando equivalência numérica exata da sincronização.

### 2. Microbenchmark de Comunicação ($\alpha$-$\beta$ e *Bus Bandwidth*)

*Ajuste em dois regimes sobre `microbench_2gpu.csv`: $\alpha$ medido no menor tensor (`3 KiB`) e $\beta$ / Banda Assintótica ($1/\beta$) por regressão linear ordinária (OLS) no regime limitado por largura de banda ($\ge 2\text{ MiB}$, $R^2 > 0{,}999$).*

| Backend | $\alpha_{3\text{KiB}}$ ($\mu$s) | $\beta$ (ns/B) | Banda Assintótica (GB/s) | Pico BusBW (GB/s) | % Pico PCIe |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `HOST_STAGED` | 45,24 | 0,9691 | 1,03 | 1,69 | 10,7% |
| **`MPI_RMA` (Ativo)** | **325,94** | **0,2207** | **4,53** | **4,49** | **28,5%** |
| `MPI_RMA_PASSIVE` | 325,73 | 0,2211 | 4,52 | 4,48 | 28,5% |
| `NCCL` | 43,22 | 0,2463 | 4,06 | 4,06 | 25,8% |
| `HYBRID` | 321,05 | 0,2461 | 4,06 | 4,06 | 25,8% |

### 3. Treinamento Fim-a-Fim, Escalabilidade e Telemetria

| Configuração | Tempo Médio $\pm$ DP (ms) | P95 (ms) | Throughput (tok/s) | Speedup vs. 1 GPU | Eficiência (%) | Uso GPU (%) | Pico VRAM (MB) | Eficiência (tok/J) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 GPU (Serial) | 991,07 $\pm$ 19,42 | 1013,38 | 4201,1 | 1,000× | 100,0% | — | — | — |
| `HOST_STAGED` | 843,76 $\pm$ 13,16 | 855,67 | 4882,8 | 1,175× | 58,7% | 67,5% | 4739 | 40,56 |
| **`MPI_RMA` (Ativo)** | **704,36 $\pm$ 11,88** | **721,03** | **5880,1** | **1,407×** | **70,4%** | **76,9%** | **4819** | **47,54** |
| `MPI_RMA_PASSIVE` | 770,52 $\pm$ 14,08 | 793,36 | 5376,4 | 1,286× | 64,3% | 75,1% | 4819 | 43,90 |
| `NCCL` (Nativo) | 664,92 $\pm$ 2,28 | 667,84 | 6158,7 | 1,491× | 74,5% | 83,4% | 4739 | 49,35 |
| `HYBRID` | 717,32 $\pm$ 9,39 | 730,66 | 5752,2 | 1,382× | 69,1% | 81,3% | 4819 | 46,38 |

### Principais Achados de PPD

* **Intra-nó (Frente 1):** reorganizar `layernorm_forward()` de 1 thread/token (V1) para 1 bloco/token com acessos coalescidos e redução em árvore na memória compartilhada (V2) produziu **28,12× de speedup** (-96,44% no tempo mediano de kernel).
* **Ganho direto de eliminar a CPU do caminho de dados (Frente 2):** o `MPI_RMA` (Ativo) entregou **+20,4% de vazão** sobre o `HOST_STAGED` (`5880,1` vs. `4882,8 tok/s`), elevou a eficiência paralela de `58,7%` para `70,4%`, alcançou **95,5% do desempenho do NCCL** e aumentou a eficiência energética em **+17,2%** (`47,54` vs. `40,56 tok/J`), pagando exatamente **+80 MB** de VRAM pela janela persistente `MPI_Win`.
* ***Data Path* vs. *Control Path* (achado central):** nos tensores grandes, o `MPI_RMA` alcançou **4,49 GB/s** (`2,66×` o `HOST_STAGED`), superando o pico do próprio `NCCL` (`4,06 GB/s`) na topologia `PHB`. Porém, nos tensores pequenos (`3–12 KiB`), a latência fixa do RMA (`~326 µs` vs. `43,2 µs` do `NCCL`) dominou porque a CPU ainda coordena `cudaStreamSynchronize()` e `MPI_Win_fence` — o que também impede sobreposição (*overlap*) de cálculo e envio.
* **Sincronização Ativa vs. Passiva e *Crossover* Híbrido:** o modo `MPI_RMA_PASSIVE` foi mais lento (`770,52 ms`) devido às barreiras extras (`2× MPI_Barrier` + `MPI_Win_flush`) por passo do anel. Já o modo `HYBRID` (`717,32 ms`) evidenciou um ponto de cruzamento inverso ao esperado: nessa topologia, o despacho ótimo é `NCCL` agrupado para tensores pequenos e `MPI_RMA` para tensores grandes.

---

## Visualizações Geradas (Frente 2 — `ambiente-kaggle-fase-2/results/figures/`)

| Validação Numérica (`fig4_corretude_loss.png`) | Throughput e Speedup (`fig3_throughput_speedup.png`) |
| :---: | :---: |
| ![Corretude da curva de loss](ambiente-kaggle-fase-2/results/figures/fig4_corretude_loss.png) | ![Throughput e Speedup](ambiente-kaggle-fase-2/results/figures/fig3_throughput_speedup.png) |

| Latência Log-Log (`fig1_latencia.png`) | Bus Bandwidth no PCIe (`fig2_busbw.png`) |
| :---: | :---: |
| ![Latência AllReduce](ambiente-kaggle-fase-2/results/figures/fig1_latencia.png) | ![Largura de Banda Efetiva](ambiente-kaggle-fase-2/results/figures/fig2_busbw.png) |

| Utilização das GPUs (`fig6a_gpu_util.png`) | Eficiência Energética (`fig6b_energia.png`) |
| :---: | :---: |
| ![Utilização média das GPUs](ambiente-kaggle-fase-2/results/figures/fig6a_gpu_util.png) | ![Eficiência Energética](ambiente-kaggle-fase-2/results/figures/fig6b_energia.png) |

*Estabilidade (*jitter*) por iteração disponível em [`ambiente-kaggle-fase-2/results/figures/fig7_boxplot_jitter.png`](ambiente-kaggle-fase-2/results/figures/fig7_boxplot_jitter.png).*

---

## Estrutura do Projeto

```text
Paralelização Intra-Nó e Multi-GPU no llm.c/
├── .gitignore
├── README.md
├── ambiente-fase-1/
│   └── Fase_1/                                   # Frente 1: OpenMP e CUDA (layernorm_forward)
│       ├── README.md                             # Resumo técnico da Fase 1
│       ├── Fase1_llmc.ipynb                      # Notebook reproduzível completo (Colab T4)
│       ├── codigos/
│       │   ├── layernorm_original.c              # Referência sequencial extraída de train_gpt2.c
│       │   ├── layernorm_openmp.c                # Versão OpenMP (collapse(2), schedule(static))
│       │   ├── layernorm_cuda_v1.cu              # CUDA V1 (1 thread/token)
│       │   ├── layernorm_cuda_v2.cu              # CUDA V2 (1 bloco/token, __shared__, árvore)
│       │   └── benchmark_cuda.cu                 # Benchmark alternado V1 vs. V2 (cudaEventRecord)
│       ├── documentacao/
│       │   └── Documentação - Testes Fase 1.docx # Relatório técnico detalhado da Fase 1
│       └── resultados/
│           ├── comparacao_cuda.png               # Gráfico comparativo CUDA V1 vs. V2 (28,12×)
│           ├── resultados_openmp.csv             # Tempos e speedup OpenMP (1, 2 e 4 threads)
│           ├── resultados_cuda.csv               # Tempos das 5 rodadas CUDA V1 e V2
│           └── validacao_numerica.csv            # Erros máximos (out, mean, rstd)
├── ambiente-kaggle-fase-2/                       # Frente 2: MPI-3 RMA GPU-Direct (2× Tesla T4)
│   ├── ppd-notebook.ipynb                        # Pipeline reproduzível completo no Kaggle
│   ├── src/
│   │   └── rma_backend.cuh                       # Backend MPI-3 RMA, HOST_STAGED, NCCL e HYBRID
│   ├── benchmarks/
│   │   ├── test_cuda_rma.cu                      # Smoke test: P2P + MPI_Put direto VRAM->VRAM
│   │   └── microbench_rma.cu                     # Microbenchmark nos 9 tamanhos de tensores do GPT-2
│   ├── scripts/
│   │   └── collect_telemetry.py                  # Coletor paralelo de telemetria via nvidia-smi (200 ms)
│   └── results/
│       ├── figures/                              # 7 gráficos em 300 DPI (fig1, fig2, fig3, fig4, fig6a, fig6b, fig7)
│       └── logs/                                 # Logs (.log), telemetria e tabelas consolidadas (.csv)
└── docs/
    ├── Paralelização Intra-Nó e Multi-GPU no llm.c.pptx
    ├── Proposta de Trabalho Unificada — Paralelização Intra-Nó e Multi-GPU no llm.c.pdf
    └── artigo/
        ├── Artigo_PPD.pdf                        # Artigo final compilado no padrão IEEE
        └── Artigo_PPD/
            ├── main.tex                          # Fonte LaTeX (pdfLaTeX / IEEEtran)
            └── figures/                          # Figuras da Fase 1 (comparacao_cuda.png) e Fase 2 (fig1–fig7)
```

---

## Como Reproduzir

### Frente 1 (Google Colab — 1× NVIDIA Tesla T4)
1. Abra `ambiente-fase-1/Fase_1/Fase1_llmc.ipynb` no Google Colab com **Runtime: GPU T4**.
2. Execute todas as células em sequência para clonar o `llm.c`, extrair `layernorm_forward()`, compilar/validar OpenMP, CUDA V1 e CUDA V2, rodar o benchmark alternado e gerar os CSVs e `comparacao_cuda.png`.

### Frente 2 (Kaggle — 2× NVIDIA Tesla T4)
O fluxo oficial e validado está concentrado em **`ambiente-kaggle-fase-2/ppd-notebook.ipynb`**:

1. Crie um notebook no Kaggle com **Accelerator: `GPU T4 x2`** e **Internet: `On`**.
2. Execute as células em ordem:
   * **Células 1–3:** diagnóstico PCIe (`nvidia-smi topo -m`), instalação isolada de `openmpi`, `ucx` e `nccl` via `micromamba` em `/tmp/rma_env` e *smoke test* `test_cuda_rma.cu` (esperado: `[PASSOU] GPU 1 recebeu 42.50 direto na VRAM via MPI-3 RMA!`).
   * **Células 4–6:** clone de `karpathy/llm.c`, download do *starter pack* (`gpt2_124M.bin` e `tinyshakespeare`), geração de `src/rma_backend.cuh` e aplicação automática do patch em `llm.c/llmc/zero.cuh`.
   * **Célula 7:** patch de compatibilidade para CUDA 13.0 (`cudaMemAdvise`), link de `libnvidia-ml.so` e compilação de `benchmarks/microbench_rma` e `llm.c/train_gpt2cu` (`-DMULTI_GPU -DUSE_MPI -DENABLE_FP32`, `sm_75`).
   * **Células 8–10:** execução do microbenchmark, treino real (1 GPU + 5 modos em 2 GPUs com telemetria) e profiling no Nsight Systems (`nsys`).
   * **Células 11–12:** regressão $\alpha$-$\beta$, geração das tabelas CSV, renderização dos gráficos em 300 DPI e compactação para download.

---

## Descrição dos Principais Artefatos Gerados (Frente 2)

* **`benchmarks/test_cuda_rma.cu`:** teste rápido de sanidade que verifica `cudaDeviceCanAccessPeer(0, 1)` e valida se `MPI_Win_create` + `MPI_Put` transfere dados direto entre as VRAMs das duas GPUs.
* **`benchmarks/microbench_rma.cu`:** mede latência ($\mu$s), *Algorithmic Bandwidth* e *Bus Bandwidth* (GB/s) isoladamente nos 9 tamanhos reais de tensores do GPT-2 124M (de 3 KiB no *LayerNorm* até 147,2 MiB no *Token Embedding*).
* **`scripts/collect_telemetry.py`:** roda em paralelo ao `mpirun`, consultando `nvidia-smi` a cada 200 ms para gravar utilização de GPU (%), pico de VRAM (MB) e potência (W).
* **Tabelas CSV (`ambiente-kaggle-fase-2/results/logs/`):** `microbench_2gpu.csv`, `table_alpha_beta.csv`, `table_loss_validation.csv`, `table_summary_train.csv` e `table_telemetry_energy.csv`.
* **7 Figuras em 300 DPI (`ambiente-kaggle-fase-2/results/figures/`):**
  1. `fig1_latencia.png` — Latência ($\mu$s) por tamanho de tensor (log-log).
  2. `fig2_busbw.png` — *Bus Bandwidth* (GB/s) vs. pico teórico do PCIe Gen3 x16.
  3. `fig3_throughput_speedup.png` — Vazão (`tokens/s`) e *Speedup* no treino real do GPT-2.
  4. `fig4_corretude_loss.png` — Sobreposição da curva de *train loss* (prova de corretude).
  5. `fig6a_gpu_util.png` e `fig6b_energia.png` — Perfil temporal de uso da GPU (%) e eficiência energética (`tokens/Joule`).
  6. `fig7_boxplot_jitter.png` — Boxplot de estabilidade (*jitter*) por iteração.

---

## Solução de Problemas Comuns (Troubleshooting)

* **Erro de `cudaMemAdvise` no CUDA 13.0 (`no suitable constructor exists to convert from "int" to "cudaMemLocation"`):** o CUDA 13.0 substituiu `cudaCpuDeviceId` por `cudaMemLocation{cudaMemLocationTypeHost, 0}` em `llm.c/llmc/cuda_utils.cuh` (corrigido automaticamente na Célula 7 do notebook).
* **Erro `/usr/bin/ld: cannot find -lnvidia-ml` no Kaggle:** o ambiente fornece apenas `libnvidia-ml.so.1` em `/usr/local/nvidia/lib64/`; basta criar um symlink `libnvidia-ml.so` em um diretório temporário e passá-lo via `-L` ao `nvcc` (já automatizado na Célula 7).
* **`Segmentation Fault` no `MPI_Put`:** o binário foi linkado ao OpenMPI padrão do sistema (`/usr/lib/...`) em vez do OpenMPI CUDA-Aware em `/tmp/rma_env/lib`. Verifique com `ldd llm.c/train_gpt2cu | grep -E "libmpi|libnccl|libucp"`.
* **Compilação em GPUs Turing (`sm_75` / T4):** compile sempre com `-DENABLE_FP32` (sem `bfloat16` nativo).

---

## Licença

Código próprio sob licença MIT. O repositório base [`karpathy/llm.c`](https://github.com/karpathy/llm.c) mantém sua licença MIT original.
