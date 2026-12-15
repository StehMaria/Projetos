# Paralelização Intra-Nó e Multi-GPU no `karpathy/llm.c`

Projeto desenvolvido para a disciplina de **Programação Paralela e Distribuída (PPD)** utilizando o repositório [`karpathy/llm.c`](https://github.com/karpathy/llm.c) (treinamento do GPT-2 124M em C e CUDA puros) como laboratório experimental em dois níveis complementares:

1. **Fase 1 — Paralelização Intra-Nó (CPU + 1 GPU):** análise de dependências e paralelização autoral da função `layernorm_forward()` em **OpenMP** e em duas versões progressivas de **CUDA** (V1 → V2 com acesso coalescido, `__shared__` e redução em árvore).
2. **Fase 2 — Paralelização Multi-GPU (2× NVIDIA Tesla T4):** decomposição SPMD em `llmc/zero.cuh` e implementação de um backend plugável (`codigos/rma_backend.cuh`) com **Ring AllReduce via MPI-3 RMA GPU-Direct** (OpenMPI CUDA-Aware + UCX) e kernels CUDA próprios de redução direta na VRAM.

---

## Estrutura do Projeto

```text
Paralelização Intra-Nó e Multi-GPU no llm.c/
├── .gitignore
├── README.md
├── docs/
│   ├── Paralelização Intra-Nó e Multi-GPU no llm.c.pptx
│   └── Proposta de Trabalho Unificada — Paralelização Intra-Nó e Multi-GPU no llm.c.pdf
├── ambiente-fase-1/
│   ├── Fase1_llmc.ipynb
|   ├── Fase1_llmc_cuda_v2.ipynb
│   ├── README.md
│   ├── codigos/
│   │   ├── layernorm_original.c
│   │   ├── layernorm_openmp.c
│   │   ├── layernorm_cuda_v1.cu
│   │   ├── layernorm_cuda_v2.cu
│   │   └── benchmark_cuda.cu
│   ├── documentacao/
│   │   └── Documentação - Testes Fase 1.docx
│   └── resultados/
│       ├── comparacao_cuda.png
│       ├── resultados_openmp.csv
│       ├── resultados_cuda.csv
│       └── validacao_numerica.csv
└── ambiente-kaggle-fase-2/
    ├── Fase2_llmc.ipynb
    ├── codigos/
    │   ├── rma_backend.cuh
    │   ├── test_cuda_rma.cu
    │   ├── microbench_rma.cu
    │   └── collect_telemetry.py
    ├── documentacao/
    │   └── Documentação - Testes Fase 2.docx
    └── resultados/
        ├── logs/
        ├── microbench_2gpu.csv
        ├── table_alpha_beta.csv
        ├── table_loss_validation.csv
        ├── table_summary_train.csv
        ├── table_telemetry_energy.csv
        ├── fig1_latencia.png
        ├── fig2_busbw.png
        ├── fig3_throughput_speedup.png
        ├── fig4_corretude_loss.png
        ├── fig6a_gpu_util.png
        ├── fig6b_energia.png
        └── fig7_boxplot_jitter.png
```

---

## Fase 1 — Paralelização Intra-Nó (`layernorm_forward`)

* **Ambiente:** Google Colab (CPU virtualizada com 2 núcleos lógicos + 1× NVIDIA Tesla T4).
* **Recorte:** `B = 4`, `T = 128`, `C = 768` (`512` tokens).
* **Estratégias implementadas:**
  * **OpenMP (`layernorm_openmp.c`):** `#pragma omp parallel for collapse(2) schedule(static)` nos laços externos `(b, t)`, com escritas disjuntas sem necessidade de `atomic`/`critical`. Speedup de **1,581×** com 2 threads (`1,330 ms` → `0,841 ms`).
  * **CUDA V1 (`layernorm_cuda_v1.cu`):** 1 thread por token (4 blocos de 128 threads, acesso global não coalescido). Mediana: `0,3239 ms`.
  * **CUDA V2 (`layernorm_cuda_v2.cu`):** 1 bloco de 128 threads por token (512 blocos), acesso global coalescido, `__shared__ float parcial[128]` e redução em árvore binária com `__syncthreads()`. Mediana: **`0,0115 ms`** (**28,12×** sobre V1, redução de 96,44%).
* **Validação numérica:** 15/15 verificações aprovadas (`out`, `mean`, `rstd`), com erro `0,0` em OpenMP/V1 e `1,43×10⁻⁶` em V2 (reordenação de ponto flutuante na árvore).

![Comparação CUDA V1 vs V2](ambiente-fase-1/resultados/comparacao_cuda.png)

---

## Fase 2 — Paralelização Multi-GPU com MPI-3 RMA GPU-Direct

* **Ambiente:** Kaggle Notebooks (**2× NVIDIA Tesla T4**, Turing `sm_75`, topologia `PHB` PCIe Gen3 x16, `cudaDeviceCanAccessPeer = 1`), CUDA 13.0, OpenMPI 5.0.11 CUDA-Aware, UCX 1.22.0 e NCCL 2.32.7.1.
* **Integração no `llm.c`:** patch mínimo em 4 pontos de `llmc/zero.cuh`, mantendo o sincronismo de *streams* (`cudaEventRecord`/`cudaStreamWaitEvent`) e compilação em `FP32` (`-DENABLE_FP32`).
* **Módulo `codigos/rma_backend.cuh`:**
  * Janela persistente `MPI_Win` de **80 MB** pré-alocada na VRAM.
  * *Ring AllReduce* genérico ($P \ge 2$) em duas fases (*Reduce-Scatter* + *AllGather*) com `MPI_Put` direto VRAM→VRAM e kernels CUDA próprios (`rma_add_kernel` e `rma_scale_kernel`).
  * 5 modos selecionáveis via `LLMC_COMM_BACKEND`: `HOST_STAGED`, `MPI_RMA` (ativo com `MPI_Win_fence`), `MPI_RMA_PASSIVE` (`lock_all` + `flush` + barreiras), `NCCL` (nativo) e `HYBRID` (limiar de 64 KiB com separação de `ncclGroup`).

### Resumo dos Resultados (GPT-2 124M, FP32, `B=4, T=512, D=4096`, 20 passos)

| Configuração | Tempo ± DP (ms) | Vazão (tok/s) | Speedup | Eficiência | Dif. Loss vs. NCCL |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 1 GPU (Serial) | 991,07 ± 19,42 | 4201,1 | 1,000× | 100,0% | — |
| `HOST_STAGED` | 843,76 ± 13,16 | 4882,8 | 1,175× | 58,7% | 0,000000 |
| **`MPI_RMA` (Ativo)** | **704,36 ± 11,88** | **5880,1** | **1,407×** | **70,4%** | **0,000000** |
| `MPI_RMA_PASSIVE` | 770,52 ± 14,08 | 5376,4 | 1,286× | 64,3% | 0,000000 |
| `NCCL` (Nativo) | 664,92 ± 2,28 | 6158,7 | 1,491× | 74,5% | Referência |
| `HYBRID` (64 KiB) | 717,32 ± 9,39 | 5752,2 | 1,382× | 69,1% | 0,000000 |

* **Ganho sobre `HOST_STAGED`:** `MPI_RMA` reduziu o tempo por passo em **16,52%**, aumentou a vazão em **+20,42%** (atingindo **95,5%** do NCCL), elevou o uso médio das GPUs de `67,5%` para `76,9%` e aumentou a eficiência energética em **+17,21%** (`40,56` → `47,54 tok/J`).
* **Microbenchmark ($\alpha$-$\beta$):** nos tensores grandes (até 147,2 MiB), `MPI_RMA` atingiu **4,49 GB/s** de *Bus Bandwidth* (`2,66×` o `HOST_STAGED` e acima dos `4,06 GB/s` do `NCCL` em `PHB`). Nos tensores pequenos (3–12 KiB), a latência fixa do *control path* na CPU (`325,94 µs` vs. `43,22 µs` do `NCCL`) explicou o comportamento do modo `HYBRID`.

![Throughput e Speedup Multi-GPU](ambiente-kaggle-fase-2/resultados/figures/fig3_throughput_speedup.png)
![Bus Bandwidth por Tamanho de Tensor](ambiente-kaggle-fase-2/resultados/figures/fig2_busbw.png)

---

## Como Reproduzir

* **Fase 1 (Google Colab):** abra `ambiente-fase-1/Fase1_llmc.ipynb`, selecione um runtime com GPU (Tesla T4) e execute as células em sequência.
* **Fase 2 (Kaggle Notebooks):** importe `ambiente-kaggle-fase-2/Fase2_llmc.ipynb`, habilite `Accelerator: GPU T4 x2` e `Internet: On`, e execute as células em sequência. Ao final, o notebook gera `ambiente-kaggle-fase-2.zip` apenas com `codigos/`, `documentacao/` e `resultados/`.