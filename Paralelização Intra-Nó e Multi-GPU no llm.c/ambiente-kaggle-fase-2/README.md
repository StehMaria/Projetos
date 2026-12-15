# Fase 2 — Comunicação Multi-GPU com MPI-3 RMA no llm.c

## Objetivo

Interceptar a operação coletiva de redução de gradientes (`AllReduce`) no projeto `llm.c` e implementar um backend próprio de comunicação multi-GPU utilizando **MPI-3 RMA (Remote Memory Access) GPU-Direct**, comparando diferentes estratégias de movimentação de dados e sincronização entre placas NVIDIA Tesla T4.

## Código de referência

Repositório original: https://github.com/karpathy/llm.c

Arquivo analisado: `llmc/zero.cuh`

Função interceptada: `multi_gpu_async_reduce_gradient()`

Módulo implementado: `codigos/rma_backend.cuh`

## Estratégias implementadas

### `HOST_STAGED` (Piso de referência)

Cópia explícita dos gradientes da memória da GPU para a memória RAM *pinned* do *host* (`cudaMemcpyDeviceToHost`), redução coletiva na CPU via `MPI_Allreduce` e retorno do resultado para a VRAM (`cudaMemcpyHostToDevice`).

### `MPI_RMA` (Ring AllReduce GPU-Direct Ativo)

Implementação autoral de um **Ring AllReduce** genérico para $P \ge 2$ GPUs dividindo cada tensor em $P$ fatias (*chunks*) e operando diretamente entre memórias de vídeo (VRAM $\rightarrow$ VRAM) sem passar pela RAM da CPU:

```cpp
// Fase 1: Reduce-Scatter no anel (P - 1 passos)
rma_put_sync(d_buf + chunk_off(send_c), chunk_len(send_c) * sizeof(float), next_rank);
rma_add_kernel<<<blocks, threads, 0, stream>>>(d_buf + chunk_off(recv_c), d_recv, rlen);
```

- **Janela persistente na VRAM:** pré-alocação de `80 MB` (`MPI_Win_create`) para evitar o custo de criar e destruir janelas MPI a cada um dos 148 tensores por passo.
- **Sincronização ativa:** épocas coletivas com `MPI_Win_fence` utilizando asserções `MPI_MODE_NOPRECEDE` e `MPI_MODE_NOSUCCEED`.
- **Kernels CUDA auxiliares:** `rma_add_kernel` e `rma_scale_kernel` (256 threads/bloco) executam a soma parcial e a média (`1/P`) diretamente na GPU.

### `MPI_RMA_PASSIVE` (Ring AllReduce GPU-Direct Passivo)

Mesmo algoritmo em anel em VRAM, substituindo `MPI_Win_fence` por janela aberta continuamente (`MPI_Win_lock_all`) e conclusão unilateral via `MPI_Win_flush` cercada por barreiras (`MPI_Barrier`) para evitar sobrescrita no deslocamento `0` da janela remota.

### `NCCL` e `HYBRID`

- **`NCCL`:** biblioteca coletiva nativa da NVIDIA utilizada como teto de referência (*baseline*).
- **`HYBRID`:** roteamento por tamanho de tensor (limiar de `64 KiB`), separando chamadas NCCL (dentro de `ncclGroupStart/End`) das chamadas MPI bloqueantes (fora do grupo) para evitar *deadlock*.

## Ambiente experimental

- Kaggle Notebooks (2× GPU)
- 2× NVIDIA Tesla T4 (16 GB VRAM cada, arquitetura Turing `sm_75`)
- Interconexão PCIe Gen3 x16 (topologia `PHB`, pico teórico unidirecional de 15,75 GB/s)
- CUDA 13.0
- OpenMPI 5.0.11 (CUDA-Aware) + UCX 1.22.0 (`cuda_ipc`) + NCCL

## Configuração dos experimentos

- Modelo: GPT-2 124M em precisão simples (`FP32`, 148 tensores de gradiente por passo)
- Dataset: `tinyshakespeare`
- Micro-batch (`B`): 4 | Comprimento de sequência (`T`): 512
- Lote global fixo (`D`): 4.096 tokens (`grad_accum = 2` em 1 GPU; `grad_accum = 1` em 2 GPUs)
- Passos de treinamento: 20
- Microbenchmark: 9 tamanhos reais de tensores do GPT-2 (de 3 KiB a 147,2 MiB), 10 aquecimentos e 40 iterações cronometradas

## Resultados do Microbenchmark (2× Tesla T4)

| Backend | Latência 3 KiB ($\alpha$, $\mu$s) | Banda Assintótica OLS (GB/s) | Pico BusBW (GB/s) | % Pico PCIe |
|---|---:|---:|---:|---:|
| `HOST_STAGED` | 45,35 | 1,03 | 1,69 | 10,7% |
| `MPI_RMA` | 325,90 | 4,53 | 4,49 | 28,5% |
| `MPI_RMA_PASSIVE` | 323,58 | 4,53 | 4,49 | 28,5% |
| `NCCL` | 43,20 | 4,06 | 4,06 | 25,8% |
| `HYBRID` | 324,81 | 4,06 | 4,06 | 25,8% |

![Largura de Banda Efetiva](resultados/figures/fig2_busbw.png)

## Resultados do Treinamento Fim-a-Fim (GPT-2 124M)

| Configuração | Tempo / Passo (ms) | Vazão (tok/s) | Speedup | Eficiência | Uso GPU (%) | Eficiência (tok/J) |
|---|---:|---:|---:|---:|---:|---:|
| 1 GPU (Serial) | 991,07 | 4.201,0 | 1,000× | 100,0% | — | — |
| `HOST_STAGED` | 843,76 | 4.883,2 | 1,175× | 58,7% | 67,5% | 40,56 |
| `MPI_RMA` (Ativo) | 704,36 | 5.880,1 | 1,407× | 70,4% | 76,9% | 47,54 |
| `MPI_RMA_PASSIVE` | 770,52 | 5.376,4 | 1,286× | 64,3% | 73,1% | 43,89 |
| `NCCL` (Nativo) | 664,92 | 6.159,3 | 1,491× | 74,5% | 80,2% | 49,31 |
| `HYBRID` | 717,32 | 5.752,1 | 1,382× | 69,1% | 76,0% | 46,35 |

Ganho do `MPI_RMA` GPU-Direct sobre o `HOST_STAGED`: **+20,4%** na vazão (atingindo **95,5%** do desempenho do NCCL nativo) e **+17,2%** em eficiência energética (`tokens/Joule`).

![Desempenho no Treinamento](resultados/figures/fig3_throughput_speedup.png)

## Validação

- **Smoke test P2P:** `cudaDeviceCanAccessPeer(0, 1) = 1` confirmado e transferência direta `MPI_Put` VRAM $\rightarrow$ VRAM aprovada (`test_cuda_rma.cu`).
- **Corretude numérica no treino:** diferença absoluta máxima de *loss* igual a **`0,000000`** frente ao `NCCL` ao longo dos 20 passos em todos os modos avaliados, comprovando ausência de condições de corrida.

![Validação Numérica da Loss](resultados/figures/fig4_corretude_loss.png)

## Reprodução

1. Abra o notebook `Fase2_llmc.ipynb` no Kaggle com o acelerador **`GPU T4 x2`** e **Internet ativada**.
2. Execute as células em sequência (instalação do OpenMPI CUDA-Aware/UCX, *smoke test*, *patch* em `llmc/zero.cuh`, compilação, microbenchmark, treinamento nos 5 modos e geração dos gráficos).
3. As variáveis de ambiente `LLMC_COMM_BACKEND` e `LLMC_RMA_THRESHOLD` permitem alternar o modo de comunicação sem recompilar o código.

## Considerações finais

- **Caminho de dados vs. caminho de controle:** eliminar a cópia intermediária via RAM elevou a largura de banda efetiva em tensores grandes para `4,49 GB/s` (`2,66×` sobre `HOST_STAGED`, superando o `NCCL` neste barramento). Nos tensores pequenos (`3–12 KiB`), porém, a coordenação via CPU (`MPI_Win_fence` e `cudaStreamSynchronize`) impõe latência fixa ($\alpha \approx 326\,\mu\text{s}$).
- **Sincronização ativa vs. passiva:** o modo ativo com `MPI_Win_fence` e asserções superou o modo passivo (`704,36 ms` vs. `770,52 ms`) devido ao custo das barreiras extras necessárias para proteger o buffer único no modo passivo.
- **Limitações e trabalhos futuros:** a sincronização explícita da *stream* antes do `MPI_Put` garante consistência, mas impede sobreposição (*overlap*) entre computação e comunicação — evoluções naturais incluem *double-buffering* e comunicação iniciada diretamente pela GPU (NVSHMEM).

## Referências

- https://github.com/karpathy/llm.c
- https://www.mpi-forum.org/docs/mpi-3.1/mpi31-report/node261.htm (MPI-3 One-Sided Communications / RMA)
- https://openucx.readthedocs.io/
- https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/