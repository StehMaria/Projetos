#ifndef LLMC_RMA_BACKEND_CUH
#define LLMC_RMA_BACKEND_CUH

#include <cuda_runtime.h>
#include <mpi.h>
#include <nccl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Modos selecionaveis via LLMC_COMM_BACKEND (implementacao direta em FP32 para Tesla T4)
enum CommMode {
    MODE_NCCL = 0,
    MODE_HOST_STAGED = 1,
    MODE_MPI_RMA = 2,          // Sincronizacao ativa (MPI_Win_fence)
    MODE_MPI_RMA_PASSIVE = 3,  // Sincronizacao passiva (lock_all + flush)
    MODE_HYBRID = 4            // <= limiar: MPI_RMA | > limiar: NCCL
};

static struct {
    CommMode mode = MODE_NCCL;
    size_t hybrid_threshold = 65536; // 64 KiB padrao
    int rank = 0;
    int world_size = 1;
    bool initialized = false;

    // Janela MPI-3 RMA persistente direto na VRAM
    void* d_win_buf = nullptr;
    size_t win_bytes = 0;
    MPI_Win win = MPI_WIN_NULL;

    // Buffer pinned na RAM usado apenas no HOST_STAGED
    float* h_buf = nullptr;
    size_t h_buf_bytes = 0;

    size_t rma_calls = 0;
    size_t nccl_calls = 0;
} g_rma;

#define RMA_CUDA_CHECK(call) do {                                             \
    cudaError_t err = (call);                                                 \
    if (err != cudaSuccess) {                                                 \
        fprintf(stderr, "[RMA CUDA ERROR] %s:%d: %s\n",                       \
                __FILE__, __LINE__, cudaGetErrorString(err));                 \
        MPI_Abort(MPI_COMM_WORLD, 1);                                         \
    }                                                                         \
} while (0)

// ============================================================================
// 1. Kernels CUDA de reducao direta na VRAM (evita voltar dados para a CPU)
// ============================================================================

__global__ void rma_add_kernel(float* __restrict__ dst, const float* __restrict__ src, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void rma_scale_kernel(float* __restrict__ dst, float scale, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) dst[i] *= scale;
}

// ============================================================================
// 2. Janela persistente na VRAM (MPI_Win) e ciclo de vida do backend
// ============================================================================

static void rma_ensure_window(size_t needed_bytes) {
    if (needed_bytes <= g_rma.win_bytes && g_rma.d_win_buf != nullptr) return;

    if (g_rma.win != MPI_WIN_NULL) {
        if (g_rma.mode == MODE_MPI_RMA_PASSIVE) MPI_Win_unlock_all(g_rma.win);
        MPI_Win_free(&g_rma.win);
    }
    if (g_rma.d_win_buf != nullptr) RMA_CUDA_CHECK(cudaFree(g_rma.d_win_buf));

    size_t alloc_bytes = (needed_bytes < 16 * 1024 * 1024) ? (16 * 1024 * 1024) : needed_bytes;
    RMA_CUDA_CHECK(cudaMalloc(&g_rma.d_win_buf, alloc_bytes));
    RMA_CUDA_CHECK(cudaMemset(g_rma.d_win_buf, 0, alloc_bytes));
    RMA_CUDA_CHECK(cudaDeviceSynchronize());

    MPI_Win_create(g_rma.d_win_buf, (MPI_Aint)alloc_bytes, 1,
                   MPI_INFO_NULL, MPI_COMM_WORLD, &g_rma.win);
    if (g_rma.mode == MODE_MPI_RMA_PASSIVE) MPI_Win_lock_all(0, g_rma.win);
    g_rma.win_bytes = alloc_bytes;
}

static void rma_ensure_host_buf(size_t needed_bytes) {
    if (needed_bytes <= g_rma.h_buf_bytes && g_rma.h_buf != nullptr) return;
    if (g_rma.h_buf != nullptr) RMA_CUDA_CHECK(cudaFreeHost(g_rma.h_buf));
    RMA_CUDA_CHECK(cudaMallocHost(&g_rma.h_buf, needed_bytes));
    g_rma.h_buf_bytes = needed_bytes;
}

static void rma_backend_init(int rank, int world_size, int local_device) {
    if (g_rma.initialized) return;
    g_rma.rank = rank;
    g_rma.world_size = world_size;

    const char* env_mode = getenv("LLMC_COMM_BACKEND");
    if (env_mode != nullptr) {
        if (strcmp(env_mode, "HOST_STAGED") == 0)          g_rma.mode = MODE_HOST_STAGED;
        else if (strcmp(env_mode, "MPI_RMA") == 0)         g_rma.mode = MODE_MPI_RMA;
        else if (strcmp(env_mode, "MPI_RMA_PASSIVE") == 0) g_rma.mode = MODE_MPI_RMA_PASSIVE;
        else if (strcmp(env_mode, "HYBRID") == 0)          g_rma.mode = MODE_HYBRID;
        else                                               g_rma.mode = MODE_NCCL;
    }

    const char* env_thresh = getenv("LLMC_RMA_THRESHOLD");
    if (env_thresh != nullptr) g_rma.hybrid_threshold = (size_t)atol(env_thresh);

    // Habilita acesso direto P2P entre GPUs quando o hardware suporta
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count > 1) {
        for (int peer = 0; peer < dev_count; ++peer) {
            if (peer == local_device) continue;
            int can_p2p = 0;
            cudaDeviceCanAccessPeer(&can_p2p, local_device, peer);
            if (can_p2p) {
                cudaError_t err = cudaDeviceEnablePeerAccess(peer, 0);
                if (err == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
            }
        }
    }

    // Pre-aloca janela fixa de 80 MB na VRAM para evitar recriar MPI_Win a cada tensor
    if (world_size > 1 && (g_rma.mode == MODE_MPI_RMA ||
                           g_rma.mode == MODE_MPI_RMA_PASSIVE ||
                           g_rma.mode == MODE_HYBRID)) {
        rma_ensure_window(80 * 1024 * 1024);
    }

    if (rank == 0) {
        const char* names[] = {"NCCL", "HOST_STAGED", "MPI_RMA_FENCE", "MPI_RMA_PASSIVE", "HYBRID"};
        printf("[RMA-BACKEND] Modo: %s | GPUs: %d | Threshold: %zu B\n",
               names[g_rma.mode], world_size, g_rma.hybrid_threshold);
    }
    g_rma.initialized = true;
}

static void rma_backend_free() {
    if (!g_rma.initialized) return;
    if (g_rma.rank == 0) {
        printf("[RMA-BACKEND] Chamadas RMA: %zu | Chamadas NCCL: %zu\n",
               g_rma.rma_calls, g_rma.nccl_calls);
    }
    if (g_rma.win != MPI_WIN_NULL) {
        if (g_rma.mode == MODE_MPI_RMA_PASSIVE) MPI_Win_unlock_all(g_rma.win);
        MPI_Win_free(&g_rma.win);
        g_rma.win = MPI_WIN_NULL;
    }
    if (g_rma.d_win_buf != nullptr) { cudaFree(g_rma.d_win_buf); g_rma.d_win_buf = nullptr; }
    if (g_rma.h_buf != nullptr)     { cudaFreeHost(g_rma.h_buf); g_rma.h_buf = nullptr; }
    g_rma.initialized = false;
}

// ============================================================================
// 3. Sincronizacao MPI-3 RMA (Ativa vs. Passiva) e Algoritmos AllReduce
// ============================================================================

static inline void rma_put_sync(const void* send_ptr, size_t nbytes, int target_rank) {
    if (g_rma.mode == MODE_MPI_RMA_PASSIVE) {
        // Passivo: barreiras evitam sobrescrever o offset 0 antes da leitura do vizinho
        MPI_Barrier(MPI_COMM_WORLD);
        MPI_Put(send_ptr, (int)nbytes, MPI_BYTE, target_rank, 0, (int)nbytes, MPI_BYTE, g_rma.win);
        MPI_Win_flush(target_rank, g_rma.win);
        MPI_Barrier(MPI_COMM_WORLD);
    } else {
        // Ativo: epoca coletiva com assercoes para reduzir overhead de sincronizacao
        MPI_Win_fence(MPI_MODE_NOPRECEDE, g_rma.win);
        MPI_Put(send_ptr, (int)nbytes, MPI_BYTE, target_rank, 0, (int)nbytes, MPI_BYTE, g_rma.win);
        MPI_Win_fence(MPI_MODE_NOSUCCEED, g_rma.win);
    }
}

// Piso de referencia: copia VRAM -> RAM, reduz na CPU via MPI e devolve RAM -> VRAM
static void allreduce_host_staged(float* d_buf, size_t nelem, cudaStream_t stream, bool do_avg) {
    size_t nbytes = nelem * sizeof(float);
    rma_ensure_host_buf(nbytes);

    RMA_CUDA_CHECK(cudaMemcpyAsync(g_rma.h_buf, d_buf, nbytes, cudaMemcpyDeviceToHost, stream));
    RMA_CUDA_CHECK(cudaStreamSynchronize(stream));

    MPI_Allreduce(MPI_IN_PLACE, g_rma.h_buf, (int)nelem, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
    if (do_avg) {
        float inv_p = 1.0f / (float)g_rma.world_size;
        for (size_t i = 0; i < nelem; ++i) g_rma.h_buf[i] *= inv_p;
    }

    RMA_CUDA_CHECK(cudaMemcpyAsync(d_buf, g_rma.h_buf, nbytes, cudaMemcpyHostToDevice, stream));
    RMA_CUDA_CHECK(cudaStreamSynchronize(stream));
    g_rma.rma_calls++;
}

// Nucleo paralelo: Ring AllReduce direto em VRAM via MPI-3 RMA + kernels CUDA
static void allreduce_mpi_rma_ring(float* d_buf, size_t nelem, cudaStream_t stream, bool do_avg) {
    int P = g_rma.world_size;
    int r = g_rma.rank;
    if (P <= 1 || nelem == 0) return;

    // Fallback simples se o tensor tiver menos elementos do que GPUs
    if (nelem < (size_t)P) {
        allreduce_host_staged(d_buf, nelem, stream, do_avg);
        return;
    }

    // Garante que o backward terminou de gravar os gradientes antes do MPI_Put
    RMA_CUDA_CHECK(cudaStreamSynchronize(stream));

    // Particiona o tensor em P fatias (chunks), distribuindo eventual resto
    size_t base = nelem / (size_t)P;
    size_t rem  = nelem % (size_t)P;
    auto chunk_off = [&](int c) { return (size_t)c * base + ((size_t)c < rem ? (size_t)c : rem); };
    auto chunk_len = [&](int c) { return base + ((size_t)c < rem ? 1 : 0); };

    rma_ensure_window((base + 1) * sizeof(float));
    float* d_recv = (float*)g_rma.d_win_buf;
    int next_rank = (r + 1) % P;
    const int threads = 256;

    // FASE 1: Reduce-Scatter no anel (P - 1 passos)
    for (int s = 0; s < P - 1; ++s) {
        int send_c = (r - s + P) % P;
        int recv_c = (r - s - 1 + P) % P;

        rma_put_sync(d_buf + chunk_off(send_c), chunk_len(send_c) * sizeof(float), next_rank);

        size_t rlen = chunk_len(recv_c);
        int blocks = (int)((rlen + threads - 1) / threads);
        rma_add_kernel<<<blocks, threads, 0, stream>>>(d_buf + chunk_off(recv_c), d_recv, rlen);
        RMA_CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    // FASE 2: AllGather no anel (P - 1 passos)
    for (int s = 0; s < P - 1; ++s) {
        int send_c = (r - s + 1 + P) % P;
        int recv_c = (r - s + P) % P;

        rma_put_sync(d_buf + chunk_off(send_c), chunk_len(send_c) * sizeof(float), next_rank);

        size_t rbytes = chunk_len(recv_c) * sizeof(float);
        RMA_CUDA_CHECK(cudaMemcpyAsync(d_buf + chunk_off(recv_c), d_recv, rbytes,
                                       cudaMemcpyDeviceToDevice, stream));
        RMA_CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    // Media final em paralelo na GPU (equivalente ao ncclAvg)
    if (do_avg) {
        int blocks = (int)((nelem + threads - 1) / threads);
        rma_scale_kernel<<<blocks, threads, 0, stream>>>(d_buf, 1.0f / (float)P, nelem);
        RMA_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    g_rma.rma_calls++;
}

// ============================================================================
// 4. Despachantes (Microbenchmark e Integracao com llmc/zero.cuh)
// ============================================================================

static void rma_dispatch_allreduce(float* d_buf, size_t nelem, ncclDataType_t nccl_dtype,
                                   ncclComm_t nccl_comm, cudaStream_t stream, bool do_avg = true) {
    if (g_rma.world_size <= 1) return;

    CommMode active = g_rma.mode;
    if (active == MODE_HYBRID) {
        active = (nelem * sizeof(float) <= g_rma.hybrid_threshold) ? MODE_MPI_RMA : MODE_NCCL;
    }

    if (active == MODE_HOST_STAGED) {
        allreduce_host_staged(d_buf, nelem, stream, do_avg);
    } else if (active == MODE_MPI_RMA || active == MODE_MPI_RMA_PASSIVE) {
        allreduce_mpi_rma_ring(d_buf, nelem, stream, do_avg);
    } else {
        ncclAllReduce(d_buf, d_buf, nelem, nccl_dtype, do_avg ? ncclAvg : ncclSum, nccl_comm, stream);
        g_rma.nccl_calls++;
    }
}

// Separa chamadas NCCL (dentro de ncclGroup) das chamadas MPI bloqueantes (evita deadlock no HYBRID)
template <size_t N>
static void rma_dispatch_gradient_group(float* const (&pointers)[N],
                                        const size_t (&pointers_sizes)[N],
                                        ncclDataType_t nccl_dtype,
                                        ncclComm_t nccl_comm,
                                        cudaStream_t stream,
                                        bool do_avg = true) {
    if (g_rma.world_size <= 1) return;

    // Passo 1: agrupa todos os tensores NCCL dentro de ncclGroupStart/End
    bool has_nccl = false;
    for (size_t i = 0; i < N; ++i) {
        size_t nbytes = pointers_sizes[i] * sizeof(float);
        bool use_nccl = (g_rma.mode == MODE_NCCL) ||
                        (g_rma.mode == MODE_HYBRID && nbytes > g_rma.hybrid_threshold);
        if (use_nccl) {
            if (!has_nccl) { ncclGroupStart(); has_nccl = true; }
            ncclAllReduce(pointers[i], pointers[i], pointers_sizes[i],
                          nccl_dtype, do_avg ? ncclAvg : ncclSum, nccl_comm, stream);
            g_rma.nccl_calls++;
        }
    }
    if (has_nccl) ncclGroupEnd();

    // Passo 2: executa tensores HOST_STAGED ou MPI_RMA fora do ncclGroup
    for (size_t i = 0; i < N; ++i) {
        size_t nbytes = pointers_sizes[i] * sizeof(float);
        CommMode active = g_rma.mode;
        if (active == MODE_HYBRID) {
            if (nbytes > g_rma.hybrid_threshold) continue;
            active = MODE_MPI_RMA;
        } else if (active == MODE_NCCL) {
            continue;
        }

        if (active == MODE_HOST_STAGED) {
            allreduce_host_staged(pointers[i], pointers_sizes[i], stream, do_avg);
        } else {
            allreduce_mpi_rma_ring(pointers[i], pointers_sizes[i], stream, do_avg);
        }
    }
}

#endif // LLMC_RMA_BACKEND_CUH
