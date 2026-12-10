#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <mma.h>
#include <c10/cuda/CUDAStream.h>

using namespace nvcuda;

// Streaming (Evict-First) 128-bit load for large weights W that are read once per call.
__device__ __forceinline__ float4 load_cs_f4(const float4* ptr) {
    float4 v;
    asm volatile("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr));
    return v;
}

// Cache-All 128-bit load for small activations X reused across all N_valid output rows.
__device__ __forceinline__ float4 load_ca_f4(const float4* ptr) {
    float4 v;
    asm volatile("ld.global.ca.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ void store_f4(__nv_bfloat16* dst, float4 v) {
    *reinterpret_cast<float4*>(dst) = v;
}

__device__ __forceinline__ void fma_bf16x8(float4 xv, float4 wv, float& acc) {
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 xf = __bfloat1622float2(x2[j]);
        float2 wf = __bfloat1622float2(w2[j]);
        acc += xf.x * wf.x + xf.y * wf.y;
    }
}

// Matches vLLM production rounding boundary: round FP32 dot product to BF16 before SiLU(x / hc_count).
__device__ __forceinline__ void store_epilogue(
    float val, int m, int row, int rank, int hc_count,
    __nv_bfloat16* Out_low, __nv_bfloat16* Out_inj
) {
    __nv_bfloat16 x_bf16 = __float2bfloat16(val);
    if (row < rank) {
        float z = __bfloat162float(x_bf16) / (float)hc_count;
        float y = z / (1.0f + expf(-z));
        Out_low[(size_t)m * rank + row] = __float2bfloat16(y);
    } else {
        Out_inj[(size_t)m * hc_count + (row - rank)] = x_bf16;
    }
}

// Track A (Small-M, M <= 2): 1 CTA (256 threads = 8 warps) per (m, output_row).
// Issues 4 independent 128-bit streaming loads per thread before FMA (high MLP) to hit 99% A800 roof.
__global__ void hc_down_sm80_ilp256_u4_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ Out_low,
    __nv_bfloat16* __restrict__ Out_inj,
    int M, int K, int rank, int hc_count
) {
    constexpr int THREADS = 256;
    constexpr int UNROLL  = 4;
    int m    = blockIdx.y;
    int row  = blockIdx.x;
    int tid  = threadIdx.x;
    int warp = tid / 32;
    int lane = tid % 32;
    int N_valid = rank + hc_count;
    if (m >= M || row >= N_valid) return;

    const float4* x_vec = reinterpret_cast<const float4*>(X + (size_t)m * K);
    const float4* w_vec = reinterpret_cast<const float4*>(W + (size_t)row * K);
    int num_vec = K / 8;

    float acc = 0.0f;
    int i = tid;
    constexpr int step = THREADS * UNROLL;
    for (; i + THREADS * (UNROLL - 1) < num_vec; i += step) {
        float4 wv[UNROLL];
        float4 xv[UNROLL];
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            wv[u] = load_cs_f4(w_vec + i + u * THREADS);
            xv[u] = load_ca_f4(x_vec + i + u * THREADS);
        }
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            fma_bf16x8(xv[u], wv[u], acc);
        }
    }
    for (; i < num_vec; i += THREADS) {
        fma_bf16x8(load_ca_f4(x_vec + i), load_cs_f4(w_vec + i), acc);
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffff, acc, offset);
    }

    __shared__ float smem[8];
    if (lane == 0) smem[warp] = acc;
    __syncthreads();

    if (warp == 0) {
        float val = (lane < 8) ? smem[lane] : 0.0f;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            val += __shfl_down_sync(0xffffffff, val, offset);
        }
        if (lane == 0) {
            store_epilogue(val, m, row, rank, hc_count, Out_low, Out_inj);
        }
    }
}

// Track B (Medium-M, 3 <= M <= 16): SM80 BF16 Tensor Core WMMA 16x16x16 + Split-K + single-pass epilogue.
template <int SPLIT_K>
__global__ void hc_down_sm80_tc_wmma_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ Out_low,
    __nv_bfloat16* __restrict__ Out_inj,
    float* __restrict__ partial,
    int* __restrict__ counter,
    int M, int K, int rank, int hc_count
) {
    constexpr int BM = 16;
    constexpr int BN = 16;
    constexpr int BK = 64;
    constexpr int LD = 72; // +8 BF16 (16-byte) stride padding to eliminate shared-memory bank conflicts

    int n_tile = blockIdx.x;
    int sk     = blockIdx.y;
    int m_tile = blockIdx.z;
    int tid    = threadIdx.x;
    int warp   = tid / 32;

    int N_valid = rank + hc_count;
    int m_base  = m_tile * BM;
    int n_base  = n_tile * BN;

    int k_per_sk = K / SPLIT_K;
    int k_start  = sk * k_per_sk;
    int k_end    = (sk == SPLIT_K - 1) ? K : (k_start + k_per_sk);

    __shared__ __align__(16) union {
        struct {
            __nv_bfloat16 sX[BM][LD];
            __nv_bfloat16 sW[BN][LD];
        } ab;
        float c[4][256];
    } smem;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    int row_load = tid / 8;         // 0..15
    int col_load = (tid % 8) * 8;   // 0, 8, ..., 56

    for (int k0 = k_start; k0 < k_end; k0 += BK) {
        int gm = m_base + row_load;
        int gn = n_base + row_load;
        int gk = k0 + col_load;

        float4 xv = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 wv = make_float4(0.f, 0.f, 0.f, 0.f);
        if (gm < M) {
            xv = load_ca_f4(reinterpret_cast<const float4*>(X + (size_t)gm * K + gk));
        }
        if (gn < N_valid) {
            wv = load_cs_f4(reinterpret_cast<const float4*>(W + (size_t)gn * K + gk));
        }
        store_f4(&smem.ab.sX[row_load][col_load], xv);
        store_f4(&smem.ab.sW[row_load][col_load], wv);
        __syncthreads();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b_frag;
        wmma::load_matrix_sync(a_frag, &smem.ab.sX[0][warp * 16], LD);
        wmma::load_matrix_sync(b_frag, &smem.ab.sW[0][warp * 16], LD);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        __syncthreads();
    }

    wmma::store_matrix_sync(smem.c[warp], c_frag, 16, wmma::mem_row_major);
    __syncthreads();

    int grid_n  = (N_valid + BN - 1) / BN;
    int tile_id = m_tile * grid_n + n_tile;
    float* p_dst = partial + ((size_t)tile_id * SPLIT_K + sk) * 256;

    #pragma unroll
    for (int e = 0; e < 2; ++e) {
        int idx = tid + e * 128;
        p_dst[idx] = smem.c[0][idx] + smem.c[1][idx] + smem.c[2][idx] + smem.c[3][idx];
    }

    // Critical memory ordering: ALL 128 writing threads must execute __threadfence()
    // BEFORE __syncthreads() + tid==0 atomicAdd() so the last retiring CTA sees every
    // partial sum in L2/global memory (caught during code review!).
    __threadfence();
    __shared__ int is_last;
    __syncthreads();
    if (tid == 0) {
        is_last = (atomicAdd(&counter[tile_id], 1) == SPLIT_K - 1) ? 1 : 0;
    }
    __syncthreads();

    if (is_last) {
        const float* p_base = partial + (size_t)tile_id * SPLIT_K * 256;
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
            int idx     = tid + e * 128;
            int local_m = idx / 16;
            int local_n = idx % 16;
            int gm      = m_base + local_m;
            int gn      = n_base + local_n;
            if (gm < M && gn < N_valid) {
                float total = 0.0f;
                #pragma unroll
                for (int s = 0; s < SPLIT_K; ++s) {
                    total += __ldcg(&p_base[s * 256 + idx]);
                }
                store_epilogue(total, gm, gn, rank, hc_count, Out_low, Out_inj);
            }
        }
        __syncthreads();
        if (tid == 0) counter[tile_id] = 0;
    }
}

void launch_hc_down_silu_sm80(
    torch::Tensor X, torch::Tensor W,
    torch::Tensor Out_low, torch::Tensor Out_inj,
    torch::Tensor partial, torch::Tensor counter,
    int rank, int hc_count
) {
    int M = X.size(0), K = X.size(1), N_valid = rank + hc_count;
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    auto xp = reinterpret_cast<const __nv_bfloat16*>(X.data_ptr<at::BFloat16>());
    auto wp = reinterpret_cast<const __nv_bfloat16*>(W.data_ptr<at::BFloat16>());
    auto lp = reinterpret_cast<__nv_bfloat16*>(Out_low.data_ptr<at::BFloat16>());
    auto ip = reinterpret_cast<__nv_bfloat16*>(Out_inj.data_ptr<at::BFloat16>());

    if (M <= 2) {
        TORCH_CHECK(K % 8 == 0, "ilp256_u4 requires K divisible by 8 (128-bit BF16x8 vectorization)");
        hc_down_sm80_ilp256_u4_kernel<<<dim3(N_valid, M), 256, 0, stream>>>(
            xp, wp, lp, ip, M, K, rank, hc_count);
    } else {
        TORCH_CHECK(K % (32 * 64) == 0, "tc_wmma_sk32 requires K divisible by SPLIT_K * BK (2048)");
        int grid_m = (M + 15) / 16;
        int grid_n = (N_valid + 15) / 16;
        hc_down_sm80_tc_wmma_kernel<32><<<dim3(grid_n, 32, grid_m), 128, 0, stream>>>(
            xp, wp, lp, ip, partial.data_ptr<float>(), counter.data_ptr<int>(),
            M, K, rank, hc_count);
    }
}
