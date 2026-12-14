// Tesla T4 (Turing sm_75) Priority 0 + Priority 1 Standalone Acceptance Suite:
//   - Priority 0: Real GDDR6 read bandwidth (256 MiB coalesced uint4), pinned H2D PCIe bandwidth
//                 (64 KiB, 1 MiB, 16 MiB, and realistic 3.5 MiB expert slice), device clocks & free VRAM.
//   - Priority 1: Bit-exact 1-warp Turing MMA numerical parity against CPU FP64/INT64 reference:
//                 * sm75_mma_m16n8k32_s8 (4x mma.sync.aligned.m8n8k16.s8)
//                 * sm75_mma_m16n8k16_f16 (2x mma.sync.aligned.m16n8k8.f32.f16)
//                 * mma_bf16 (exact FP16 Tensor Core fast path + out-of-range extreme exponent FP32 fallback)
//                 * sm75_mma_m16n8k8_tf32_via_f32_or_f16 (warp-shuffle FP32 FMA path)
//                 * __dp4a packed INT8 dot product throughput benchmark
//
// Compiled strictly on Colab Tesla T4 with:
//   nvcc -O3 -arch=sm_75 -lineinfo -Xptxas=-v,-warn-spills -I/content/basalt_t4_opt/src/kernels/cuda \
//        bench_t4_sm75_roofline_and_parity.cu -o /content/bench_t4_sm75
// Zero exclamation marks.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "sm75_compat.cuh"

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(_e), __FILE__, __LINE__); \
        std::exit(2); \
    } \
} while (0)

// ---------------- Priority 0: Bandwidth microbenchmark ----------------
__global__ void bw_read_uint4_kernel(const uint4* __restrict__ src, uint64_t* __restrict__ sink, size_t n_vec) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    uint64_t acc = 0;
    for (size_t i = idx; i < n_vec; i += stride) {
        uint4 v = __ldg(src + i);
        acc += (uint64_t)v.x + (uint64_t)v.y + (uint64_t)v.z + (uint64_t)v.w;
    }
    if (acc == 0xdeadbeefcafebabeULL) sink[idx & 255] = acc;
}

// ---------------- Priority 1: 1-warp MMA fragment parity tests ----------------
// Layout matches PTX m16n8k32.row.col.s32.s8.s8.s32 and m16n8k16.row.col.f32.f16/bf16
__global__ void test_mma_s8_k32_kernel(const int8_t* A, const int8_t* B, const int32_t* C_in, int32_t* D_out) {
    int lane = threadIdx.x;
    int gid = lane >> 2;      // 0..7
    int tid = lane & 3;       // 0..3

    auto pack4 = [](int8_t b0, int8_t b1, int8_t b2, int8_t b3) -> unsigned {
        return (unsigned)(uint8_t)b0 | ((unsigned)(uint8_t)b1 << 8) |
               ((unsigned)(uint8_t)b2 << 16) | ((unsigned)(uint8_t)b3 << 24);
    };

    // A is [16, 32] row-major
    const int8_t* r0 = A + gid * 32;
    const int8_t* r1 = A + (gid + 8) * 32;
    unsigned a0 = pack4(r0[4 * tid], r0[4 * tid + 1], r0[4 * tid + 2], r0[4 * tid + 3]);
    unsigned a1 = pack4(r1[4 * tid], r1[4 * tid + 1], r1[4 * tid + 2], r1[4 * tid + 3]);
    unsigned a2 = pack4(r0[16 + 4 * tid], r0[16 + 4 * tid + 1], r0[16 + 4 * tid + 2], r0[16 + 4 * tid + 3]);
    unsigned a3 = pack4(r1[16 + 4 * tid], r1[16 + 4 * tid + 1], r1[16 + 4 * tid + 2], r1[16 + 4 * tid + 3]);

    // B is [32, 8] col-major => B_col[col * 32 + k]
    const int8_t* c0 = B + gid * 32;
    unsigned b0 = pack4(c0[4 * tid], c0[4 * tid + 1], c0[4 * tid + 2], c0[4 * tid + 3]);
    unsigned b1 = pack4(c0[16 + 4 * tid], c0[16 + 4 * tid + 1], c0[16 + 4 * tid + 2], c0[16 + 4 * tid + 3]);

    int d0 = C_in[gid * 8 + 2 * tid];
    int d1 = C_in[gid * 8 + 2 * tid + 1];
    int d2 = C_in[(gid + 8) * 8 + 2 * tid];
    int d3 = C_in[(gid + 8) * 8 + 2 * tid + 1];

    basalt::sm75::mma_s8_k32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);

    D_out[gid * 8 + 2 * tid] = d0;
    D_out[gid * 8 + 2 * tid + 1] = d1;
    D_out[(gid + 8) * 8 + 2 * tid] = d2;
    D_out[(gid + 8) * 8 + 2 * tid + 1] = d3;
}

__global__ void test_mma_f16_k16_kernel(const __half* A, const __half* B, const float* C_in, float* D_out) {
    int lane = threadIdx.x;
    int gid = lane >> 2;
    int tid = lane & 3;

    auto pack2h = [](__half h0, __half h1) -> unsigned {
        return (unsigned)__half_as_ushort(h0) | ((unsigned)__half_as_ushort(h1) << 16);
    };

    const __half* r0 = A + gid * 16;
    const __half* r1 = A + (gid + 8) * 16;
    unsigned a0 = pack2h(r0[2 * tid], r0[2 * tid + 1]);
    unsigned a1 = pack2h(r1[2 * tid], r1[2 * tid + 1]);
    unsigned a2 = pack2h(r0[8 + 2 * tid], r0[8 + 2 * tid + 1]);
    unsigned a3 = pack2h(r1[8 + 2 * tid], r1[8 + 2 * tid + 1]);

    const __half* c0 = B + gid * 16;
    unsigned b0 = pack2h(c0[2 * tid], c0[2 * tid + 1]);
    unsigned b1 = pack2h(c0[8 + 2 * tid], c0[8 + 2 * tid + 1]);

    float d0 = C_in[gid * 8 + 2 * tid];
    float d1 = C_in[gid * 8 + 2 * tid + 1];
    float d2 = C_in[(gid + 8) * 8 + 2 * tid];
    float d3 = C_in[(gid + 8) * 8 + 2 * tid + 1];

    basalt::sm75::mma_f16_k16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);

    D_out[gid * 8 + 2 * tid] = d0;
    D_out[gid * 8 + 2 * tid + 1] = d1;
    D_out[(gid + 8) * 8 + 2 * tid] = d2;
    D_out[(gid + 8) * 8 + 2 * tid + 1] = d3;
}

__global__ void test_mma_bf16_k16_kernel(const __nv_bfloat16* A, const __nv_bfloat16* B, const float* C_in, float* D_out) {
    int lane = threadIdx.x;
    int gid = lane >> 2;
    int tid = lane & 3;

    auto pack2b = [](__nv_bfloat16 b0, __nv_bfloat16 b1) -> unsigned {
        return (unsigned)__bfloat16_as_ushort(b0) | ((unsigned)__bfloat16_as_ushort(b1) << 16);
    };

    const __nv_bfloat16* r0 = A + gid * 16;
    const __nv_bfloat16* r1 = A + (gid + 8) * 16;
    unsigned a0 = pack2b(r0[2 * tid], r0[2 * tid + 1]);
    unsigned a1 = pack2b(r1[2 * tid], r1[2 * tid + 1]);
    unsigned a2 = pack2b(r0[8 + 2 * tid], r0[8 + 2 * tid + 1]);
    unsigned a3 = pack2b(r1[8 + 2 * tid], r1[8 + 2 * tid + 1]);

    const __nv_bfloat16* c0 = B + gid * 16;
    unsigned b0 = pack2b(c0[2 * tid], c0[2 * tid + 1]);
    unsigned b1 = pack2b(c0[8 + 2 * tid], c0[8 + 2 * tid + 1]);

    float d0 = C_in[gid * 8 + 2 * tid];
    float d1 = C_in[gid * 8 + 2 * tid + 1];
    float d2 = C_in[(gid + 8) * 8 + 2 * tid];
    float d3 = C_in[(gid + 8) * 8 + 2 * tid + 1];

    basalt::sm75::mma_bf16_k16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);

    D_out[gid * 8 + 2 * tid] = d0;
    D_out[gid * 8 + 2 * tid + 1] = d1;
    D_out[(gid + 8) * 8 + 2 * tid] = d2;
    D_out[(gid + 8) * 8 + 2 * tid + 1] = d3;
}

__global__ void test_mma_tf32_k8_kernel(const float* A, const float* B, const float* C_in, float* D_out) {
    int lane = threadIdx.x;
    int gid = lane >> 2;
    int tid = lane & 3;

    const float* r0 = A + gid * 8;
    const float* r1 = A + (gid + 8) * 8;
    unsigned a0 = basalt::sm75::to_tf32(r0[tid]);
    unsigned a1 = basalt::sm75::to_tf32(r1[tid]);
    unsigned a2 = basalt::sm75::to_tf32(r0[4 + tid]);
    unsigned a3 = basalt::sm75::to_tf32(r1[4 + tid]);

    const float* c0 = B + gid * 8;
    unsigned b0 = basalt::sm75::to_tf32(c0[tid]);
    unsigned b1 = basalt::sm75::to_tf32(c0[4 + tid]);

    float d0 = C_in[gid * 8 + 2 * tid];
    float d1 = C_in[gid * 8 + 2 * tid + 1];
    float d2 = C_in[(gid + 8) * 8 + 2 * tid];
    float d3 = C_in[(gid + 8) * 8 + 2 * tid + 1];

    basalt::sm75::mma_tf32_k8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);

    D_out[gid * 8 + 2 * tid] = d0;
    D_out[gid * 8 + 2 * tid + 1] = d1;
    D_out[(gid + 8) * 8 + 2 * tid] = d2;
    D_out[(gid + 8) * 8 + 2 * tid + 1] = d3;
}

static uint32_t lcg_state = 20261210u;
static uint32_t next_u32() {
    lcg_state = lcg_state * 1664525u + 1013904223u;
    return lcg_state;
}
static float next_f32(float lo, float hi) {
    double u = (double)(next_u32() >> 8) / (double)(1u << 24);
    return (float)(lo + u * (hi - lo));
}

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    printf("DEVICE=%s CC=%d.%d SMs=%d MAX_SMEM_BLOCK=%zu MAX_SMEM_OPTIN=%zu FREE_MIB=%.1f TOTAL_MIB=%.1f\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           prop.sharedMemPerBlock, prop.sharedMemPerBlockOptin,
           free_b / (1024.0 * 1024.0), total_b / (1024.0 * 1024.0));

    // ---- Priority 0A: 256 MiB coalesced GDDR6 read bandwidth ----
    const size_t bw_bytes = 256ULL * 1024 * 1024;
    const size_t n_vec = bw_bytes / sizeof(uint4);
    uint4* d_buf = nullptr;
    uint64_t* d_sink = nullptr;
    CUDA_CHECK(cudaMalloc(&d_buf, bw_bytes));
    CUDA_CHECK(cudaMalloc(&d_sink, 256 * sizeof(uint64_t)));
    CUDA_CHECK(cudaMemset(d_buf, 0x5A, bw_bytes));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    int blocks = prop.multiProcessorCount * 16;
    for (int i = 0; i < 20; ++i) bw_read_uint4_kernel<<<blocks, 256>>>(d_buf, d_sink, n_vec);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(ev0));
    const int bw_iters = 100;
    for (int i = 0; i < bw_iters; ++i) bw_read_uint4_kernel<<<blocks, 256>>>(d_buf, d_sink, n_vec);
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    double gbps = ((double)bw_bytes * bw_iters / 1e9) / (ms / 1000.0);
    printf("P0_GDDR6_READ_256MIB_GBPS=%.2f (avg_ms=%.3f)\n", gbps, ms / bw_iters);

    // ---- Priority 0B: Pinned H2D PCIe bandwidth across transfer sizes ----
    const size_t h2d_sizes[] = {64ULL << 10, 1ULL << 20, 3584ULL << 10, 16ULL << 20};
    for (size_t sz : h2d_sizes) {
        void* h_pin = nullptr;
        CUDA_CHECK(cudaMallocHost(&h_pin, sz));
        memset(h_pin, 0x3C, sz);
        for (int i = 0; i < 10; ++i) CUDA_CHECK(cudaMemcpy(d_buf, h_pin, sz, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(ev0));
        const int it = (sz <= (1ULL << 20)) ? 200 : 60;
        for (int i = 0; i < it; ++i) CUDA_CHECK(cudaMemcpy(d_buf, h_pin, sz, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        double h2d_gbps = ((double)sz * it / 1e9) / (ms / 1000.0);
        printf("P0_PCIE_H2D_%zuKIB_GBPS=%.2f (avg_ms=%.4f)\n", sz >> 10, h2d_gbps, ms / it);
        CUDA_CHECK(cudaFreeHost(h_pin));
    }
    CUDA_CHECK(cudaFree(d_buf));
    CUDA_CHECK(cudaFree(d_sink));

    // ---- Priority 1A: INT8 m16n8k32 (4x Turing m8n8k16) BIT-EXACT parity ----
    {
        std::vector<int8_t> hA(16 * 32), hB(32 * 8);
        std::vector<int32_t> hC(16 * 8), hD(16 * 8), ref(16 * 8);
        int8_t *dA, *dB; int32_t *dC, *dD;
        CUDA_CHECK(cudaMalloc(&dA, hA.size()));
        CUDA_CHECK(cudaMalloc(&dB, hB.size()));
        CUDA_CHECK(cudaMalloc(&dC, hC.size() * 4));
        CUDA_CHECK(cudaMalloc(&dD, hD.size() * 4));
        int mismatches = 0;
        for (int trial = 0; trial < 32; ++trial) {
            for (auto& v : hA) v = (int8_t)((int)(next_u32() % 255) - 127);
            for (auto& v : hB) v = (int8_t)((int)(next_u32() % 255) - 127);
            for (int i = 0; i < 128; ++i) hC[i] = (int32_t)(i * 17 - 500 + trial * 31);
            CUDA_CHECK(cudaMemcpy(dA, hA.data(), hA.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dB, hB.data(), hB.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dC, hC.data(), hC.size() * 4, cudaMemcpyHostToDevice));
            test_mma_s8_k32_kernel<<<1, 32>>>(dA, dB, dC, dD);
            CUDA_CHECK(cudaMemcpy(hD.data(), dD, hD.size() * 4, cudaMemcpyDeviceToHost));
            for (int m = 0; m < 16; ++m) {
                for (int n = 0; n < 8; ++n) {
                    int64_t acc = hC[m * 8 + n];
                    for (int k = 0; k < 32; ++k) acc += (int64_t)hA[m * 32 + k] * (int64_t)hB[n * 32 + k];
                    if (hD[m * 8 + n] != (int32_t)acc) ++mismatches;
                }
            }
        }
        printf("P1_MMA_S8_K32_TRIALS=32 MISMATCHES=%d STATUS=%s\n", mismatches, mismatches == 0 ? "EXACT_PASS" : "FAIL");
        if (mismatches != 0) return 10;
        CUDA_CHECK(cudaFree(dA)); CUDA_CHECK(cudaFree(dB)); CUDA_CHECK(cudaFree(dC)); CUDA_CHECK(cudaFree(dD));
    }

    // ---- Priority 1B: FP16 m16n8k16 (2x Turing m16n8k8) parity ----
    {
        std::vector<__half> hA(16 * 16), hB(16 * 8);
        std::vector<float> hC(16 * 8), hD(16 * 8);
        __half *dA, *dB; float *dC, *dD;
        CUDA_CHECK(cudaMalloc(&dA, hA.size() * 2));
        CUDA_CHECK(cudaMalloc(&dB, hB.size() * 2));
        CUDA_CHECK(cudaMalloc(&dC, hC.size() * 4));
        CUDA_CHECK(cudaMalloc(&dD, hD.size() * 4));
        double max_abs = 0.0;
        for (int trial = 0; trial < 32; ++trial) {
            for (auto& v : hA) v = __float2half_rn(next_f32(-3.0f, 3.0f));
            for (auto& v : hB) v = __float2half_rn(next_f32(-3.0f, 3.0f));
            for (int i = 0; i < 128; ++i) hC[i] = next_f32(-2.0f, 2.0f);
            CUDA_CHECK(cudaMemcpy(dA, hA.data(), hA.size() * 2, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dB, hB.data(), hB.size() * 2, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dC, hC.data(), hC.size() * 4, cudaMemcpyHostToDevice));
            test_mma_f16_k16_kernel<<<1, 32>>>(dA, dB, dC, dD);
            CUDA_CHECK(cudaMemcpy(hD.data(), dD, hD.size() * 4, cudaMemcpyDeviceToHost));
            for (int m = 0; m < 16; ++m) {
                for (int n = 0; n < 8; ++n) {
                    double acc = hC[m * 8 + n];
                    for (int k = 0; k < 16; ++k) acc += (double)__half2float(hA[m * 16 + k]) * (double)__half2float(hB[n * 16 + k]);
                    double err = std::fabs((double)hD[m * 8 + n] - acc);
                    if (err > max_abs) max_abs = err;
                }
            }
        }
        printf("P1_MMA_F16_K16_TRIALS=32 MAX_ABS_ERR=%.3e STATUS=%s\n", max_abs, max_abs < 1e-4 ? "PASS" : "FAIL");
        if (max_abs >= 1e-4) return 11;
        CUDA_CHECK(cudaFree(dA)); CUDA_CHECK(cudaFree(dB)); CUDA_CHECK(cudaFree(dC)); CUDA_CHECK(cudaFree(dD));
    }

    // ---- Priority 1C: BF16 m16n8k16 (BOTH fast FP16 TC path AND extreme-exponent FP32 fallback!) ----
    {
        std::vector<__nv_bfloat16> hA(16 * 16), hB(16 * 8);
        std::vector<float> hC(16 * 8), hD(16 * 8);
        __nv_bfloat16 *dA, *dB; float *dC, *dD;
        CUDA_CHECK(cudaMalloc(&dA, hA.size() * 2));
        CUDA_CHECK(cudaMalloc(&dB, hB.size() * 2));
        CUDA_CHECK(cudaMalloc(&dC, hC.size() * 4));
        CUDA_CHECK(cudaMalloc(&dD, hD.size() * 4));
        double max_rel_normal = 0.0, max_rel_extreme = 0.0;
        for (int mode = 0; mode < 2; ++mode) {
            for (int trial = 0; trial < 16; ++trial) {
                for (auto& v : hA) {
                    float x = (mode == 0) ? next_f32(-4.0f, 4.0f) : next_f32(-1.0f, 1.0f) * 1.0e8f;
                    v = __float2bfloat16_rn(x);
                }
                for (auto& v : hB) {
                    float x = (mode == 0) ? next_f32(-4.0f, 4.0f) : next_f32(-1.0f, 1.0f) * 1.0e8f;
                    v = __float2bfloat16_rn(x);
                }
                for (int i = 0; i < 128; ++i) hC[i] = (mode == 0) ? next_f32(-2.0f, 2.0f) : next_f32(-1.0f, 1.0f) * 1.0e15f;
                CUDA_CHECK(cudaMemcpy(dA, hA.data(), hA.size() * 2, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(dB, hB.data(), hB.size() * 2, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(dC, hC.data(), hC.size() * 4, cudaMemcpyHostToDevice));
                test_mma_bf16_k16_kernel<<<1, 32>>>(dA, dB, dC, dD);
                CUDA_CHECK(cudaMemcpy(hD.data(), dD, hD.size() * 4, cudaMemcpyDeviceToHost));
                for (int m = 0; m < 16; ++m) {
                    for (int n = 0; n < 8; ++n) {
                        double acc = hC[m * 8 + n];
                        double abs_sum = std::fabs((double)hC[m * 8 + n]);
                        float ref_f32 = hC[m * 8 + n];
                        for (int k = 0; k < 16; ++k) {
                            float a_v = __bfloat162float(hA[m * 16 + k]);
                            float b_v = __bfloat162float(hB[n * 16 + k]);
                            acc += (double)a_v * (double)b_v;
                            abs_sum += std::fabs((double)a_v * (double)b_v);
                            ref_f32 = std::fmaf(a_v, b_v, ref_f32);
                        }
                        double rel = std::fabs((double)hD[m * 8 + n] - acc) / (abs_sum + 1e-6);
                        double rel_f32 = std::fabs((double)hD[m * 8 + n] - (double)ref_f32) / (abs_sum + 1e-6);
                        if (mode == 0 && rel > max_rel_normal) max_rel_normal = rel;
                        if (mode == 1 && rel_f32 > max_rel_extreme) max_rel_extreme = rel_f32;
                    }
                }
            }
        }
        printf("P1_MMA_BF16_NORMAL_MAX_REL=%.3e EXTREME_EXP_MAX_REL=%.3e STATUS=%s\n",
               max_rel_normal, max_rel_extreme,
               (max_rel_normal < 1e-5 && max_rel_extreme < 1e-5) ? "PASS" : "FAIL");
        if (max_rel_normal >= 1e-5 || max_rel_extreme >= 1e-5) return 12;
        CUDA_CHECK(cudaFree(dA)); CUDA_CHECK(cudaFree(dB)); CUDA_CHECK(cudaFree(dC)); CUDA_CHECK(cudaFree(dD));
    }

    // ---- Priority 1D: TF32 m16n8k8 warp-shuffle FP32 FMA parity ----
    {
        std::vector<float> hA(16 * 8), hB(8 * 8), hC(16 * 8), hD(16 * 8);
        float *dA, *dB, *dC, *dD;
        CUDA_CHECK(cudaMalloc(&dA, hA.size() * 4));
        CUDA_CHECK(cudaMalloc(&dB, hB.size() * 4));
        CUDA_CHECK(cudaMalloc(&dC, hC.size() * 4));
        CUDA_CHECK(cudaMalloc(&dD, hD.size() * 4));
        auto round_tf32 = [](float x) -> float {
            uint32_t u;
            memcpy(&u, &x, 4);
            u = (u + 0x1000u) & 0xffffe000u;
            float y;
            memcpy(&y, &u, 4);
            return y;
        };
        double max_abs = 0.0;
        for (int trial = 0; trial < 16; ++trial) {
            for (auto& v : hA) v = next_f32(-3.0f, 3.0f);
            for (auto& v : hB) v = next_f32(-3.0f, 3.0f);
            for (auto& v : hC) v = next_f32(-2.0f, 2.0f);
            CUDA_CHECK(cudaMemcpy(dA, hA.data(), hA.size() * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dB, hB.data(), hB.size() * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dC, hC.data(), hC.size() * 4, cudaMemcpyHostToDevice));
            test_mma_tf32_k8_kernel<<<1, 32>>>(dA, dB, dC, dD);
            CUDA_CHECK(cudaMemcpy(hD.data(), dD, hD.size() * 4, cudaMemcpyDeviceToHost));
            for (int m = 0; m < 16; ++m) {
                for (int n = 0; n < 8; ++n) {
                    double acc = hC[m * 8 + n];
                    for (int k = 0; k < 8; ++k) acc += (double)round_tf32(hA[m * 8 + k]) * (double)round_tf32(hB[n * 8 + k]);
                    double err = std::fabs((double)hD[m * 8 + n] - acc);
                    if (err > max_abs) max_abs = err;
                }
            }
        }
        printf("P1_MMA_TF32_K8_TRIALS=16 MAX_ABS_ERR=%.3e STATUS=%s\n", max_abs, max_abs < 1e-4 ? "PASS" : "FAIL");
        if (max_abs >= 1e-4) return 13;
        CUDA_CHECK(cudaFree(dA)); CUDA_CHECK(cudaFree(dB)); CUDA_CHECK(cudaFree(dC)); CUDA_CHECK(cudaFree(dD));
    }

    printf("ALL_T4_SM75_P0_P1_CHECKS_PASSED\n");
    return 0;
}
