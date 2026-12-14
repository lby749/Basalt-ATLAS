// Standalone T4 parity probe. Build and run on the target device.
#include "../../src/kernels/cuda/sm75_compat.cuh"
#include <cstdio>

namespace {
using namespace basalt::sm75;
constexpr int groups = 10;

__device__ int iv(int row, int k, bool weight) {
    return ((row * (weight ? 23 : 37) + k * (weight ? 61 : 41) + k * row) & 255) - 128;
}
__device__ int fv(int row, int k, bool weight) {
    return ((row * (weight ? 3 : 5) + k * 7 + k * row) % 11) - 5;
}
__device__ unsigned int_word(int row, int k, bool weight) {
    unsigned w = 0;
    for (int j = 0; j < 4; ++j) w |= (unsigned(iv(row, k + j, weight)) & 255u) << (8 * j);
    return w;
}
__device__ unsigned half_word(float lo, float hi) {
    return unsigned(__half_as_ushort(__float2half_rn(lo))) |
           (unsigned(__half_as_ushort(__float2half_rn(hi))) << 16);
}
__device__ float half_at(unsigned p, int j) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(p >> (16 * j))));
}
__device__ void check(int* failures, int group, bool ok) {
    if (ok == false) atomicAdd(failures + group, 1);
}
__global__ void check_fragments(int* failures, const uint4* data) {
    const int lane = threadIdx.x, g = lane / 4, t = lane % 4;
    for (int mode = 0; mode < 3; ++mode) {
        const int K = mode == 0 ? 16 : 32;
        int d[4] = {13, -7, 3, -15};
        const auto a0 = int_word(g, t * 4, false), a1 = int_word(g + 8, t * 4, false);
        const auto a2 = int_word(g, 16 + t * 4, false), a3 = int_word(g + 8, 16 + t * 4, false);
        const auto b0 = int_word(g, t * 4, true), b1 = int_word(g, 16 + t * 4, true);
        if (mode == 0) sm75_mma_m16n8k16_s8(d[0], d[1], d[2], d[3], a0, a1, b0);
        if (mode == 1) sm75_mma_m16n8k32_s8(d[0], d[1], d[2], d[3], a0,a1,a2,a3,b0,b1);
        if (mode == 2) sm75_mma_m16n8k32_s8<true>(d[0], d[1], d[2], d[3], a0,a1,a2,a3,b0,b1);
        const int c[4] = {13,-7,3,-15};
        for (int j = 0; j < 4; ++j) {
            int sum = c[j];
            for (int k = 0; k < K; ++k) {
                const int a = iv(g + (j / 2) * 8, k, false);
                sum += (mode == 2 ? (a & 255) : a) * iv(t * 2 + j % 2, k, true);
            }
            check(failures, mode, d[j] == sum);
        }
    }

    for (int mode = 3; mode <= 7; ++mode) {
        const int K = mode == 5 ? 8 : 16;
        float d[4] = {2, -3, 4, -5};
        unsigned h[2] = {half_word(2,-3), half_word(4,-5)};
        // Exact powers of two exercise BF16 beyond both ends of FP16's range.
        const float scale = mode == 7 ? 0x1p50f : 1.0f;
        auto load = [&](int row, int k, bool b) {
            return float(fv(row, k, b)) * (b ? 1.0f / scale : scale);
        };
        auto pack = [&](int row, int k, bool b) {
            const float x = load(row,k,b), y = load(row,k+1,b);
            return mode >= 6 ? pack_bf(x,y) : half_word(x,y);
        };
        const unsigned a0 = pack(g,2*t,false), a1 = pack(g+8,2*t,false);
        const unsigned a2 = pack(g,2*t+8,false), a3 = pack(g+8,2*t+8,false);
        const unsigned b0 = pack(g,2*t,true), b1 = pack(g,2*t+8,true);
        if (mode == 3) sm75_mma_m16n8k16_f16(d[0],d[1],d[2],d[3],a0,a1,a2,a3,b0,b1);
        if (mode == 4) sm75_mma_m16n8k16_f16_h(h[0],h[1],a0,a1,a2,a3,b0,b1);
        if (mode == 5)
            sm75_mma_m16n8k8_tf32_via_f32_or_f16(d[0],d[1],d[2],d[3],
                __float_as_uint(load(g,t,false)),__float_as_uint(load(g+8,t,false)),
                __float_as_uint(load(g,t+4,false)),__float_as_uint(load(g+8,t+4,false)),
                __float_as_uint(load(g,t,true)),__float_as_uint(load(g,t+4,true)));
        if (mode >= 6) mma_bf16(d[0],d[1],d[2],d[3],a0,a1,a2,a3,b0,b1);
        const int c[4] = {2,-3,4,-5};
        for (int j = 0; j < 4; ++j) {
            float sum = float(c[j]);
            for (int k = 0; k < K; ++k)
                sum += fv(g + (j/2)*8,k,false) * fv(t*2+j%2,k,true);
            check(failures, mode, (mode == 4 ? half_at(h[j/2],j%2) : d[j]) == sum);
        }
    }
    __shared__ uint4 copied[32];
    const int bytes = lane % 17;
    sm75_cp16(copied + lane, bytes ? data + lane : nullptr, bytes);
    __syncthreads();
    const int peer = lane ^ 1;
    const unsigned char* p = reinterpret_cast<const unsigned char*>(copied + peer);
    for (int i = 0; i < 16; ++i) check(failures, 8, p[i] == (i < peer % 17 ? 0xa5 : 0));
    check(failures, 9, sm75_redux_add(lane) == 496 && redux_or(1u << lane) == ~0u && redux_max(lane) == 31);
}
bool ok(cudaError_t e) {
    if (e == cudaSuccess) return true;
    std::fprintf(stderr, "%s\n", cudaGetErrorString(e));
    return false;
}
}

int main() {
    static_assert(basalt::sm75::sm75_cap_smem(75, 80000, 2048) == 63488);
    static_assert(basalt::sm75::sm75_cap_smem(80, 80000, 2048) == 80000);
    cudaDeviceProp dev{};
    if (ok(cudaGetDeviceProperties(&dev, 0)) == false) return 2;
    if (dev.major * 10 + dev.minor != 75) {
        std::fprintf(stderr, "This probe requires an sm_75 device\n");
        return 2;
    }
    int* fails;
    uint4* data;
    if (ok(cudaMalloc(&fails, groups * sizeof(int))) == false || ok(cudaMalloc(&data, 32 * sizeof(uint4))) == false) return 2;
    if (ok(cudaMemset(fails, 0, groups * sizeof(int))) == false || ok(cudaMemset(data, 0xa5, 32 * sizeof(uint4))) == false) return 2;
    check_fragments<<<1, 32>>>(fails, data);
    int h[groups] = {};
    if (ok(cudaGetLastError()) == false || ok(cudaMemcpy(h, fails, sizeof(h), cudaMemcpyDeviceToHost)) == false) return 2;
    const char* names[] = {"s8-k16","s8-k32","u8-s8","f16-f32","f16-f16","tf32-fma",
                           "bf16-tensor","bf16-wide","copy-prefix","redux"};
    int total = 0;
    for (int g = 0; g < groups; ++g) {
        std::printf("%s mismatches %d\n", names[g], h[g]);
        total += h[g];
    }
    cudaFree(data);
    cudaFree(fails);
    return total == 0 ? 0 : 1;
}
