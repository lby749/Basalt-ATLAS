#pragma once

#include "../kernels/cuda/sm75_compat.cuh"
#include "basalt/kernels/kv_fp4.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace basalt::prefill::portable_mma {

__device__ __forceinline__ unsigned encode_e2m1(float x) {
    return kernels::kv4_e2m1_code(x);
}

__device__ __forceinline__ float e2m1(unsigned x) {
    constexpr float magnitudes[8] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
    return (x & 8u) ? -magnitudes[x & 7u] : magnitudes[x & 7u];
}

__device__ __forceinline__ float e4m3(uint8_t x) {
    return kernels::kv4_e4m3_value(x);
}

__device__ __forceinline__ float ue4m3(uint8_t x) {
    const uint8_t mag = x & 127u;
    return mag == 127 ? 0.0f : e4m3(mag);
}

__device__ __forceinline__ unsigned half_pair(float x, float y) {
    const __half2_raw h = __floats2half2_rn(x, y);
    return static_cast<unsigned>(h.x) | (static_cast<unsigned>(h.y) << 16);
}

// A warp computes 16 token rows by 8 weight rows. Loaders take logical rows and K.
template<class LoadA, class LoadB>
__device__ __forceinline__ void dot8(float (&d)[4], LoadA a, LoadB b, int k) {
    const int lane = threadIdx.x & 31;
    const int row = lane >> 2, col = k + 2 * (lane & 3);
    const unsigned a0 = half_pair(a(row, col), a(row, col + 1));
    const unsigned a1 = half_pair(a(row + 8, col), a(row + 8, col + 1));
    const unsigned b0 = half_pair(b(row, col), b(row, col + 1));
    ::basalt::sm75::half8(d[0], d[1], d[2], d[3], a0, a1, b0);
}

}  // namespace basalt::prefill::portable_mma
