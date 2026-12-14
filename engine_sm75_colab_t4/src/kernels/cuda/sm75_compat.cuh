#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstddef>
#include <type_traits>

namespace basalt::sm75 {

// Compare this allowance to the full tile extent before choosing a launch.
inline constexpr size_t sm75_cap_smem(int cc, size_t requested, size_t static_bytes = 0) {
    const size_t available = static_bytes < 65536 ? 65536 - static_bytes : 0;
    return cc > 0 && cc < 80 && requested > available ? available : requested;
}

template<int Bytes>
__device__ __forceinline__ void copy(void* dst, const void* src, int count = Bytes) {
    static_assert(Bytes == 4 || Bytes == 8 || Bytes == 16);
    using Vec = std::conditional_t<Bytes == 16, uint4, std::conditional_t<Bytes == 8, uint2, unsigned>>;
    if (count == Bytes) *static_cast<Vec*>(dst) = *static_cast<const Vec*>(src);
    else if (count == 0) *static_cast<Vec*>(dst) = Vec{};
    else {
        auto* out = static_cast<unsigned char*>(dst);
        auto* in = static_cast<const unsigned char*>(src);
#pragma unroll
        for (int i = 0; i < Bytes; ++i) out[i] = i < count ? in[i] : 0;
    }
}
__device__ __forceinline__ void sm75_cp16(void* dst, const void* src, int count = 16) {
    copy<16>(dst, src, count);
}

// Older kernels use shared-space addresses. Their existing warp or CTA sync
// publishes the completed copies. A commit can be issued by a producer subset.
template<int Bytes, bool CG>
__device__ __forceinline__ void stage(unsigned dst, const void* src, int count) {
    static_assert(Bytes == 16 || CG == false);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    auto* ptr = __cvta_shared_to_generic(dst);
    if constexpr (Bytes == 16) sm75_cp16(ptr, src, count);
    else copy<Bytes>(ptr, src, count);
#else
    if constexpr (CG)
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(count) : "memory");
    else
        asm volatile("cp.async.ca.shared.global [%0], [%1], %2, %3;" :: "r"(dst), "l"(src), "n"(Bytes), "r"(count) : "memory");
#endif
}
template<int Bytes, bool CG>
__device__ __forceinline__ void stage(unsigned dst, const void* src) {
    static_assert(Bytes == 16 || CG == false);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    stage<Bytes, CG>(dst, src, Bytes);
#else
    if constexpr (CG)
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
    else
        asm volatile("cp.async.ca.shared.global [%0], [%1], %2;" :: "r"(dst), "l"(src), "n"(Bytes) : "memory");
#endif
}
__device__ __forceinline__ void commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}
template<int N>
__device__ __forceinline__ void wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
#endif
}

template<bool UnsignedA>
__device__ __forceinline__ void mma8(int& x, int& y, unsigned a, unsigned b) {
    if constexpr (UnsignedA)
        asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {%0,%1},{%2},{%3},{%0,%1};"
                     : "+r"(x), "+r"(y) : "r"(a), "r"(b));
    else
        asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1},{%2},{%3},{%0,%1};"
                     : "+r"(x), "+r"(y) : "r"(a), "r"(b));
}
__device__ __forceinline__ void sm75_mma_m16n8k16_s8(int& x, int& y, int& z, int& w, unsigned a, unsigned b, unsigned v) {
    mma8<false>(x, y, a, v);
    mma8<false>(z, w, b, v);
}
template<bool UnsignedA = false>
__device__ __forceinline__ void sm75_mma_m16n8k32_s8(int& x, int& y, int& z, int& w,
        unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    mma8<UnsignedA>(x, y, a0, b0);
    mma8<UnsignedA>(z, w, a1, b0);
    mma8<UnsignedA>(x, y, a2, b1);
    mma8<UnsignedA>(z, w, a3, b1);
}
__device__ __forceinline__ void half8(float& x, float& y, float& z, float& w, unsigned a, unsigned b, unsigned v) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                 : "+f"(x), "+f"(y), "+f"(z), "+f"(w) : "r"(a), "r"(b), "r"(v));
}
__device__ __forceinline__ void sm75_mma_m16n8k16_f16(float& x, float& y, float& z, float& w,
        unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    half8(x, y, z, w, a0, a1, b0);
    half8(x, y, z, w, a2, a3, b1);
}
__device__ __forceinline__ void half8_h(unsigned& x, unsigned& y, unsigned a, unsigned b, unsigned v) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1},{%2,%3},{%4},{%0,%1};"
                 : "+r"(x), "+r"(y) : "r"(a), "r"(b), "r"(v));
}
__device__ __forceinline__ void sm75_mma_m16n8k16_f16_h(unsigned& x, unsigned& y,
        unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    half8_h(x, y, a0, a1, b0);
    half8_h(x, y, a2, a3, b1);
}

__device__ __forceinline__ unsigned lane_id() {
    unsigned lane;
    asm("mov.u32 %0, %%laneid;" : "=r"(lane));
    return lane;
}
// The owner lane in each group contributes one K element. Each destination
// lane holds two adjacent columns in both the upper and lower eight rows.
__device__ __forceinline__ void outer(float& x, float& y, float& z, float& w, float a, float b, float v, int owner) {
    const unsigned lane = lane_id();
    const float top = __shfl_sync(~0u, a, (lane & ~3u) + owner);
    const float bot = __shfl_sync(~0u, b, (lane & ~3u) + owner);
    const float left = __shfl_sync(~0u, v, (lane & 3) * 8 + owner);
    const float right = __shfl_sync(~0u, v, (lane & 3) * 8 + 4 + owner);
    x = __fmaf_rn(top, left, x);
    y = __fmaf_rn(top, right, y);
    z = __fmaf_rn(bot, left, z);
    w = __fmaf_rn(bot, right, w);
}
__device__ __forceinline__ void sm75_mma_m16n8k8_tf32_via_f32_or_f16(float& x, float& y, float& z, float& w,
        unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
#pragma unroll
    for (int k = 0; k < 8; ++k)
        outer(x, y, z, w, __uint_as_float(k < 4 ? a0 : a2), __uint_as_float(k < 4 ? a1 : a3),
              __uint_as_float(k < 4 ? b0 : b1), k & 3);
}
__device__ __forceinline__ float bf_lane(unsigned p, int high) {
    return __uint_as_float(high ? p & 0xffff0000u : p << 16);
}
__device__ __forceinline__ bool half_exact(unsigned p) {
    const unsigned x = p & 0x7fffu, y = (p >> 16) & 0x7fffu;
    return (x == 0 || (x >= 0x3880 && x <= 0x477f)) &&
           (y == 0 || (y >= 0x3880 && y <= 0x477f));
}
__device__ __forceinline__ unsigned bf_to_half(unsigned p) {
    return __half_as_ushort(__float2half_rn(bf_lane(p, 0))) |
           (unsigned(__half_as_ushort(__float2half_rn(bf_lane(p, 1)))) << 16);
}
__device__ __forceinline__ void mma_bf16(float& x, float& y, float& z, float& w,
        unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    if (__all_sync(~0u, half_exact(a0) && half_exact(a1) && half_exact(a2) &&
                         half_exact(a3) && half_exact(b0) && half_exact(b1))) {
        sm75_mma_m16n8k16_f16(x, y, z, w, bf_to_half(a0), bf_to_half(a1), bf_to_half(a2),
                             bf_to_half(a3), bf_to_half(b0), bf_to_half(b1));
    } else {
#pragma unroll
        for (int k = 0; k < 16; ++k)
            outer(x, y, z, w, bf_lane(k < 8 ? a0 : a2, k & 1), bf_lane(k < 8 ? a1 : a3, k & 1),
                  bf_lane(k < 8 ? b0 : b1, k & 1), (k >> 1) & 3);
    }
}
__device__ __forceinline__ unsigned pack_bf(float lo, float hi) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(lo)) |
           (unsigned(__bfloat16_as_ushort(__float2bfloat16_rn(hi))) << 16);
}
__device__ __forceinline__ unsigned tf32(float x) {
    const unsigned u = __float_as_uint(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fffffffu;
    return (u + 0x1000u) & 0xffffe000u;
}

// Callers use complete warps. Match the operation in every lane.
template<class T>
__device__ __forceinline__ T sm75_redux_add(T v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    unsigned sum = static_cast<unsigned>(v);
#pragma unroll
    for (int i = 16; i; i >>= 1) sum += __shfl_xor_sync(~0u, sum, i);
    return static_cast<T>(sum);
#else
    return __reduce_add_sync(~0u, v);
#endif
}
template<class T>
__device__ __forceinline__ T redux_max(T v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#pragma unroll
    for (int i = 16; i; i >>= 1) v = max(v, __shfl_xor_sync(~0u, v, i));
    return v;
#else
    return __reduce_max_sync(~0u, v);
#endif
}
__device__ __forceinline__ unsigned redux_or(unsigned v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#pragma unroll
    for (int i = 16; i; i >>= 1) v |= __shfl_xor_sync(~0u, v, i);
    return v;
#else
    return __reduce_or_sync(~0u, v);
#endif
}

__device__ __forceinline__ void mma_s8_k16(int& d0, int& d1, int& d2, int& d3,
        unsigned a0, unsigned a1, unsigned b0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    sm75_mma_m16n8k16_s8(d0, d1, d2, d3, a0, a1, b0);
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                 : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                 : "r"(a0), "r"(a1), "r"(b0));
#endif
}

__device__ __forceinline__ void mma_s8_k32(int& d0, int& d1, int& d2, int& d3,
        unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    sm75_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
#else
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void mma_u8s8_k32(int& d0, int& d1, int& d2, int& d3,
        unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    sm75_mma_m16n8k32_s8<true>(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
#else
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void mma_f16_k16(float& d0, float& d1, float& d2, float& d3,
        unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    sm75_mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void mma_f16_h_k16(unsigned& d0, unsigned& d1,
        unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    sm75_mma_m16n8k16_f16_h(d0, d1, a0, a1, a2, a3, b0, b1);
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
                 : "+r"(d0), "+r"(d1)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void mma_tf32_k8(float& d0, float& d1, float& d2, float& d3,
        unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    sm75_mma_m16n8k8_tf32_via_f32_or_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
#else
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void mma_bf16_k16(float& d0, float& d1, float& d2, float& d3,
        unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    mma_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ unsigned to_bf(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    return pack_bf(lo, hi);
#else
    unsigned p;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(p) : "f"(hi), "f"(lo));
    return p;
#endif
}
__device__ __forceinline__ unsigned to_tf32(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    return tf32(x);
#else
    unsigned p;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(p) : "f"(x));
    return p;
#endif
}
}  // namespace basalt::sm75
