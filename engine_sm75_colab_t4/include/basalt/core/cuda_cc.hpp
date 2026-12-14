// include/basalt/core/cuda_cc.hpp - compute capabilities this build's kernels support, plus runtime capability gates.
//
// Multi-arch builds (e.g. CMAKE_CUDA_ARCHITECTURES="86;89;120") embed cubin/PTX for RTX 30-series (Ampere sm_86),
// RTX 40-series (Ada sm_89), and RTX 50-series (Blackwell sm_120). Every "is this card ours" check and runtime
// feature gate (sm_90+ TMA/PDL/cluster, sm_120+ NVFP4 block-scaled MMA) reads these helpers.
// Optional env var BASALT_FORCE_CC (e.g. 86 or 89) clamps the effective runtime CC downward for testing older-card
// execution paths on newer hardware.
#pragma once

#include <cstdlib>
#include <string>
#include <vector>

#ifndef BASALT_CUDA_CC
#define BASALT_CUDA_CC 120
#endif
#ifndef BASALT_CUDA_MIN_CC
#define BASALT_CUDA_MIN_CC BASALT_CUDA_CC
#endif
#ifndef BASALT_CUDA_MAX_CC
#define BASALT_CUDA_MAX_CC BASALT_CUDA_CC
#endif
#ifndef BASALT_CUDA_HAS_PTX
#define BASALT_CUDA_HAS_PTX 0
#endif
#ifndef BASALT_CUDA_ARCH_LIST
#define BASALT_CUDA_ARCH_LIST "120"
#endif

namespace basalt::core {

inline constexpr int kCudaCC = BASALT_CUDA_CC;
inline constexpr int kCudaCCMajor = kCudaCC / 10;
inline constexpr int kCudaCCMinor = kCudaCC % 10;
inline constexpr int kCudaMinCC = BASALT_CUDA_MIN_CC;
inline constexpr int kCudaMaxCC = BASALT_CUDA_MAX_CC;
inline constexpr bool kCudaHasPtx = BASALT_CUDA_HAS_PTX != 0;

/// Sorted list of integer compute capabilities compiled into this binary (e.g. {86, 89, 120}).
inline const std::vector<int>& cuda_compiled_ccs() {
    static const std::vector<int> list = [] {
        std::vector<int> out;
        const char* p = BASALT_CUDA_ARCH_LIST;
        while (p && *p) {
            char* end = nullptr;
            const long v = std::strtol(p, &end, 10);
            if (end == p) break;
            if (v > 0) out.push_back((int) v);
            p = (*end == ',') ? end + 1 : end;
        }
        if (out.empty()) out.push_back(kCudaCC);
        return out;
    }();
    return list;
}

/// Optional downward runtime capability override via BASALT_FORCE_CC (0 when unset).
inline int cuda_force_cc() {
    static const int v = [] {
        const char* env = std::getenv("BASALT_FORCE_CC");
        if (env == nullptr || *env == '\0') return 0;
        const int parsed = std::atoi(env);
        return parsed >= 70 && parsed <= 200 ? parsed : 0;
    }();
    return v;
}

/// Whether a card of compute capability major.minor runs this build's main kernels.
inline bool cuda_cc_is_ours(int major, int minor) {
    const int cc = major * 10 + minor;
    for (int c : cuda_compiled_ccs())
        if (c == cc) return true;
    return kCudaHasPtx && cc >= kCudaMinCC;
}

/// "sm_86/sm_89/sm_120" (or "sm_120" for single-arch builds), for messages.
inline std::string cuda_cc_name() {
    std::string s;
    for (int c : cuda_compiled_ccs()) {
        if (!s.empty()) s += '/';
        s += "sm_" + std::to_string(c);
    }
    return s;
}

/// "8.6, 8.9, 12.0" (or "8.6+" when PTX is present for forward compatibility), for messages.
inline std::string cuda_cc_dotted() {
    std::string s;
    for (int c : cuda_compiled_ccs()) {
        if (!s.empty()) s += ", ";
        s += std::to_string(c / 10) + "." + std::to_string(c % 10);
    }
    if (kCudaHasPtx) s += " (or newer via PTX)";
    return s;
}

}  // namespace basalt::core

#if defined(__CUDACC__) || defined(__CUDA_RUNTIME_H__) || (defined(__has_include) && __has_include(<cuda_runtime.h>))
#include <cuda_runtime.h>
#include <atomic>

namespace basalt::core {

/// Hardware compute capability (major * 10 + minor) of `ordinal` (or current device if < 0), cached per device.
inline int cuda_hw_cc(int ordinal = -1) {
    int dev = ordinal;
    if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        dev = 0;
    }
    if (dev < 0 || dev >= 64) return 0;
    static std::atomic<int> cache[64];
    int v = cache[dev].load(std::memory_order_acquire);
    if (v != 0) return v;
    int major = 0, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0;
    }
    v = major * 10 + minor;
    cache[dev].store(v, std::memory_order_release);
    return v;
}

/// Effective runtime compute capability: min(hw_cc, compiled max_cc, optional BASALT_FORCE_CC).
inline int cuda_effective_cc(int ordinal = -1) {
    int cc = cuda_hw_cc(ordinal);
    if (cc <= 0) return 0;
    if (cc > kCudaMaxCC) cc = kCudaMaxCC;
    const int forced = cuda_force_cc();
    if (forced > 0 && forced < cc) cc = forced;
    return cc;
}

inline bool cuda_has_sm90(int ordinal = -1) { return cuda_effective_cc(ordinal) >= 90; }
inline bool cuda_has_sm120(int ordinal = -1) { return cuda_effective_cc(ordinal) >= 120; }

/// True when both the effective device capability AND the loaded kernel image support at least `min_cc`.
inline bool cuda_kernel_cc_ok(const void* func, int min_cc, int ordinal = -1) {
    if (cuda_effective_cc(ordinal) < min_cc) return false;
    cudaFuncAttributes fa{};
    if (cudaFuncGetAttributes(&fa, func) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return fa.ptxVersion >= min_cc && fa.binaryVersion >= min_cc;
}

}  // namespace basalt::core
#endif
