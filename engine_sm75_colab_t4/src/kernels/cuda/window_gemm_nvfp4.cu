// src/kernels/cuda/window_gemm_nvfp4.cu - the decode window products against NVFP4 matrices in planes, alone and as a
// SwiGLU pair (window_gemm.cuh).
// Adapted from Infernix (Ian Ranson and contributors), Apache-2.0: see THIRD_PARTY_LICENSES.
#include "window_gemm_kernels.hpp"
#include "basalt/core/cuda_cc.hpp"

namespace basalt::kernels::wgemm::detail {
namespace {
constexpr int F = (int) Format::Nvfp4, CH = 256, MW = 1;
}

template <int ST> static const Kernel& nvfp4_stages(int nt) {
    static const Kernel k1 = make_kernel<F, 64, 1, CH, ST, 1, MW>(), k2 = make_kernel<F, 64, 1, CH, ST, 2, MW>(),
                        k4 = make_kernel<F, 64, 1, CH, ST, 4, MW>(), k8 = make_kernel<F, 64, 1, CH, ST, 8, MW>();
    return nt > 4 ? k8 : nt > 2 ? k4 : nt > 1 ? k2 : k1;
}

template <int ST> static const Kernel& nvfp4_swiglu_stages(int nt) {
    static const Kernel k1 = make_kernel<F, 32, 2, CH, ST, 1, MW>(), k2 = make_kernel<F, 32, 2, CH, ST, 2, MW>(),
                        k4 = make_kernel<F, 32, 2, CH, ST, 4, MW>(), k8 = make_kernel<F, 32, 2, CH, ST, 8, MW>();
    return nt > 4 ? k8 : nt > 2 ? k4 : nt > 1 ? k2 : k1;
}

const Kernel& nvfp4(int nt) {
    return core::cuda_effective_cc() < 80 ? nvfp4_stages<2>(nt) : nvfp4_stages<4>(nt);
}

const Kernel& nvfp4_swiglu(int nt) {
    return core::cuda_effective_cc() < 80 ? nvfp4_swiglu_stages<2>(nt) : nvfp4_swiglu_stages<4>(nt);
}

}  // namespace basalt::kernels::wgemm::detail
