// include/basalt/kernels/cpu/nvfp4_avx2.hpp - AVX2 multi-token dot products for NVFP4 expert rows against Q8_0
// activations, bitwise equal per token to ggml's single-token NVFP4 dot on an AVX2 CPU.
#pragma once

#include <cstddef>
#include <cstdint>

#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/swiglu.hpp"

namespace basalt::kernels::cpu {

struct alignas(32) Nvfp4TokBlk {
    uint8_t raw[96];
};
inline constexpr int kRustNvfp4MaxBlocks = 64;   // up to 4096 values (Qwen4-35B uses 2048/512)

bool rust_nvfp4_active(const NativeFmt& f, bool is_gu) noexcept;
void rust_nvfp4_prep_token(const void* act, int n, Nvfp4TokBlk* dst) noexcept;
void rust_nvfp4_gu_rows_tokptrs(const NativeFmt& f, const uint8_t* blob, const Nvfp4TokBlk* const* tbs, int nt,
                                float* const* ff, int r0, int r1) noexcept;
void rust_nvfp4_down_rows_tokptrs(const NativeFmt& f, const uint8_t* blob, const Nvfp4TokBlk* const* tbs, int nt,
                                  float* const* out, int r0, int r1) noexcept;

/// Whether a layer's geometry fits these kernels (rows a multiple of 64 values, at most 16384).
bool nvfp4_256_fits(int n_embd, int n_ff) noexcept;
/// ff[t][r] = swiglu(glu, g, u) with g = sg * gate_r . a[t], u = su * up_r . a[t], rows [r0, r1); gate rows at blob, up
/// at blob + up_off.
void nvfp4_256_gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su, const SwiGlu& glu,
                       const void* const* act, int nt, float* const* ff, int r0, int r1);
/// out[t][r] = sd * (w_r . a[t]), rows [r0, r1).
void nvfp4_256_down_rows(const uint8_t* w, size_t row_bytes, int n, float sd, const void* const* act, int nt,
                         float* const* out, int r0, int r1);

/// The same two with the rows' dot spelled out, for the tests and benchmarks: `_base` uses `vpsignb` + `vpmaddubsw` +
/// `vpmaddwd`, `_dpbusd` uses AVX-VNNI `vpdpbusd` (callable only where cpu_avxvnni_ok()), `_vnni` uses AVX-VNNI-INT8
/// `vpdpbssd` directly on the signed bytes (callable only where cpu_avxvnni_int8_ok()). Every output bit is the same.
void nvfp4_256_gu_rows_base(const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su, const SwiGlu& glu,
                            const void* const* act, int nt, float* const* ff, int r0, int r1);
void nvfp4_256_gu_rows_dpbusd(const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su, const SwiGlu& glu,
                              const void* const* act, int nt, float* const* ff, int r0, int r1);
void nvfp4_256_gu_rows_vnni(const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su, const SwiGlu& glu,
                            const void* const* act, int nt, float* const* ff, int r0, int r1);
void nvfp4_256_down_rows_base(const uint8_t* w, size_t row_bytes, int n, float sd, const void* const* act, int nt,
                              float* const* out, int r0, int r1);
void nvfp4_256_down_rows_dpbusd(const uint8_t* w, size_t row_bytes, int n, float sd, const void* const* act, int nt,
                                float* const* out, int r0, int r1);
void nvfp4_256_down_rows_vnni(const uint8_t* w, size_t row_bytes, int n, float sd, const void* const* act, int nt,
                              float* const* out, int r0, int r1);

}  // namespace basalt::kernels::cpu
