// src/kernels/cpu/nvfp4_avx2.cpp - NVFP4 expert rows against Q8_0 activations, several tokens at once, in 256-bit
// lanes (nvfp4_avx2_rows.inc), and the choice between this file's rows and the AVX-VNNI-INT8 build of the same code.
#include "basalt/kernels/cpu/nvfp4_avx2.hpp"
#include "basalt/ggml/ggml.h"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"

#include <immintrin.h>

#include <bit>
#include <cmath>
#include <cstring>

#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/log.hpp"

#ifdef BASALT_HAS_RUST_NVFP4
extern "C" {
void rust_nvfp4_prep_one(const uint8_t* act, int nb, basalt::kernels::cpu::Nvfp4TokBlk* dst);
void rust_nvfp4_256_gu_rows_tokptrs(const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su,
                                    const basalt::kernels::cpu::SwiGlu* glu,
                                    const basalt::kernels::cpu::Nvfp4TokBlk* const* tbs, int nt, float* const* ff,
                                    int r0, int r1);
void rust_nvfp4_256_down_rows_tokptrs(const uint8_t* w, size_t row_bytes, int n, float sd,
                                      const basalt::kernels::cpu::Nvfp4TokBlk* const* tbs, int nt, float* const* out,
                                      int r0, int r1);
void rust_nvfp4_256_gu_rows_scratch(const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su,
                                    const basalt::kernels::cpu::SwiGlu* glu, const uint8_t* const* act, int nt,
                                    float* const* ff, int r0, int r1, basalt::kernels::cpu::Nvfp4TokBlk* scratch);
void rust_nvfp4_256_down_rows_scratch(const uint8_t* w, size_t row_bytes, int n, float sd, const uint8_t* const* act,
                                      int nt, float* const* out, int r0, int r1,
                                      basalt::kernels::cpu::Nvfp4TokBlk* scratch);
}
#endif

#define BASALT_NVFP4_VNNI_INT8 0
#define BASALT_NVFP4_VNNI 0
#define BASALT_NVFP4_EXPORT(name) name##_base
#include "nvfp4_avx2_rows.inc"

namespace basalt::kernels::cpu {

namespace {
bool rust_nvfp4_env_on() noexcept {
#ifdef BASALT_HAS_RUST_NVFP4
    static const bool ok = []() {
        const bool hw = !cpu_avx512_ok() && !cpu_avxvnni_int8_ok() && cpu_avxvnni_ok();
        const bool on = hw && (basalt::core::exp_flag("rust_nvfp4", 1.0) > 0.0);
        if (hw) basalt::log::info("basalt cpu", "Rust LLVM NVFP4 AVX-VNNI kernel: %s", on ? "ON" : "OFF (--exp rust_nvfp4=0)");
        return on;
    }();
    return ok;
#else
    return false;
#endif
}

Nvfp4TokBlk* rust_tls_scratch() noexcept {
    alignas(32) static thread_local Nvfp4TokBlk buf[kMaxT * (kMaxN / QK_NVFP4)];
    return buf;
}
}  // namespace

bool rust_nvfp4_active(const NativeFmt& f, bool is_gu) noexcept {
#ifdef BASALT_HAS_RUST_NVFP4
    if (!rust_nvfp4_env_on()) return false;
    if (is_gu) {
        return f.gu_type == GGML_TYPE_NVFP4 && f.up_type == GGML_TYPE_NVFP4 && f.n_embd > 0 &&
               (f.n_embd % QK_NVFP4) == 0 && (f.n_embd / QK_NVFP4) <= kRustNvfp4MaxBlocks;
    }
    return f.d_type == GGML_TYPE_NVFP4 && f.n_ff > 0 && (f.n_ff % QK_NVFP4) == 0 &&
           (f.n_ff / QK_NVFP4) <= kRustNvfp4MaxBlocks;
#else
    (void) f; (void) is_gu;
    return false;
#endif
}

void rust_nvfp4_prep_token(const void* act, int n, Nvfp4TokBlk* dst) noexcept {
#ifdef BASALT_HAS_RUST_NVFP4
    rust_nvfp4_prep_one(reinterpret_cast<const uint8_t*>(act), n / QK_NVFP4, dst);
#else
    (void) act; (void) n; (void) dst;
#endif
}

void rust_nvfp4_gu_rows_tokptrs(const NativeFmt& f, const uint8_t* blob, const Nvfp4TokBlk* const* tbs, int nt,
                                float* const* ff, int r0, int r1) noexcept {
#ifdef BASALT_HAS_RUST_NVFP4
    float sg = 1.f, su = 1.f;
    if (f.tail) {
        std::memcpy(&sg, blob + f.bytes - f.tail, 4);
        std::memcpy(&su, blob + f.bytes - f.tail + 4, 4);
    }
    const SwiGlu glu{f.swiglu_limit, f.gate_softcap, f.up_softcap, f.gelu};
    rust_nvfp4_256_gu_rows_tokptrs(blob, f.gu_row, f.up_off, (int) f.n_embd, sg, su, &glu, tbs, nt, ff, r0, r1);
#else
    (void) f; (void) blob; (void) tbs; (void) nt; (void) ff; (void) r0; (void) r1;
#endif
}

void rust_nvfp4_down_rows_tokptrs(const NativeFmt& f, const uint8_t* blob, const Nvfp4TokBlk* const* tbs, int nt,
                                  float* const* out, int r0, int r1) noexcept {
#ifdef BASALT_HAS_RUST_NVFP4
    float sd = 1.f;
    if (f.tail) std::memcpy(&sd, blob + f.bytes - f.tail + 8, 4);
    rust_nvfp4_256_down_rows_tokptrs(blob + f.down_off, f.d_row, (int) f.n_ff, sd, tbs, nt, out, r0, r1);
#else
    (void) f; (void) blob; (void) tbs; (void) nt; (void) out; (void) r0; (void) r1;
#endif
}

bool nvfp4_256_fits(int n_embd, int n_ff) noexcept {
    return n_embd % QK_NVFP4 == 0 && n_ff % QK_NVFP4 == 0 && n_embd <= kMaxN && n_ff <= kMaxN;
}

void nvfp4_256_gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su, const SwiGlu& glu,
                       const void* const* act, int nt, float* const* ff, int r0, int r1) {
    static const bool vnni8 = cpu_avxvnni_int8_ok();
    static const bool vnni = !vnni8 && cpu_avxvnni_ok();
    if (vnni8) nvfp4_256_gu_rows_vnni(blob, gu_row, up_off, n, sg, su, glu, act, nt, ff, r0, r1);
#ifdef BASALT_HAS_RUST_NVFP4
    else if (vnni && rust_nvfp4_env_on())
        rust_nvfp4_256_gu_rows_scratch(blob, gu_row, up_off, n, sg, su, &glu,
                                       reinterpret_cast<const uint8_t* const*>(act), nt, ff, r0, r1,
                                       rust_tls_scratch());
#endif
    else if (vnni) nvfp4_256_gu_rows_dpbusd(blob, gu_row, up_off, n, sg, su, glu, act, nt, ff, r0, r1);
    else nvfp4_256_gu_rows_base(blob, gu_row, up_off, n, sg, su, glu, act, nt, ff, r0, r1);
}

void nvfp4_256_down_rows(const uint8_t* w, size_t row_bytes, int n, float sd, const void* const* act, int nt,
                         float* const* out, int r0, int r1) {
    static const bool vnni8 = cpu_avxvnni_int8_ok();
    static const bool vnni = !vnni8 && cpu_avxvnni_ok();
    if (vnni8) nvfp4_256_down_rows_vnni(w, row_bytes, n, sd, act, nt, out, r0, r1);
#ifdef BASALT_HAS_RUST_NVFP4
    else if (vnni && rust_nvfp4_env_on())
        rust_nvfp4_256_down_rows_scratch(w, row_bytes, n, sd, reinterpret_cast<const uint8_t* const*>(act), nt, out,
                                         r0, r1, rust_tls_scratch());
#endif
    else if (vnni) nvfp4_256_down_rows_dpbusd(w, row_bytes, n, sd, act, nt, out, r0, r1);
    else nvfp4_256_down_rows_base(w, row_bytes, n, sd, act, nt, out, r0, r1);
}

}  // namespace basalt::kernels::cpu
