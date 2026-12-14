// Persistent spin-pool head-to-head pure-lossless A/B benchmark & non-dyadic parity test:
// MSVC cl.exe original nvfp4_avx2_dpbusd vs Rust 1.99 LLVM 20 Raptor Lake per-token L1-tiled kernel.
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <immintrin.h>
#include <random>
#include <thread>
#include <vector>

#include "basalt/kernels/cpu/nvfp4_avx2.hpp"
#include "basalt/kernels/cpu/swiglu.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"

extern "C" {
struct alignas(32) RustTokBlk {
    uint8_t raw[96];
};
void rust_nvfp4_prep_one(const uint8_t* act, int nb, RustTokBlk* dst);
void rust_nvfp4_256_gu_rows_tokptrs(const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su,
                                    const basalt::kernels::cpu::SwiGlu* glu, const RustTokBlk* const* tbs, int nt,
                                    float* const* ff, int r0, int r1);
void rust_nvfp4_256_down_rows_tokptrs(const uint8_t* w, size_t row_bytes, int n, float sd, const RustTokBlk* const* tbs,
                                      int nt, float* const* out, int r0, int r1);
void rust_nvfp4_256_gu_rows_scratch(const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su,
                                    const basalt::kernels::cpu::SwiGlu* glu, const uint8_t* const* act, int nt,
                                    float* const* ff, int r0, int r1, RustTokBlk* scratch);
void rust_nvfp4_256_down_rows_scratch(const uint8_t* w, size_t row_bytes, int n, float sd, const uint8_t* const* act,
                                      int nt, float* const* out, int r0, int r1, RustTokBlk* scratch);
}

struct SpinPool {
    int n_workers;
    std::atomic<uint64_t> epoch{0};
    std::atomic<int> done{0};
    std::atomic<bool> stop{false};
    std::function<void(int)> fn;
    std::vector<std::thread> threads;

    explicit SpinPool(int nw) : n_workers(nw) {
        threads.reserve(nw);
        for (int i = 0; i < nw; ++i) {
            threads.emplace_back([this, i]() {
                uint64_t seen = 0;
                while (true) {
                    uint64_t ep;
                    while ((ep = epoch.load(std::memory_order_acquire)) == seen) {
                        if (stop.load(std::memory_order_relaxed)) return;
                        _mm_pause();
                    }
                    seen = ep;
                    if (stop.load(std::memory_order_relaxed)) return;
                    fn(i);
                    done.fetch_add(1, std::memory_order_release);
                }
            });
        }
    }
    ~SpinPool() {
        stop.store(true, std::memory_order_release);
        epoch.fetch_add(1, std::memory_order_release);
        for (auto& t : threads) t.join();
    }
    void run(std::function<void(int)> f) {
        fn = std::move(f);
        done.store(0, std::memory_order_relaxed);
        epoch.fetch_add(1, std::memory_order_release);
        fn(n_workers);
        while (done.load(std::memory_order_acquire) < n_workers) _mm_pause();
    }
};

static RustTokBlk* tls_scratch() {
    alignas(32) static thread_local RustTokBlk buf[8 * 256];
    return buf;
}

int main() {
    using namespace basalt::kernels::cpu;
    constexpr int H = 2048;
    constexpr int FF = 512;
    constexpr int NB_H = H / QK_NVFP4;    // 32
    constexpr int NB_F = FF / QK_NVFP4;   // 8
    constexpr size_t GU_ROW = (size_t) NB_H * sizeof(block_nvfp4);
    constexpr size_t UP_OFF = (size_t) FF * GU_ROW;
    constexpr size_t D_ROW  = (size_t) NB_F * sizeof(block_nvfp4);
    constexpr size_t DOWN_OFF = 2 * UP_OFF;
    constexpr size_t BLOB_SZ = DOWN_OFF + (size_t) H * D_ROW;
    constexpr int N_EXPERTS = 32;

    std::mt19937 rng(42);
    std::vector<uint8_t> blobs((size_t) N_EXPERTS * BLOB_SZ);
    for (size_t i = 0; i < blobs.size(); ++i) blobs[i] = (uint8_t) (rng() & 0xFF);
    for (int e = 0; e < N_EXPERTS; ++e) {
        uint8_t* b = blobs.data() + (size_t) e * BLOB_SZ;
        for (size_t off = 0; off < BLOB_SZ; off += sizeof(block_nvfp4)) {
            auto* blk = (block_nvfp4*) (b + off);
            for (int k = 0; k < 4; ++k) blk->d[k] = (uint8_t) (45 + (rng() % 35));
        }
    }

    constexpr int MAXT = 8;
    std::vector<block_q8_0> act_h(MAXT * (H / QK8_0));
    std::vector<block_q8_0> act_f(MAXT * (FF / QK8_0));
    // Non-dyadic varied fp16 scales (0x2D13..0x35AB) to rigorously test FP32 associativity
    auto fill_q8 = [&](std::vector<block_q8_0>& v) {
        for (auto& blk : v) {
            blk.d = (uint16_t) (0x2D00 + (rng() % 0x07FF));
            for (int i = 0; i < QK8_0; ++i) blk.qs[i] = (int8_t) ((int) (rng() % 201) - 100);
        }
    };
    fill_q8(act_h);
    fill_q8(act_f);

    const void* ah_p[MAXT];
    const uint8_t* ah_u[MAXT];
    const void* af_p[MAXT];
    const uint8_t* af_u[MAXT];
    for (int t = 0; t < MAXT; ++t) {
        ah_p[t] = act_h.data() + t * (H / QK8_0);
        ah_u[t] = (const uint8_t*) ah_p[t];
        af_p[t] = act_f.data() + t * (FF / QK8_0);
        af_u[t] = (const uint8_t*) af_p[t];
    }

    SwiGlu glu{};
    const float sg = 0.0053f, su = 0.0047f, sd = 0.0061f;

    std::printf("=== 1. STRICT NON-DYADIC NUMERICAL PARITY CHECK (NT = 1..8) ===\n");
    for (int nt = 1; nt <= 8; ++nt) {
        std::vector<float> ff_m(nt * FF), ff_r(nt * FF), out_m(nt * H), out_r(nt * H);
        float *ffmp[MAXT], *ffrp[MAXT], *omp[MAXT], *orp[MAXT];
        for (int t = 0; t < nt; ++t) {
            ffmp[t] = ff_m.data() + t * FF;
            ffrp[t] = ff_r.data() + t * FF;
            omp[t] = out_m.data() + t * H;
            orp[t] = out_r.data() + t * H;
        }
        nvfp4_256_gu_rows_dpbusd(blobs.data(), GU_ROW, UP_OFF, H, sg, su, glu, ah_p, nt, ffmp, 0, FF);
        rust_nvfp4_256_gu_rows_scratch(blobs.data(), GU_ROW, UP_OFF, H, sg, su, &glu, ah_u, nt, ffrp, 0, FF, tls_scratch());
        nvfp4_256_down_rows_dpbusd(blobs.data() + DOWN_OFF, D_ROW, FF, sd, af_p, nt, omp, 0, H);
        rust_nvfp4_256_down_rows_scratch(blobs.data() + DOWN_OFF, D_ROW, FF, sd, af_u, nt, orp, 0, H, tls_scratch());
        double max_gu = 0.0, max_dn = 0.0, mag_gu = 0.0, mag_dn = 0.0;
        for (size_t i = 0; i < ff_m.size(); ++i) {
            max_gu = std::max(max_gu, (double) std::fabs(ff_m[i] - ff_r[i]));
            mag_gu = std::max(mag_gu, (double) std::fabs(ff_m[i]));
        }
        for (size_t i = 0; i < out_m.size(); ++i) {
            max_dn = std::max(max_dn, (double) std::fabs(out_m[i] - out_r[i]));
            mag_dn = std::max(mag_dn, (double) std::fabs(out_m[i]));
        }
        std::printf("  NT=%d | gu_mag=%7.2f rel_err=%.2e | dn_mag=%6.2f rel_err=%.2e\n",
                    nt, mag_gu, max_gu / std::max(mag_gu, 1e-12),
                    mag_dn, max_dn / std::max(mag_dn, 1e-12));
    }

    std::printf("\n=== 2. PERSISTENT 19+1 SPIN-POOL BENCHMARK (ALL NT = 1..8, 56.6 MB > L3) ===\n");
    SpinPool pool(19);
    const int n_threads = 20;
    std::vector<float> ff_buf((size_t) n_threads * MAXT * FF);
    std::vector<float> out_buf((size_t) n_threads * MAXT * H);
    std::vector<RustTokBlk> tb_h(MAXT * NB_H);
    std::vector<RustTokBlk> tb_f(MAXT * NB_F);
    const RustTokBlk* tbh_ptrs[MAXT];
    const RustTokBlk* tbf_ptrs[MAXT];
    for (int t = 0; t < MAXT; ++t) {
        tbh_ptrs[t] = tb_h.data() + t * NB_H;
        tbf_ptrs[t] = tb_f.data() + t * NB_F;
    }

    auto bench_pool = [&](int nt, int mode, int iters) -> double {
        constexpr int GU_PARTS = 8, D_PARTS = 4;
        const int tot_gu = N_EXPERTS * GU_PARTS;
        const int tot_d  = N_EXPERTS * D_PARTS;
        auto run_once = [&]() {
            if (mode == 2) {
                for (int t = 0; t < nt; ++t) {
                    rust_nvfp4_prep_one(ah_u[t], NB_H, tb_h.data() + t * NB_H);
                    rust_nvfp4_prep_one(af_u[t], NB_F, tb_f.data() + t * NB_F);
                }
            }
            std::atomic<int> cur_gu{0}, cur_d{0};
            pool.run([&](int tid) {
                float *ffp[MAXT], *op[MAXT];
                for (int t = 0; t < nt; ++t) {
                    ffp[t] = ff_buf.data() + (tid * MAXT + t) * FF;
                    op[t]  = out_buf.data() + (tid * MAXT + t) * H;
                }
                while (true) {
                    int idx = cur_gu.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= tot_gu) break;
                    int e = idx / GU_PARTS, p = idx % GU_PARTS;
                    int r0 = p * (FF / GU_PARTS), r1 = (p + 1) * (FF / GU_PARTS);
                    const uint8_t* b = blobs.data() + (size_t) e * BLOB_SZ;
                    if (mode == 0) nvfp4_256_gu_rows_dpbusd(b, GU_ROW, UP_OFF, H, sg, su, glu, ah_p, nt, ffp, r0, r1);
                    else if (mode == 1) rust_nvfp4_256_gu_rows_scratch(b, GU_ROW, UP_OFF, H, sg, su, &glu, ah_u, nt, ffp, r0, r1, tls_scratch());
                    else rust_nvfp4_256_gu_rows_tokptrs(b, GU_ROW, UP_OFF, H, sg, su, &glu, tbh_ptrs, nt, ffp, r0, r1);
                }
                while (true) {
                    int idx = cur_d.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= tot_d) break;
                    int e = idx / D_PARTS, p = idx % D_PARTS;
                    int r0 = p * (H / D_PARTS), r1 = (p + 1) * (H / D_PARTS);
                    const uint8_t* b = blobs.data() + (size_t) e * BLOB_SZ;
                    if (mode == 0) nvfp4_256_down_rows_dpbusd(b + DOWN_OFF, D_ROW, FF, sd, af_p, nt, op, r0, r1);
                    else if (mode == 1) rust_nvfp4_256_down_rows_scratch(b + DOWN_OFF, D_ROW, FF, sd, af_u, nt, op, r0, r1, tls_scratch());
                    else rust_nvfp4_256_down_rows_tokptrs(b + DOWN_OFF, D_ROW, FF, sd, tbf_ptrs, nt, op, r0, r1);
                }
            });
        };
        run_once();
        run_once();
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) run_once();
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
    };

    double gb = (double) N_EXPERTS * (double) BLOB_SZ / 1e9;
    for (int nt = 1; nt <= 8; ++nt) {
        double m0 = bench_pool(nt, 0, 35);
        double m1 = bench_pool(nt, 1, 35);
        double m2 = bench_pool(nt, 2, 35);
        std::printf("  Pool20 NT=%d | MSVC=%6.3f ms (%5.1f GB/s) | Rust=%6.3f ms (%5.1f GB/s, %+5.1f%%) | Rust+TokPtr=%6.3f ms (%5.1f GB/s, %+5.1f%%)\n",
                    nt, m0, gb / (m0 / 1000.0), m1, gb / (m1 / 1000.0), 100.0 * (m0 / m1 - 1.0),
                    m2, gb / (m2 / 1000.0), 100.0 * (m0 / m2 - 1.0));
    }
    return 0;
}
