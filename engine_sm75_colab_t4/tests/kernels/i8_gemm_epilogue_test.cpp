// tests/kernels/i8_gemm_epilogue_test.cpp - the int8 product's epilogues agree bit for bit: StoreBF16 stores the BF16
// rounding (to nearest even) of what Store stores, and Add adds Store's value to what was there, on every path the token
// count and the split-K workspace pick (the few-token GEMV, the Tiny / Small / Mid / Big tiles, split K, stream-K), and
// what the workspace's paths store is what the tiles alone store.
#include "basalt/prefill/i8_gemm.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

namespace i8 = basalt::prefill::i8;

#define CK(x) do { cudaError_t e_ = (x); if (e_) { std::printf("CUDA %s @%d\n", cudaGetErrorString(e_), __LINE__); std::exit(1); } } while (0)

static uint16_t bf16_rne(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

static void check_row_map_and_mma() {
    constexpr int R = 128, K = 256, ld = R + 4;
    std::vector<int8_t> w(R * K), x(9 * K);
    std::vector<float> scales(R);
    std::vector<int32_t> ids(R);
    for (int r = 0; r < R; ++r) {
        ids[r] = (r % 7 == 0) ? -1 : (37 * r + 9) % R;
        scales[r] = (1 + r % 3) * 0.125f;
        for (int k = 0; k < K; ++k) w[r * K + k] = (int8_t) ((13 * k + r * 7 + k / 16) % 255 - 127);
    }
    for (int t = 0; t < 9; ++t)
        for (int k = 0; k < K; ++k) x[t * K + k] = (int8_t) ((k * 3 + t * 29 + k / 8) % 251 - 125);
    int8_t* dw;
    int32_t* di;
    float *ds, *dy;
    CK(cudaMalloc(&dw, w.size()));
    CK(cudaMalloc(&di, ids.size() * sizeof(int32_t)));
    CK(cudaMalloc(&ds, (R + 1) * sizeof(float)));
    CK(cudaMalloc(&dy, 9 * ld * sizeof(float)));
    CK(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(di, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(ds + 1, scales.data(), R * sizeof(float), cudaMemcpyHostToDevice));
    for (int T : {8, 9}) {
        void* act;
        CK(cudaMalloc(&act, i8::plane_bytes(T, K)));
        std::vector<float> sa(T);
        for (int t = 0; t < T; ++t) sa[t] = 0.25f * (1 + t % 4);
        CK(cudaMemcpy(act, x.data(), T * K, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(i8::plane_scales(act, T, K), sa.data(), T * sizeof(float), cudaMemcpyHostToDevice));
        std::vector<float> got(T * ld, -99.0f);
        CK(cudaMemcpy(dy, got.data(), got.size() * sizeof(float), cudaMemcpyHostToDevice));
        i8::Segment seg{dw, R, dy, ld, ds + 1, T == 8 ? di : nullptr};
        i8::gemm_segmented(&seg, 1, K, act, T, i8::Epilogue::Add, nullptr);
        CK(cudaMemcpy(got.data(), dy, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (int t = 0; t < T; ++t) for (int r = 0; r < ld; ++r) {
            float ref = -99.0f;
            if (r < R) {
                const int wr = T == 8 ? (ids[r] < 0 ? 0 : ids[r]) : r;
                int sum = 0;
                for (int k = 0; k < K; ++k) sum += (int) x[t * K + k] * (int) w[wr * K + k];
                ref += ((float) sum * sa[t]) * scales[wr];
            }
            if (got[t * ld + r] != ref) {
                std::printf("FAIL I8 reference T=%d token=%d row=%d got=%g expected=%g\n", T, t, r, got[t * ld + r], ref);
                std::exit(1);
            }
        }
        CK(cudaFree(act));
    }
    CK(cudaFree(dy)); CK(cudaFree(ds)); CK(cudaFree(di)); CK(cudaFree(dw));
}

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) { std::printf("no CUDA device\n"); return 77; }
    check_row_map_and_mma();
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.f, 1.f);
    int bad = 0;
    // one wide weight (split K where the tiles leave SMs idle) and a two-segment product
    // (a short K: the persistent tiles)
    for (const auto& [rows, K] : {std::pair<int64_t, int64_t>{256, 4096}, {2048, 4096}, {2048, 512}}) {
        const int64_t rows2 = 128;
        std::vector<float> wh((size_t) (rows + rows2) * K);
        for (auto& v : wh) v = nd(rng);
        void *w = nullptr, *w2 = nullptr, *act = nullptr, *ws = nullptr;
        float *xf = nullptr, *wf = nullptr;
        CK(cudaMalloc(&w, i8::plane_bytes(rows, K)));
        CK(cudaMalloc(&w2, i8::plane_bytes(rows2, K)));
        CK(cudaMalloc(&wf, wh.size() * 4));
        CK(cudaMemcpy(wf, wh.data(), wh.size() * 4, cudaMemcpyHostToDevice));
        i8::quantize(wf, i8::In::F32, rows, K, K, w, nullptr);
        i8::quantize(wf + rows * K, i8::In::F32, rows2, K, K, w2, nullptr);
        const size_t ws_bytes = 64ull << 20;
        CK(cudaMalloc(&ws, ws_bytes));
        for (const int64_t T : {1, 5, 8, 24, 100, 300, 1000, 4700, 5000}) {
            std::vector<float> xh((size_t) T * K);
            for (auto& v : xh) v = nd(rng);
            CK(cudaMalloc(&xf, xh.size() * 4));
            CK(cudaMalloc(&act, i8::plane_bytes(T, K)));
            CK(cudaMemcpy(xf, xh.data(), xh.size() * 4, cudaMemcpyHostToDevice));
            i8::quantize(xf, i8::In::F32, T, K, K, act, nullptr);
            const int64_t ld = rows + rows2;
            float *ys = nullptr, *ya = nullptr;
            uint16_t* yb = nullptr;
            CK(cudaMalloc(&ys, (size_t) T * ld * 4));
            CK(cudaMalloc(&ya, (size_t) T * ld * 4));
            CK(cudaMalloc(&yb, (size_t) T * ld * 2));
            std::vector<float> base((size_t) T * ld);
            for (auto& v : base) v = nd(rng);
            CK(cudaMemcpy(ya, base.data(), base.size() * 4, cudaMemcpyHostToDevice));
            std::vector<float> ref;   // Store without the workspace
            for (const bool split : {false, true}) {
                const i8::Segment ss[2] = {{w, rows, ys, ld, nullptr}, {w2, rows2, ys + rows, ld, nullptr}};
                const i8::Segment sb[2] = {{w, rows, yb, ld, nullptr}, {w2, rows2, yb + rows, ld, nullptr}};
                const i8::Segment sa[2] = {{w, rows, ya, ld, nullptr}, {w2, rows2, ya + rows, ld, nullptr}};
                for (const int nseg : {1, 2}) {
                    CK(cudaMemcpy(ya, base.data(), base.size() * 4, cudaMemcpyHostToDevice));
                    CK(cudaMemset(ys, 0, (size_t) T * ld * 4));
                    CK(cudaMemset(yb, 0, (size_t) T * ld * 2));
                    void* wsp = split ? ws : nullptr;
                    const size_t wsb = split ? ws_bytes : 0;
                    i8::gemm_segmented(ss, nseg, K, act, T, i8::Epilogue::Store, nullptr, wsp, wsb);
                    i8::gemm_segmented(sb, nseg, K, act, T, i8::Epilogue::StoreBF16, nullptr, wsp, wsb);
                    i8::gemm_segmented(sa, nseg, K, act, T, i8::Epilogue::Add, nullptr, wsp, wsb);
                    CK(cudaDeviceSynchronize());
                    std::vector<float> hs((size_t) T * ld), ha((size_t) T * ld);
                    std::vector<uint16_t> hb((size_t) T * ld);
                    CK(cudaMemcpy(hs.data(), ys, hs.size() * 4, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(ha.data(), ya, ha.size() * 4, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(hb.data(), yb, hb.size() * 2, cudaMemcpyDeviceToHost));
                    const int64_t cols = nseg == 2 ? ld : rows;
                    if (!split && nseg == 1) ref = hs;
                    int64_t diff_b = 0, diff_a = 0, zero = 0, diff_w = 0;
                    for (int64_t t = 0; t < T; ++t)
                        for (int64_t r = 0; r < cols; ++r) {
                            const size_t i = (size_t) (t * ld + r);
                            diff_b += hb[i] != bf16_rne(hs[i]);
                            diff_a += ha[i] != base[i] + hs[i];
                            zero += hs[i] == 0.0f;
                            if (r < rows) diff_w += hs[i] != ref[i];
                        }
                    const bool ok = diff_b == 0 && diff_a == 0 && diff_w == 0 && zero < T * cols / 100;
                    if (!ok) ++bad;
                    std::printf("%s   rows %lld+%d K %lld T %lld %s %d segment(s): BF16 %lld differ, Add %lld differ, %lld differ from the tiles alone\n", ok ? "ok" : "FAIL",
                                (long long) rows, nseg == 2 ? (int) rows2 : 0, (long long) K, (long long) T, split ? "split-K allowed" : "no split",
                                nseg, (long long) diff_b, (long long) diff_a, (long long) diff_w);
                }
            }
            CK(cudaFree(ys)); CK(cudaFree(ya)); CK(cudaFree(yb)); CK(cudaFree(xf)); CK(cudaFree(act));
        }
        CK(cudaFree(w)); CK(cudaFree(w2)); CK(cudaFree(wf)); CK(cudaFree(ws));
    }
    std::printf(bad ? "FAILED\n" : "all passed\n");
    return bad ? 1 : 0;
}
