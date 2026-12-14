// src/models/qwen4exp/kernels/cvec.cu - dual-slot LLNA-preserving control vectors + zero-launch L25 hidden-state tap.
#include "basalt/core/checkpoint_regions.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/models/qwen4exp/kernels/cvec.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace basalt::kernels {
namespace {

constexpr int THREADS = 256;
constexpr int MAXK = 16;   // n_embd up to 4096, held in registers between reductions and updates

Cvec g_cvec;
float g_gain1_host = 0.0f;
float g_gain2_host = 0.0f;
int32_t g_wb_bank_host = -1;
float g_wb_gain_host = 0.0f;

constexpr int kDevices = 64;
struct DevTables {
    float* dir1 = nullptr;
    float* s1 = nullptr;
    float* gain1 = nullptr;
    float* dir2 = nullptr;
    float* s2 = nullptr;
    float* gain2 = nullptr;
    float* wb_dirs = nullptr;         // [wb_n_ops, n_layers, n_embd]
    int32_t* wb_bank = nullptr;       // 4-byte device int32 (-1 = inactive)
    float* wb_gain = nullptr;         // 4-byte device float (0.0 = inactive)
    float* wb_wp_u = nullptr;         // [(wb_wp_hi - wb_wp_lo + 1), wb_wp_rank, n_embd]
    float* wb_wp_v = nullptr;         // [(wb_wp_hi - wb_wp_lo + 1), wb_wp_rank, n_embd]
    float* wb_wp_basis = nullptr;
    float* wb_wp_latch = nullptr;     // [n_layers * 16] prompt-level Paper 1 two-axis gate latch
    int32_t* wb_wp_step = nullptr;    // [n_layers] Paper 3 finite-horizon zero-tail decode counter
    float* wb_rb = nullptr;           // [n_layers, n_expert] router logit bias
    float* wb_rb_k = nullptr;         // [(wb_rb_hi - wb_rb_lo + 1), wb_rb_rank, n_embd] input-conditioned router keys
    float* wb_rb_w = nullptr;         // [(wb_rb_hi - wb_rb_lo + 1), wb_rb_rank, n_expert] input-conditioned router deltas
    float* wb_rb_latch = nullptr;     // [n_layers * 16] prompt-level router two-axis gate latch
    int32_t* wb_rb_step = nullptr;    // [n_layers] router zero-tail decode counter
    float* tap_buf = nullptr;       // [kCvecTapMaxT * hc * n_embd] when probe_layer >= 0 and not in trace_buf
    float* trace_buf = nullptr;       // [n_tap_layers, kCvecTapMaxT, hc, n_embd] fp32 when trace_sandbox
    int32_t* route_ids_buf = nullptr; // [n_layers, kCvecTapMaxT, kCvecTraceTopK] int32 when trace_sandbox
    float* route_w_buf = nullptr;     // [n_layers, kCvecTapMaxT, kCvecTraceTopK] fp32 when trace_sandbox
    int32_t* pack_ids_buf = nullptr;  // [kCvecTapMaxT, n_layers, kCvecTraceTopK] int32 packed for D2H
    uint16_t* pack_w_fp16_buf = nullptr;   // [kCvecTapMaxT, n_layers, kCvecTraceTopK] fp16 packed for D2H
    uint16_t* pack_res_fp16_buf = nullptr; // [kCvecTapMaxT, n_tap_layers, n_embd] fp16 hc-averaged for D2H
    float* moe_in_buf = nullptr;      // [n_tap_layers, kCvecTapMaxT, n_embd] fp32 post-HC-read pre-MoE input
    uint16_t* pack_moe_fp16_buf = nullptr; // [kCvecTapMaxT, n_tap_layers, n_embd] fp16 packed for D2H
    int32_t* h_pack_ids = nullptr;    // pinned host staging for pack_ids_buf
    uint16_t* h_pack_w = nullptr;     // pinned host staging for pack_w_fp16_buf
    uint16_t* h_pack_res = nullptr;   // pinned host staging for pack_res_fp16_buf
    uint16_t* h_pack_moe = nullptr;   // pinned host staging for pack_moe_fp16_buf
};
DevTables g_dev[kDevices];
std::vector<float> g_dir1_host, g_s1_host;
std::vector<float> g_dir2_host, g_s2_host;
std::vector<float> g_wb_dirs_host;
std::vector<float> g_wb_wp_u_host, g_wb_wp_v_host;
std::vector<float> g_wb_wp_basis, g_wb_wp_angles;
int g_wb_protected_rank = 0;
std::vector<float> g_wb_rb_host, g_wb_rb_k_host, g_wb_rb_w_host;
std::vector<float> g_probe_dir_host;
std::vector<float> g_tap_stage_host;

int cur_device() {
    int d = 0;
    if (cudaGetDevice(&d) not_eq cudaSuccess || d < 0 || d >= kDevices) d = 0;
    return d;
}

void free_dev(DevTables& t) {
    if (t.dir1 not_eq nullptr) cudaFree(t.dir1);
    if (t.s1 not_eq nullptr) cudaFree(t.s1);
    if (t.gain1 not_eq nullptr) cudaFree(t.gain1);
    if (t.dir2 not_eq nullptr) cudaFree(t.dir2);
    if (t.s2 not_eq nullptr) cudaFree(t.s2);
    if (t.gain2 not_eq nullptr) cudaFree(t.gain2);
    if (t.wb_dirs not_eq nullptr) cudaFree(t.wb_dirs);
    if (t.wb_bank not_eq nullptr) cudaFree(t.wb_bank);
    if (t.wb_gain not_eq nullptr) cudaFree(t.wb_gain);
    if (t.wb_wp_u not_eq nullptr) cudaFree(t.wb_wp_u);
    if (t.wb_wp_v not_eq nullptr) cudaFree(t.wb_wp_v);
    if (t.wb_wp_basis) cudaFree(t.wb_wp_basis);
    if (t.wb_wp_latch not_eq nullptr) cudaFree(t.wb_wp_latch);
    if (t.wb_wp_step not_eq nullptr) cudaFree(t.wb_wp_step);
    if (t.wb_rb not_eq nullptr) cudaFree(t.wb_rb);
    if (t.wb_rb_k not_eq nullptr) cudaFree(t.wb_rb_k);
    if (t.wb_rb_w not_eq nullptr) cudaFree(t.wb_rb_w);
    if (t.wb_rb_latch not_eq nullptr) cudaFree(t.wb_rb_latch);
    if (t.wb_rb_step not_eq nullptr) cudaFree(t.wb_rb_step);
    if (t.tap_buf not_eq nullptr) cudaFree(t.tap_buf);
    if (t.trace_buf not_eq nullptr) cudaFree(t.trace_buf);
    if (t.route_ids_buf not_eq nullptr) cudaFree(t.route_ids_buf);
    if (t.route_w_buf not_eq nullptr) cudaFree(t.route_w_buf);
    if (t.pack_ids_buf not_eq nullptr) cudaFree(t.pack_ids_buf);
    if (t.pack_w_fp16_buf not_eq nullptr) cudaFree(t.pack_w_fp16_buf);
    if (t.pack_res_fp16_buf not_eq nullptr) cudaFree(t.pack_res_fp16_buf);
    if (t.moe_in_buf not_eq nullptr) cudaFree(t.moe_in_buf);
    if (t.pack_moe_fp16_buf not_eq nullptr) cudaFree(t.pack_moe_fp16_buf);
    if (t.h_pack_ids not_eq nullptr) cudaFreeHost(t.h_pack_ids);
    if (t.h_pack_w not_eq nullptr) cudaFreeHost(t.h_pack_w);
    if (t.h_pack_res not_eq nullptr) cudaFreeHost(t.h_pack_res);
    if (t.h_pack_moe not_eq nullptr) cudaFreeHost(t.h_pack_moe);
    t = DevTables{};
}

bool upload_wb_here(std::string& err) {
    DevTables& t = g_dev[cur_device()];
    if (not g_wb_dirs_host.empty() && g_cvec.wb_n_ops > 0 && t.wb_dirs == nullptr) {
        const bool ok =
            cudaMalloc(&t.wb_dirs, g_wb_dirs_host.size() * sizeof(float)) == cudaSuccess &&
            cudaMalloc(&t.wb_bank, sizeof(int32_t)) == cudaSuccess &&
            cudaMalloc(&t.wb_gain, sizeof(float)) == cudaSuccess &&
            basalt::core::device_copy(t.wb_dirs, g_wb_dirs_host.data(), g_wb_dirs_host.size() * sizeof(float),
                                      cudaMemcpyHostToDevice) == cudaSuccess &&
            basalt::core::device_copy(t.wb_bank, &g_wb_bank_host, sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess &&
            basalt::core::device_copy(t.wb_gain, &g_wb_gain_host, sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
        if (not ok) {
            if (t.wb_dirs not_eq nullptr) { cudaFree(t.wb_dirs); t.wb_dirs = nullptr; }
            if (t.wb_bank not_eq nullptr) { cudaFree(t.wb_bank); t.wb_bank = nullptr; }
            if (t.wb_gain not_eq nullptr) { cudaFree(t.wb_gain); t.wb_gain = nullptr; }
            err = "wb_isa_bank: device allocation failed";
            return false;
        }
    }
    if (not g_wb_wp_u_host.empty() && g_cvec.wb_wp_rank > 0 && t.wb_wp_u == nullptr) {
        const size_t step_elems = (size_t) g_cvec.n_layers * ((g_cvec.wb_wp_flags & 16) ? kCvecLatchSlots : 1);
        const size_t latch_elems = step_elems * 16;
        const bool ok =
            cudaMalloc(&t.wb_wp_u, g_wb_wp_u_host.size() * sizeof(float)) == cudaSuccess &&
            cudaMalloc(&t.wb_wp_v, g_wb_wp_v_host.size() * sizeof(float)) == cudaSuccess &&
            (g_wb_wp_basis.empty() ||
             (cudaMalloc(&t.wb_wp_basis, g_wb_wp_basis.size() * sizeof(float)) == cudaSuccess &&
              basalt::core::device_copy(t.wb_wp_basis, g_wb_wp_basis.data(), g_wb_wp_basis.size() * sizeof(float),
                                        cudaMemcpyHostToDevice) == cudaSuccess)) &&
            cudaMalloc(&t.wb_wp_latch, latch_elems * sizeof(float)) == cudaSuccess &&
            cudaMalloc(&t.wb_wp_step, step_elems * sizeof(int32_t)) == cudaSuccess &&
            cudaMemset(t.wb_wp_latch, 0, latch_elems * sizeof(float)) == cudaSuccess &&
            cudaMemset(t.wb_wp_step, 0, step_elems * sizeof(int32_t)) == cudaSuccess &&
            basalt::core::device_copy(t.wb_wp_u, g_wb_wp_u_host.data(), g_wb_wp_u_host.size() * sizeof(float),
                                      cudaMemcpyHostToDevice) == cudaSuccess &&
            basalt::core::device_copy(t.wb_wp_v, g_wb_wp_v_host.data(), g_wb_wp_v_host.size() * sizeof(float),
                                      cudaMemcpyHostToDevice) == cudaSuccess;
        if (not ok) {
            if (t.wb_wp_u not_eq nullptr) { cudaFree(t.wb_wp_u); t.wb_wp_u = nullptr; }
            if (t.wb_wp_v not_eq nullptr) { cudaFree(t.wb_wp_v); t.wb_wp_v = nullptr; }
            if (t.wb_wp_latch not_eq nullptr) { cudaFree(t.wb_wp_latch); t.wb_wp_latch = nullptr; }
            if (t.wb_wp_step not_eq nullptr) { cudaFree(t.wb_wp_step); t.wb_wp_step = nullptr; }
            if (t.wb_wp_basis) { cudaFree(t.wb_wp_basis); t.wb_wp_basis = nullptr; }
            err = "wb_weight_patch: device allocation failed";
            return false;
        }
    }
    if (not g_wb_rb_host.empty() && g_cvec.wb_rb_loaded && t.wb_rb == nullptr) {
        const size_t step_elems = (size_t) g_cvec.n_layers * ((g_cvec.wb_rb_flags & 16) ? kCvecLatchSlots : 1);
        const size_t latch_elems = step_elems * 16;
        bool ok =
            cudaMalloc(&t.wb_rb, g_wb_rb_host.size() * sizeof(float)) == cudaSuccess &&
            basalt::core::device_copy(t.wb_rb, g_wb_rb_host.data(), g_wb_rb_host.size() * sizeof(float),
                                      cudaMemcpyHostToDevice) == cudaSuccess;
        if (ok && g_cvec.wb_rb_rank > 0 && not g_wb_rb_k_host.empty() && not g_wb_rb_w_host.empty()) {
            ok = cudaMalloc(&t.wb_rb_k, g_wb_rb_k_host.size() * sizeof(float)) == cudaSuccess &&
                 cudaMalloc(&t.wb_rb_w, g_wb_rb_w_host.size() * sizeof(float)) == cudaSuccess &&
                 cudaMalloc(&t.wb_rb_latch, latch_elems * sizeof(float)) == cudaSuccess &&
                 cudaMalloc(&t.wb_rb_step, step_elems * sizeof(int32_t)) == cudaSuccess &&
                 cudaMemset(t.wb_rb_latch, 0, latch_elems * sizeof(float)) == cudaSuccess &&
                 cudaMemset(t.wb_rb_step, 0, step_elems * sizeof(int32_t)) == cudaSuccess &&
                 basalt::core::device_copy(t.wb_rb_k, g_wb_rb_k_host.data(), g_wb_rb_k_host.size() * sizeof(float),
                                           cudaMemcpyHostToDevice) == cudaSuccess &&
                 basalt::core::device_copy(t.wb_rb_w, g_wb_rb_w_host.data(), g_wb_rb_w_host.size() * sizeof(float),
                                           cudaMemcpyHostToDevice) == cudaSuccess;
        }
        if (not ok) {
            if (t.wb_rb not_eq nullptr) { cudaFree(t.wb_rb); t.wb_rb = nullptr; }
            if (t.wb_rb_k not_eq nullptr) { cudaFree(t.wb_rb_k); t.wb_rb_k = nullptr; }
            if (t.wb_rb_w not_eq nullptr) { cudaFree(t.wb_rb_w); t.wb_rb_w = nullptr; }
            if (t.wb_rb_latch not_eq nullptr) { cudaFree(t.wb_rb_latch); t.wb_rb_latch = nullptr; }
            if (t.wb_rb_step not_eq nullptr) { cudaFree(t.wb_rb_step); t.wb_rb_step = nullptr; }
            err = "wb_route_bias: device allocation failed";
            return false;
        }
    }
    return true;
}

bool upload_here(std::string& err) {
    DevTables& t = g_dev[cur_device()];
    if (t.gain1 not_eq nullptr) return true;
    const bool ok1 = not g_dir1_host.empty();
    const bool ok2 = not g_dir2_host.empty();
    const int probe_tap_slot = (g_cvec.trace_sandbox && g_cvec.probe_layer >= 0 && g_cvec.probe_layer < g_cvec.n_layers)
                                   ? g_cvec.layer_to_tap_slot[(size_t) g_cvec.probe_layer]
                                   : -1;
    const bool ok_tap = g_cvec.probe_layer >= 0 && probe_tap_slot < 0;
    const bool ok_trace = g_cvec.trace_sandbox && g_cvec.n_tap_layers > 0 && g_cvec.n_layers > 0;
    const size_t tap_elems = (size_t) kCvecTapMaxT * (size_t) g_cvec.hc * (size_t) g_cvec.n_embd;
    const size_t trace_elems = (size_t) g_cvec.n_tap_layers * tap_elems;
    const size_t route_elems = (size_t) g_cvec.n_layers * (size_t) kCvecTapMaxT * (size_t) kCvecTraceTopK;

    bool ok = true;
    ok = ok && cudaMalloc(&t.gain1, sizeof(float)) == cudaSuccess &&
         basalt::core::device_copy(t.gain1, &g_gain1_host, sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
    ok = ok && cudaMalloc(&t.gain2, sizeof(float)) == cudaSuccess &&
         basalt::core::device_copy(t.gain2, &g_gain2_host, sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
    if (ok && ok1) {
        ok = cudaMalloc(&t.dir1, g_dir1_host.size() * sizeof(float)) == cudaSuccess &&
             cudaMalloc(&t.s1, g_s1_host.size() * sizeof(float)) == cudaSuccess &&
             basalt::core::device_copy(t.dir1, g_dir1_host.data(), g_dir1_host.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
             basalt::core::device_copy(t.s1, g_s1_host.data(), g_s1_host.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
    }
    if (ok && ok2) {
        ok = cudaMalloc(&t.dir2, g_dir2_host.size() * sizeof(float)) == cudaSuccess &&
             cudaMalloc(&t.s2, g_s2_host.size() * sizeof(float)) == cudaSuccess &&
             basalt::core::device_copy(t.dir2, g_dir2_host.data(), g_dir2_host.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
             basalt::core::device_copy(t.s2, g_s2_host.data(), g_s2_host.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
    }
    if (ok && ok_tap) {
        ok = cudaMalloc(&t.tap_buf, tap_elems * sizeof(float)) == cudaSuccess &&
             cudaMemset(t.tap_buf, 0, tap_elems * sizeof(float)) == cudaSuccess;
    }
    if (ok && ok_trace) {
        const size_t pack_res_elems = (size_t) kCvecTapMaxT * (size_t) g_cvec.n_tap_layers * (size_t) g_cvec.n_embd;
        const size_t pack_moe_elems = (size_t) kCvecTapMaxT * (size_t) g_cvec.moe_n_tap_layers * (size_t) g_cvec.n_embd;
        ok = cudaMalloc(&t.trace_buf, trace_elems * sizeof(float)) == cudaSuccess &&
             cudaMemset(t.trace_buf, 0, trace_elems * sizeof(float)) == cudaSuccess &&
             cudaMalloc(&t.route_ids_buf, route_elems * sizeof(int32_t)) == cudaSuccess &&
             cudaMemset(t.route_ids_buf, 0, route_elems * sizeof(int32_t)) == cudaSuccess &&
             cudaMalloc(&t.route_w_buf, route_elems * sizeof(float)) == cudaSuccess &&
             cudaMemset(t.route_w_buf, 0, route_elems * sizeof(float)) == cudaSuccess &&
             cudaMalloc(&t.pack_ids_buf, route_elems * sizeof(int32_t)) == cudaSuccess &&
             cudaMalloc(&t.pack_w_fp16_buf, route_elems * sizeof(uint16_t)) == cudaSuccess &&
             cudaMalloc(&t.pack_res_fp16_buf, pack_res_elems * sizeof(uint16_t)) == cudaSuccess &&
             cudaHostAlloc(&t.h_pack_ids, route_elems * sizeof(int32_t), cudaHostAllocDefault) == cudaSuccess &&
             cudaHostAlloc(&t.h_pack_w, route_elems * sizeof(uint16_t), cudaHostAllocDefault) == cudaSuccess &&
             cudaHostAlloc(&t.h_pack_res, pack_res_elems * sizeof(uint16_t), cudaHostAllocDefault) == cudaSuccess;
        if (ok && g_cvec.trace_moe_input && pack_moe_elems > 0) {
            ok = cudaMalloc(&t.moe_in_buf, pack_moe_elems * sizeof(float)) == cudaSuccess &&
                 cudaMemset(t.moe_in_buf, 0, pack_moe_elems * sizeof(float)) == cudaSuccess &&
                 cudaMalloc(&t.pack_moe_fp16_buf, pack_moe_elems * sizeof(uint16_t)) == cudaSuccess &&
                 cudaHostAlloc(&t.h_pack_moe, pack_moe_elems * sizeof(uint16_t), cudaHostAllocDefault) == cudaSuccess;
        }
    }
    if (not ok || not upload_wb_here(err)) {
        free_dev(t);
        if (err.empty()) err = "control vector: device allocation failed";
        return false;
    }
    return true;
}

__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ void block_reduce3(float& s0, float& s1, float& s2, int count, float part[3][THREADS / 32]) {
    __syncthreads();  // The previous slot may still be reading the shared totals.
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        s0 += __shfl_xor_sync(0xffffffffu, s0, o);
        if (count >= 2) s1 += __shfl_xor_sync(0xffffffffu, s1, o);
        if (count >= 3) s2 += __shfl_xor_sync(0xffffffffu, s2, o);
    }
    if ((threadIdx.x & 31) == 0) {
        const int warp = threadIdx.x >> 5;
        part[0][warp] = s0;
        if (count >= 2) part[1][warp] = s1;
        if (count >= 3) part[2][warp] = s2;
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        const bool active = threadIdx.x < THREADS / 32;
        float p0 = active ? part[0][threadIdx.x] : 0.0f;
        float p1 = (active && count >= 2) ? part[1][threadIdx.x] : 0.0f;
        float p2 = (active && count >= 3) ? part[2][threadIdx.x] : 0.0f;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            p0 += __shfl_xor_sync(0xffffffffu, p0, o);
            if (count >= 2) p1 += __shfl_xor_sync(0xffffffffu, p1, o);
            if (count >= 3) p2 += __shfl_xor_sync(0xffffffffu, p2, o);
        }
        if (threadIdx.x == 0) {
            part[0][0] = p0;
            if (count >= 2) part[1][0] = p1;
            if (count >= 3) part[2][0] = p2;
        }
    }
    __syncthreads();
}

// One block per (stream c, token t):
//   1. Apply the pending FFN write when enabled
//   2. Save exact pre-steer residual into `tap_out` when the tap exists and the row is below kCvecTapMaxT
//   3. Apply Slot 1 (persona / primary) if active at this layer
//   4. Apply Slot 2 (V12-NeuroGate LLNA-preserving orth_add) if active at this layer
//   5. Apply WB-ISA 5-op orthogonal actuator bank (LLNA-preserving orth_add) if wb_bank >= 0
__global__ void cvec_kernel(float* __restrict__ R,
                            const float* __restrict__ dir1, const float* __restrict__ s1_l, const float* __restrict__ gain1_d, int mode1,
                            const float* __restrict__ dir2, const float* __restrict__ s2_l, const float* __restrict__ gain2_d,
                            const float* __restrict__ wb_dirs, const int32_t* __restrict__ wb_bank_d, const float* __restrict__ wb_gain_d,
                            int wb_n_ops, int wb_lo, int wb_hi, int n_layers,
                            float* __restrict__ tap_out,
                            int64_t layer, int n, int hc, int64_t r_ld,
                            const float* __restrict__ bo, int64_t bo_ld, const float* __restrict__ inj, int64_t inj_ld, int write) {
    const int c = blockIdx.x;
    const int64_t t = blockIdx.y;
    float* r = R + t * r_ld + (int64_t) c * n;

    const float g1 = gain1_d not_eq nullptr ? *gain1_d : 0.0f;
    const float s1 = (s1_l not_eq nullptr) ? s1_l[layer] : 0.0f;
    const bool steer1 = (dir1 not_eq nullptr) && (g1 not_eq 0.0f) && (s1 not_eq 0.0f);

    const float g2 = gain2_d not_eq nullptr ? *gain2_d : 0.0f;
    const float s2 = (s2_l not_eq nullptr) ? s2_l[layer] : 0.0f;
    const bool steer2 = (dir2 not_eq nullptr) && (g2 not_eq 0.0f) && (s2 not_eq 0.0f);

    const int wb_bank = (wb_bank_d not_eq nullptr) ? *wb_bank_d : -1;
    const float wb_gain = (wb_gain_d not_eq nullptr) ? *wb_gain_d : 0.0f;
    const bool steer_wb = (wb_dirs not_eq nullptr) && (wb_bank >= 0) && (wb_bank < wb_n_ops) &&
                          (wb_gain not_eq 0.0f) && (layer >= wb_lo) && (layer <= wb_hi);

    const bool do_tap = (tap_out not_eq nullptr) && (t < kCvecTapMaxT);
    if (not steer1 && not steer2 && not steer_wb && not write && not do_tap) return;

    const float w = write ? 2.0f * sigmoidf_(inj[t * inj_ld + c] / (float) hc) : 0.0f;
    const float* b = write ? bo + t * bo_ld : nullptr;
    float* tap_row = do_tap ? (tap_out + ((t * (int64_t) hc + (int64_t) c) * (int64_t) n)) : nullptr;

    float x[MAXK];
    __shared__ float part[3][THREADS / 32];

    // Step 1 + 2: Load residual, fold pending FFN write, and capture pre-steer tap directly from registers.
#pragma unroll
    for (int k = 0; k < MAXK; ++k) {
        const int d = threadIdx.x + k * THREADS;
        if (d < n) {
            float xv = r[d];
            if (write) xv = fmaf(b[d], w, xv);
            x[k] = xv;
            if (do_tap) tap_row[d] = xv;
        }
    }

    // Step 3: Slot 1 (persona / primary control vector with continuous gain g1)
    if (steer1) {
        const float* v1 = dir1 + layer * n;
        if (mode1 == 1) {
#pragma unroll
            for (int k = 0; k < MAXK; ++k) {
                const int d = threadIdx.x + k * THREADS;
                if (d < n) x[k] = fmaf(g1, v1[d], x[k]);
            }
        } else {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
#pragma unroll
            for (int k = 0; k < MAXK; ++k) {
                const int d = threadIdx.x + k * THREADS;
                if (d < n) {
                    const float xv = x[k];
                    const float vd = v1[d];
                    if (mode1 == 0) {
                        a0 = fmaf(xv, vd, a0);
                    } else if (mode1 == 2) {
                        const float sum = fmaf(g1, vd, xv);
                        a0 = fmaf(xv, xv, a0);
                        a1 = fmaf(sum, sum, a1);
                    } else {
                        const float gvd = g1 * vd;
                        a0 = fmaf(xv, xv, a0);
                        a1 = fmaf(xv, gvd, a1);
                        a2 = fmaf(gvd, gvd, a2);
                    }
                }
            }
            block_reduce3(a0, a1, a2, mode1 == 0 ? 1 : (mode1 == 2 ? 2 : 3), part);
            float coeff_h = 1.0f, coeff_v = 0.0f;
            if (mode1 == 0) {
                coeff_h = 1.0f;
                coeff_v = -(part[0][0] * s1 * g1);
            } else if (mode1 == 2) {
                const float h2 = part[0][0];
                const float hd2 = fmaxf(part[1][0], 1e-12f);
                const float scale = (h2 > 1e-12f) ? sqrtf(h2 / hd2) : 1.0f;
                coeff_h = scale;
                coeff_v = scale * g1;
            } else {
                const float h2 = part[0][0];
                const float hd = part[1][0];
                const float d2 = part[2][0];
                const float inv_h2 = (h2 > 1e-12f) ? (1.0f / h2) : 0.0f;
                const float alpha = hd * inv_h2;
                const float d_perp2 = fmaxf(d2 - hd * alpha, 0.0f);
                const float beta = (h2 > 1e-12f) ? sqrtf(h2 / fmaxf(h2 + d_perp2, 1e-12f)) : 1.0f;
                coeff_h = beta * (1.0f - alpha);
                coeff_v = h2 > 1e-12f ? beta * g1 : 0.0f;
            }
#pragma unroll
            for (int k = 0; k < MAXK; ++k) {
                const int d = threadIdx.x + k * THREADS;
                if (d < n) {
                    if (mode1 == 0) x[k] = fmaf(coeff_v, v1[d], x[k]);
                    else x[k] = fmaf(coeff_h, x[k], coeff_v * v1[d]);
                }
            }
        }
    }

    // Step 4: Slot 2 (V12-NeuroGate think controller — ALWAYS exact LLNA-preserving orth_add geodesic)
    if (steer2) {
        const float* v2 = dir2 + layer * n;
        const float eff_g2 = g2 * s2;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
#pragma unroll
        for (int k = 0; k < MAXK; ++k) {
            const int d = threadIdx.x + k * THREADS;
            if (d < n) {
                const float xv = x[k];
                const float gvd = eff_g2 * v2[d];
                a0 = fmaf(xv, xv, a0);
                a1 = fmaf(xv, gvd, a1);
                a2 = fmaf(gvd, gvd, a2);
            }
        }
        block_reduce3(a0, a1, a2, 3, part);
        const float h2 = part[0][0];
        const float hd = part[1][0];
        const float d2 = part[2][0];
        const float inv_h2 = (h2 > 1e-12f) ? (1.0f / h2) : 0.0f;
        const float alpha = hd * inv_h2;
        const float d_perp2 = fmaxf(d2 - hd * alpha, 0.0f);
        const float beta = (h2 > 1e-12f) ? sqrtf(h2 / fmaxf(h2 + d_perp2, 1e-12f)) : 1.0f;
        const float coeff_h = beta * (1.0f - alpha);
        const float coeff_v = h2 > 1e-12f ? beta * eff_g2 : 0.0f;
#pragma unroll
        for (int k = 0; k < MAXK; ++k) {
            const int d = threadIdx.x + k * THREADS;
            if (d < n) x[k] = fmaf(coeff_h, x[k], coeff_v * v2[d]);
        }
    }

    // Step 5: WB-ISA 5-op orthogonal actuator bank (exact LLNA-preserving orth_add geodesic)
    if (steer_wb) {
        const float* v_wb = wb_dirs + ((size_t) wb_bank * (size_t) n_layers + (size_t) layer) * (size_t) n;
        const float eff_g = wb_gain;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
#pragma unroll
        for (int k = 0; k < MAXK; ++k) {
            const int d = threadIdx.x + k * THREADS;
            if (d < n) {
                const float xv = x[k];
                const float gvd = eff_g * v_wb[d];
                a0 = fmaf(xv, xv, a0);
                a1 = fmaf(xv, gvd, a1);
                a2 = fmaf(gvd, gvd, a2);
            }
        }
        block_reduce3(a0, a1, a2, 3, part);
        const float h2 = part[0][0];
        const float hd = part[1][0];
        const float d2 = part[2][0];
        const float inv_h2 = (h2 > 1e-12f) ? (1.0f / h2) : 0.0f;
        const float alpha = hd * inv_h2;
        const float d_perp2 = fmaxf(d2 - hd * alpha, 0.0f);
        const float beta = (h2 > 1e-12f) ? sqrtf(h2 / fmaxf(h2 + d_perp2, 1e-12f)) : 1.0f;
        const float coeff_h = beta * (1.0f - alpha);
        const float coeff_v = h2 > 1e-12f ? beta * eff_g : 0.0f;
#pragma unroll
        for (int k = 0; k < MAXK; ++k) {
            const int d = threadIdx.x + k * THREADS;
            if (d < n) x[k] = fmaf(coeff_h, x[k], coeff_v * v_wb[d]);
        }
    }

    // Store back if anything modified R
    if (write || steer1 || steer2 || steer_wb) {
#pragma unroll
        for (int k = 0; k < MAXK; ++k) {
            const int d = threadIdx.x + k * THREADS;
            if (d < n) r[d] = x[k];
        }
    }
}

bool g_dump_active = false;
int64_t g_dump_layers = 0;
int64_t g_dump_n_embd = 0;
int64_t g_dump_hc = 0;
std::vector<float> g_dump_buf;

}  // namespace

const Cvec& cvec() { return g_cvec; }

bool cvec_upload_dual(const std::vector<float>& dir1, const std::vector<float>& s1, int mode1, bool has_slot1,
                      const std::vector<float>& dir2, const std::vector<float>& s2, bool has_slot2,
                      int probe_layer, const std::vector<float>& probe_dir,
                      int64_t n_embd, int64_t hc, std::string& err,
                      const std::vector<int>& trace_layers,
                      bool trace_moe_input,
                      const std::vector<int>& moe_trace_layers) {
    if (n_embd < 1 || n_embd > (int64_t) THREADS * MAXK) { err = "control vector: unsupported n_embd"; return false; }
    const size_t n_layers = std::max(s1.size(), s2.size());
    if (n_layers == 0) { err = "control vector: empty layer tables"; return false; }
    if (has_slot1 && dir1.size() not_eq n_layers * (size_t) n_embd) { err = "control vector: bad slot1 table sizes"; return false; }
    if (has_slot2 && dir2.size() not_eq n_layers * (size_t) n_embd) { err = "control vector: bad slot2 table sizes"; return false; }
    if (probe_layer >= 0 && (size_t) probe_layer >= n_layers) { err = "control vector: probe_layer out of range"; return false; }
    if (probe_layer >= 0 && not probe_dir.empty() && probe_dir.size() not_eq (size_t) n_embd) {
        err = "control vector: probe_dir size mismatch";
        return false;
    }

    for (int tl : trace_layers) {
        if (tl == 0) {
            err = "trace_sandbox: layer 0 is forbidden (PLE double-add on layer 1)";
            return false;
        }
        if (tl < 1 || (size_t) tl >= n_layers) {
            err = "trace_sandbox: tap layer out of range";
            return false;
        }
    }
    int prev = 0;
    cudaGetDevice(&prev);
    for (int d = 0; d < kDevices; ++d) {
        if (g_dev[d].gain1 == nullptr) continue;
        cudaSetDevice(d);
        cudaDeviceSynchronize();
        free_dev(g_dev[d]);
    }
    cudaSetDevice(prev);

    g_cvec = Cvec{};
    g_cvec.n_embd = n_embd;
    g_cvec.hc = hc;
    g_cvec.mode = mode1;
    g_cvec.has_slot1 = has_slot1;
    g_cvec.has_slot2 = has_slot2;
    g_cvec.probe_layer = probe_layer;
    g_cvec.n_layers = (int) n_layers;
    g_cvec.layer_to_tap_slot.assign(n_layers, -1);
    for (int tl : trace_layers) {
        if (tl >= 1 && (size_t) tl < n_layers && g_cvec.layer_to_tap_slot[(size_t) tl] < 0 &&
            g_cvec.n_tap_layers < kCvecTraceMaxTap) {
            g_cvec.tap_layers[g_cvec.n_tap_layers] = tl;
            g_cvec.layer_to_tap_slot[(size_t) tl] = g_cvec.n_tap_layers++;
        }
    }
    g_cvec.trace_sandbox = g_cvec.n_tap_layers > 0;
    g_cvec.layer_to_moe_slot.assign(n_layers, -1);
    g_cvec.moe_n_tap_layers = 0;
    if (trace_moe_input && g_cvec.trace_sandbox) {
        const std::vector<int>& mlist = not moe_trace_layers.empty() ? moe_trace_layers : trace_layers;
        for (int ml : mlist) {
            if (ml >= 0 && (size_t) ml < n_layers && g_cvec.layer_to_moe_slot[(size_t) ml] < 0 &&
                g_cvec.moe_n_tap_layers < kCvecMoeMaxTap) {
                g_cvec.moe_tap_layers[g_cvec.moe_n_tap_layers] = ml;
                g_cvec.layer_to_moe_slot[(size_t) ml] = g_cvec.moe_n_tap_layers++;
            }
        }
    }
    g_cvec.trace_moe_input = (g_cvec.moe_n_tap_layers > 0);

    g_dir1_host = has_slot1 ? dir1 : std::vector<float>();
    g_s1_host = has_slot1 ? s1 : std::vector<float>();
    g_dir2_host = has_slot2 ? dir2 : std::vector<float>();
    g_s2_host = has_slot2 ? s2 : std::vector<float>();
    g_wb_dirs_host.clear();
    g_wb_wp_u_host.clear();
    g_wb_wp_v_host.clear();
    g_wb_wp_basis.clear();
    g_wb_wp_angles.clear();
    g_wb_protected_rank = 0;
    g_wb_rb_host.clear();
    g_wb_rb_k_host.clear();
    g_wb_rb_w_host.clear();
    g_wb_bank_host = -1;
    g_wb_gain_host = 0.0f;
    g_probe_dir_host = probe_dir;
    if (probe_layer >= 0) g_tap_stage_host.assign((size_t) hc * (size_t) n_embd, 0.0f);
    else g_tap_stage_host.clear();

    g_gain1_host = has_slot1 ? 1.0f : 0.0f;
    g_gain2_host = 0.0f;

    if (not upload_here(err)) {
        g_dir1_host.clear(); g_s1_host.clear();
        g_dir2_host.clear(); g_s2_host.clear();
        g_probe_dir_host.clear(); g_tap_stage_host.clear();
        g_gain1_host = 0.0f; g_gain2_host = 0.0f;
        g_cvec = Cvec{};
        return false;
    }

    const DevTables& t = g_dev[cur_device()];
    g_cvec.dir = t.dir1;
    g_cvec.s = t.s1;
    g_cvec.gain1 = t.gain1;
    g_cvec.dir2 = t.dir2;
    g_cvec.s2 = t.s2;
    g_cvec.gain2 = t.gain2;

    g_cvec.steered.assign(n_layers, false);
    int first = (int) n_layers, last = -1;
    for (size_t l = 0; l < n_layers; ++l) {
        const bool m1 = has_slot1 && l < s1.size() && s1[l] not_eq 0.0f;
        const bool m2 = has_slot2 && l < s2.size() && s2[l] not_eq 0.0f;
        const bool mp = (probe_layer >= 0 && (int) l == probe_layer);
        const bool mt = g_cvec.trace_sandbox && g_cvec.layer_to_tap_slot[l] >= 0;
        if (m1 || m2 || mp || mt) {
            g_cvec.steered[l] = true;
            first = std::min(first, (int) l);
            last = std::max(last, (int) l);
        }
    }
    g_cvec.first = last >= 0 ? first : 0;
    g_cvec.last = last;
    return true;
}

bool cvec_upload(const std::vector<float>& dir, const std::vector<float>& s, int mode, int first, int last,
                 int64_t n_embd, int64_t hc, std::string& err) {
    (void) first; (void) last;
    std::vector<float> empty;
    return cvec_upload_dual(dir, s, mode, true, empty, empty, false, -1, empty, n_embd, hc, err);
}

bool cvec_replicate(std::string& err) { return not g_cvec.loaded() || upload_here(err); }

bool cvec_upload_wb_bank(const std::vector<float>& bank_dirs, int n_ops, int n_layers, int n_embd,
                         int lo, int hi, std::string& err) {
    if (n_ops <= 0 || n_layers <= 0 || n_embd < 1 || n_embd > (int64_t) THREADS * MAXK) {
        err = "wb_isa_bank: invalid geometry";
        return false;
    }
    if (lo < 1 || lo > hi || hi >= n_layers) {
        err = "wb_isa_bank: active layer range must satisfy 1 <= lo <= hi < n_layers";
        return false;
    }
    if ((g_cvec.n_layers > 0 && g_cvec.n_layers not_eq n_layers) ||
        (g_cvec.n_embd > 0 && g_cvec.n_embd not_eq n_embd)) {
        err = "wb_isa_bank: model geometry mismatch";
        return false;
    }
    const size_t expected = (size_t) n_ops * (size_t) n_layers * (size_t) n_embd;
    if (bank_dirs.size() not_eq expected) {
        err = "wb_isa_bank: unexpected payload size";
        return false;
    }

    int prev = 0;
    cudaGetDevice(&prev);
    for (int d = 0; d < kDevices; ++d) {
        DevTables& dt = g_dev[d];
        if (dt.wb_dirs == nullptr && dt.wb_bank == nullptr && dt.wb_gain == nullptr) continue;
        cudaSetDevice(d);
        cudaDeviceSynchronize();
        if (dt.wb_dirs not_eq nullptr) { cudaFree(dt.wb_dirs); dt.wb_dirs = nullptr; }
        if (dt.wb_bank not_eq nullptr) { cudaFree(dt.wb_bank); dt.wb_bank = nullptr; }
        if (dt.wb_gain not_eq nullptr) { cudaFree(dt.wb_gain); dt.wb_gain = nullptr; }
    }
    cudaSetDevice(prev);

    g_wb_dirs_host = bank_dirs;
    g_wb_bank_host = -1;
    g_wb_gain_host = 0.0f;
    g_cvec.wb_n_ops = n_ops;
    g_cvec.wb_lo = lo;
    g_cvec.wb_hi = hi;
    if (g_cvec.n_layers == 0) g_cvec.n_layers = n_layers;
    if (g_cvec.n_embd == 0) g_cvec.n_embd = n_embd;

    const int cur = cur_device();
    if (g_dev[cur].gain1 == nullptr) {
        if (not upload_here(err)) {
            g_wb_dirs_host.clear();
            g_cvec.wb_n_ops = 0;
            g_cvec.wb_lo = 0;
            g_cvec.wb_hi = -1;
            return false;
        }
    } else if (not upload_wb_here(err)) {
        g_wb_dirs_host.clear();
        g_cvec.wb_n_ops = 0;
        g_cvec.wb_lo = 0;
        g_cvec.wb_hi = -1;
        return false;
    }
    for (int d = 0; d < kDevices; ++d) {
        if (d == cur || g_dev[d].gain1 == nullptr) continue;
        cudaSetDevice(d);
        if (not upload_wb_here(err)) {
            cudaSetDevice(prev);
            return false;
        }
    }
    cudaSetDevice(prev);

    const DevTables& t = g_dev[cur];
    g_cvec.wb_dirs = t.wb_dirs;
    g_cvec.wb_bank = t.wb_bank;
    g_cvec.wb_gain = t.wb_gain;
    if ((int) g_cvec.steered.size() < n_layers) g_cvec.steered.resize((size_t) n_layers, false);
    for (int l = lo; l <= hi; ++l) {
        g_cvec.steered[(size_t) l] = true;
        g_cvec.first = (g_cvec.last >= 0) ? std::min(g_cvec.first, l) : l;
        g_cvec.last = std::max(g_cvec.last, l);
    }
    return true;
}

void cvec_set_wb_bank(int bank_idx, float gain) {
    if (g_cvec.wb_dirs == nullptr || g_cvec.wb_n_ops <= 0) return;
    if (bank_idx < 0 || bank_idx >= g_cvec.wb_n_ops) {
        bank_idx = -1;
        gain = 0.0f;
    }
    if (bank_idx == g_wb_bank_host && std::fabs(gain - g_wb_gain_host) < 1e-4f) return;
    int prev = 0;
    cudaGetDevice(&prev);
    for (int d = 0; d < kDevices; ++d) {
        if (g_dev[d].wb_bank == nullptr || g_dev[d].wb_gain == nullptr) continue;
        cudaSetDevice(d);
        cudaDeviceSynchronize();
        basalt::core::device_copy(g_dev[d].wb_bank, &bank_idx, sizeof(int32_t), cudaMemcpyHostToDevice);
        basalt::core::device_copy(g_dev[d].wb_gain, &gain, sizeof(float), cudaMemcpyHostToDevice);
    }
    cudaSetDevice(prev);
    g_wb_bank_host = bank_idx;
    g_wb_gain_host = gain;
}

bool cvec_wb_bank_loaded() { return g_cvec.wb_dirs not_eq nullptr && g_cvec.wb_n_ops > 0; }

bool cvec_upload_wb_weight_patch(const std::vector<float>& u_data, const std::vector<float>& v_data,
                                 int rank, int n_layers, int n_embd, int lo, int hi, int flags, std::string& err,
                                 int protected_rank, const std::vector<float>& basis, const std::vector<float>& angles) {
    if (rank < 1 || rank > 32 || n_layers <= 0 || n_embd < 1 || n_embd > (int64_t) THREADS * MAXK) {
        err = "wb_weight_patch: invalid geometry or rank > 32 (Constraint A)";
        return false;
    }
    if (lo < 1 || lo > hi || hi >= n_layers) {
        err = "wb_weight_patch: active layer range must satisfy 1 <= lo <= hi < n_layers";
        return false;
    }
    if ((g_cvec.n_layers > 0 && g_cvec.n_layers not_eq n_layers) ||
        (g_cvec.n_embd > 0 && g_cvec.n_embd not_eq n_embd)) {
        err = "wb_weight_patch: model geometry mismatch";
        return false;
    }
    const size_t n_active = (size_t) (hi - lo + 1);
    const size_t expected = n_active * (size_t) rank * (size_t) n_embd;
    if (flags & 32) {
        const auto finite = [](float x) { return std::isfinite(x); };
        if (protected_rank < 0 || protected_rank > 16 || protected_rank > n_embd ||
            angles.size() not_eq n_active || basis.size() not_eq n_active * protected_rank * n_embd ||
            ((flags & 4) && rank % 2) || ((flags & 16) && (flags & 4) == 0 && rank > 16) ||
            ((flags & 64) && (n_embd < 4 || rank not_eq 2 || (flags & 4) == 0)) ||
            not std::all_of(angles.begin(), angles.end(), finite) || not std::all_of(basis.begin(), basis.end(), finite) ||
            not std::all_of(u_data.begin(), u_data.end(), finite) || not std::all_of(v_data.begin(), v_data.end(), finite)) {
            err = "wb32: incompatible rank, angle, basis or actuator";
            return false;
        }
        for (size_t l = 0; l < n_active; ++l) {
            for (int a = 0; a < protected_rank; ++a) {
                const float* qa = basis.data() + (l * protected_rank + a) * n_embd;
                for (int b = 0; b <= a; ++b) {
                    const float* qb = basis.data() + (l * protected_rank + b) * n_embd;
                    double dot = 0;
                    for (int d = 0; d < n_embd; ++d) dot += (double) qa[d] * qb[d];
                    if (std::abs(dot - (a == b ? 1.0 : 0.0)) > 1e-6) {
                        err = "wb32: protected basis rows must be orthonormal";
                        return false;
                    }
                }
            }
        }
    }
    if (u_data.size() not_eq expected || v_data.size() not_eq expected) {
        err = "wb_weight_patch: payload size mismatch";
        return false;
    }
    int prev = 0;
    cudaGetDevice(&prev);
    for (int d = 0; d < kDevices; ++d) {
        DevTables& dt = g_dev[d];
        if (dt.wb_wp_u == nullptr && dt.wb_wp_v == nullptr) continue;
        cudaSetDevice(d);
        cudaDeviceSynchronize();
        if (dt.wb_wp_u not_eq nullptr) { cudaFree(dt.wb_wp_u); dt.wb_wp_u = nullptr; }
        if (dt.wb_wp_v not_eq nullptr) { cudaFree(dt.wb_wp_v); dt.wb_wp_v = nullptr; }
        if (dt.wb_wp_basis) { cudaFree(dt.wb_wp_basis); dt.wb_wp_basis = nullptr; }
        if (dt.wb_wp_step) { cudaFree(dt.wb_wp_step); dt.wb_wp_step = nullptr; }
        if (dt.wb_wp_latch) { cudaFree(dt.wb_wp_latch); dt.wb_wp_latch = nullptr; }
    }
    cudaSetDevice(prev);

    g_wb_protected_rank = protected_rank;
    g_wb_wp_basis = basis;
    g_wb_wp_angles = angles;
    g_wb_wp_u_host = u_data;
    g_wb_wp_v_host = v_data;
    g_cvec.wb_wp_rank = rank;
    g_cvec.wb_wp_lo = lo;
    g_cvec.wb_wp_hi = hi;
    g_cvec.wb_wp_flags = flags;
    if (g_cvec.n_layers == 0) g_cvec.n_layers = n_layers;
    if (g_cvec.n_embd == 0) g_cvec.n_embd = n_embd;

    const int cur = cur_device();
    if (g_dev[cur].gain1 == nullptr) {
        if (not upload_here(err)) {
            g_wb_wp_u_host.clear(); g_wb_wp_v_host.clear(); g_cvec.wb_wp_rank = 0;
            return false;
        }
    } else if (not upload_wb_here(err)) {
        g_wb_wp_u_host.clear(); g_wb_wp_v_host.clear(); g_cvec.wb_wp_rank = 0;
        return false;
    }
    for (int d = 0; d < kDevices; ++d) {
        if (d == cur || g_dev[d].gain1 == nullptr) continue;
        cudaSetDevice(d);
        if (not upload_wb_here(err)) { cudaSetDevice(prev); return false; }
    }
    cudaSetDevice(prev);

    if ((int) g_cvec.steered.size() < n_layers) g_cvec.steered.resize((size_t) n_layers, false);
    for (int l = lo; l <= hi; ++l) {
        g_cvec.steered[(size_t) l] = true;
        g_cvec.first = (g_cvec.last >= 0) ? std::min(g_cvec.first, l) : l;
        g_cvec.last = std::max(g_cvec.last, l);
    }
    return true;
}

bool cvec_upload_wb_router_patch(const std::vector<float>& bias_data,
                                 const std::vector<float>& k_data,
                                 const std::vector<float>& w_data,
                                 int n_layers, int n_expert, int n_embd, int rank,
                                 int lo, int hi, int flags, std::string& err) {
    if (n_layers <= 0 || n_expert <= 0 || lo < 0 || lo > hi || hi >= n_layers || rank < 0 || rank > 16) {
        err = "wb_router_patch: invalid geometry, rank > 16, or layer range";
        return false;
    }
    if (g_cvec.n_layers > 0 && g_cvec.n_layers not_eq n_layers) {
        err = "wb_router_patch: layer count mismatch";
        return false;
    }
    const size_t exp_b = (size_t) n_layers * (size_t) n_expert;
    if (bias_data.size() not_eq exp_b) {
        err = "wb_router_patch: bias payload size mismatch";
        return false;
    }
    if (rank > 0) {
        const size_t n_act = (size_t) (hi - lo + 1);
        if (n_embd < 1 || n_embd > THREADS * MAXK ||
            k_data.size() not_eq n_act * (size_t) rank * (size_t) n_embd ||
            w_data.size() not_eq n_act * (size_t) rank * (size_t) n_expert) {
            err = "wb_router_patch: K/W payload size mismatch";
            return false;
        }
    }
    int prev = 0;
    cudaGetDevice(&prev);
    for (int d = 0; d < kDevices; ++d) {
        if (g_dev[d].wb_rb == nullptr && g_dev[d].wb_rb_k == nullptr) continue;
        cudaSetDevice(d);
        cudaDeviceSynchronize();
        if (g_dev[d].wb_rb not_eq nullptr) { cudaFree(g_dev[d].wb_rb); g_dev[d].wb_rb = nullptr; }
        if (g_dev[d].wb_rb_k not_eq nullptr) { cudaFree(g_dev[d].wb_rb_k); g_dev[d].wb_rb_k = nullptr; }
        if (g_dev[d].wb_rb_latch) { cudaFree(g_dev[d].wb_rb_latch); g_dev[d].wb_rb_latch = nullptr; }
        if (g_dev[d].wb_rb_step) { cudaFree(g_dev[d].wb_rb_step); g_dev[d].wb_rb_step = nullptr; }
        if (g_dev[d].wb_rb_w not_eq nullptr) { cudaFree(g_dev[d].wb_rb_w); g_dev[d].wb_rb_w = nullptr; }
    }
    cudaSetDevice(prev);

    g_cvec.n_layers = n_layers;
    g_wb_rb_host = bias_data;
    g_wb_rb_k_host = (rank > 0) ? k_data : std::vector<float>();
    g_wb_rb_w_host = (rank > 0) ? w_data : std::vector<float>();
    g_cvec.wb_rb_loaded = true;
    g_cvec.wb_rb_n_expert = n_expert;
    g_cvec.wb_rb_n_embd = n_embd;
    g_cvec.wb_rb_rank = rank;
    g_cvec.wb_rb_flags = flags;
    g_cvec.wb_rb_lo = lo;
    g_cvec.wb_rb_hi = hi;

    const int cur = cur_device();
    if (g_dev[cur].gain1 == nullptr) {
        if (not upload_here(err)) {
            g_wb_rb_host.clear(); g_wb_rb_k_host.clear(); g_wb_rb_w_host.clear();
            g_cvec.wb_rb_loaded = false; g_cvec.wb_rb_rank = 0;
            return false;
        }
    } else if (not upload_wb_here(err)) {
        g_wb_rb_host.clear(); g_wb_rb_k_host.clear(); g_wb_rb_w_host.clear();
        g_cvec.wb_rb_loaded = false; g_cvec.wb_rb_rank = 0;
        return false;
    }
    for (int d = 0; d < kDevices; ++d) {
        if (d == cur || g_dev[d].gain1 == nullptr) continue;
        cudaSetDevice(d);
        if (not upload_wb_here(err)) { cudaSetDevice(prev); return false; }
    }
    cudaSetDevice(prev);
    return true;
}

bool cvec_upload_wb_route_bias(const std::vector<float>& bias_data, int n_layers, int n_expert,
                               int lo, int hi, std::string& err) {
    std::vector<float> empty;
    return cvec_upload_wb_router_patch(bias_data, empty, empty, n_layers, n_expert, 0, 0, lo, hi, 0, err);
}

__device__ __forceinline__ float block_reduce_sum(float v, float* smem, int tid) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((tid & 31) == 0) smem[tid >> 5] = v;
    __syncthreads();
    if (tid < 32) {
        float x = (tid < (THREADS / 32)) ? smem[tid] : 0.0f;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
        if (tid == 0) smem[0] = x;
    }
    __syncthreads();
    const float total = smem[0];
    __syncthreads();  // All warps consume the result before the buffer is reused.
    return total;
}

// Version 2 stores fitted endpoint pairs in the unused second actuator row.
__device__ inline float wb_affine_gate(float score, const float* endpoints) {
    const float margin = endpoints[1] - endpoints[0];
    return margin > 1e-6f ? fminf(fmaxf((score - endpoints[0]) / margin, 0.0f), 1.0f) : 0.0f;
}

__device__ __forceinline__ CvecRow wb_latch_row(const CvecRow* rows, int index, int count, int prefill, int slot) {
    return rows ? rows[index] : CvecRow{slot, index, count, prefill};
}

// One CTA handles one token. The two vector workspaces are reused for each HC stream.
__global__ __launch_bounds__(THREADS) void wb32_rotate(
        float* residual, const float* u, const float* keys, const float* basis,
        int kp, float angle, int rank, int n, int hc, int64_t stride, int flags,
        int tokens, bool prefill, float* latch, int32_t* step,
        const CvecRow* rows, int prompt_slot, int layers) {
    const int t = blockIdx.x, tid = threadIdx.x;
    const bool latched = (flags & 16) > 0;
    int index = t;
    if (latched) {
        const CvecRow row = wb_latch_row(rows, t, tokens, prefill, prompt_slot);
        prefill = row.prompt;
        index = row.index;
        if (prefill && index + 1 < row.count) return;
        step += (size_t) row.slot * layers;
        latch += (size_t) row.slot * layers * 16;
    }
    const int64_t logical = latched && not prefill ? (int64_t) *step + index : 0;
    if (logical >= 32) return;
    __shared__ float r[THREADS * MAXK], v[THREADS * MAXK];
    __shared__ float gates[32], qh[16], qw[16], sums[THREADS / 32];
    float* row = residual + t * stride;
    const bool paired = (flags & 4) > 0;
    const int count = paired ? rank / 2 : rank;
    const bool direct = rank == 1 && (flags & (2 | 4)) == 0;
    if (direct) {
        if (tid == 0) {
            gates[0] = 1.0f;
            if (latched && prefill) { latch[0] = 1.0f; *step = 0; }
        }
    } else if (latched && not prefill) {
        if (tid < count) gates[tid] = latch[tid] * (1.0f - logical / 32.0f);
    } else {
        float sq = 0;
        for (int d = tid; d < n; d += THREADS) {
            float mean = 0;
            for (int c = 0; c < hc; ++c) mean += row[c * n + d];
            r[d] = mean * (1.0f / hc);
            sq += r[d] * r[d];
        }
        const float inv = (flags & 1) ? rsqrtf(block_reduce_sum(sq, sums, tid) / n + 1e-6f) : 1.0f;
        for (int k = 0; k < count; ++k) {
            float a = 0, b = 0;
            const int idx = paired ? 2*k : k;
            for (int d = tid; d < n; d += THREADS) {
                const float h = r[d] * inv;
                a += h * keys[idx*n+d];
                if (paired) b += h * keys[(idx+1)*n+d];
            }
            a = block_reduce_sum(a, sums, tid);
            if (paired) {
                b = block_reduce_sum(b, sums, tid);
                const float* endpoints = u + (idx+1)*n;
                const float ta = ((flags >> 8) & 255) * 0.01f;
                const float tb = ((flags >> 16) & 255) * 0.01f;
                a = (flags & 64) ? wb_affine_gate(a, endpoints) :
                    fminf(fmaxf((a-ta)/fmaxf(1.0f-ta,0.05f),0.0f),1.0f);
                b = (flags & 64) ? wb_affine_gate(b, endpoints+2) :
                    fminf(fmaxf((b-tb)/fmaxf(1.0f-tb,0.05f),0.0f),1.0f);
                a = a*b;
                a = a >= 0.20f ? fminf(1.0f,a/0.88f) : 0.0f;
            } else if (flags & 2) {
                const float tau = ((flags >> 8) & 65535) * 1e-4f;
                a = fminf(fmaxf((a-tau)/fmaxf(1.0f-tau,0.05f),0.0f),2.0f);
            }
            if (tid == 0) {
                gates[k] = a;
                if (latched) latch[k] = a;
            }
        }
        if (latched && tid == 0) *step = 0;
    }
    __syncthreads();
    float gain = 0;
    for (int k = 0; k < count; ++k) gain = fmaxf(gain, fabsf(gates[k]));
    const float theta = angle * gain;
    if (theta == 0.0f || not isfinite(theta)) return;
    float sn, cs;
    sincosf(theta, &sn, &cs);
    for (int c = 0; c < hc; ++c) {
        float* h = row + c*n;
        for (int d = tid; d < n; d += THREADS) {
            float w = 0;
            for (int k = 0; k < count; ++k) w += gates[k] * u[(paired ? 2*k : k)*n+d];
            r[d] = h[d];
            v[d] = w;
        }
        float input_h2 = 0, input_w2 = 0;
        for (int d = tid; d < n; d += THREADS) {
            input_h2 = fmaf(r[d],r[d],input_h2);
            input_w2 = fmaf(v[d],v[d],input_w2);
        }
        input_h2 = block_reduce_sum(input_h2,sums,tid);
        input_w2 = block_reduce_sum(input_w2,sums,tid);
        // Repeat the projection to remove the residual of finite precision Q.
        for (int pass = 0; pass < 2 && kp > 0; ++pass) {
            for (int k = tid / 32; k < kp; k += THREADS/32) {
                float a = 0, b = 0;
                for (int d = tid % 32; d < n; d += 32) {
                    const float q = basis[k*n+d];
                    a = fmaf(q,r[d],a);
                    b = fmaf(q,v[d],b);
                }
                for (int off = 16; off; off /= 2) {
                    a += __shfl_down_sync(0xffffffffu,a,off);
                    b += __shfl_down_sync(0xffffffffu,b,off);
                }
                if (tid % 32 == 0) { qh[k] = a; qw[k] = b; }
            }
            __syncthreads();
            for (int d = tid; d < n; d += THREADS) {
                float x = r[d], y = v[d];
                for (int k = 0; k < kp; ++k) {
                    const float q = basis[k*n+d];
                    x = fmaf(-qh[k],q,x);
                    y = fmaf(-qw[k],q,y);
                }
                r[d] = x;
                v[d] = y;
            }
            __syncthreads();
        }
        float rr = 0, rv = 0;
        for (int d = tid; d < n; d += THREADS) {
            rr = fmaf(r[d],r[d],rr);
            rv = fmaf(r[d],v[d],rv);
        }
        rr = block_reduce_sum(rr,sums,tid);
        rv = block_reduce_sum(rv,sums,tid);
        if (not isfinite(input_h2) || not isfinite(input_w2) || not isfinite(rr) || not isfinite(rv)) continue;
        if (rr < fmaxf(1e-10f,1e-12f * input_h2)) continue;
        for (int pass = 0; pass < 2; ++pass) {
            const float along = rv/rr;
            rv = 0;
            for (int d = tid; d < n; d += THREADS) {
                v[d] = fmaf(-along,r[d],v[d]);
                rv = fmaf(r[d],v[d],rv);
            }
            if (pass == 0) rv = block_reduce_sum(rv,sums,tid);
        }
        float qq = 0;
        for (int d = tid; d < n; d += THREADS) qq = fmaf(v[d],v[d],qq);
        qq = block_reduce_sum(qq,sums,tid);
        if (not isfinite(qq)) continue;
        if (qq < fmaxf(1e-10f,1e-12f * input_w2)) continue;
        const float scale = sn * (sqrtf(rr)/sqrtf(qq));
        for (int d = tid; d < n; d += THREADS)
            h[d] = fmaf(scale,v[d],fmaf(cs-1.0f,r[d],h[d]));
        __syncthreads();
    }
}

__global__ void wb_weight_patch_kernel(float* __restrict__ R,
                                       const float* __restrict__ U_layer,
                                       const float* __restrict__ V_layer,
                                       int rank, int n_embd, int hc, int64_t r_ld, int flags,
                                       int T_tot, int is_prefill,
                                       float* __restrict__ latch_layer,
                                       int32_t* __restrict__ step_layer, const CvecRow* rows,
                                       int prompt_slot, int layers) {
    const int t = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const bool two_axis = (flags & 4) not_eq 0;
    const bool orth_add = (flags & 8) not_eq 0;
    const bool use_latch = (flags & 16) not_eq 0 && latch_layer not_eq nullptr && step_layer not_eq nullptr;
    constexpr int kZeroTailT0 = 32;

    int index = t;
    if (use_latch) {
        const CvecRow row = wb_latch_row(rows, t, T_tot, is_prefill, prompt_slot);
        is_prefill = row.prompt;
        index = row.index;
        step_layer += (size_t) row.slot * layers;
        latch_layer += (size_t) row.slot * layers * 16;
        if (is_prefill && index + 1 < row.count) return;
        if (not is_prefill && (int64_t) *step_layer + index >= kZeroTailT0) return;
    }

    float* r_tok = R + (size_t) t * (size_t) r_ld;
    float hbar[MAXK];
    float delta[MAXK];
    const float inv_hc = 1.0f / (float) hc;
    float local_sq = 0.0f;
    int cnt = 0;
    for (int d = tid; d < n_embd; d += THREADS) {
        float acc = 0.0f;
        for (int c = 0; c < hc; ++c) acc += r_tok[(size_t) c * (size_t) n_embd + d];
        const float hv = acc * inv_hc;
        hbar[cnt] = hv;
        delta[cnt] = 0.0f;
        local_sq += hv * hv;
        ++cnt;
    }
    __shared__ float smem[THREADS / 32];
    if ((flags & 1) not_eq 0) {
        const float tot_sq = block_reduce_sum(local_sq, smem, tid);
        const float inv_rms = rsqrtf(tot_sq / (float) n_embd + 1e-6f);
        for (int i = 0; i < cnt; ++i) hbar[i] *= inv_rms;
    }

    if (two_axis) {
        const int n_pairs = min(rank / 2, 16);
        const float tau_a = (float) ((flags >> 8) & 0xFF) * 0.01f;
        const float tau_b = (float) ((flags >> 16) & 0xFF) * 0.01f;
        const float decay = (use_latch && not is_prefill)
                                ? fmaxf(0.0f, 1.0f - (float) ((int64_t) *step_layer + index) / (float) kZeroTailT0)
                                : 1.0f;
        for (int kp = 0; kp < n_pairs; ++kp) {
            float coeff = 0.0f;
            if (use_latch && not is_prefill) {
                coeff = latch_layer[kp] * decay;
            } else {
                const float* va = V_layer + (size_t) (2 * kp) * (size_t) n_embd;
                const float* vb = V_layer + (size_t) (2 * kp + 1) * (size_t) n_embd;
                float da = 0.0f, db = 0.0f;
                for (int i = 0, d = tid; i < cnt; ++i, d += THREADS) {
                    da += hbar[i] * va[d];
                    db += hbar[i] * vb[d];
                }
                const float sa = block_reduce_sum(da, smem, tid);
                const float sb = block_reduce_sum(db, smem, tid);
                const float* endpoints = U_layer + (size_t) (2 * kp + 1) * n_embd;
                const float ga = (flags & 64) ? wb_affine_gate(sa, endpoints) : fminf(fmaxf((sa - tau_a) / fmaxf(1.0f - tau_a, 0.05f), 0.0f), 1.0f);
                const float gb = (flags & 64) ? wb_affine_gate(sb, endpoints + 2) : fminf(fmaxf((sb - tau_b) / fmaxf(1.0f - tau_b, 0.05f), 0.0f), 1.0f);
                const float prod = ga * gb;
                // Paper 1 Eq. (3) dead-zone product gate: exact 0.0 below 0.20
                coeff = (prod >= 0.20f) ? fminf(1.0f, prod / 0.88f) : 0.0f;
                if (use_latch && is_prefill && tid == 0) latch_layer[kp] = coeff;
            }
            if (coeff > 0.0f) {
                const float* ur = U_layer + (size_t) (2 * kp) * (size_t) n_embd;
                for (int i = 0, d = tid; i < cnt; ++i, d += THREADS) delta[i] += coeff * ur[d];
            }
        }
        if (use_latch && is_prefill && tid == 0) *step_layer = 0;
    } else {
        const float decay = (use_latch && not is_prefill)
                                ? fmaxf(0.0f, 1.0f - (float) ((int64_t) *step_layer + index) / (float) kZeroTailT0)
                                : 1.0f;
        for (int rk = 0; rk < rank; ++rk) {
            float coeff = 0.0f;
            if (use_latch && not is_prefill && rk < 16) {
                coeff = latch_layer[rk] * decay;
            } else {
                const float* vr = V_layer + (size_t) rk * (size_t) n_embd;
                float dot_p = 0.0f;
                for (int i = 0, d = tid; i < cnt; ++i, d += THREADS) dot_p += hbar[i] * vr[d];
                coeff = block_reduce_sum(dot_p, smem, tid);
                if ((flags & 2) not_eq 0) {
                    const float tau = (float) ((flags >> 8) & 0xFFFF) * 1e-4f;
                    const float excess = coeff - tau;
                    coeff = (excess > 0.0f) ? fminf(excess / fmaxf(1.0f - tau, 0.05f), 2.0f) : 0.0f;
                }
                if (use_latch && is_prefill && rk < 16 && tid == 0) latch_layer[rk] = coeff;
            }
            if (coeff not_eq 0.0f) {
                const float* ur = U_layer + (size_t) rk * (size_t) n_embd;
                for (int i = 0, d = tid; i < cnt; ++i, d += THREADS) delta[i] += coeff * ur[d];
            }
        }
        if (use_latch && is_prefill && tid == 0) *step_layer = 0;
    }

    if (orth_add) {
        float l_dsq = 0.0f;
        for (int i = 0; i < cnt; ++i) l_dsq += delta[i] * delta[i];
        const float d_sq = block_reduce_sum(l_dsq, smem, tid);
        if (d_sq <= 1e-12f) return;
        // Paper 2 / Theorem N1 exact LLNA norm-preserving spherical orthogonal rotation per stream
        for (int c = 0; c < hc; ++c) {
            float* rc = r_tok + (size_t) c * (size_t) n_embd;
            float l_rsq = 0.0f, l_rd = 0.0f;
            for (int i = 0, d = tid; i < cnt; ++i, d += THREADS) {
                const float rv = rc[d];
                l_rsq += rv * rv;
                l_rd += rv * delta[i];
            }
            const float r_sq = block_reduce_sum(l_rsq, smem, tid);
            const float rd = block_reduce_sum(l_rd, smem, tid);
            if (r_sq > 1e-12f) {
                const float proj = rd / r_sq;
                const float dp_sq = fmaxf(0.0f, d_sq - proj * rd);
                const float scale = rsqrtf(1.0f + dp_sq / r_sq);
                for (int i = 0, d = tid; i < cnt; ++i, d += THREADS) {
                    const float rv = rc[d];
                    rc[d] = scale * (rv + (delta[i] - proj * rv));
                }
            }
        }
    } else {
        for (int i = 0, d = tid; i < cnt; ++i, d += THREADS) {
            const float dv = delta[i];
            for (int c = 0; c < hc; ++c) r_tok[(size_t) c * (size_t) n_embd + d] += dv;
        }
    }
}

__global__ void wb_route_bias_kernel(float* __restrict__ logits, const float* __restrict__ bias,
                                     int n_tok, int n_expert) {
    const int idx = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (idx < n_tok * n_expert) {
        logits[idx] += bias[idx % n_expert];
    }
}

__global__ void wb_router_patch_kernel(float* __restrict__ logits,
                                       const float* __restrict__ bias,
                                       const float* __restrict__ x_f32,
                                       const uint16_t* __restrict__ x_bf16,
                                       const float* __restrict__ K_layer,
                                       const float* __restrict__ W_layer,
                                       int n_expert, int n_embd, int rank, int flags,
                                       int n_tok, int is_prefill, int row_offset, int window_rows,
                                       float* __restrict__ latch_layer,
                                       int32_t* __restrict__ step_layer, const CvecRow* rows,
                                       int prompt_slot, int layers) {
    const int t = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const bool two_axis = (flags & 4) not_eq 0;
    const bool use_latch = (flags & 16) not_eq 0 && latch_layer not_eq nullptr && step_layer not_eq nullptr;
    constexpr int kZeroTailT0 = 32;

    int index = row_offset + t;
    if (use_latch) {
        const CvecRow row = wb_latch_row(rows, index, window_rows, is_prefill, prompt_slot);
        is_prefill = row.prompt;
        index = row.index;
        window_rows = row.count;
        step_layer += (size_t) row.slot * layers;
        latch_layer += (size_t) row.slot * layers * 16;
    }
    if (use_latch && is_prefill && index not_eq window_rows - 1) {
        for (int e = tid; e < n_expert; e += THREADS) logits[(size_t) t * (size_t) n_expert + e] += bias[e];
        return;
    }
    if (use_latch && not is_prefill && ((int64_t) *step_layer + index) >= kZeroTailT0) {
        for (int e = tid; e < n_expert; e += THREADS) logits[(size_t) t * (size_t) n_expert + e] += bias[e];
        return;
    }

    float xbar[MAXK];
    float local_sq = 0.0f;
    int cnt = 0;
    for (int d = tid; d < n_embd; d += THREADS) {
        float xv = 0.0f;
        if (x_f32 not_eq nullptr) {
            xv = x_f32[(size_t) t * (size_t) n_embd + d];
        } else if (x_bf16 not_eq nullptr) {
            const uint32_t bits = ((uint32_t) x_bf16[(size_t) t * (size_t) n_embd + d]) << 16;
            xv = __uint_as_float(bits);
        }
        xbar[cnt] = xv;
        local_sq += xv * xv;
        ++cnt;
    }
    __shared__ float smem[THREADS / 32];
    __shared__ float gates[16];
    if ((flags & 1) not_eq 0) {
        const float tot_sq = block_reduce_sum(local_sq, smem, tid);
        const float inv_rms = rsqrtf(tot_sq / (float) n_embd + 1e-6f);
        for (int i = 0; i < cnt; ++i) xbar[i] *= inv_rms;
    }

    const float decay = (use_latch && not is_prefill)
                            ? fmaxf(0.0f, 1.0f - (float) ((int64_t) *step_layer + index) / (float) kZeroTailT0)
                            : 1.0f;
    if (two_axis) {
        const int n_pairs = min(rank / 2, 16);
        const float tau_a = (float) ((flags >> 8) & 0xFF) * 0.01f;
        const float tau_b = (float) ((flags >> 16) & 0xFF) * 0.01f;
        for (int kp = 0; kp < n_pairs; ++kp) {
            float coeff = 0.0f;
            if (use_latch && not is_prefill) {
                coeff = latch_layer[kp] * decay;
            } else {
                const float* ka = K_layer + (size_t) (2 * kp) * (size_t) n_embd;
                const float* kb = K_layer + (size_t) (2 * kp + 1) * (size_t) n_embd;
                float da = 0.0f, db = 0.0f;
                for (int i = 0, d = tid; i < cnt; ++i, d += THREADS) {
                    da += xbar[i] * ka[d];
                    db += xbar[i] * kb[d];
                }
                const float sa = block_reduce_sum(da, smem, tid);
                const float sb = block_reduce_sum(db, smem, tid);
                const float* endpoints = W_layer + (size_t) (2 * kp + 1) * n_expert;
                const float ga = (flags & 64) ? wb_affine_gate(sa, endpoints) : fminf(fmaxf((sa - tau_a) / fmaxf(1.0f - tau_a, 0.05f), 0.0f), 1.0f);
                const float gb = (flags & 64) ? wb_affine_gate(sb, endpoints + 2) : fminf(fmaxf((sb - tau_b) / fmaxf(1.0f - tau_b, 0.05f), 0.0f), 1.0f);
                const float prod = ga * gb;
                coeff = (prod >= 0.20f) ? fminf(1.0f, prod / 0.88f) : 0.0f;
                if (use_latch && is_prefill && tid == 0) latch_layer[kp] = coeff;
            }
            if (tid == 0) gates[kp] = coeff;
            __syncthreads();
        }
        if (use_latch && is_prefill && tid == 0) *step_layer = 0;
        for (int e = tid; e < n_expert; e += THREADS) {
            float dl = bias[e];
            for (int kp = 0; kp < n_pairs; ++kp) {
                dl = fmaf(gates[kp], W_layer[(size_t) (2 * kp) * (size_t) n_expert + e], dl);
            }
            logits[(size_t) t * (size_t) n_expert + e] += dl;
        }
    } else {
        for (int rk = 0; rk < rank; ++rk) {
            float coeff = 0.0f;
            if (use_latch && not is_prefill && rk < 16) {
                coeff = latch_layer[rk] * decay;
            } else {
                const float* kr = K_layer + (size_t) rk * (size_t) n_embd;
                float dot_p = 0.0f;
                for (int i = 0, d = tid; i < cnt; ++i, d += THREADS) dot_p += xbar[i] * kr[d];
                coeff = block_reduce_sum(dot_p, smem, tid);
                if ((flags & 2) not_eq 0) {
                    const float tau = (float) ((flags >> 8) & 0xFFFF) * 1e-4f;
                    const float excess = coeff - tau;
                    coeff = (excess > 0.0f) ? fminf(excess / fmaxf(1.0f - tau, 0.05f), 2.0f) : 0.0f;
                }
                if (use_latch && is_prefill && rk < 16 && tid == 0) latch_layer[rk] = coeff;
            }
            if (tid == 0) gates[rk] = coeff;
            __syncthreads();
        }
        if (use_latch && is_prefill && tid == 0) *step_layer = 0;
        for (int e = tid; e < n_expert; e += THREADS) {
            float dl = bias[e];
            for (int rk = 0; rk < rank; ++rk) {
                dl = fmaf(gates[rk], W_layer[(size_t) rk * (size_t) n_expert + e], dl);
            }
            logits[(size_t) t * (size_t) n_expert + e] += dl;
        }
    }
}

void cvec_add_route_bias(int layer, int n_tok, int n_expert, float* logits_d, void* stream,
                         const float* x_f32, const uint16_t* x_bf16, int n_embd, int row_offset, int window_rows, const CvecRow* rows, int prompt_slot) {
    if (not g_cvec.wb_rb_loaded || logits_d == nullptr || n_tok <= 0 || n_expert <= 0) return;
    if (layer < g_cvec.wb_rb_lo || layer > g_cvec.wb_rb_hi || n_expert not_eq g_cvec.wb_rb_n_expert) return;
    const DevTables& t = g_dev[cur_device()];
    if (t.wb_rb == nullptr) return;
    const float* bl = t.wb_rb + (size_t) layer * (size_t) n_expert;
    if (g_cvec.wb_rb_rank > 0 && t.wb_rb_k not_eq nullptr && t.wb_rb_w not_eq nullptr &&
        (x_f32 not_eq nullptr || x_bf16 not_eq nullptr) && n_embd == g_cvec.wb_rb_n_embd) {
        const size_t l_idx = (size_t) (layer - g_cvec.wb_rb_lo);
        const float* kl = t.wb_rb_k + l_idx * (size_t) g_cvec.wb_rb_rank * (size_t) n_embd;
        const float* wl = t.wb_rb_w + l_idx * (size_t) g_cvec.wb_rb_rank * (size_t) n_expert;
        const int is_prefill = (x_bf16 not_eq nullptr) ? 1 : 0;
        float* ll = (t.wb_rb_latch not_eq nullptr) ? (t.wb_rb_latch + (size_t) layer * 16) : nullptr;
        int32_t* sl = (t.wb_rb_step not_eq nullptr) ? (t.wb_rb_step + (size_t) layer) : nullptr;
        wb_router_patch_kernel<<<(unsigned) n_tok, THREADS, 0, (cudaStream_t) stream>>>(
            logits_d, bl, x_f32, x_bf16, kl, wl, n_expert, n_embd, g_cvec.wb_rb_rank, g_cvec.wb_rb_flags,
            n_tok, is_prefill, row_offset, window_rows ? window_rows : n_tok, ll, sl, rows, prompt_slot, (int) g_cvec.n_layers);
        return;
    }
    const int total = n_tok * n_expert;
    const int blocks = (total + 255) / 256;
    wb_route_bias_kernel<<<(unsigned) blocks, 256, 0, (cudaStream_t) stream>>>(logits_d, bl, n_tok, n_expert);
}

uint64_t cvec_latch_cache_identity() {
    if (g_cvec.wb_wp_rank == 0 && not g_cvec.wb_rb_loaded) return 0;
    uint64_t hash = 14695981039346656037ull;
    const auto mix = [&](const void* data, size_t bytes) {
        const auto p = static_cast<const unsigned char*>(data);
        for (size_t i = 0; i < bytes; ++i) hash = (hash ^ p[i]) * 1099511628211ull;
    };
    const int64_t geometry[] = {1, g_cvec.n_layers, g_cvec.n_embd, g_cvec.hc, g_cvec.wb_wp_flags,
        g_cvec.wb_wp_rank, g_cvec.wb_wp_lo, g_cvec.wb_wp_hi, g_wb_protected_rank,
        g_cvec.wb_rb_flags, g_cvec.wb_rb_rank, g_cvec.wb_rb_lo, g_cvec.wb_rb_hi, g_cvec.wb_rb_n_expert};
    mix(geometry,sizeof(geometry));
    for (auto v : {&g_wb_wp_u_host,&g_wb_wp_v_host,&g_wb_wp_angles,&g_wb_wp_basis,
                   &g_wb_rb_host,&g_wb_rb_k_host,&g_wb_rb_w_host}) mix(v->data(),v->size()*sizeof(float));
    return hash ? hash : 1;
}

bool cvec_has_decode_latch() {
    return (g_cvec.wb_wp_rank > 0 && (g_cvec.wb_wp_flags & 16)) ||
           (g_cvec.wb_rb_rank > 0 && (g_cvec.wb_rb_flags & 16));
}

void cvec_latch_regions(std::vector<basalt::core::DeviceRegion>& out, int slot) {
    if (not cvec_has_decode_latch()) return;
    const auto& tab = g_dev[cur_device()];
    const size_t n = (size_t) g_cvec.n_layers;
    if (slot < 0 || slot >= kCvecLatchSlots) throw std::out_of_range("cvec checkpoint slot");
    const size_t offset = slot * n;
    if (g_cvec.wb_wp_flags & 16) {
        out.push_back({tab.wb_wp_step ? tab.wb_wp_step + offset : nullptr, n * sizeof(int32_t)});
        out.push_back({tab.wb_wp_latch ? tab.wb_wp_latch + offset * 16 : nullptr, n * 16 * sizeof(float)});
    }
    if (g_cvec.wb_rb_flags & 16) {
        out.push_back({tab.wb_rb_step ? tab.wb_rb_step + offset : nullptr, n * sizeof(int32_t)});
        out.push_back({tab.wb_rb_latch ? tab.wb_rb_latch + offset * 16 : nullptr, n * 16 * sizeof(float)});
    }
}

bool cvec_reset_decode_latch(void* stream, int slot) {
    if (not cvec_has_decode_latch()) return true;
    std::vector<basalt::core::DeviceRegion> regions;
    if (slot < 0 || slot >= kCvecLatchSlots) return false;
    cvec_latch_regions(regions, slot);
    for (const auto& r : regions) {
        if (r.dev == nullptr || cudaMemsetAsync(r.dev, 0, r.bytes, (cudaStream_t) stream) not_eq cudaSuccess)
            return false;
    }
    return true;
}

__global__ void wb_step_commit_kernel(int32_t* weight, int32_t* router, int accepted, int first, int end) {
    const int l = first + blockIdx.x * blockDim.x + threadIdx.x;
    if (l >= end) return;
    if (weight) weight[l] += min(accepted, 2147483647 - weight[l]);
    if (router) router[l] += min(accepted, 2147483647 - router[l]);
}

bool cvec_commit_decode_steps(int accepted, void* stream, int layer_lo, int layer_end, int slot) {
    if (accepted < 0 || slot < 0 || slot >= kCvecLatchSlots) return false;
    if (accepted == 0 || not cvec_has_decode_latch()) return true;
    const auto& tab = g_dev[cur_device()];
    auto weight = (g_cvec.wb_wp_flags & 16) ? tab.wb_wp_step : nullptr;
    auto router = (g_cvec.wb_rb_flags & 16) ? tab.wb_rb_step : nullptr;
    if (((g_cvec.wb_wp_flags & 16) && not weight) || ((g_cvec.wb_rb_flags & 16) && not router)) return false;
    const int first = std::max(0, layer_lo), end = std::min((int) g_cvec.n_layers, layer_end);
    if (end <= first) return true;
    const size_t offset = (size_t) slot * g_cvec.n_layers;
    if (weight) weight += offset;
    if (router) router += offset;
    wb_step_commit_kernel<<<(end-first+127)/128, 128, 0, (cudaStream_t) stream>>>(weight,router,accepted,first,end);
    return cudaPeekAtLastError() == cudaSuccess;
}

bool cvec_p0_read_steps(int layer, int& weight_step, int& router_step, int slot) {
    if (slot < 0 || slot >= kCvecLatchSlots || layer < 0 || layer >= g_cvec.n_layers ||
        (g_cvec.wb_wp_flags & 16) == 0 || (g_cvec.wb_rb_flags & 16) == 0) return false;
    const size_t at = (size_t) slot * g_cvec.n_layers + layer;
    const DevTables& tab = g_dev[cur_device()];
    if (tab.wb_wp_step == nullptr || tab.wb_rb_step == nullptr) return false;
    if (cudaDeviceSynchronize() not_eq cudaSuccess) return false;
    return cudaMemcpy(&weight_step, tab.wb_wp_step + at, sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess &&
           cudaMemcpy(&router_step, tab.wb_rb_step + at, sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess;
}

void cvec_set_gain1(float gain) {
    if (not g_cvec.has_slot1) return;
    if (std::fabs(gain - g_gain1_host) < 1e-5f) return;
    int prev = 0;
    cudaGetDevice(&prev);
    for (int d = 0; d < kDevices; ++d) {
        if (g_dev[d].gain1 == nullptr) continue;
        cudaSetDevice(d);
        cudaDeviceSynchronize();
        basalt::core::device_copy(g_dev[d].gain1, &gain, sizeof(float), cudaMemcpyHostToDevice);
    }
    cudaSetDevice(prev);
    g_gain1_host = gain;
}

float cvec_gain1() { return g_cvec.has_slot1 ? g_gain1_host : 0.0f; }

void cvec_set_enabled(bool on) { cvec_set_gain1(on ? 1.0f : 0.0f); }

bool cvec_enabled() { return g_cvec.has_slot1 && g_gain1_host not_eq 0.0f; }

void cvec_set_gain2(float gain) {
    if (not g_cvec.has_slot2) return;
    if (std::fabs(gain - g_gain2_host) < 1e-5f) return;
    int prev = 0;
    cudaGetDevice(&prev);
    for (int d = 0; d < kDevices; ++d) {
        if (g_dev[d].gain2 == nullptr) continue;
        cudaSetDevice(d);
        cudaDeviceSynchronize();
        basalt::core::device_copy(g_dev[d].gain2, &gain, sizeof(float), cudaMemcpyHostToDevice);
    }
    cudaSetDevice(prev);
    g_gain2_host = gain;
}

float cvec_gain2() { return g_cvec.has_slot2 ? g_gain2_host : 0.0f; }

const std::vector<float>& cvec_probe_dir() { return g_probe_dir_host; }

bool cvec_read_probe_row(int row, std::vector<float>& out_unit_h, float& out_dot, float& out_norm) {
    out_dot = 0.0f;
    out_norm = 0.0f;
    if (g_cvec.probe_layer < 0 || row < 0 || row >= kCvecTapMaxT) return false;
    const DevTables& t = g_dev[cur_device()];
    const size_t n = (size_t) g_cvec.n_embd;
    const size_t hc = (size_t) g_cvec.hc;
    const size_t row_elems = hc * n;
    const int tap_slot = (g_cvec.trace_sandbox && g_cvec.probe_layer < (int) g_cvec.layer_to_tap_slot.size())
                             ? g_cvec.layer_to_tap_slot[(size_t) g_cvec.probe_layer]
                             : -1;
    const float* base = (tap_slot >= 0)
                            ? (t.trace_buf not_eq nullptr ? t.trace_buf + (size_t) tap_slot * (size_t) kCvecTapMaxT * row_elems : nullptr)
                            : t.tap_buf;
    if (base == nullptr) return false;
    if (g_tap_stage_host.size() not_eq row_elems) g_tap_stage_host.resize(row_elems);
    const float* src = base + (size_t) row * row_elems;
    // Fence all cudaStreamNonBlocking compute streams (dflash2 / head_split / verify) before reading tap memory.
    if (cudaDeviceSynchronize() not_eq cudaSuccess) return false;
    if (cudaMemcpy(g_tap_stage_host.data(), src, row_elems * sizeof(float), cudaMemcpyDeviceToHost) not_eq cudaSuccess) return false;

    out_unit_h.assign(n, 0.0f);
    const float inv_hc = 1.0f / (float) hc;
    for (size_t c = 0; c < hc; ++c) {
        const float* sc = g_tap_stage_host.data() + c * n;
        for (size_t j = 0; j < n; ++j) out_unit_h[j] += sc[j];
    }
    double n2 = 0.0;
    for (size_t j = 0; j < n; ++j) {
        out_unit_h[j] *= inv_hc;
        n2 += (double) out_unit_h[j] * (double) out_unit_h[j];
    }
    const double nrm = std::sqrt(n2);
    out_norm = (float) nrm;
    if (nrm > 1e-12) {
        const float inv = (float) (1.0 / nrm);
        for (size_t j = 0; j < n; ++j) out_unit_h[j] *= inv;
    }
    if (g_probe_dir_host.size() == n) {
        double dp = 0.0;
        for (size_t j = 0; j < n; ++j) dp += (double) out_unit_h[j] * (double) g_probe_dir_host[j];
        out_dot = (float) dp;
    }
    return true;
}

void cvec_apply(float* R, int64_t layer, int64_t T, int64_t r_ld, const float* bo, int64_t bo_ld, const float* inj,
                int64_t inj_ld, bool write, void* stream, bool is_prefill, const CvecRow* rows, int prompt_slot) {
    if (not g_cvec.loaded() || T < 1) return;
    const DevTables& t = g_dev[cur_device()];
    if (t.gain1 == nullptr) throw std::runtime_error("cvec_apply: the control vector is not on this device (cvec_replicate)");
    float* tap_ptr = nullptr;
    if (T <= kCvecTapMaxT) {
        if (g_cvec.trace_sandbox && layer >= 0 && layer < g_cvec.n_layers &&
            g_cvec.layer_to_tap_slot[(size_t) layer] >= 0 && t.trace_buf not_eq nullptr) {
            const size_t slot = (size_t) g_cvec.layer_to_tap_slot[(size_t) layer];
            tap_ptr = t.trace_buf + slot * (size_t) kCvecTapMaxT * (size_t) g_cvec.hc * (size_t) g_cvec.n_embd;
        } else if (g_cvec.probe_layer >= 0 && layer == (int64_t) g_cvec.probe_layer) {
            tap_ptr = t.tap_buf;
        }
    }
    const dim3 grid((unsigned) g_cvec.hc, (unsigned) T);
    cvec_kernel<<<grid, THREADS, 0, (cudaStream_t) stream>>>(
        R, t.dir1, t.s1, t.gain1, g_cvec.mode,
        t.dir2, t.s2, t.gain2,
        t.wb_dirs, t.wb_bank, t.wb_gain, g_cvec.wb_n_ops, g_cvec.wb_lo, g_cvec.wb_hi, g_cvec.n_layers,
        tap_ptr,
        layer, (int) g_cvec.n_embd, (int) g_cvec.hc, r_ld, bo, bo_ld, inj, inj_ld, write ? 1 : 0);
    if (g_cvec.wb_wp_rank > 0 && layer >= (int64_t) g_cvec.wb_wp_lo && layer <= (int64_t) g_cvec.wb_wp_hi &&
        t.wb_wp_u not_eq nullptr && t.wb_wp_v not_eq nullptr) {
        const size_t l_idx = (size_t) (layer - g_cvec.wb_wp_lo);
        const size_t l_stride = (size_t) g_cvec.wb_wp_rank * (size_t) g_cvec.n_embd;
        float* ll = (t.wb_wp_latch not_eq nullptr) ? (t.wb_wp_latch + (size_t) layer * 16) : nullptr;
        int32_t* sl = (t.wb_wp_step not_eq nullptr) ? (t.wb_wp_step + (size_t) layer) : nullptr;
        const float* u = t.wb_wp_u + l_idx * l_stride;
        const float* v = t.wb_wp_v + l_idx * l_stride;
        if (g_cvec.wb_wp_flags & 32) {
            const float* q = t.wb_wp_basis ? t.wb_wp_basis + l_idx * g_wb_protected_rank * g_cvec.n_embd : nullptr;
            wb32_rotate<<<(unsigned) T, THREADS, 0, (cudaStream_t) stream>>>(
                R, u, v, q, g_wb_protected_rank, g_wb_wp_angles[l_idx], g_cvec.wb_wp_rank,
                (int) g_cvec.n_embd, (int) g_cvec.hc, r_ld, g_cvec.wb_wp_flags, (int) T, is_prefill, ll, sl, rows, prompt_slot, (int) g_cvec.n_layers);
        } else {
            wb_weight_patch_kernel<<<(unsigned) T, THREADS, 0, (cudaStream_t) stream>>>(
                R, u, v, g_cvec.wb_wp_rank, (int) g_cvec.n_embd, (int) g_cvec.hc, r_ld, g_cvec.wb_wp_flags,
                (int) T, is_prefill, ll, sl, rows, prompt_slot, (int) g_cvec.n_layers);
        }
    }
    if (cudaPeekAtLastError() not_eq cudaSuccess) throw std::runtime_error("cvec_apply: launch failed");
}

void cvec_record_route(int layer, int n_tok, int k, const int32_t* ids_d, const float* w_d, void* stream) {
    if (not g_cvec.trace_sandbox || ids_d == nullptr || w_d == nullptr) return;
    if (layer < 0 || layer >= g_cvec.n_layers || n_tok <= 0 || k <= 0) return;
    const DevTables& t = g_dev[cur_device()];
    if (t.route_ids_buf == nullptr || t.route_w_buf == nullptr) return;
    const int n_copy = std::min(n_tok, kCvecTapMaxT);
    const int k_copy = std::min(k, kCvecTraceTopK);
    const size_t layer_off = (size_t) layer * (size_t) kCvecTapMaxT * (size_t) kCvecTraceTopK;
    int32_t* dst_ids = t.route_ids_buf + layer_off;
    float* dst_w = t.route_w_buf + layer_off;
    const cudaStream_t cs = (cudaStream_t) stream;
    if (k == kCvecTraceTopK) {
        const size_t n_elems = (size_t) n_copy * (size_t) kCvecTraceTopK;
        cudaMemcpyAsync(dst_ids, ids_d, n_elems * sizeof(int32_t), cudaMemcpyDeviceToDevice, cs);
        cudaMemcpyAsync(dst_w, w_d, n_elems * sizeof(float), cudaMemcpyDeviceToDevice, cs);
    } else {
        cudaMemcpy2DAsync(dst_ids, (size_t) kCvecTraceTopK * sizeof(int32_t),
                          ids_d, (size_t) k * sizeof(int32_t),
                          (size_t) k_copy * sizeof(int32_t), (size_t) n_copy,
                          cudaMemcpyDeviceToDevice, cs);
        cudaMemcpy2DAsync(dst_w, (size_t) kCvecTraceTopK * sizeof(float),
                          w_d, (size_t) k * sizeof(float),
                          (size_t) k_copy * sizeof(float), (size_t) n_copy,
                          cudaMemcpyDeviceToDevice, cs);
    }
}

// Single-launch pack kernel:
//   blockIdx.x in [0, M): reduces trace_buf across HC streams and converts to IEEE fp16 in [n_rows, M, N]
//   blockIdx.x == M:       transposes route_ids_buf and converts route_w_buf -> fp16 in [n_rows, L, K]
__global__ void cvec_pack_trace_window_kernel(const int32_t* __restrict__ route_ids_buf,
                                              const float* __restrict__ route_w_buf,
                                              const float* __restrict__ trace_buf,
                                              int32_t* __restrict__ pack_ids_buf,
                                              uint16_t* __restrict__ pack_w_fp16_buf,
                                              uint16_t* __restrict__ pack_res_fp16_buf,
                                              int row0, int n_rows, int L, int M, int K, int HC, int N) {
    const int tr = (int) blockIdx.y;
    if (tr >= n_rows) return;
    const int t = row0 + tr;
    if ((int) blockIdx.x < M) {
        const int m = (int) blockIdx.x;
        const float inv_hc = 1.0f / (float) HC;
        const size_t base = ((size_t) m * (size_t) kCvecTapMaxT + (size_t) t) * (size_t) HC * (size_t) N;
        uint16_t* dst = pack_res_fp16_buf + ((size_t) tr * (size_t) M + (size_t) m) * (size_t) N;
        for (int d = (int) threadIdx.x; d < N; d += THREADS) {
            float sum = 0.0f;
            for (int c = 0; c < HC; ++c) {
                sum += trace_buf[base + (size_t) c * (size_t) N + (size_t) d];
            }
            dst[d] = f16_from_f32(sum * inv_hc);
        }
    } else if ((int) blockIdx.x == M) {
        const int total = L * K;
        const size_t dst_base = (size_t) tr * (size_t) total;
        for (int idx = (int) threadIdx.x; idx < total; idx += THREADS) {
            const int l = idx / K;
            const int k = idx % K;
            const size_t src_off = ((size_t) l * (size_t) kCvecTapMaxT + (size_t) t) * (size_t) K + (size_t) k;
            pack_ids_buf[dst_base + (size_t) idx] = route_ids_buf[src_off];
            pack_w_fp16_buf[dst_base + (size_t) idx] = f16_from_f32(route_w_buf[src_off]);
        }
    }
}

bool cvec_read_trace_window(int row0, int n_rows,
                            int32_t* out_route_ids,
                            uint16_t* out_route_w_fp16,
                            uint16_t* out_tap_res_fp16) {
    if (not g_cvec.trace_sandbox || row0 < 0 || n_rows <= 0 || row0 + n_rows > kCvecTapMaxT) return false;
    if (out_route_ids == nullptr || out_route_w_fp16 == nullptr || out_tap_res_fp16 == nullptr) return false;
    const DevTables& t = g_dev[cur_device()];
    if (t.route_ids_buf == nullptr || t.route_w_buf == nullptr || t.trace_buf == nullptr ||
        t.pack_ids_buf == nullptr || t.pack_w_fp16_buf == nullptr || t.pack_res_fp16_buf == nullptr ||
        t.h_pack_ids == nullptr || t.h_pack_w == nullptr || t.h_pack_res == nullptr) {
        return false;
    }

    const int L = g_cvec.n_layers;
    const int M = g_cvec.n_tap_layers;
    const int K = kCvecTraceTopK;
    const int HC = (int) g_cvec.hc;
    const int N = (int) g_cvec.n_embd;
    if (L <= 0 || M <= 0 || HC <= 0 || N <= 0) return false;

    // Fence all cudaStreamNonBlocking compute streams before packing/copying trace buffers on stream 0.
    if (cudaDeviceSynchronize() not_eq cudaSuccess) return false;
    const dim3 grid((unsigned) (M + 1), (unsigned) n_rows);
    cvec_pack_trace_window_kernel<<<grid, THREADS, 0, nullptr>>>(
        t.route_ids_buf, t.route_w_buf, t.trace_buf,
        t.pack_ids_buf, t.pack_w_fp16_buf, t.pack_res_fp16_buf,
        row0, n_rows, L, M, K, HC, N);
    if (cudaPeekAtLastError() not_eq cudaSuccess) return false;

    const size_t route_elems = (size_t) n_rows * (size_t) L * (size_t) K;
    const size_t res_elems = (size_t) n_rows * (size_t) M * (size_t) N;
    if (cudaMemcpyAsync(t.h_pack_ids, t.pack_ids_buf, route_elems * sizeof(int32_t), cudaMemcpyDeviceToHost, nullptr) not_eq cudaSuccess ||
        cudaMemcpyAsync(t.h_pack_w, t.pack_w_fp16_buf, route_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, nullptr) not_eq cudaSuccess ||
        cudaMemcpyAsync(t.h_pack_res, t.pack_res_fp16_buf, res_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, nullptr) not_eq cudaSuccess ||
        cudaStreamSynchronize(nullptr) not_eq cudaSuccess) {
        return false;
    }

    std::memcpy(out_route_ids, t.h_pack_ids, route_elems * sizeof(int32_t));
    std::memcpy(out_route_w_fp16, t.h_pack_w, route_elems * sizeof(uint16_t));
    std::memcpy(out_tap_res_fp16, t.h_pack_res, res_elems * sizeof(uint16_t));
    return true;
}

void cvec_record_moe_input(int layer, int n_tok, const float* x_d, void* stream) {
    if (not g_cvec.trace_moe_input || x_d == nullptr) return;
    if (layer < 0 || layer >= g_cvec.n_layers || n_tok <= 0) return;
    if ((size_t) layer >= g_cvec.layer_to_moe_slot.size()) return;
    const int slot = g_cvec.layer_to_moe_slot[(size_t) layer];
    if (slot < 0) return;
    const DevTables& t = g_dev[cur_device()];
    if (t.moe_in_buf == nullptr) return;
    const int n_copy = std::min(n_tok, kCvecTapMaxT);
    const size_t off = (size_t) slot * (size_t) kCvecTapMaxT * (size_t) g_cvec.n_embd;
    cudaMemcpyAsync(t.moe_in_buf + off, x_d, (size_t) n_copy * (size_t) g_cvec.n_embd * sizeof(float),
                    cudaMemcpyDeviceToDevice, (cudaStream_t) stream);
}

__global__ void cvec_pack_moe_window_kernel(const float* __restrict__ moe_in_buf,
                                            uint16_t* __restrict__ pack_moe_fp16_buf,
                                            int row0, int n_rows, int M, int N) {
    const int m = (int) blockIdx.x;
    const int tr = (int) blockIdx.y;
    if (m >= M || tr >= n_rows) return;
    const int t = row0 + tr;
    const float* src = moe_in_buf + ((size_t) m * (size_t) kCvecTapMaxT + (size_t) t) * (size_t) N;
    uint16_t* dst = pack_moe_fp16_buf + ((size_t) tr * (size_t) M + (size_t) m) * (size_t) N;
    for (int d = (int) threadIdx.x; d < N; d += THREADS) {
        dst[d] = f16_from_f32(src[d]);
    }
}

bool cvec_read_moe_input_window(int row0, int n_rows, uint16_t* out_moe_in_fp16) {
    if (not g_cvec.trace_moe_input || row0 < 0 || n_rows <= 0 || row0 + n_rows > kCvecTapMaxT) return false;
    if (out_moe_in_fp16 == nullptr) return false;
    const DevTables& t = g_dev[cur_device()];
    if (t.moe_in_buf == nullptr || t.pack_moe_fp16_buf == nullptr || t.h_pack_moe == nullptr) return false;
    const int M = g_cvec.moe_n_tap_layers;
    const int N = (int) g_cvec.n_embd;
    if (M <= 0 || N <= 0) return false;
    if (cudaDeviceSynchronize() not_eq cudaSuccess) return false;
    const dim3 grid((unsigned) M, (unsigned) n_rows);
    cvec_pack_moe_window_kernel<<<grid, THREADS, 0, nullptr>>>(t.moe_in_buf, t.pack_moe_fp16_buf, row0, n_rows, M, N);
    if (cudaPeekAtLastError() not_eq cudaSuccess) return false;
    const size_t elems = (size_t) n_rows * (size_t) M * (size_t) N;
    if (cudaMemcpyAsync(t.h_pack_moe, t.pack_moe_fp16_buf, elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, nullptr) not_eq cudaSuccess ||
        cudaStreamSynchronize(nullptr) not_eq cudaSuccess) {
        return false;
    }
    std::memcpy(out_moe_in_fp16, t.h_pack_moe, elems * sizeof(uint16_t));
    return true;
}

void cvec_dump_begin(int64_t n_layers, int64_t n_embd, int64_t hc) {
    if (n_layers <= 0 || n_embd <= 0 || hc <= 0) { g_dump_active = false; return; }
    g_dump_layers = n_layers;
    g_dump_n_embd = n_embd;
    g_dump_hc = hc;
    g_dump_buf.assign((size_t) (n_layers * hc * n_embd), 0.0f);
    g_dump_active = true;
}

bool cvec_dump_active() { return g_dump_active; }

void cvec_dump_record(const float* R_last_tok, int64_t layer, void* stream) {
    if (not g_dump_active || R_last_tok == nullptr || layer < 0 || layer >= g_dump_layers) return;
    const size_t stride = (size_t) (g_dump_hc * g_dump_n_embd);
    cudaMemcpyAsync(g_dump_buf.data() + (size_t) layer * stride, R_last_tok, stride * sizeof(float),
                    cudaMemcpyDeviceToHost, (cudaStream_t) stream);
}

bool cvec_dump_save_and_clear(const std::string& path, std::string& err) {
    if (not g_dump_active) return true;
    g_dump_active = false;
    const cudaError_t se = cudaDeviceSynchronize();
    if (se not_eq cudaSuccess) {
        err = std::string("dump_layers: cudaDeviceSynchronize failed: ") + cudaGetErrorString(se);
        return false;
    }
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) {
        err = "dump_layers: cannot open " + path;
        return false;
    }
    const int32_t hdr[4] = {0x5631324C, (int32_t) g_dump_layers, (int32_t) g_dump_hc, (int32_t) g_dump_n_embd};
    const bool ok = std::fwrite(hdr, sizeof hdr, 1, f) == 1 &&
                    std::fwrite(g_dump_buf.data(), sizeof(float), g_dump_buf.size(), f) == g_dump_buf.size();
    std::fclose(f);
    if (not ok) {
        err = "dump_layers: short write to " + path;
        return false;
    }
    return true;
}

}  // namespace basalt::kernels
