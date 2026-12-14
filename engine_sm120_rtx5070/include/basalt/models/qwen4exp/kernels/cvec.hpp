// include/basalt/models/qwen4exp/kernels/cvec.hpp - dual-slot white-box control vectors & single-layer tap on residual stream.
//
// Slot 1 (primary / persona): --control-vector-scaled, mode 0=project, 1=add, 2=norm_add, 3=orth_add, continuous gain1 in [0, 1].
// Slot 2 (V12-NeuroGate think controller): --think-ctrl-vec, always LLNA-preserving orth_add, continuous gain2 in [0, u_max],
//   active ONLY inside <think>, driven by closed-loop PID from live pre-steer hidden-state tap at `probe_layer` (default L25).
//
// Zero CUDA-graph recaptures: gain1 & gain2 are 4-byte device floats updated between decode windows; tap_buf is a fixed
// [kTapMaxT, hc, n_embd] buffer written directly from registers in cvec_kernel at layer == probe_layer (zero extra launches).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core { struct DeviceRegion; }

namespace basalt::kernels {

constexpr int kCvecTapMaxT = 16;
constexpr int kCvecTraceMaxTap = 8;
constexpr int kCvecMoeMaxTap = 64;
constexpr int kCvecTraceTopK = 8;

/// Logical decode progress for finite-horizon weight and router patches on the current device.
bool cvec_has_decode_latch();
// Logical position of a verify row, owned by the verifier that replays its graph.
struct CvecRow { int slot, index, count, prompt; };
constexpr int kCvecLatchSlots = 64;
uint64_t cvec_latch_cache_identity();
bool cvec_reset_decode_latch(void* stream = nullptr, int slot = 0);
bool cvec_commit_decode_steps(int accepted, void* stream = nullptr, int layer_lo = 0,
                              int layer_end = 2147483647, int slot = 0);
void cvec_latch_regions(std::vector<basalt::core::DeviceRegion>& out, int slot = 0);

/// Synchronous readback for the opt-in single-card P0 latch audit.
bool cvec_p0_read_steps(int layer, int& weight_step, int& router_step, int slot = 0);

struct Cvec {
    const float* dir = nullptr;    ///< device, n_layers * n_embd: Slot 1 direction table
    const float* s = nullptr;      ///< device, n_layers: Slot 1 per-layer scale (0 = inactive)
    const float* gain1 = nullptr;  ///< device float: Slot 1 live continuous gain (0.0 = stock bit-identical)
    const float* dir2 = nullptr;   ///< device, n_layers * n_embd: Slot 2 (V12-NeuroGate) direction table (optional)
    const float* s2 = nullptr;     ///< device, n_layers: Slot 2 per-layer scale (0 = inactive)
    const float* gain2 = nullptr;  ///< device float: Slot 2 live continuous gain (always starts 0.0)
    int mode = 0;                  ///< Slot 1 mode: 0 = project, 1 = add, 2 = norm_add, 3 = orth_add
    int first = 0, last = -1;      ///< union of steered / probed layer span, inclusive
    int probe_layer = -1;          ///< single tapped layer for V12-NeuroGate (e.g. 25), or -1 if disabled
    bool has_slot1 = false;
    bool has_slot2 = false;
    bool trace_sandbox = false;
    bool trace_moe_input = false;
    int n_layers = 0;
    int n_tap_layers = 0;
    int tap_layers[kCvecTraceMaxTap] = {-1, -1, -1, -1, -1, -1, -1, -1};
    std::vector<int> layer_to_tap_slot;   ///< [n_layers]: -1 if not tapped, else 0..n_tap_layers-1
    int moe_n_tap_layers = 0;
    int moe_tap_layers[kCvecMoeMaxTap] = {};
    std::vector<int> layer_to_moe_slot;   ///< [n_layers]: -1 if not tapped, else 0..moe_n_tap_layers-1
    const float* wb_dirs = nullptr;       ///< device, wb_n_ops * n_layers * n_embd: WB-ISA 5-op orthogonal bank
    const int32_t* wb_bank = nullptr;     ///< device int32: active bank slot (-1 = inactive)
    const float* wb_gain = nullptr;       ///< device float: active bank continuous gain (0.0 = inactive)
    int wb_n_ops = 0;
    int wb_lo = 0, wb_hi = -1;
    // WB-Lang v3 WEIGHT primitive: low-rank native weight patch U_l @ (V_l^T @ h_bar), r <= 32, lo >= 1
    int wb_wp_rank = 0;
    int wb_wp_lo = 0, wb_wp_hi = -1;
    int wb_wp_flags = 0;
    // WB-Lang v3 CONNECT / EDIT_ROUTER primitive: per-layer MoE router logit bias + optional input-conditioned WBRP0001
    bool wb_rb_loaded = false;
    int wb_rb_n_expert = 0;
    int wb_rb_n_embd = 0;
    int wb_rb_rank = 0;
    int wb_rb_flags = 0;
    int wb_rb_lo = 0, wb_rb_hi = -1;
    int64_t n_embd = 0, hc = 0;
    bool loaded() const {
        return dir != nullptr || dir2 != nullptr || probe_layer >= 0 || trace_sandbox ||
               wb_dirs != nullptr || wb_wp_rank > 0 || wb_rb_loaded;
    }
    bool covers(int64_t l) const { return loaded() && l >= first && l <= last && l < (int64_t) steered.size() && steered[(size_t) l]; }
    std::vector<bool> steered;     ///< host union mask: either scale active, the probe layer, or a trace layer
};

/// The loaded vector descriptor.
const Cvec& cvec();

/// Backwards-compatible Slot-1-only upload (starts enabled with gain1 = 1.0f).
bool cvec_upload(const std::vector<float>& dir, const std::vector<float>& s, int mode, int first, int last,
                 int64_t n_embd, int64_t hc, std::string& err);

/// V12-NeuroGate dual-slot upload: optional Slot 1 (persona), optional Slot 2 (think ctrl, orth_add), optional probe tap,
/// optional 8-layer trace_sandbox residual tap & 40-layer Top-8 MoE routing capture.
bool cvec_upload_dual(const std::vector<float>& dir1, const std::vector<float>& s1, int mode1, bool has_slot1,
                      const std::vector<float>& dir2, const std::vector<float>& s2, bool has_slot2,
                      int probe_layer, const std::vector<float>& probe_dir,
                      int64_t n_embd, int64_t hc, std::string& err,
                      const std::vector<int>& trace_layers = {},
                      bool trace_moe_input = false,
                      const std::vector<int>& moe_trace_layers = {});

/// Multi-GPU replication helper.
bool cvec_replicate(std::string& err);

/// Slot 1 switch / continuous gain (Paper 5/8 Fisher-margin damping).
void cvec_set_enabled(bool on);
bool cvec_enabled();
void cvec_set_gain1(float gain);
float cvec_gain1();

/// Slot 2 continuous gain (V12-NeuroGate PID think controller; always 0.0 outside <think>).
void cvec_set_gain2(float gain);
float cvec_gain2();

/// Read pre-steer mean-across-hc hidden state [n_embd] at `probe_layer` for decode row `row` (0 <= row < kCvecTapMaxT),
/// plus dot product against unit `probe_dir` and raw L2 norm.
bool cvec_read_probe_row(int row, std::vector<float>& out_unit_h, float& out_dot, float& out_norm);
const std::vector<float>& cvec_probe_dir();

/// Layer `layer`'s vector kernel (pending FFN write + optional probe tap + Slot 1 + Slot 2).
void cvec_apply(float* R, int64_t layer, int64_t T, int64_t r_ld, const float* bo, int64_t bo_ld, const float* inj,
                int64_t inj_ld, bool write, void* stream, bool is_prefill = false,
                const CvecRow* rows = nullptr, int prompt_slot = 0);

/// CUDA-graph-safe MoE routing capture: records Top-8 expert ids and weights for layer `layer`, `n_tok` tokens.
void cvec_record_route(int layer, int n_tok, int k, const int32_t* ids_d, const float* w_d, void* stream);

/// Read trace_sandbox window rows [row0, row0 + n_rows) into caller-supplied host buffers in [t, layer, ...] layout.
bool cvec_read_trace_window(int row0, int n_rows,
                            int32_t* out_route_ids,
                            uint16_t* out_route_w_fp16,
                            uint16_t* out_tap_res_fp16);

/// CUDA-graph-safe post-HC-read pre-MoE input tap (research probe): records [n_tok, n_embd] fp32 on tapped layers.
void cvec_record_moe_input(int layer, int n_tok, const float* x_d, void* stream);
/// Read packed FP16 pre-MoE input window rows [row0, row0 + n_rows) in [t, tap_layer, n_embd] layout.
bool cvec_read_moe_input_window(int row0, int n_rows, uint16_t* out_moe_in_fp16);

/// Upload WB-ISA 5-op orthogonal actuator bank (strictly lo >= 1, hi < n_layers; starts inactive: bank=-1, gain=0.0f).
bool cvec_upload_wb_bank(const std::vector<float>& bank_dirs, int n_ops, int n_layers, int n_embd,
                         int lo, int hi, std::string& err);
void cvec_set_wb_bank(int bank_idx, float gain);
bool cvec_wb_bank_loaded();

/// Upload WB-Lang v3 native low-rank weight patch WBWP0001 (strictly 1 <= rank <= 32, 1 <= lo <= hi < n_layers).
bool cvec_upload_wb_weight_patch(const std::vector<float>& u_data, const std::vector<float>& v_data,
                                 int rank, int n_layers, int n_embd, int lo, int hi, int flags, std::string& err,
                                 int protected_rank = 0, const std::vector<float>& basis = {},
                                 const std::vector<float>& angles = {});
/// Upload WB-Lang v3 MoE router bias table WBRB0001 ([n_layers, n_expert] fp32).
bool cvec_upload_wb_route_bias(const std::vector<float>& bias_data, int n_layers, int n_expert,
                               int lo, int hi, std::string& err);
/// Upload WB-Lang v3 input-conditioned router weight edit WBRP0001 (bias + low-rank K[n_act,r,n_embd], W[n_act,r,n_expert]).
bool cvec_upload_wb_router_patch(const std::vector<float>& bias_data,
                                 const std::vector<float>& k_data,
                                 const std::vector<float>& w_data,
                                 int n_layers, int n_expert, int n_embd, int rank,
                                 int lo, int hi, int flags, std::string& err);
/// Add compiled MoE router logit bias / input-conditioned WBRP0001 delta in-place on `logits_d` ([n_tok, n_expert] fp32).
void cvec_add_route_bias(int layer, int n_tok, int n_expert, float* logits_d, void* stream,
                         const float* x_f32 = nullptr, const uint16_t* x_bf16 = nullptr, int n_embd = 0, int row_offset = 0, int window_rows = 0,
                         const CvecRow* rows = nullptr, int prompt_slot = 0);

/// White-box 40-layer residual capture (last prefill token, [n_layers, hc, n_embd] fp32) for control-vector extraction.
void cvec_dump_begin(int64_t n_layers, int64_t n_embd, int64_t hc);
bool cvec_dump_active();
void cvec_dump_record(const float* R_last_tok, int64_t layer, void* stream);
bool cvec_dump_save_and_clear(const std::string& path, std::string& err);

}  // namespace basalt::kernels
