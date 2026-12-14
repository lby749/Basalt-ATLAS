#include "basalt/models/qwen4exp/shared_names.hpp"
#include "control_vectors.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/kernels/cvec.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/options.hpp"
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace basalt::models::qwen4exp::cli {
namespace {

bool read_cvec_files(const std::vector<std::pair<std::string, float>>& files, int64_t L, int64_t N,
                     std::vector<float>& data, std::vector<bool>& have, std::string& err) {
    data.assign((size_t) (L * N), 0.0f);
    have.assign((size_t) L, false);
    for (const auto& [path, scale] : files) {
        try {
            basalt::GgufFile f(path);
            const basalt::MetaValue* arch = f.get("general.architecture");
            if (arch == nullptr || arch->s != "controlvector") {
                err = path + ": not a control vector GGUF (general.architecture is not 'controlvector')";
                return false;
            }
            const basalt::MetaValue* hint = f.get("controlvector.model_hint");
            if (hint != nullptr && hint->s != "qwen4exp")
                basalt::log::warn("basalt generate", "%s was made for '%s', not qwen4exp", path.c_str(), hint->s.c_str());
            int found = 0;
            for (const basalt::TensorInfo& t : f.tensors()) {
                if (t.name.rfind("direction.", 0) != 0) continue;
                const long l = std::strtol(t.name.c_str() + 10, nullptr, 10);
                if (l < 1 || l >= L) continue;
                if (t.type != 0 || t.elements() != (uint64_t) N) {
                    err = path + ": " + t.name + " must be " + std::to_string((long long) N) + " f32";
                    return false;
                }
                const float* src = reinterpret_cast<const float*>(f.tensor_data(t));
                for (int64_t j = 0; j < N; ++j) data[(size_t) (l * N + j)] += scale * src[j];
                have[(size_t) l] = true;
                ++found;
            }
            if (found == 0) { err = path + ": no direction.<layer> tensors"; return false; }
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
    }
    return true;
}

}  // namespace

bool load_control_vectors(const Options& o, const basalt::core::ModelGeometry& g, std::string& summary, std::string& err) {
    const int64_t L = g.n_layers, N = g.n_embd;
    const bool want_slot1 = !o.cvec_files.empty();
    const bool want_slot2 = !o.think_ctrl_files.empty();
    const bool want_probe = !o.think_probe_file.empty() || o.think_probe_layer >= 0;
    const bool want_wb = !o.wb_isa_bank_file.empty();
    const bool want_trace = o.trace_sandbox || o.trace_moe_input || want_wb;

    std::vector<float> dir1((size_t) (L * N), 0.0f), s1((size_t) L, 0.0f);
    std::vector<float> dir2((size_t) (L * N), 0.0f), s2((size_t) L, 0.0f);
    std::vector<float> probe_dir;
    std::vector<int> trace_layers;
    int probe_layer = o.think_probe_layer;

    std::string parts;

    if (want_slot1) {
        std::vector<float> data;
        std::vector<bool> have;
        if (!read_cvec_files(o.cvec_files, L, N, data, have, err)) return false;
        const int first = o.cvec_first <= 0 ? 1 : o.cvec_first;
        const int last = (o.cvec_last <= 0 || o.cvec_last >= L) ? (int) L - 1 : o.cvec_last;
        const int single = o.cvec_mode == 0 ? o.cvec_single : -1;
        if (single >= 0 && (single >= L || !have[(size_t) single])) {
            err = "--cvec-dir single:" + std::to_string(single) + ": the vector has no direction for that layer";
            return false;
        }
        int steered = 0;
        for (int64_t l = first; l <= last; ++l) {
            if (o.cvec_layer_mask == 1 && basalt::core::is_qsa_layer(g, l)) continue;
            if (o.cvec_layer_mask == 2 && !basalt::core::is_qsa_layer(g, l)) continue;
            const int64_t src = single >= 0 ? single : l;
            if (!have[(size_t) src]) continue;
            const float* d = data.data() + (size_t) (src * N);
            if (o.cvec_mode == 0) {
                double nrm = 0.0;
                for (int64_t j = 0; j < N; ++j) nrm += (double) d[j] * d[j];
                nrm = std::sqrt(nrm);
                if (nrm <= 0.0) continue;
                s1[(size_t) l] = (float) nrm;
                for (int64_t j = 0; j < N; ++j) dir1[(size_t) (l * N + j)] = (float) (d[j] / nrm);
            } else {
                s1[(size_t) l] = 1.0f;
                std::copy(d, d + N, dir1.begin() + (size_t) (l * N));
            }
            ++steered;
        }
        if (steered == 0) {
            err = "the control vector has no direction in layers " + std::to_string(first) + ".." + std::to_string(last);
            return false;
        }
        const char* mode_name = o.cvec_mode == 0 ? "project" : (o.cvec_mode == 2 ? "norm_add" : (o.cvec_mode == 3 ? "orth_add" : "add"));
        const char* mask_name = o.cvec_layer_mask == 1 ? "gdn" : (o.cvec_layer_mask == 2 ? "qsa" : "all");
        parts = std::string(mode_name) + ":" + std::to_string(first) + "-" + std::to_string(last) +
                (o.cvec_layer_mask != 0 ? (std::string(":") + mask_name) : std::string()) +
                (single >= 0 ? ":single" + std::to_string(single) : "");
        basalt::log::info("basalt generate", "control vector slot1 mode = %s, mask = %s, dir = %s, layers %d..%d (%d steered)",
                          mode_name, mask_name, single >= 0 ? "single" : "per-layer", first, last, steered);
    }

    if (want_slot2) {
        std::vector<float> data2;
        std::vector<bool> have2;
        if (!read_cvec_files(o.think_ctrl_files, L, N, data2, have2, err)) return false;
        const int first2 = o.think_ctrl_first <= 0 ? 1 : o.think_ctrl_first;
        const int last2 = (o.think_ctrl_last <= 0 || o.think_ctrl_last >= L) ? (int) L - 1 : o.think_ctrl_last;
        int steered2 = 0;
        for (int64_t l = first2; l <= last2; ++l) {
            if (o.think_ctrl_mask == 1 && basalt::core::is_qsa_layer(g, l)) continue;
            if (o.think_ctrl_mask == 2 && !basalt::core::is_qsa_layer(g, l)) continue;
            if (!have2[(size_t) l]) continue;
            s2[(size_t) l] = 1.0f;
            std::copy(data2.begin() + (size_t) (l * N), data2.begin() + (size_t) ((l + 1) * N), dir2.begin() + (size_t) (l * N));
            ++steered2;
        }
        if (steered2 == 0) {
            err = "think_ctrl vector has no direction in layers " + std::to_string(first2) + ".." + std::to_string(last2);
            return false;
        }
        const char* mask2 = o.think_ctrl_mask == 1 ? "gdn" : (o.think_ctrl_mask == 2 ? "qsa" : "all");
        if (!parts.empty()) parts += "+";
        parts += "neurogate:" + std::to_string(first2) + "-" + std::to_string(last2) + ":" + mask2;
        basalt::log::info("basalt generate", "V12-NeuroGate slot2 mode = orth_add, mask = %s, layers %d..%d (%d steered)",
                          mask2, first2, last2, steered2);
    }

    if (want_probe) {
        if (probe_layer < 0) probe_layer = 25;
        if (probe_layer < 1 || probe_layer >= L) {
            err = "--think-probe-layer out of range (1.." + std::to_string((long long) (L - 1)) + ")";
            return false;
        }
        if (!o.think_probe_file.empty()) {
            std::vector<float> pdata;
            std::vector<bool> phave;
            if (!read_cvec_files({{o.think_probe_file, 1.0f}}, L, N, pdata, phave, err)) return false;
            if (!phave[(size_t) probe_layer]) {
                err = o.think_probe_file + ": missing direction." + std::to_string(probe_layer);
                return false;
            }
            probe_dir.assign(pdata.begin() + (size_t) (probe_layer * N), pdata.begin() + (size_t) ((probe_layer + 1) * N));
            double nrm = 0.0;
            for (float v : probe_dir) nrm += (double) v * (double) v;
            nrm = std::sqrt(nrm);
            if (nrm > 1e-12) {
                for (float& v : probe_dir) v = (float) ((double) v / nrm);
            }
        }
        if (!parts.empty()) parts += "+";
        parts += "probeL" + std::to_string(probe_layer);
        basalt::log::info("basalt generate", "V12-NeuroGate white-box pre-steer tap enabled at layer %d (probe_dir=%s)",
                          probe_layer, probe_dir.empty() ? "none" : "loaded");
    }

    std::vector<int> moe_trace_layers;
    if (want_trace) {
        static constexpr int kStrategicLayers[] = {1, 8, 14, 22, 25, 31, 35, 39};
        for (int sl : kStrategicLayers) {
            if (sl >= 1 && (int64_t) sl < L) trace_layers.push_back(sl);
        }
        if (o.trace_moe_all_layers) {
            for (int ml = 0; ml < (int) L; ++ml) moe_trace_layers.push_back(ml);
        }
        if (!parts.empty()) parts += "+";
        parts += "trace" + std::to_string(trace_layers.size());
        if (o.trace_moe_all_layers) parts += "+moein" + std::to_string(moe_trace_layers.size());
        else if (o.trace_moe_input) parts += "+moein";
        basalt::log::info("basalt generate",
                          "trace_sandbox enabled: %zu pre-steer residual tap layers + %lld-layer Top-8 MoE routing capture%s",
                          trace_layers.size(), (long long) L,
                          o.trace_moe_all_layers ? " + ALL-layer pre-MoE input (.moein)" :
                          (o.trace_moe_input ? " + pre-MoE input (.moein)" : ""));
    }

    if (!basalt::kernels::cvec_upload_dual(dir1, s1, o.cvec_mode, want_slot1,
                                           dir2, s2, want_slot2,
                                           want_probe ? probe_layer : -1, probe_dir,
                                           N, g.hc, err, trace_layers, o.trace_moe_input, moe_trace_layers)) {
        return false;
    }
    if (want_wb) {
        struct WbBankHeader {
            char magic[8];
            int32_t n_ops;
            int32_t n_layers;
            int32_t n_embd;
            int32_t active_layer_lo;
            int32_t active_layer_hi;
            int32_t reserved;
        };
        static_assert(sizeof(WbBankHeader) == 32, "WBISABK1 header must be 32 bytes");
        std::FILE* bf = basalt::platform::open_file_utf8(o.wb_isa_bank_file, "rb");
        if (bf == nullptr) {
            err = "--wb-isa-bank: cannot open " + o.wb_isa_bank_file;
            return false;
        }
        WbBankHeader hdr{};
        const bool hdr_ok = std::fread(&hdr, sizeof(hdr), 1, bf) == 1 && std::memcmp(hdr.magic, "WBISABK1", 8) == 0;
        if (!hdr_ok) {
            std::fclose(bf);
            err = o.wb_isa_bank_file + ": invalid WBISABK1 header";
            return false;
        }
        if (hdr.n_ops < 1 || hdr.n_ops > 32 || (int64_t) hdr.n_layers != L || (int64_t) hdr.n_embd != N ||
            hdr.active_layer_lo < 1 || hdr.active_layer_lo > hdr.active_layer_hi ||
            (int64_t) hdr.active_layer_hi >= L) {
            std::fclose(bf);
            err = o.wb_isa_bank_file + ": incompatible WBISABK1 geometry or layer bounds";
            return false;
        }
        const size_t n_floats = (size_t) hdr.n_ops * (size_t) hdr.n_layers * (size_t) hdr.n_embd;
        std::vector<float> wb_dirs(n_floats);
        const size_t got = std::fread(wb_dirs.data(), sizeof(float), n_floats, bf);
        const int extra = std::fgetc(bf);
        std::fclose(bf);
        if (got != n_floats || extra != EOF) {
            err = o.wb_isa_bank_file + ": unexpected file size (expected " +
                  std::to_string(32ULL + (unsigned long long) n_floats * 4ULL) + " bytes)";
            return false;
        }
        if (!basalt::kernels::cvec_upload_wb_bank(wb_dirs, hdr.n_ops, hdr.n_layers, hdr.n_embd,
                                                  hdr.active_layer_lo, hdr.active_layer_hi, err)) {
            return false;
        }
        if (!parts.empty()) parts += "+";
        parts += "wb_isa5";
        basalt::log::info("basalt generate",
                          "WB-ISA 5-op orthogonal actuator bank loaded from %s (L%d..L%d, %lld dims)",
                          o.wb_isa_bank_file.c_str(), hdr.active_layer_lo, hdr.active_layer_hi, (long long) N);
    }
#if BASALT_RESEARCH_PROBES
    if (!o.wb_weight_patch_file.empty()) {
        struct WbWpHeader {
            char magic[8];
            int32_t n_layers;
            int32_t n_embd;
            int32_t rank;
            int32_t layer_lo;
            int32_t layer_hi;
            int32_t flags;
        };
        static_assert(sizeof(WbWpHeader) == 32, "WBWP0001 header must be 32 bytes");
        std::FILE* wf = basalt::platform::open_file_utf8(o.wb_weight_patch_file, "rb");
        if (wf == nullptr) { err = "--wb-weight-patch: cannot open " + o.wb_weight_patch_file; return false; }
        WbWpHeader wh{};
        const bool read_wh = std::fread(&wh, sizeof(wh), 1, wf) == 1;
        const bool affine_wh = read_wh && std::memcmp(wh.magic, "WBWP0002", 8) == 0;
        const bool hok = read_wh && (std::memcmp(wh.magic, "WBWP0001", 8) == 0 ||
                                     (affine_wh && wh.rank == 2 && wh.n_embd >= 4 && (wh.flags & 4)));
        if (read_wh) wh.flags = (wh.flags & ~64) | (affine_wh ? 64 : 0);
        if (!hok || wh.rank < 1 || wh.rank > 32 || (int64_t) wh.n_layers != L || (int64_t) wh.n_embd != N ||
            wh.layer_lo < 1 || wh.layer_lo > wh.layer_hi || (int64_t) wh.layer_hi >= L) {
            std::fclose(wf);
            err = o.wb_weight_patch_file + ": invalid WBWP0001 header, rank > 32, or layer bounds";
            return false;
        }
        const size_t n_active = (size_t) (wh.layer_hi - wh.layer_lo + 1);
        const size_t n_floats = n_active * (size_t) wh.rank * (size_t) N;
        std::vector<float> u_data(n_floats), v_data(n_floats);
        bool pok = std::fread(u_data.data(), sizeof(float), n_floats, wf) == n_floats &&
                   std::fread(v_data.data(), sizeof(float), n_floats, wf) == n_floats;
        // Bit 32 appends a protected rank, one signed angle per active layer, then row-major Q.
        int32_t protected_rank = 0;
        std::vector<float> angles, basis;
        if (pok && (wh.flags & 32)) {
            pok = std::fread(&protected_rank, sizeof(protected_rank), 1, wf) == 1 &&
                  protected_rank >= 0 && protected_rank <= 16 && protected_rank <= N;
            if (pok) {
                angles.resize(n_active);
                basis.resize(n_active * (size_t) protected_rank * (size_t) N);
                pok = std::fread(angles.data(), sizeof(float), angles.size(), wf) == angles.size() &&
                      (basis.empty() || std::fread(basis.data(), sizeof(float), basis.size(), wf) == basis.size());
            }
        }
        pok = pok && std::fgetc(wf) == EOF && std::ferror(wf) == 0;
        std::fclose(wf);
        if (!pok) { err = o.wb_weight_patch_file + ": unexpected WBWP0001 payload size"; return false; }
        if (!basalt::kernels::cvec_upload_wb_weight_patch(u_data, v_data, wh.rank, wh.n_layers, wh.n_embd,
                                                          wh.layer_lo, wh.layer_hi, wh.flags, err,
                                                          protected_rank, basis, angles)) return false;
        if (!parts.empty()) parts += "+";
        parts += "wb_wp_r" + std::to_string(wh.rank);
        basalt::log::info("basalt generate",
                          "WB-Lang v3 native low-rank weight patch loaded from %s (L%d..L%d, rank=%d, flags=%d)",
                          o.wb_weight_patch_file.c_str(), wh.layer_lo, wh.layer_hi, wh.rank, wh.flags);
    }
    if (!o.wb_route_bias_file.empty()) {
        struct WbRbHeader {
            char magic[8];
            int32_t n_layers;
            int32_t n_expert;
            int32_t layer_lo;
            int32_t layer_hi;
            int32_t rank;
            int32_t flags;
        };
        static_assert(sizeof(WbRbHeader) == 32, "WBRB/WBRP header must be 32 bytes");
        std::FILE* rf = basalt::platform::open_file_utf8(o.wb_route_bias_file, "rb");
        if (rf == nullptr) { err = "--wb-route-bias: cannot open " + o.wb_route_bias_file; return false; }
        WbRbHeader rh{};
        const bool is_rb = std::fread(&rh, sizeof(rh), 1, rf) == 1 && std::memcmp(rh.magic, "WBRB0001", 8) == 0;
        const bool affine_rp = std::memcmp(rh.magic, "WBRP0002", 8) == 0 && rh.rank == 2 &&
                               rh.n_expert >= 4 && (rh.flags & 4);
        const bool is_rp = std::memcmp(rh.magic, "WBRP0001", 8) == 0 || affine_rp;
        if (is_rp) rh.flags = (rh.flags & ~64) | (affine_rp ? 64 : 0);
        if ((!is_rb && !is_rp) || (int64_t) rh.n_layers != L || (int64_t) rh.n_expert != g.n_expert ||
            rh.layer_lo < 0 || rh.layer_lo > rh.layer_hi || (int64_t) rh.layer_hi >= L ||
            (is_rp && (rh.rank < 1 || rh.rank > 16))) {
            std::fclose(rf);
            err = o.wb_route_bias_file + ": invalid WBRB0001/WBRP0001 header, rank > 16, or geometry";
            return false;
        }
        const size_t n_floats = (size_t) rh.n_layers * (size_t) rh.n_expert;
        std::vector<float> b_data(n_floats);
        std::vector<float> k_data, w_data;
        bool pok = std::fread(b_data.data(), sizeof(float), n_floats, rf) == n_floats;
        if (pok && is_rp) {
            const size_t n_act = (size_t) (rh.layer_hi - rh.layer_lo + 1);
            const size_t nk = n_act * (size_t) rh.rank * (size_t) N;
            const size_t nw = n_act * (size_t) rh.rank * (size_t) rh.n_expert;
            k_data.resize(nk);
            w_data.resize(nw);
            pok = std::fread(k_data.data(), sizeof(float), nk, rf) == nk &&
                  std::fread(w_data.data(), sizeof(float), nw, rf) == nw;
        }
        pok = pok && (std::fgetc(rf) == EOF);
        std::fclose(rf);
        if (!pok) { err = o.wb_route_bias_file + ": unexpected WBRB0001/WBRP0001 payload size"; return false; }
        if (is_rp) {
            if (!basalt::kernels::cvec_upload_wb_router_patch(b_data, k_data, w_data, rh.n_layers, rh.n_expert,
                                                             (int) N, rh.rank, rh.layer_lo, rh.layer_hi, rh.flags, err))
                return false;
            if (!parts.empty()) parts += "+";
            parts += "wb_rp_r" + std::to_string(rh.rank);
            basalt::log::info("basalt generate",
                              "WB-Lang v3 EDIT_ROUTER input-conditioned patch loaded from %s (L%d..L%d, rank=%d, flags=%d)",
                              o.wb_route_bias_file.c_str(), rh.layer_lo, rh.layer_hi, rh.rank, rh.flags);
        } else {
            if (!basalt::kernels::cvec_upload_wb_route_bias(b_data, rh.n_layers, rh.n_expert,
                                                            rh.layer_lo, rh.layer_hi, err)) return false;
            if (!parts.empty()) parts += "+";
            parts += "wb_rb";
            basalt::log::info("basalt generate",
                              "WB-Lang v3 CONNECT route bias loaded from %s (L%d..L%d, %d experts)",
                              o.wb_route_bias_file.c_str(), rh.layer_lo, rh.layer_hi, rh.n_expert);
        }
    }
#endif
    summary = parts.empty() ? "0" : parts;
    return true;
}

}  // namespace basalt::models::qwen4exp::cli
