// include/basalt/models/qwen4exp/wb_isa_vm.hpp
// Generic, strictly causal C++20 interpreter for `wb_isa_bytecode_v1` and `wb_isa_bytecode_v2`
// multi-step white-box behavioral programs (Paper 1 + Paper 8 Theorem N6 + V12.5 Physics VM).
//
// Backward-compatible with all `wb_isa_bytecode_v1` JSON programs and 5-slot `WBISABK1` banks.
// V2 adds O(1) live geometric/information-theoretic registers (Theorem T1 Peclet coherence,
// Theorem T2 L25 routing entropy & L39 norm contraction, deterministic 4-gram recurrence,
// logit margin EMA, auxiliary sensor group), typed early-prune/tool-escalation opcodes
// (`OP_PRUNE_DOOMED`, `OP_ESCALATE_TOOL`), and up to 32 depth-banded orthogonal bank slots
// (`OP_STEER_SLOT`), strictly clamped to Theorem N3 subcritical stability bound (<= 0.085).
#pragma once

#include "basalt/core/model_file.hpp"
#include "basalt/kernels/f16_bits.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace basalt::models::qwen4exp {

struct WbIsaVm {
    static constexpr int kNumRegs = 20;
    static constexpr int kNumOps = 9;
    static constexpr int kMaxBankSlots = 32;
    static constexpr double kMaxSafeGainN3 = 0.085;

    static constexpr int kGeomSubDims = 64;
    static constexpr int kPecletWin = 32;
    static constexpr int kRepBufLen = 2048;
    static constexpr int kRepHashCap = 4096;
    static constexpr int kRepHitWin = 256;
    static constexpr int kOrbitAnchors = 64;
    static constexpr int kOrbitStride = 16;

    enum RegId : int {
        REG_DOMAIN = 0,
        REG_STAGE = 1,
        REG_VERIFY_CNT = 2,
        REG_RETRY_TIER = 3,
        REG_INTERVENE_STEPS = 4,
        REG_HOLD_STEPS = 5,
        REG_STALL_EMA = 6,
        REG_CLOSE_EMA = 7,
        REG_THINK_CLOSED = 8,
        REG_TOKEN_IDX = 9,
        REG_DOMAIN_LOCKED = 10,
        REG_CONSEC_STALL = 11,
        REG_CONSEC_CLOSE = 12,
        // V2 live physics & recurrence registers
        REG_ROUTE_ENT = 13,
        REG_PECLET = 14,
        REG_NORM_RATIO = 15,
        REG_REP_SCORE = 16,
        REG_MARGIN_EMA = 17,
        REG_AUX_EMA = 18,
        REG_PRUNE_REASON = 19,
    };

    enum OpId : int {
        OP_NOOP = 0,
        OP_VERIFY_HOLD = 1,
        OP_PIVOT_EXPLORE = 2,
        OP_CONVERGE_CLOSE = 3,
        OP_DOMAIN_FORMAT_GUARD = 4,
        OP_ESCALATE_MCP = 5,
        // V2 opcodes
        OP_PRUNE_DOOMED = 6,
        OP_ESCALATE_TOOL = 7,
        OP_STEER_SLOT = 8,
    };

    enum GainLaw : int {
        GAIN_ZERO = 0,
        GAIN_ZERO_FACTUAL_MID = 1,
        GAIN_BOUNDED_HOLD = 2,
        GAIN_PID_T1 = 3,
        GAIN_PID_T2 = 4,
        GAIN_FISHER_GUARD = 5,
        GAIN_ZERO_MCP = 6,
        // V2 adaptive physics gain laws (all strictly <= kMaxSafeGainN3)
        GAIN_GEOM_PECLET_PID = 7,
        GAIN_DEPTH_CASCADE = 8,
        GAIN_CONFIDENCE_ADAPTIVE = 9,
    };

    enum Conj : int { CONJ_AND = 0, CONJ_OR = 1, CONJ_ELSE = 2 };
    enum CmpOp : int { CMP_EQ = 0, CMP_GE = 1, CMP_LT = 2, CMP_IN = 3, CMP_GT = 4, CMP_LE = 5 };
    enum UpdOp : int { UPD_SET = 0, UPD_INC = 1 };
    enum SensorGroup : int {
        GRP_DOM = 0,
        GRP_STALL = 1,
        GRP_CLOSE = 2,
        GRP_AUX = 3,
        GRP_DOM_CODE = 4,
        GRP_DOM_SCI = 5,
    };

    struct SensorDef {
        int sensor_id = 0;
        bool is_moe = false;       // true = moe_expert, false = residual_channel
        int layer = 0;
        int index = 0;
        int group = GRP_DOM;
        double mu = 0.0;
        double sd = 1.0;
        double weight = 1.0;       // weight or polarity
    };

    struct Clause {
        int reg_id = 0;
        int cmp = CMP_EQ;
        double val = 0.0;
        std::vector<double> in_vals;
    };

    struct Update {
        int reg_id = 0;
        int op = UPD_SET;
        double arg = 0.0;
    };

    struct Rule {
        int priority = 0;
        int conj = CONJ_ELSE;
        std::vector<Clause> clauses;
        std::vector<Update> updates;
        int emit_op = OP_NOOP;
        int gain_law = GAIN_ZERO;
        int bank_slot = -1;        // explicit slot override for OP_STEER_SLOT (0..31)
    };

    struct StepOut {
        int active_op = OP_NOOP;
        int active_bank = -1;      // -1 for NOOP/MCP/PRUNE/TOOL, else 0..31 (strictly One-Hot)
        float active_gain = 0.0f;
        bool mcp_escalated = false;
    };

    // Loaded bytecode program metadata & config
    bool loaded = false;
    bool is_v2 = false;
    bool has_multidom = false;
    std::string program_id;
    double dom_threshold = 0.0;
    double dom_lock_margin = 0.25;
    int dom_min_tokens = 24;
    int dom_max_tokens = 256;
    double stall_alpha = 1.0 / 64.0;
    double stall_tau_enter = 0.7;
    double close_alpha = 1.0 / 6.0;
    double close_tau_enter = 1.0;
    double aux_alpha = 1.0 / 16.0;
    double geom_alpha = 1.0 / 8.0;
    double peclet_target = 1.60;
    double hold_gain = 0.035;
    double pid_gamma = 0.5;
    double pid_t1_max = 0.050;
    double pid_t2_max = 0.060;
    double fisher_g_max = 0.050;
    double fisher_m_threshold = 0.60;

    std::array<double, kNumRegs> reg_init{};
    std::vector<SensorDef> sensors;
    std::vector<Rule> rules;

    // Live per-request register file & execution telemetry
    std::array<double, kNumRegs> regs{};
    double dom_cum = 0.0;
    double dom_code_cum = 0.0;
    double dom_sci_cum = 0.0;
    double pid_integral = 0.0;
    int dom_lock_tok = -1;
    int handoff_tok = -1;
    int first_verify_hold_tok = -1;
    int first_tier1_tok = -1;
    int first_tier2_tok = -1;
    int first_commit_tok = -1;
    int multi_op_collisions = 0;
    std::array<int, kNumOps> op_counts{};

    // Live V2 O(1) physics & recurrence state
    double inst_route_ent = 1.8;
    double inst_peclet = 2.0;
    double inst_norm_ratio = 1.0;
    double inst_aux = 0.0;
    double inst_orbit_sim = 0.0;
    double inst_dom_code = 0.0;
    double inst_dom_sci = 0.0;
    double l39_norm_ema = 0.0;
    bool has_prev_l25 = false;
    std::array<float, kGeomSubDims> prev_l25{};
    std::array<std::array<float, kGeomSubDims>, kPecletWin> dh_ring{};
    std::array<double, kPecletWin> dh_sq_ring{};
    std::array<double, kGeomSubDims> dh_sum{};
    double dh_sq_sum = 0.0;
    int dh_head = 0;
    int dh_count = 0;

    // O(1) 1024-token strictly-causal running-mean-centered Poincare residual-orbit recurrence ring
    std::array<double, kGeomSubDims> orbit_accum{};
    int orbit_accum_n = 0;
    std::array<double, kGeomSubDims> orbit_run_mean{};
    int orbit_run_n = 0;
    std::array<std::array<float, kGeomSubDims>, kOrbitAnchors> orbit_anchors{};
    int orbit_anchor_count = 0;
    int orbit_anchor_head = 0;

    // O(1) dual-scale recurrence detector: 4-gram short [4..96] + 6-gram long [16..2048]
    std::array<int32_t, kRepBufLen> tok_ring{};
    std::array<uint64_t, kRepHashCap> rep4_keys{};
    std::array<int32_t, kRepHashCap> rep4_pos{};
    std::array<uint64_t, kRepHashCap> rep6_keys{};
    std::array<int32_t, kRepHashCap> rep6_pos{};
    std::array<uint8_t, kRepHitWin> rep4_hits{};
    std::array<uint8_t, kRepHitWin> rep6_hits{};
    int rep4_hit_sum = 0;
    int rep6_hit_sum = 0;
    int tok_ring_n = 0;

    static int parse_reg_id(const std::string& name) {
        if (name == "R_domain") return REG_DOMAIN;
        if (name == "R_stage") return REG_STAGE;
        if (name == "R_verify_cnt") return REG_VERIFY_CNT;
        if (name == "R_retry_tier") return REG_RETRY_TIER;
        if (name == "R_intervene_steps") return REG_INTERVENE_STEPS;
        if (name == "R_hold_steps") return REG_HOLD_STEPS;
        if (name == "R_stall_ema") return REG_STALL_EMA;
        if (name == "R_close_ema") return REG_CLOSE_EMA;
        if (name == "R_think_closed") return REG_THINK_CLOSED;
        if (name == "R_token_idx") return REG_TOKEN_IDX;
        if (name == "R_domain_locked") return REG_DOMAIN_LOCKED;
        if (name == "R_consec_stall") return REG_CONSEC_STALL;
        if (name == "R_consec_close") return REG_CONSEC_CLOSE;
        if (name == "R_route_ent") return REG_ROUTE_ENT;
        if (name == "R_peclet") return REG_PECLET;
        if (name == "R_norm_ratio") return REG_NORM_RATIO;
        if (name == "R_rep_score") return REG_REP_SCORE;
        if (name == "R_margin_ema") return REG_MARGIN_EMA;
        if (name == "R_aux_ema" || name == "R_orbit_sim") return REG_AUX_EMA;
        if (name == "R_prune_reason") return REG_PRUNE_REASON;
        return -1;
    }

    static int parse_op_id(const std::string& name) {
        if (name == "OP_NOOP") return OP_NOOP;
        if (name == "OP_VERIFY_HOLD") return OP_VERIFY_HOLD;
        if (name == "OP_PIVOT_EXPLORE") return OP_PIVOT_EXPLORE;
        if (name == "OP_CONVERGE_CLOSE") return OP_CONVERGE_CLOSE;
        if (name == "OP_DOMAIN_FORMAT_GUARD") return OP_DOMAIN_FORMAT_GUARD;
        if (name == "OP_ESCALATE_MCP") return OP_ESCALATE_MCP;
        if (name == "OP_PRUNE_DOOMED") return OP_PRUNE_DOOMED;
        if (name == "OP_ESCALATE_TOOL") return OP_ESCALATE_TOOL;
        if (name == "OP_STEER_SLOT") return OP_STEER_SLOT;
        return -1;
    }

    static int parse_gain_law(const std::string& name) {
        if (name == "ZERO") return GAIN_ZERO;
        if (name == "ZERO_FACTUAL_MID") return GAIN_ZERO_FACTUAL_MID;
        if (name == "BOUNDED_HOLD_LLNA") return GAIN_BOUNDED_HOLD;
        if (name == "SUBCRITICAL_PID_T1") return GAIN_PID_T1;
        if (name == "SUBCRITICAL_PID_T2") return GAIN_PID_T2;
        if (name == "FISHER_MARGIN_GUARD") return GAIN_FISHER_GUARD;
        if (name == "ZERO_EMIT_SNAPSHOT") return GAIN_ZERO_MCP;
        if (name == "GEOM_PECLET_PID") return GAIN_GEOM_PECLET_PID;
        if (name == "DEPTH_CASCADE") return GAIN_DEPTH_CASCADE;
        if (name == "CONFIDENCE_ADAPTIVE") return GAIN_CONFIDENCE_ADAPTIVE;
        return -1;
    }

    static int parse_cmp(const std::string& s) {
        if (s == "==") return CMP_EQ;
        if (s == ">=") return CMP_GE;
        if (s == "<") return CMP_LT;
        if (s == "in") return CMP_IN;
        if (s == ">") return CMP_GT;
        if (s == "<=") return CMP_LE;
        return -1;
    }

    void reset() {
        regs = reg_init;
        // Sensible physics initial priors so early rules never false-fire before warmup
        if (reg_init[REG_ROUTE_ENT] == 0.0) regs[REG_ROUTE_ENT] = 1.8;
        if (reg_init[REG_PECLET] == 0.0) regs[REG_PECLET] = 2.0;
        if (reg_init[REG_NORM_RATIO] == 0.0) regs[REG_NORM_RATIO] = 1.0;
        if (reg_init[REG_MARGIN_EMA] == 0.0) regs[REG_MARGIN_EMA] = 1.5;
        dom_cum = 0.0;
        dom_code_cum = 0.0;
        dom_sci_cum = 0.0;
        pid_integral = 0.0;
        dom_lock_tok = -1;
        handoff_tok = -1;
        first_verify_hold_tok = -1;
        first_tier1_tok = -1;
        first_tier2_tok = -1;
        first_commit_tok = -1;
        multi_op_collisions = 0;
        op_counts.fill(0);

        inst_route_ent = 1.8;
        inst_peclet = 2.0;
        inst_norm_ratio = 1.0;
        inst_aux = 0.0;
        inst_orbit_sim = 0.0;
        inst_dom_code = 0.0;
        inst_dom_sci = 0.0;
        l39_norm_ema = 0.0;
        has_prev_l25 = false;
        prev_l25.fill(0.0f);
        for (auto& r : dh_ring) r.fill(0.0f);
        dh_sq_ring.fill(0.0);
        dh_sum.fill(0.0);
        dh_sq_sum = 0.0;
        dh_head = 0;
        dh_count = 0;
        orbit_accum.fill(0.0);
        orbit_accum_n = 0;
        orbit_run_mean.fill(0.0);
        orbit_run_n = 0;
        for (auto& a : orbit_anchors) a.fill(0.0f);
        orbit_anchor_count = 0;
        orbit_anchor_head = 0;
        tok_ring.fill(-1);
        rep4_keys.fill(0ULL);
        rep4_pos.fill(-1);
        rep6_keys.fill(0ULL);
        rep6_pos.fill(-1);
        rep4_hits.fill(0);
        rep6_hits.fill(0);
        rep4_hit_sum = 0;
        rep6_hit_sum = 0;
        tok_ring_n = 0;
    }

    bool load_from_json_text(const std::string& text, std::string& err) {
        loaded = false;
        is_v2 = false;
        has_multidom = false;
        basalt::core::Json root;
        if (!basalt::core::parse_json(text.data(), text.size(), root, err) || !root.is_object()) {
            if (err.empty()) err = "wb_isa_vm: root JSON must be an object";
            return false;
        }
        const auto* schema_j = root.get("schema");
        if (!schema_j || !schema_j->is_string() ||
            (schema_j->s != "wb_isa_bytecode_v1" && schema_j->s != "wb_isa_bytecode_v2")) {
            err = "wb_isa_vm: expected schema wb_isa_bytecode_v1 or wb_isa_bytecode_v2";
            return false;
        }
        is_v2 = (schema_j->s == "wb_isa_bytecode_v2");
        const auto* pid_j = root.get("program_id");
        program_id = (pid_j && pid_j->is_string()) ? pid_j->s : "unnamed";

        const auto* cfg = root.get("config");
        if (!cfg || !cfg->is_object()) {
            err = "wb_isa_vm: missing config object";
            return false;
        }
        auto get_d = [&](const char* k, double defv) -> double {
            const auto* v = cfg->get(k);
            return (v && v->is_number()) ? v->num() : defv;
        };
        auto get_i = [&](const char* k, int defv) -> int {
            const auto* v = cfg->get(k);
            return (v && v->is_number()) ? (int) v->i64() : defv;
        };
        dom_threshold = get_d("dom_threshold", 0.0);
        dom_lock_margin = get_d("dom_lock_margin", 0.25);
        dom_min_tokens = get_i("dom_min_tokens", 24);
        dom_max_tokens = get_i("dom_max_tokens", 256);
        stall_alpha = get_d("stall_alpha", 1.0 / 64.0);
        stall_tau_enter = get_d("stall_tau_enter", 0.7);
        close_alpha = get_d("close_alpha", 1.0 / 6.0);
        close_tau_enter = get_d("close_tau_enter", 1.0);
        aux_alpha = get_d("aux_alpha", 1.0 / 16.0);
        geom_alpha = get_d("geom_alpha", 1.0 / 8.0);
        peclet_target = get_d("peclet_target", 1.60);
        hold_gain = std::min(kMaxSafeGainN3, std::max(0.0, get_d("hold_gain", 0.035)));
        pid_gamma = get_d("pid_gamma", 0.5);
        pid_t1_max = std::min(kMaxSafeGainN3, std::max(0.0, get_d("pid_t1_max", 0.050)));
        pid_t2_max = std::min(kMaxSafeGainN3, std::max(0.0, get_d("pid_t2_max", 0.060)));
        fisher_g_max = std::min(kMaxSafeGainN3, std::max(0.0, get_d("fisher_g_max", 0.050)));
        fisher_m_threshold = get_d("fisher_m_threshold", 0.60);

        reg_init.fill(0.0);
        if (const auto* rarr = root.get("registers"); rarr && rarr->is_array()) {
            for (const auto& rj : rarr->items) {
                if (!rj.is_object()) continue;
                const auto* id_j = rj.get("id");
                const auto* init_j = rj.get("init");
                if (id_j && id_j->is_number()) {
                    const int rid = (int) id_j->i64();
                    if (rid >= 0 && rid < kNumRegs && init_j && init_j->is_number()) {
                        reg_init[(size_t) rid] = init_j->num();
                    }
                }
            }
        }

        sensors.clear();
        const auto* sarr = root.get("sensors");
        if (!sarr || !sarr->is_array() || sarr->items.empty()) {
            err = "wb_isa_vm: missing sensors array";
            return false;
        }
        for (const auto& sj : sarr->items) {
            if (!sj.is_object()) continue;
            SensorDef sd;
            if (const auto* v = sj.get("sensor_id"); v && v->is_number()) sd.sensor_id = (int) v->i64();
            if (const auto* v = sj.get("source_kind"); v && v->is_string()) sd.is_moe = (v->s == "moe_expert");
            if (const auto* v = sj.get("layer"); v && v->is_number()) sd.layer = (int) v->i64();
            if (const auto* v = sj.get("index"); v && v->is_number()) sd.index = (int) v->i64();
            if (const auto* v = sj.get("mu"); v && v->is_number()) sd.mu = v->num();
            if (const auto* v = sj.get("sd"); v && v->is_number()) sd.sd = std::max(1e-6, v->num());
            if (const auto* v = sj.get("weight"); v && v->is_number()) sd.weight = v->num();
            else if (const auto* vp = sj.get("polarity"); vp && vp->is_number()) sd.weight = vp->num();
            std::string sname;
            if (const auto* vn = sj.get("name"); vn && vn->is_string()) sname = vn->s;
            if (const auto* vg = sj.get("group"); vg && vg->is_string()) {
                if (vg->s == "stall") sd.group = GRP_STALL;
                else if (vg->s == "close") sd.group = GRP_CLOSE;
                else if (vg->s == "aux") sd.group = GRP_AUX;
                else if (vg->s == "dom_code") { sd.group = GRP_DOM_CODE; has_multidom = true; }
                else if (vg->s == "dom_sci") { sd.group = GRP_DOM_SCI; has_multidom = true; }
                else sd.group = GRP_DOM;
            } else if (sname.find("STALL") != std::string::npos) {
                sd.group = GRP_STALL;
            } else if (sname.find("CLOSE") != std::string::npos) {
                sd.group = GRP_CLOSE;
            } else {
                sd.group = GRP_DOM;
            }
            sensors.push_back(sd);
        }

        rules.clear();
        const auto* ru_arr = root.get("rules");
        if (!ru_arr || !ru_arr->is_array() || ru_arr->items.empty()) {
            err = "wb_isa_vm: missing rules array";
            return false;
        }
        for (const auto& rj : ru_arr->items) {
            if (!rj.is_object()) continue;
            Rule ru;
            if (const auto* v = rj.get("priority"); v && v->is_number()) ru.priority = (int) v->i64();
            if (const auto* v = rj.get("conjunction"); v && v->is_string()) {
                if (v->s == "AND") ru.conj = CONJ_AND;
                else if (v->s == "OR") ru.conj = CONJ_OR;
                else ru.conj = CONJ_ELSE;
            }
            if (const auto* carr = rj.get("clauses"); carr && carr->is_array()) {
                for (const auto& cj : carr->items) {
                    if (!cj.is_object()) continue;
                    Clause cl;
                    const auto* rn = cj.get("reg");
                    const auto* cm = cj.get("cmp");
                    const auto* vl = cj.get("val");
                    if (!rn || !rn->is_string() || !cm || !cm->is_string() || !vl) {
                        err = "wb_isa_vm: malformed clause";
                        return false;
                    }
                    cl.reg_id = parse_reg_id(rn->s);
                    cl.cmp = parse_cmp(cm->s);
                    if (cl.reg_id < 0 || cl.cmp < 0) {
                        err = "wb_isa_vm: unknown reg or cmp in clause";
                        return false;
                    }
                    if (cl.cmp == CMP_IN && vl->is_array()) {
                        for (const auto& iv : vl->items) {
                            if (iv.is_number()) cl.in_vals.push_back(iv.num());
                        }
                    } else if (vl->is_number()) {
                        cl.val = vl->num();
                    }
                    ru.clauses.push_back(std::move(cl));
                }
            }
            if (const auto* uarr = rj.get("updates"); uarr && uarr->is_array()) {
                for (const auto& uj : uarr->items) {
                    if (!uj.is_object()) continue;
                    Update up;
                    const auto* rn = uj.get("reg");
                    const auto* op = uj.get("op");
                    const auto* ag = uj.get("arg");
                    if (!rn || !rn->is_string() || !op || !op->is_string() || !ag || !ag->is_number()) {
                        err = "wb_isa_vm: malformed update";
                        return false;
                    }
                    up.reg_id = parse_reg_id(rn->s);
                    if (up.reg_id < 0) { err = "wb_isa_vm: unknown reg in update"; return false; }
                    up.op = (op->s == "INC") ? UPD_INC : UPD_SET;
                    up.arg = ag->num();
                    ru.updates.push_back(up);
                }
            }
            const auto* eop = rj.get("emit_op");
            const auto* glw = rj.get("gain_law");
            if (!eop || !eop->is_string() || !glw || !glw->is_string()) {
                err = "wb_isa_vm: rule missing emit_op or gain_law";
                return false;
            }
            ru.emit_op = parse_op_id(eop->s);
            ru.gain_law = parse_gain_law(glw->s);
            if (ru.emit_op < 0 || ru.gain_law < 0) {
                err = "wb_isa_vm: unknown emit_op or gain_law";
                return false;
            }
            if (const auto* bs = rj.get("bank_slot"); bs && bs->is_number()) {
                ru.bank_slot = (int) bs->i64();
            }
            rules.push_back(std::move(ru));
        }
        std::stable_sort(rules.begin(), rules.end(),
                         [](const Rule& a, const Rule& b) { return a.priority < b.priority; });
        loaded = true;
        reset();
        return true;
    }

    bool load_from_file(const std::string& path, std::string& err) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) {
            err = "wb_isa_vm: cannot open bytecode file " + path;
            return false;
        }
        std::ostringstream oss;
        oss << ifs.rdbuf();
        return load_from_json_text(oss.str(), err);
    }

    static bool eval_clause(double reg_val, const Clause& cl) {
        switch (cl.cmp) {
            case CMP_EQ: return std::fabs(reg_val - cl.val) < 1e-9;
            case CMP_GE: return reg_val >= cl.val;
            case CMP_LT: return reg_val < cl.val;
            case CMP_GT: return reg_val > cl.val;
            case CMP_LE: return reg_val <= cl.val;
            case CMP_IN:
                for (double v : cl.in_vals) {
                    if (std::fabs(reg_val - v) < 1e-9) return true;
                }
                return false;
            default: return false;
        }
    }

    // Extract standardized sensors + live V2 O(1) physics sensors (L25 entropy, L25 Peclet, L39 norm contraction)
    void extract_live_sensors(const int32_t* route_ids_row,
                              const uint16_t* route_w_fp16_row,
                              const uint16_t* tap_res_fp16_row,
                              int n_layers, int top_k,
                              const int* tap_layers, int n_tap_layers, int n_embd,
                              double& out_dom, double& out_stall, double& out_close) {
        double dom_acc = 0.0, stall_acc = 0.0, close_acc = 0.0, close_wsum = 0.0;
        double aux_acc = 0.0, dcode_acc = 0.0, dsci_acc = 0.0;
        int dom_cnt = 0, stall_cnt = 0, aux_cnt = 0, dcode_cnt = 0, dsci_cnt = 0;

        for (const SensorDef& s : sensors) {
            double raw = 0.0;
            bool ok = false;
            if (s.is_moe) {
                if (route_ids_row && route_w_fp16_row && s.layer >= 0 && s.layer < n_layers) {
                    const int base = s.layer * top_k;
                    for (int k = 0; k < top_k; ++k) {
                        if (route_ids_row[base + k] == s.index) {
                            raw = (double) basalt::kernels::f32_from_f16(route_w_fp16_row[base + k]);
                            break;
                        }
                    }
                    ok = true;
                }
            } else {
                if (tap_res_fp16_row && s.index >= 0 && s.index < n_embd) {
                    int tap_slot = -1;
                    for (int m = 0; m < n_tap_layers; ++m) {
                        if (tap_layers[m] == s.layer) { tap_slot = m; break; }
                    }
                    if (tap_slot >= 0) {
                        raw = (double) basalt::kernels::f32_from_f16(tap_res_fp16_row[tap_slot * n_embd + s.index]);
                        ok = true;
                    }
                }
            }
            if (!ok) continue;
            const double z = (raw - s.mu) / s.sd;
            if (s.group == GRP_DOM) {
                dom_acc += s.weight * z; ++dom_cnt;
            } else if (s.group == GRP_STALL) {
                stall_acc += s.weight * z; ++stall_cnt;
            } else if (s.group == GRP_CLOSE) {
                close_acc += s.weight * z; close_wsum += std::fabs(s.weight);
            } else if (s.group == GRP_AUX) {
                aux_acc += s.weight * z; ++aux_cnt;
            } else if (s.group == GRP_DOM_CODE) {
                dcode_acc += s.weight * z; ++dcode_cnt;
            } else if (s.group == GRP_DOM_SCI) {
                dsci_acc += s.weight * z; ++dsci_cnt;
            }
        }
        out_dom = (dom_cnt > 0) ? (dom_acc / (double) dom_cnt) : 0.0;
        out_stall = (stall_cnt > 0) ? (stall_acc / (double) stall_cnt) : 0.0;
        out_close = (close_wsum > 1e-6) ? (close_acc / close_wsum) : 0.0;
        inst_aux = (aux_cnt > 0) ? (aux_acc / (double) aux_cnt) : 0.0;
        inst_dom_code = (dcode_cnt > 0) ? (dcode_acc / (double) dcode_cnt) : 0.0;
        inst_dom_sci = (dsci_cnt > 0) ? (dsci_acc / (double) dsci_cnt) : 0.0;

        // V2 O(1) live physics sensors (negligible < 0.3 us/tok)
        if (route_w_fp16_row && n_layers > 0 && top_k > 0) {
            const int l25 = (25 < n_layers) ? 25 : (n_layers / 2);
            const int base = l25 * top_k;
            double wsum = 0.0;
            double ws[16];
            const int kk = std::min(top_k, 16);
            for (int k = 0; k < kk; ++k) {
                ws[k] = std::max(0.0, (double) basalt::kernels::f32_from_f16(route_w_fp16_row[base + k]));
                wsum += ws[k];
            }
            if (wsum > 1e-8) {
                double ent = 0.0;
                for (int k = 0; k < kk; ++k) {
                    const double p = ws[k] / wsum;
                    if (p > 1e-9) ent -= p * std::log(p);
                }
                inst_route_ent = ent;
            }
        }

        if (tap_res_fp16_row && n_tap_layers > 0 && n_embd >= kGeomSubDims) {
            int slot_l25 = -1;
            int slot_l39 = n_tap_layers - 1;
            for (int m = 0; m < n_tap_layers; ++m) {
                if (tap_layers[m] == 25) slot_l25 = m;
                if (tap_layers[m] == n_layers - 1) slot_l39 = m;
            }
            if (slot_l25 < 0) slot_l25 = n_tap_layers / 2;
            const int stride = std::max(1, n_embd / kGeomSubDims);

            // Theorem T1: L25 sliding-window Peclet directional coherence
            const uint16_t* row25 = tap_res_fp16_row + slot_l25 * n_embd;
            std::array<float, kGeomSubDims> cur25{};
            for (int j = 0; j < kGeomSubDims; ++j) {
                cur25[(size_t) j] = basalt::kernels::f32_from_f16(row25[j * stride]);
            }
            if (has_prev_l25) {
                if (dh_count == kPecletWin) {
                    const auto& old_dh = dh_ring[(size_t) dh_head];
                    for (int j = 0; j < kGeomSubDims; ++j) dh_sum[(size_t) j] -= (double) old_dh[(size_t) j];
                    dh_sq_sum = std::max(0.0, dh_sq_sum - dh_sq_ring[(size_t) dh_head]);
                } else {
                    ++dh_count;
                }
                double step_sq = 0.0;
                auto& dst_dh = dh_ring[(size_t) dh_head];
                for (int j = 0; j < kGeomSubDims; ++j) {
                    const float d = cur25[(size_t) j] - prev_l25[(size_t) j];
                    dst_dh[(size_t) j] = d;
                    dh_sum[(size_t) j] += (double) d;
                    step_sq += (double) d * (double) d;
                }
                dh_sq_ring[(size_t) dh_head] = step_sq;
                dh_sq_sum += step_sq;
                dh_head = (dh_head + 1) % kPecletWin;
                if (dh_count >= 4) {
                    double net_sq = 0.0;
                    for (int j = 0; j < kGeomSubDims; ++j) net_sq += dh_sum[(size_t) j] * dh_sum[(size_t) j];
                    inst_peclet = net_sq / (dh_sq_sum + 1e-8);
                }
            }
            prev_l25 = cur25;
            has_prev_l25 = true;

            // O(1) 1024-token strictly-causal running-mean-centered Poincare residual-orbit recurrence sensor
            // Subtracting causal running mean removes static-cone bias (+6.17 AUROC on 1,106-run corpus).
            for (int j = 0; j < kGeomSubDims; ++j) orbit_accum[(size_t) j] += (double) cur25[(size_t) j];
            ++orbit_accum_n;
            if (orbit_accum_n >= kOrbitStride) {
                ++orbit_run_n;
                const double inv_rn = 1.0 / (double) orbit_run_n;
                std::array<double, kGeomSubDims> cvec{};
                double sq_u = 0.0;
                for (int j = 0; j < kGeomSubDims; ++j) {
                    const double m = orbit_accum[(size_t) j] / (double) orbit_accum_n;
                    orbit_run_mean[(size_t) j] += (m - orbit_run_mean[(size_t) j]) * inv_rn;
                    const double c = m - orbit_run_mean[(size_t) j];
                    cvec[(size_t) j] = c;
                    sq_u += c * c;
                }
                std::array<float, kGeomSubDims> unit_v{};
                const double inv_n = (sq_u > 1e-12 && orbit_run_n >= 4) ? (1.0 / std::sqrt(sq_u)) : 0.0;
                for (int j = 0; j < kGeomSubDims; ++j) {
                    unit_v[(size_t) j] = (float) (cvec[(size_t) j] * inv_n);
                }
                // Compare against historical centered anchors at least 4 strides (64 tokens) earlier
                double best_cos = 0.0;
                if (orbit_anchor_count > 4 && orbit_run_n >= 8) {
                    const int n_cmp = orbit_anchor_count - 4;
                    for (int k = 0; k < n_cmp; ++k) {
                        const int idx = (orbit_anchor_head - 5 - k + kOrbitAnchors * 2) % kOrbitAnchors;
                        const auto& anc = orbit_anchors[(size_t) idx];
                        double dot = 0.0;
                        for (int j = 0; j < kGeomSubDims; ++j) dot += (double) unit_v[(size_t) j] * (double) anc[(size_t) j];
                        if (dot > best_cos) best_cos = dot;
                    }
                }
                // Block-level EMA across 8 blocks (128 tokens) so per-token updates never collapse to single-block spikes
                inst_orbit_sim = (orbit_anchor_count <= 8)
                                     ? best_cos
                                     : (0.875 * inst_orbit_sim + 0.125 * best_cos);
                orbit_anchors[(size_t) orbit_anchor_head] = unit_v;
                orbit_anchor_head = (orbit_anchor_head + 1) % kOrbitAnchors;
                if (orbit_anchor_count < kOrbitAnchors) ++orbit_anchor_count;
                orbit_accum.fill(0.0);
                orbit_accum_n = 0;
            }
            if (aux_cnt == 0) {
                inst_aux = inst_orbit_sim;
            }

            // Theorem T2: L39 residual norm contraction ratio
            const uint16_t* row39 = tap_res_fp16_row + slot_l39 * n_embd;
            double sq39 = 0.0;
            for (int j = 0; j < kGeomSubDims; ++j) {
                const double v = (double) basalt::kernels::f32_from_f16(row39[j * stride]);
                sq39 += v * v;
            }
            const double n39 = std::sqrt(sq39);
            if (l39_norm_ema <= 1e-6) {
                l39_norm_ema = std::max(n39, 1e-3);
                inst_norm_ratio = 1.0;
            } else {
                inst_norm_ratio = n39 / l39_norm_ema;
                l39_norm_ema = (63.0 / 64.0) * l39_norm_ema + (1.0 / 64.0) * n39;
            }
        }
    }

    static bool probe_and_update_hash(std::array<uint64_t, kRepHashCap>& keys,
                                      std::array<int32_t, kRepHashCap>& positions,
                                      uint64_t h, int cur_pos, int min_lag, int max_lag) {
        if (h == 0ULL) h = 1ULL;
        const size_t mask = (size_t) (kRepHashCap - 1);
        size_t slot = (size_t) (h ^ (h >> 33)) & mask;
        size_t evict_slot = slot;
        int32_t oldest_pos = cur_pos;
        for (int p = 0; p < 8; ++p) {
            const size_t idx = (slot + (size_t) p) & mask;
            if (keys[idx] == h) {
                const int lag = cur_pos - positions[idx];
                positions[idx] = cur_pos;
                return (lag >= min_lag && lag <= max_lag);
            }
            if (keys[idx] == 0ULL) {
                keys[idx] = h;
                positions[idx] = cur_pos;
                return false;
            }
            if (positions[idx] < oldest_pos) {
                oldest_pos = positions[idx];
                evict_slot = idx;
            }
        }
        keys[evict_slot] = h;
        positions[evict_slot] = cur_pos;
        return false;
    }

    double update_rep_score(int32_t token_id) {
        const int cur = tok_ring_n;
        tok_ring[(size_t) (cur % kRepBufLen)] = token_id;
        ++tok_ring_n;

        uint8_t h4_dup = 0;
        if (cur >= 3) {
            const uint64_t a = (uint64_t) (uint32_t) tok_ring[(size_t) ((cur - 3) % kRepBufLen)];
            const uint64_t b = (uint64_t) (uint32_t) tok_ring[(size_t) ((cur - 2) % kRepBufLen)];
            const uint64_t c = (uint64_t) (uint32_t) tok_ring[(size_t) ((cur - 1) % kRepBufLen)];
            const uint64_t d = (uint64_t) (uint32_t) token_id;
            const uint64_t h4 = (a * 1315423911ULL) ^ (b * 2654435761ULL) ^ (c * 2246822519ULL) ^ (d * 3266489917ULL) ^ 0x9e3779b97f4a7c15ULL;
            h4_dup = probe_and_update_hash(rep4_keys, rep4_pos, h4, cur, 4, 96) ? 1 : 0;
        }

        uint8_t h6_dup = 0;
        if (cur >= 5) {
            uint64_t h6 = 0xcbf29ce484222325ULL;
            for (int k = 5; k >= 0; --k) {
                const uint64_t tk = (uint64_t) (uint32_t) tok_ring[(size_t) ((cur - k) % kRepBufLen)];
                h6 ^= tk + 0x9e3779b97f4a7c15ULL + (h6 << 6) + (h6 >> 2);
                h6 *= 0x100000001b3ULL;
            }
            h6_dup = probe_and_update_hash(rep6_keys, rep6_pos, h6, cur, 16, kRepBufLen) ? 1 : 0;
        }

        const size_t widx = (size_t) (cur % kRepHitWin);
        rep4_hit_sum += (int) h4_dup - (int) rep4_hits[widx];
        rep4_hits[widx] = h4_dup;
        rep6_hit_sum += (int) h6_dup - (int) rep6_hits[widx];
        rep6_hits[widx] = h6_dup;

        if (tok_ring_n < kRepHitWin) return 0.0;
        const double s4 = (double) rep4_hit_sum / (double) kRepHitWin;
        const double s6 = (double) rep6_hit_sum / (double) kRepHitWin;
        return std::max(s4, s6);
    }

    // Execute one strictly causal VM step at token index `t`.
    StepOut step_token(int t, int32_t token_id, int32_t think_close_id,
                       double dom_inst, double stall_inst, double close_inst,
                       float live_margin) {
        StepOut out{};
        if (!loaded) return out;

        regs[REG_TOKEN_IDX] = (double) t;

        if ((int) regs[REG_DOMAIN_LOCKED] == 0) {
            dom_cum += dom_inst;
            dom_code_cum += inst_dom_code;
            dom_sci_cum += inst_dom_sci;
            if (t < dom_max_tokens) {
                const double denom = (double) (t + 1);
                const double mean_d = dom_cum / denom;
                if (has_multidom) {
                    const double mc = dom_code_cum / denom;
                    const double ms = dom_sci_cum / denom;
                    double best_v = mean_d;
                    int best_cls = 1;
                    if (mc > best_v) { best_v = mc; best_cls = 2; }
                    if (ms > best_v) { best_v = ms; best_cls = 3; }
                    if ((t + 1 >= dom_min_tokens && best_v >= dom_lock_margin) || (t + 1 == dom_max_tokens)) {
                        regs[REG_DOMAIN] = (best_v >= dom_threshold) ? (double) best_cls : 4.0;
                        regs[REG_DOMAIN_LOCKED] = 1.0;
                        dom_lock_tok = t;
                    }
                } else {
                    if ((t + 1 >= dom_min_tokens && std::fabs(mean_d - dom_threshold) >= dom_lock_margin) ||
                        (t + 1 == dom_max_tokens)) {
                        regs[REG_DOMAIN] = (mean_d >= dom_threshold) ? 1.0 : 2.0;
                        regs[REG_DOMAIN_LOCKED] = 1.0;
                        dom_lock_tok = t;
                    }
                }
            }
        }

        const double stall_ema = (1.0 - stall_alpha) * regs[REG_STALL_EMA] + stall_alpha * stall_inst;
        regs[REG_STALL_EMA] = stall_ema;
        regs[REG_CONSEC_STALL] = (stall_ema >= stall_tau_enter) ? (regs[REG_CONSEC_STALL] + 1.0) : 0.0;

        const double close_ema = (1.0 - close_alpha) * regs[REG_CLOSE_EMA] + close_alpha * close_inst;
        regs[REG_CLOSE_EMA] = close_ema;
        regs[REG_CONSEC_CLOSE] = (close_ema >= close_tau_enter) ? (regs[REG_CONSEC_CLOSE] + 1.0) : 0.0;

        // V2 physics & recurrence register updates
        regs[REG_ROUTE_ENT] = (1.0 - geom_alpha) * regs[REG_ROUTE_ENT] + geom_alpha * inst_route_ent;
        regs[REG_PECLET] = (1.0 - geom_alpha) * regs[REG_PECLET] + geom_alpha * inst_peclet;
        regs[REG_NORM_RATIO] = (1.0 - geom_alpha) * regs[REG_NORM_RATIO] + geom_alpha * inst_norm_ratio;
        regs[REG_REP_SCORE] = update_rep_score(token_id);
        if (live_margin > 0.0f && std::isfinite(live_margin)) {
            regs[REG_MARGIN_EMA] = (1.0 - aux_alpha) * regs[REG_MARGIN_EMA] + aux_alpha * (double) live_margin;
        }
        regs[REG_AUX_EMA] = (1.0 - aux_alpha) * regs[REG_AUX_EMA] + aux_alpha * inst_aux;

        if (think_close_id > 0 && token_id == think_close_id) {
            regs[REG_THINK_CLOSED] = 1.0;
        }

        int active_op = OP_NOOP;
        int matched_gain_law = GAIN_ZERO;
        int matched_bank_slot = -1;

        for (const Rule& ru : rules) {
            bool matched = false;
            if (ru.conj == CONJ_ELSE) {
                matched = true;
            } else if (ru.conj == CONJ_AND) {
                matched = true;
                for (const Clause& cl : ru.clauses) {
                    if (!eval_clause(regs[(size_t) cl.reg_id], cl)) { matched = false; break; }
                }
            } else {
                matched = false;
                for (const Clause& cl : ru.clauses) {
                    if (eval_clause(regs[(size_t) cl.reg_id], cl)) { matched = true; break; }
                }
            }
            if (matched) {
                for (const Update& up : ru.updates) {
                    if (up.op == UPD_SET) regs[(size_t) up.reg_id] = up.arg;
                    else regs[(size_t) up.reg_id] += up.arg;
                }
                active_op = ru.emit_op;
                matched_gain_law = ru.gain_law;
                matched_bank_slot = ru.bank_slot;
                break;
            }
        }

        double active_gain = 0.0;
        switch (matched_gain_law) {
            case GAIN_ZERO:
            case GAIN_ZERO_FACTUAL_MID:
                active_gain = 0.0;
                if (active_op == OP_NOOP && (int) regs[REG_RETRY_TIER] == 0) pid_integral *= pid_gamma;
                break;
            case GAIN_BOUNDED_HOLD:
            case GAIN_DEPTH_CASCADE:
                active_gain = std::min(kMaxSafeGainN3, hold_gain);
                break;
            case GAIN_PID_T1: {
                const double err = std::clamp(stall_ema - stall_tau_enter + 0.5, 0.0, 1.0);
                pid_integral = pid_gamma * pid_integral + err;
                active_gain = std::min({kMaxSafeGainN3, pid_t1_max, 0.025 * err + 0.012 * pid_integral});
                break;
            }
            case GAIN_PID_T2: {
                const double err = std::clamp(stall_ema - stall_tau_enter + 0.5, 0.0, 1.0);
                pid_integral = pid_gamma * pid_integral + err;
                active_gain = std::min({kMaxSafeGainN3, pid_t2_max, 0.030 * err + 0.015 * pid_integral});
                break;
            }
            case GAIN_GEOM_PECLET_PID: {
                const double deficit = std::clamp((peclet_target - regs[REG_PECLET]) / std::max(peclet_target, 0.2), 0.0, 1.0);
                pid_integral = pid_gamma * pid_integral + deficit;
                active_gain = std::min({kMaxSafeGainN3, pid_t2_max, 0.028 * deficit + 0.014 * pid_integral});
                break;
            }
            case GAIN_CONFIDENCE_ADAPTIVE: {
                const double m = regs[REG_MARGIN_EMA];
                const double unc = std::clamp((2.0 - m) / 1.6, 0.0, 1.0);
                active_gain = std::min({kMaxSafeGainN3, pid_t1_max, pid_t1_max * unc});
                break;
            }
            case GAIN_FISHER_GUARD: {
                pid_integral = 0.0;
                const double m = (live_margin > 0.0f && std::isfinite(live_margin))
                                     ? (double) live_margin
                                     : ((int) regs[REG_THINK_CLOSED] == 1 ? 0.60 : 0.45);
                active_gain = (m >= fisher_m_threshold)
                                  ? fisher_g_max
                                  : (fisher_g_max * std::max(0.0, m) / std::max(fisher_m_threshold, 1e-6));
                active_gain = std::min(kMaxSafeGainN3, active_gain);
                break;
            }
            case GAIN_ZERO_MCP:
            default:
                pid_integral = 0.0;
                active_gain = 0.0;
                break;
        }

        // Strict One-Hot actuator bank routing (at most 1 orthogonal slot active per token)
        int bank = -1;
        bool escalated = false;
        if (active_op == OP_VERIFY_HOLD) {
            bank = (matched_bank_slot >= 0 && matched_bank_slot < kMaxBankSlots) ? matched_bank_slot : 0;
            if (first_verify_hold_tok < 0) first_verify_hold_tok = t;
        } else if (active_op == OP_PIVOT_EXPLORE) {
            bank = (matched_bank_slot >= 0 && matched_bank_slot < kMaxBankSlots) ? matched_bank_slot : 1;
            if (first_tier1_tok < 0) first_tier1_tok = t;
        } else if (active_op == OP_CONVERGE_CLOSE) {
            bank = (matched_bank_slot >= 0 && matched_bank_slot < kMaxBankSlots) ? matched_bank_slot : 2;
            if (first_tier2_tok < 0) first_tier2_tok = t;
        } else if (active_op == OP_DOMAIN_FORMAT_GUARD) {
            if (matched_bank_slot >= 0 && matched_bank_slot < kMaxBankSlots) {
                bank = matched_bank_slot;
            } else {
                bank = ((int) regs[REG_DOMAIN] == 1) ? 3 : 4;
            }
            if (first_commit_tok < 0) first_commit_tok = t;
        } else if (active_op == OP_STEER_SLOT) {
            bank = (matched_bank_slot >= 0 && matched_bank_slot < kMaxBankSlots) ? matched_bank_slot : -1;
            if (bank < 0) active_gain = 0.0;
        } else if (active_op == OP_ESCALATE_MCP || active_op == OP_PRUNE_DOOMED || active_op == OP_ESCALATE_TOOL) {
            bank = -1;
            active_gain = 0.0;
            escalated = true;
            if (handoff_tok < 0) handoff_tok = t;
        }
        if ((active_op == OP_NOOP || escalated) && active_gain != 0.0) {
            ++multi_op_collisions;
            active_gain = 0.0;
        }
        if (active_op >= 0 && active_op < kNumOps) ++op_counts[(size_t) active_op];

        out.active_op = active_op;
        out.active_bank = bank;
        out.active_gain = (float) active_gain;
        out.mcp_escalated = escalated;
        return out;
    }

    std::string format_summary(double vm_us_total) const {
        char buf[640];
        if (is_v2) {
            std::snprintf(
                buf, sizeof(buf),
                "W %s %d %d %d %d %d %d,%d,%d,%d,%d,%d %d %.2f v2=%d,%d,%d|%d|%.3f|%.3f|%.3f|%.3f|%.3f|%.3f",
                program_id.c_str(),
                (int) regs[REG_DOMAIN],
                (int) regs[REG_VERIFY_CNT],
                (int) regs[REG_RETRY_TIER],
                (int) regs[REG_INTERVENE_STEPS],
                handoff_tok,
                op_counts[0], op_counts[1], op_counts[2], op_counts[3], op_counts[4], op_counts[5],
                multi_op_collisions,
                vm_us_total,
                op_counts[6], op_counts[7], op_counts[8],
                (int) regs[REG_PRUNE_REASON],
                regs[REG_ROUTE_ENT],
                regs[REG_PECLET],
                regs[REG_NORM_RATIO],
                regs[REG_REP_SCORE],
                regs[REG_MARGIN_EMA],
                regs[REG_AUX_EMA]);
        } else {
            std::snprintf(
                buf, sizeof(buf),
                "W %s %d %d %d %d %d %d,%d,%d,%d,%d,%d %d %.2f",
                program_id.c_str(),
                (int) regs[REG_DOMAIN],
                (int) regs[REG_VERIFY_CNT],
                (int) regs[REG_RETRY_TIER],
                (int) regs[REG_INTERVENE_STEPS],
                handoff_tok,
                op_counts[0], op_counts[1], op_counts[2], op_counts[3], op_counts[4], op_counts[5],
                multi_op_collisions,
                vm_us_total);
        }
        return std::string(buf);
    }
};

}  // namespace basalt::models::qwen4exp
