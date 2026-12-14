// src/program/serve/decode_loop.hpp - the window loop of a request, one instance per model backend.
//
// `B` is the model's request class: every call on it is inline, so a window pays no indirect call.  `B::kSpeculates`
// adds drafted windows, prompt lookup and pipelined windows; without it every window holds one token.
#pragma once

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include "request.hpp"
#include "logprobs.hpp"
#include "basalt/models/qwen4exp/kernels/cvec.hpp"
#include "reply_rows.hpp"
#include "basalt/core/trace.hpp"
#include "basalt/core/window_clock.hpp"
#include "basalt/models/qwen4exp/decode/fluid_q8.hpp"
#include "basalt/models/qwen4exp/wb_isa_vm.hpp"

namespace basalt::program::serve {

template <class B>
Flow Request::decode_loop(B& b) {
    constexpr bool kSpec = B::kSpeculates;
    if (const Flow flow = b.decode_begin(); flow != Flow::proceed) return flow;
    p = fold_p0;
    x = (int32_t) ids[(size_t) fold_p0];
    b.seed_tiers();
    first_window = true;
    produced_n = 0;
    draft_offered = 0;
    draft_accepted = 0;
    windows = 0;
    const int64_t row_cap = ppl != nullptr ? std::max<int64_t>(b.max_window(), b.max_verify_window()) : (int64_t) b.max_window();
    const size_t win_cap = (size_t) std::max<int64_t>(row_cap, n - fold_p0);
    window = std::vector<int32_t>(win_cap);
    outv = std::vector<int32_t>(win_cap);
    const int64_t fb_ctx_room = std::max<int64_t>((int64_t) max_new, (int64_t) runtime_.o.max_context - 8 - n);
    const int64_t fb_soft_max = (int64_t) max_new;
    const int64_t fb_hard_max = (ppl == nullptr && req_fluid_hard_max > max_new)
                                    ? std::min<int64_t>((int64_t) req_fluid_hard_max, fb_ctx_room)
                                    : fb_soft_max;
    const bool fb_on = (fb_hard_max > fb_soft_max);
    const int64_t fb_ext_step = std::max<int64_t>(256, (int64_t) req_fluid_ext_step);
    const int64_t fb_ans_reserve = std::max<int64_t>(0, (int64_t) req_fluid_ans_reserve);
    int fb_extensions = 0;
    int64_t fb_ans_ext = 0;
    bool fb_seen_close = false;
    consumed.reserve((size_t) (n + fb_hard_max + row_cap));
    for (int64_t i = 0; i < fold_p0; ++i) consumed.push_back((int32_t) ids[(size_t) i]);
    finish = "length";
    b.decode_state_begin();
    d0 = Clock::now();
    b.decode_stats_begin();
    if (cancelled) finish = "cancel";

    const std::vector<int64_t>& eos_ids = runtime_.o.eos_ids;
    std::vector<float> lp_rows;             // logprobs=K: the picks' rows (row_logprobs)
    std::vector<std::string> lp_fields;     // and each pick's P line fields, sent ahead of its T line
    // the decode gap warnings (decode_gaps.hpp): the window record, and this slot's baselines it is judged against
    Clock::time_point prev_emit{};
    double idle0 = runtime_.gap_idle_ms;
    bool armed = false;
    basalt::core::WindowParts wp0{}, wp1{};
    WindowRecord rec;
    const bool dyn_cvec = b.has_cvec() && req_cvec != 0 && (req_cvec_phase > 0 || req_cvec_margin > 0.0f);
    const bool think_ctrl_on = req_think_ctrl > 0 && b.has_think_ctrl() && req_think_close > 0 && ppl == nullptr;
    const bool track_think = (req_cvec_phase > 0 || think_ctrl_on) && req_think_close > 0;
    bool in_think = track_think;
    bool in_code = false;
    float g1_env = 1.0f;
    float live_cvec_gain = dyn_cvec ? (in_think ? 0.0f : 1.0f) : (want_cvec ? 1.0f : 0.0f);
    if (dyn_cvec) b.set_cvec_gain_live(live_cvec_gain);
    float live_think_gain = 0.0f;
    if (b.has_think_ctrl()) b.set_think_gain_live(0.0f);
    // V12-NeuroGate closed-loop white-box PID state (L25 pre-steer tap + Paper 1 ring buffer + Regime I suffix surge)
    std::vector<std::vector<float>> tc_ring;
    std::vector<float> tc_cur_h;
    int tc_toks_since_probe = 0;
    bool tc_has_ema = false;
    float tc_p_ema = -0.20f;
    float tc_integ = 0.0f;
    float tc_prev_err = 0.0f;
    float tc_next_gain2 = 0.0f;
    float tc_max_p_ema = -1.0f;
    float tc_max_rho = -1.0f;
    float tc_max_gain2 = 0.0f;
    int tc_active_steps = 0;
    int tc_sfx_streak = 0;
    int tc_sfx_hits = 0;
    const bool fluid_on = (req_fluid_topm > 0 && ppl == nullptr);
    struct FluidQ8ScopeGuard {
        bool active = false;
        ~FluidQ8ScopeGuard() {
            if (active) basalt::core::fluid_q8_manager().clear_request();
        }
    } fluid_guard{fluid_on};
    int fluid_hold = 0;
    if (fluid_on) {
        basalt::core::fluid_q8_manager().reset_request(req_fluid_topm, req_fluid_mask, req_fluid_margin_tau <= 0.0f);
    }
    const bool fast_lp = req_lp_fast > 0 && req_logprobs >= 0 && ppl == nullptr;
    if (fast_lp) b.set_fast_lp(std::max(1, req_logprobs));
    const bool lp_summ = req_lp_summary > 0 && req_logprobs >= 2 && ppl == nullptr;
    std::vector<float> summ_all_m, summ_ans_m, summ_ans_e;
    if (lp_summ) { summ_all_m.reserve(1024); summ_ans_m.reserve(512); summ_ans_e.reserve(512); }
    bool summ_seen_close = (req_think_close <= 0);
    std::vector<int32_t> cg_hist;
    if (req_cycle_guard > 0) cg_hist.reserve(256);
    int cg_cooldown = 0;
    int64_t cg_breaks = 0;
    if (b.has_wb_bank()) b.set_wb_bank_live(-1, 0.0f);
    struct WbBankScopeGuard {
        B& b;
        bool has_bank = false;
        ~WbBankScopeGuard() {
            if (has_bank) b.set_wb_bank_live(-1, 0.0f);
        }
    } wb_bank_guard{b, b.has_wb_bank()};
    const bool wb_isa_on = !req_wb_isa.empty();
    basalt::models::qwen4exp::WbIsaVm wb_vm;
    int wb_tok_idx = 0;
    const bool p0_trace = wb_isa_on && std::getenv("BASALT_P0_TRACE");
    int p0_effective_bank = -1;
    float p0_effective_gain = 0.0f;
    const bool p0_latch = p0_trace && std::getenv("BASALT_P0_LATCH_PROBE");
    const bool p0_replay = p0_trace && std::getenv("BASALT_P0_REPLAY");
    std::vector<std::pair<int,float>> p0_schedule;
    if (p0_replay) {
        p0_schedule.assign((size_t) max_new + 1, {-1, 0.0f});
        std::FILE* fp = std::fopen("p0_schedule.txt", "r");
        if (fp == nullptr) {
            std::printf("ERR missing P0 schedule\n");
            return Flow::next;
        }
        int step, slot, previous = -1, nread;
        float gain;
        while ((nread = std::fscanf(fp, "%d %d %f", &step, &slot, &gain)) == 3) {
            if (step <= previous || step > max_new || slot < 0 || slot >= 5 || !std::isfinite(gain)) break;
            p0_schedule[(size_t) step] = {slot, gain};
            previous = step;
        }
        std::fclose(fp);
        if (nread != EOF) {
            std::printf("ERR invalid P0 replay schedule\n");
            return Flow::next;
        }
    }
    int wb_next_bank = -1;
    float wb_next_gain = 0.0f;
    double wb_vm_us = 0.0;
    if (wb_isa_on) {
        if (!b.has_trace_sandbox() || !b.has_wb_bank() || ppl != nullptr) {
            std::printf("ERR wb_isa: requires --wb-isa-bank and ppl=off\n");
            std::fflush(stdout);
            return Flow::next;
        }
        std::string wb_err;
        if (!wb_vm.load_from_file(req_wb_isa, wb_err)) {
            std::printf("ERR wb_isa: %s\n", wb_err.c_str());
            std::fflush(stdout);
            return Flow::next;
        }
    }
    const bool want_trace_tap = !req_trace_out.empty() && b.has_trace_sandbox() && ppl == nullptr;
    const basalt::model::ModelSession::TraceMeta trace_meta =
        ((want_trace_tap || wb_isa_on) && b.has_trace_sandbox()) ? b.trace_sandbox_meta()
                                                                 : basalt::model::ModelSession::TraceMeta{};
    const bool tap_meta_ok = trace_meta.n_layers > 0 && trace_meta.top_k > 0 &&
                             trace_meta.n_tap_layers > 0 && trace_meta.n_embd > 0;
    const bool trace_on = want_trace_tap && tap_meta_ok;
#if BASALT_RESEARCH_PROBES
    const bool trace_moe_on = trace_on && b.has_trace_moe_input();
#else
    const bool trace_moe_on = false;
#endif
    const bool run_wb_isa = wb_isa_on && tap_meta_ok;
    const int trace_stride = std::max(1, req_trace_stride);
    int64_t trace_tok_seq = 0;
    std::vector<int32_t> trace_token_ids, trace_route_ids, trace_win_ids;
    std::vector<uint16_t> trace_route_w_fp16, trace_tap_res_fp16, trace_win_w, trace_win_res;
    std::vector<uint16_t> trace_moe_in_fp16, trace_win_moe;
    while (!cancelled && produced_n < max_new && !batch_first) {   // (a batch slot's first token comes from the batch window)
        rec = WindowRecord{};   // this window's record, filled at its end
        int T = 1;
        if constexpr (kSpec) T = b.draft_window();
        if (first_window) T = (int) (n - fold_p0);
        const int e0 = first_window ? T - 1 : 0;   // rows before it are prompt tokens: forced, not emitted
        if (ppl != nullptr) {
            if (p >= ppl->end()) break;
            T = (int) std::min<int64_t>(req_ppl_t, ppl->end() - p);
        }
        bool from_sfx = false;
        int sfx_match = 0;
        if constexpr (kSpec) b.lookup_window(T, from_sfx, sfx_match);
        const bool timed_round = !first_window;
        const bool first_win = first_window;   // the gap warning's exclusion: the first window of this request (it is cleared below)
        const Clock::time_point round0 = Clock::now();
        if (p + T > runtime_.o.max_context) break;
        window[0] = x;
        if constexpr (kSpec) b.fill_drafts(T, from_sfx);
        bool from_grammar = false;
        int n_neural = from_sfx ? 0 : (T - 1);
        if constexpr (kSpec) {
            if (gguard != nullptr && gguard->on() && !first_window && ppl == nullptr && !b.window_held() &&
                !(b.is_tree_draft() && !from_sfx)) {
                const int most = (int) std::min<int64_t>({(int64_t) b.max_window(), b.most_rows(), runtime_.o.max_context - p});
                if (most >= 2) {
                    const int n_in = T - 1;
                    const int cap = (int) std::min<int64_t>((int64_t) (most - 1), std::max<int64_t>(0, max_new - produced_n - 1));
                    const bool allow_extend = from_sfx || req_sp.greedy || req_temperature <= 0.0f;
                    const int max_extend_kept = allow_extend ? b.grammar_extend_limit(n_in, from_sfx, sfx_match) : 0;
                    const auto gr = gguard->refine_drafts(window.data() + 1, n_in, cap, b.can_grammar_draft(),
                                                          allow_extend, true, max_extend_kept);
                    if (gr.pruned || gr.added) {
                        T = gr.n + 1;
                        from_grammar = true;
                        if (!from_sfx) n_neural = gr.kept;
                        b.note_grammar_draft(gr.pruned, gr.added);
                    }
                }
            }
        }
        if (e0 > 0)
            for (int i = 1; i < T; ++i) window[(size_t) i] = (int32_t) ids[(size_t) (p + i)];
        if (ppl != nullptr)
            for (int i = 0; i < T; ++i) window[(size_t) i] = ppl->token(p + i);
        int TB = 0;
        const Clock::time_point kv0 = Clock::now();
        const int room_verdict = b.before_window(T, p);   // 0 go on, 1 the reply ends here (kv_stop), 2 failed
        const double kv_ms = std::chrono::duration<double, std::milli>(Clock::now() - kv0).count();
        if (room_verdict == 1) break;
        if (room_verdict == 2) { std::printf("ERR %s\n", runtime_.err.c_str()); return Flow::error; }
        if (hist_n > 0) {
            // the tails the penalties count over, one per row: the tokens the state has consumed, the fed-back
            // head `x` (it joins `consumed` only after this window commits), then the drafts before that row -
            // what plain decode would have counted there
            basalt::kernels::penalty_rows(consumed.data(), (int64_t) consumed.size(), window.data(), T,
                                          hist_n, b.history_stage());
            b.upload_history(T);
        }
        b.mark_before_run();
        runtime_.stats_lookups_begin();
        typename B::TierStep tier(b);
        tier.before_window(T, e0, from_sfx || from_grammar);
        const Clock::time_point tw0 = Clock::now();
        const bool have_parts = b.window_parts(wp0);
        bool ran;
        {
            const basalt::core::window_clock::Owner owner;   // this thread owns the window: its timers fill the parts
            {
                const basalt::core::trace::Scope ts(basalt::core::trace::Site::decode_window, &rec.window_ms);
                ran = b.run_window(T, e0, TB);
            }
            if (have_parts) b.window_parts(wp1);   // while the window is still owned: the parts are this thread's own
        }
        const bool paired = TB > 0;
        bool held_run = false;
        if constexpr (kSpec) held_run = b.take_held(T);
        if (!ran || b.window_failed()) {
            std::printf("ERR %s\n", b.window_error());
            return b.window_refused() ? Flow::next : Flow::error;   // refused: the session holds what it held, the engine serves on
        }
        int a = 0;
        if (e0 > 0) {
            for (int i = 0; i < e0; ++i) outv[(size_t) i] = window[(size_t) i + 1];
            a = T - 1;
            if constexpr (kSpec) b.relax_note_forced(a);
        } else if constexpr (kSpec) {
            a = b.accept_drafts(T);
        }
        int emit_a = a;   // last row whose pick is emitted (< e0 if grammar hits a dead end on row e0)
        if (gguard != nullptr && gguard->on() && ppl == nullptr) {
            bool cont_ok = false;
            if constexpr (kSpec) cont_ok = e0 == 0 && b.can_continue_after_redraw(req_sp.greedy || req_temperature <= 0.0f);
            int scan_from = e0;
            bool first_scan = true;
            while (scan_from <= a) {
                // Only scan picks this window would actually emit (stopping at max_new or the first EOS).
                const ReplyRows pre = reply_rows(outv.data(), e0, a, produced_n, max_new, eos_ids, false);
                const int scan_rows = e0 + pre.emit;
                if (scan_from >= scan_rows) break;
                const int miss = gguard->scan(outv.data(), scan_rows, scan_from, first_scan);
                first_scan = false;
                if (miss < 0) break;
                int32_t gtok = 0;
                const basalt::program::grammar::Redraw verdict = gguard->redraw(
                    req_bias,
                    [&](const std::vector<float>& bias, int32_t& t) { return b.resample_row(miss, p, bias, t, runtime_.err); },
                    [&](std::vector<float>& lg) {
                        lg.resize((size_t) runtime_.n_vocab);
                        return b.copy_logits(miss, lg.data());
                    },
                    gtok);
                if (verdict == basalt::program::grammar::Redraw::failed) {
                    std::printf("ERR %s\n", runtime_.err.empty() ? "the masked draw failed" : runtime_.err.c_str());
                    return Flow::error;
                }
                if (verdict == basalt::program::grammar::Redraw::dead) {
                    grammar_dead = true;
                    emit_a = miss - 1;
                    a = std::max(e0, miss - 1);
                    break;
                }
                outv[(size_t) miss] = gtok;
                emit_a = a = miss;
                ++grammar_resamples;
                const ReplyRows cur_rr = reply_rows(outv.data(), e0, miss, produced_n, max_new, eos_ids, false);
                if (!cont_ok || miss + 1 >= T || window[(size_t) miss + 1] != gtok || cur_rr.ends ||
                    produced_n + cur_rr.emit >= max_new)
                    break;
                a = miss + 1;
                while (a < T - 1 && window[(size_t) a + 1] == outv[(size_t) a]) ++a;
                emit_a = a;
                scan_from = miss + 1;
            }
        }
        if (req_cycle_guard > 0 && ppl == nullptr && emit_a >= e0 && !grammar_dead) {
            const int32_t tail_tok = outv[(size_t) emit_a];
            const bool protected_tok =
                (req_think_close > 0 && tail_tok == req_think_close) ||
                std::find(eos_ids.begin(), eos_ids.end(), (int64_t) tail_tok) != eos_ids.end();
            const size_t prev_sz = cg_hist.size();
            for (int i = e0; i <= emit_a; ++i) cg_hist.push_back(outv[(size_t) i]);
            if (cg_cooldown > 0) {
                cg_cooldown = std::max(0, cg_cooldown - (emit_a - e0 + 1));
            } else if (!protected_tok && cg_hist.size() >= 6) {
                const size_t sz = cg_hist.size();
                int hit_L = 0;
                for (int L = 2; L <= 32 && (size_t) (3 * L) <= sz; ++L) {
                    const int32_t* p3 = cg_hist.data() + sz - (size_t) L;
                    const int32_t* p2 = p3 - (size_t) L;
                    const int32_t* p1 = p2 - (size_t) L;
                    if (std::equal(p3, p3 + L, p2) && std::equal(p3, p3 + L, p1)) { hit_L = L; break; }
                }
                if (hit_L > 0) {
                    std::vector<float> cg_bias = req_bias.empty() ? std::vector<float>((size_t) runtime_.n_vocab, 0.0f) : req_bias;
                    const float pen = req_cycle_penalty > 0.0f ? req_cycle_penalty : 12.0f;
                    const int32_t* cyc = cg_hist.data() + sz - (size_t) hit_L;
                    for (int j = 0; j < hit_L; ++j) {
                        const int32_t tid = cyc[j];
                        if (tid < 0 || tid >= runtime_.n_vocab) continue;
                        if (req_think_close > 0 && tid == req_think_close) continue;
                        if (std::find(eos_ids.begin(), eos_ids.end(), (int64_t) tid) != eos_ids.end()) continue;
                        cg_bias[(size_t) tid] -= pen;
                    }
                    int32_t escaped = tail_tok;
                    if (b.resample_row(emit_a, p, cg_bias, escaped, runtime_.err)) {
                        outv[(size_t) emit_a] = escaped;
                        cg_hist.back() = escaped;
                        a = emit_a;
                        cg_cooldown = std::max(16, hit_L);
                        ++cg_breaks;
                    }
                }
            }
            (void) prev_sz;
            if (cg_hist.size() > 256) cg_hist.erase(cg_hist.begin(), cg_hist.end() - 192);
        }
        if (req_logprobs >= 0 && ppl == nullptr && emit_a >= e0) {   // the picks are final: read their rows before the commit
            constexpr int S = basalt::kernels::kLogprobStride;
            lp_rows.resize((size_t) (emit_a + 1 - e0) * S);
            lp_fields.assign((size_t) emit_a + 1, std::string());
            const bool lp_ok = fast_lp
                ? b.row_logprobs_fast(e0, emit_a + 1 - e0, outv.data() + e0, req_logprobs, lp_rows.data())
                : b.row_logprobs(e0, emit_a + 1 - e0, outv.data() + e0, req_logprobs, lp_rows.data());
            if (!lp_ok) {
                std::printf("ERR logprobs: the head logits read failed\n");
                if (fast_lp) b.set_fast_lp(0);
                return Flow::error;
            }
            if (!lp_summ) {
                for (int i = e0; i <= emit_a; ++i)
                    lp_fields[(size_t) i] = logprob_fields(lp_rows.data() + (size_t) (i - e0) * S, outv[(size_t) i], req_logprobs);
            } else {
                for (int i = e0; i <= emit_a; ++i) {
                    const float* row = lp_rows.data() + (size_t) (i - e0) * S;
                    int32_t id2 = -1;
                    std::memcpy(&id2, &row[4], sizeof id2);
                    const float lp1 = row[3], lp2 = row[5];
                    const float m = (id2 >= 0 && std::isfinite(lp1) && std::isfinite(lp2)) ? (lp1 - lp2) : 12.0f;
                    double sum_p = 0.0, ent = 0.0;
                    const int kt = std::min(req_logprobs, kMaxTopLogprobs);
                    for (int k = 0; k < kt; ++k) {
                        int32_t idk = -1;
                        std::memcpy(&idk, &row[2 + 2 * k], sizeof idk);
                        if (idk < 0) break;
                        const float lpk = row[3 + 2 * k];
                        if (!std::isfinite(lpk)) continue;
                        const double pk = std::exp((double) std::max(lpk, -30.0f));
                        sum_p += pk;
                        ent -= pk * std::log(std::max(pk, 1e-12));
                    }
                    const double rem = std::max(0.0, 1.0 - sum_p);
                    if (rem > 1e-9) ent -= rem * std::log(rem);
                    summ_all_m.push_back(m);
                    if (summ_seen_close) {
                        summ_ans_m.push_back(m);
                        summ_ans_e.push_back((float) ent);
                    }
                    if (!summ_seen_close && req_think_close > 0 && outv[(size_t) i] == req_think_close) summ_seen_close = true;
                }
            }
        }
        // V12-NeuroGate: read pre-steer L25 hidden state BEFORE draft_next launches while tap_buf holds this finished window.
        if (think_ctrl_on && in_think && !first_window && emit_a >= e0 && !grammar_dead) {
            bool closed_this_win = false;
            for (int i = e0; i <= emit_a; ++i) {
                if (outv[(size_t) i] == req_think_close) { closed_this_win = true; break; }
            }
            if (closed_this_win) {
                tc_next_gain2 = 0.0f;
            } else {
                const int win_n = emit_a - e0 + 1;
                tc_toks_since_probe += win_n;
                if (from_sfx && (emit_a - e0) >= 3) ++tc_sfx_streak;
                else if (tc_sfx_streak > 0) --tc_sfx_streak;
                const int64_t next_prod = produced_n + win_n;
                const bool sfx_ready = (tc_sfx_streak >= 4 && next_prod >= 512);
                const bool onset_ready = (next_prod >= req_tc_min_tok) || sfx_ready;
                if (onset_ready && tc_toks_since_probe >= req_tc_stride && emit_a < 16 && b.has_think_probe()) {
                    tc_toks_since_probe = 0;
                    float p_dot = 0.0f, h_norm = 0.0f;
                    if (b.read_think_probe_row(emit_a, tc_cur_h, p_dot, h_norm)) {
                        tc_p_ema = tc_has_ema ? (0.35f * p_dot + 0.65f * tc_p_ema) : p_dot;
                        tc_has_ema = true;
                        tc_max_p_ema = std::max(tc_max_p_ema, tc_p_ema);
                        // Paper 1 lag>=2 max cosine recurrence over W=8 white-box L25 ring buffer
                        float rho = -1.0f;
                        if (tc_ring.size() >= 2) {
                            for (size_t k = 0; k + 2 <= tc_ring.size(); ++k) {
                                const auto& prev_h = tc_ring[k];
                                double dp = 0.0;
                                for (size_t j = 0; j < tc_cur_h.size(); ++j) dp += (double) tc_cur_h[j] * (double) prev_h[j];
                                rho = std::max(rho, (float) dp);
                            }
                        }
                        if (rho > -0.9f) tc_max_rho = std::max(tc_max_rho, rho);
                        if (tc_ring.size() >= 8) tc_ring.erase(tc_ring.begin());
                        tc_ring.push_back(tc_cur_h);

                        // Dual-regime composite stall error: Regime II (L25 organic stall probe) + Regime I (recurrence / suffix surge)
                        const float e_probe = std::max(0.0f, tc_p_ema - req_tc_tau);
                        const float e_rho = (rho > 0.94f) ? 1.5f * (rho - 0.94f) : 0.0f;
                        const float e_sfx = sfx_ready ? 0.04f : 0.0f;
                        if (e_sfx > 0.0f) ++tc_sfx_hits;
                        const float err_t = e_probe + e_rho + e_sfx;

                        if (err_t > 0.0f) {
                            tc_integ = std::min(0.40f, tc_integ + err_t);
                            const float deriv = std::max(0.0f, err_t - tc_prev_err);
                            tc_next_gain2 = std::clamp(req_tc_kp * err_t + req_tc_ki * tc_integ + req_tc_kd * deriv, 0.0f, req_tc_umax);
                        } else {
                            // Fast anti-windup decay when trajectory returns to productive reasoning or self-correction
                            tc_integ *= 0.5f;
                            tc_next_gain2 = std::clamp(req_tc_ki * tc_integ, 0.0f, req_tc_umax);
                        }
                        tc_prev_err = err_t;
                        tc_max_gain2 = std::max(tc_max_gain2, tc_next_gain2);
                        if (tc_next_gain2 > 0.01f) ++tc_active_steps;
                    }
                }
            }
        }
        // Sandbox trace capture & live WB-ISA v1 VM step: read finished verify window BEFORE draft_next overwrites GPU tap buffers.
        if ((trace_on || run_wb_isa) && !first_window && emit_a >= e0 && !grammar_dead) {
            const ReplyRows tr_rr = reply_rows(outv.data(), e0, emit_a, produced_n, max_new, eos_ids, false);
            const int n_cap = std::min(tr_rr.emit, std::max(0, 16 - e0));
            if (n_cap > 0) {
                bool any_keep = run_wb_isa || (trace_stride == 1);
                if (!any_keep) {
                    for (int i = 0; i < n_cap; ++i) {
                        if (((trace_tok_seq + i) % trace_stride) == 0) { any_keep = true; break; }
                    }
                }
                if (any_keep) {
                    const size_t route_stride = (size_t) trace_meta.n_layers * (size_t) trace_meta.top_k;
                    const size_t tap_stride = (size_t) trace_meta.n_tap_layers * (size_t) trace_meta.n_embd;
                    const size_t moe_n_tap = (size_t) (trace_meta.moe_n_tap_layers > 0 ? trace_meta.moe_n_tap_layers : trace_meta.n_tap_layers);
                    const size_t moe_stride = moe_n_tap * (size_t) trace_meta.n_embd;
                    trace_win_ids.resize((size_t) n_cap * route_stride);
                    trace_win_w.resize((size_t) n_cap * route_stride);
                    trace_win_res.resize((size_t) n_cap * tap_stride);
                    if (trace_moe_on) trace_win_moe.resize((size_t) n_cap * moe_stride);
                    if (b.read_trace_sandbox_window(e0, n_cap, trace_win_ids.data(), trace_win_w.data(), trace_win_res.data())) {
                        const bool moe_win_ok = trace_moe_on && b.read_trace_moe_input_window(e0, n_cap, trace_win_moe.data());
                        float win_min_m = -1.0f;
                        if (run_wb_isa && req_logprobs >= 2 && ppl == nullptr) {
                            float m_lo = 99.0f;
                            bool saw_m = false;
                            for (int i = e0; i < e0 + n_cap; ++i) {
                                const float* row = lp_rows.data() + (size_t) (i - e0) * basalt::kernels::kLogprobStride;
                                int32_t id2 = -1;
                                std::memcpy(&id2, &row[4], sizeof id2);
                                const float lp1 = row[3], lp2 = row[5];
                                if (id2 >= 0 && std::isfinite(lp1) && std::isfinite(lp2)) {
                                    m_lo = std::min(m_lo, lp1 - lp2);
                                    saw_m = true;
                                }
                            }
                            if (saw_m) win_min_m = m_lo;
                        }
                        for (int i = 0; i < n_cap; ++i) {
                            const size_t r_off = (size_t) i * route_stride;
                            const size_t t_off = (size_t) i * tap_stride;
                            if (trace_on && (trace_stride == 1 || ((trace_tok_seq + i) % trace_stride) == 0)) {
                                trace_token_ids.push_back(outv[(size_t) (e0 + i)]);
                                trace_route_ids.insert(trace_route_ids.end(),
                                                       trace_win_ids.begin() + (ptrdiff_t) r_off,
                                                       trace_win_ids.begin() + (ptrdiff_t) (r_off + route_stride));
                                trace_route_w_fp16.insert(trace_route_w_fp16.end(),
                                                          trace_win_w.begin() + (ptrdiff_t) r_off,
                                                          trace_win_w.begin() + (ptrdiff_t) (r_off + route_stride));
                                trace_tap_res_fp16.insert(trace_tap_res_fp16.end(),
                                                          trace_win_res.begin() + (ptrdiff_t) t_off,
                                                          trace_win_res.begin() + (ptrdiff_t) (t_off + tap_stride));
                                if (moe_win_ok) {
                                    const size_t m_off = (size_t) i * moe_stride;
                                    trace_moe_in_fp16.insert(trace_moe_in_fp16.end(),
                                                             trace_win_moe.begin() + (ptrdiff_t) m_off,
                                                             trace_win_moe.begin() + (ptrdiff_t) (m_off + moe_stride));
                                }
                            }
                            if (run_wb_isa) {
                                const auto vm_t0 = Clock::now();
                                double d_inst = 0.0, s_inst = 0.0, c_inst = 0.0;
                                wb_vm.extract_live_sensors(
                                    trace_win_ids.data() + r_off,
                                    trace_win_w.data() + r_off,
                                    trace_win_res.data() + t_off,
                                    trace_meta.n_layers, trace_meta.top_k,
                                    trace_meta.tap_layers, trace_meta.n_tap_layers, trace_meta.n_embd,
                                    d_inst, s_inst, c_inst);
                                const int32_t tc_id = req_think_close > 0 ? (int32_t) req_think_close : 248069;
                                const auto vm_out = wb_vm.step_token(
                                    wb_tok_idx++, outv[(size_t) (e0 + i)], tc_id,
                                    d_inst, s_inst, c_inst, win_min_m);
                                if (p0_trace) std::printf("P0_STEP %d %d\n", wb_tok_idx - 1, (int) outv[(size_t) (e0 + i)]);
                                wb_next_bank = vm_out.active_bank;
                                wb_next_gain = vm_out.active_gain;
                                wb_vm_us += std::chrono::duration<double, std::micro>(Clock::now() - vm_t0).count();
                            }
                        }
                    }
                }
                trace_tok_seq += n_cap;
            }
        }
        if (ppl != nullptr) {   // every row scored and committed
            emit_a = a = T - 1;
            for (int t = 0; t < T; ++t) {
                std::vector<float> lg((size_t) runtime_.n_vocab);
                if (!b.copy_logits(t, lg.data()) || !ppl->score(p + t, std::move(lg), runtime_.err)) {
                    std::printf("ERR ppl: %s\n", runtime_.err.empty() ? "the head logits copy failed" : runtime_.err.c_str());
                    return Flow::error;
                }
                outv[(size_t) t] = ppl->token(p + t + 1);   // as if every draft were accepted: x, the MTP
            }
        }
        // After verification and before acceptance or rollback, read the actual device counters.
        if (p0_latch && produced_n <= 34) {
            int wp_step = -1, rp_step = -1;
            const int slot = runtime_.solo_slot >= 0 ? runtime_.solo_slot : std::max(0, runtime_.admit_slot);
            if (basalt::kernels::cvec_p0_read_steps(18, wp_step, rp_step, slot))
                std::printf("P0_LATCH %lld %d %d %d %d\n", (long long) produced_n,
                            first_window ? 1 : 0, T - e0, wp_step, rp_step);
        }
        bool hold = false;
        if constexpr (kSpec) {
            if (!b.after_accept(T, a, e0, from_sfx, from_grammar, held_run, paired, hold)) {
                std::printf("ERR %s\n", runtime_.err.c_str());
                return Flow::error;
            }
        }
        // In-place White-Box Fluid Token Budget: flow budget inside the same KV cache when actively progressing
        // or when anticipatory closing highway ignites, and guarantee post-</think> answer headroom without forced truncation.
        if (fb_on && !first_window && emit_a >= e0 && !grammar_dead) {
            const int32_t fb_tc_id = req_think_close > 0 ? (int32_t) req_think_close : 248069;
            const int win_emit_est = emit_a - e0 + 1;
            if (!fb_seen_close) {
                for (int i = e0; i <= emit_a; ++i) {
                    if (outv[(size_t) i] == fb_tc_id) {
                        fb_seen_close = true;
                        break;
                    }
                }
                if (fb_seen_close && fb_ans_reserve > 0) {
                    const int64_t need = std::min<int64_t>(fb_hard_max, produced_n + win_emit_est + fb_ans_reserve);
                    if (need > max_new) {
                        fb_ans_ext += (need - (int64_t) max_new);
                        max_new = (long long) need;
                    }
                }
            }
            if (!fb_seen_close && max_new < fb_hard_max && (produced_n + win_emit_est + 64 >= max_new)) {
                using WbVm = basalt::models::qwen4exp::WbIsaVm;
                const bool wb_mcp_sat = run_wb_isa && (wb_vm.handoff_tok >= 0);
                const bool wb_closing = run_wb_isa && (wb_vm.regs[WbVm::REG_CLOSE_EMA] >= 0.4 * wb_vm.close_tau_enter);
                const bool tc_sat = (!run_wb_isa) && think_ctrl_on && (tc_active_steps >= 64) && (tc_next_gain2 >= 0.90f);
                const bool allow_flow = wb_closing || (req_fluid_stall_guard == 0) || (!wb_mcp_sat && !tc_sat);
                if (allow_flow) {
                    const int64_t next_cap = std::min<int64_t>(fb_hard_max, (int64_t) max_new + fb_ext_step);
                    if (next_cap > max_new) {
                        max_new = (long long) next_cap;
                        ++fb_extensions;
                    }
                }
            }
        }
        const bool wb_handoff_now = run_wb_isa && req_wb_early_handoff > 0 && wb_vm.handoff_tok >= 0 && !fb_seen_close && (int) wb_vm.regs[basalt::models::qwen4exp::WbIsaVm::REG_THINK_CLOSED] == 0;
        const Clock::time_point tw1 = Clock::now();
        // the picks this window sends and the rows it keeps: a window that ends the reply keeps no row past its
        // last pick, and that pick is the next token, as at any window's end
        const ReplyRows rr = reply_rows(outv.data(), e0, emit_a, produced_n, max_new, eos_ids, ppl != nullptr);
        if (p0_trace) std::printf("P0_WINDOW %lld %d %d %d\n", (long long) produced_n,
                                  first_window ? 1 : 0, T - e0, rr.emit);
        const int keep = grammar_dead ? std::max(e0 + 1, rr.keep) : rr.keep;
        // the draft launches first; the commit, the adaptive round and the output go in its shadow
        const bool will_draft = !grammar_dead && !rr.ends && !wb_handoff_now && produced_n + rr.emit < max_new;
        if constexpr (kSpec) b.note_draft_probs(from_sfx, n_neural);
        b.stamp_before_commit();
        if (!hold && !b.commit(keep, runtime_.err, 2)) {
            std::printf("ERR %s\n", runtime_.err.c_str());
            return Flow::error;
        }
        for (int i = 0; i < keep; ++i) consumed.push_back(window[(size_t) i]);
        draft_offered += T - 1 - e0;
        draft_accepted += std::max(0, emit_a - e0);
        ++windows;
        first_window = false;
        bool commit_ok = true, after_ran = false, eos = false;
        std::string cerr;
        Clock::time_point emitted{};   // when the token line was out (the gap warning's gap point)
        double emit_ms_w = 0;          // the write itself, the gap warning's emit
        auto after_launch = [&] {
            after_ran = true;
            commit_ok = hold ? true : b.commit(keep, cerr, 1);
            if (!hold) tier.after_commit();
            const basalt::core::trace::Scope es(basalt::core::trace::Site::emit, &emit_ms_w);
            for (int i = e0; i <= emit_a && produced_n < max_new && !eos; ++i) {
                if (req_logprobs >= 0 && !lp_summ && ppl == nullptr) std::printf("P%s\n", lp_fields[(size_t) i].c_str());
                if (p0_trace) std::printf("P0_EFFECT %lld %d %.9g\n", (long long) produced_n,
                                          p0_effective_bank, (double) p0_effective_gain);
                std::printf("T %d\n", (int) outv[(size_t) i]);
                basalt::core::progress_beat();
                ++produced_n;
                b.on_token(outv[(size_t) i]);
                eos = ppl == nullptr &&
                      std::find(eos_ids.begin(), eos_ids.end(), (int64_t) outv[(size_t) i]) != eos_ids.end();
            }
            std::fflush(stdout);
            emitted = Clock::now();
        };
        b.count_round();
        const int64_t sent0 = produced_n;
        const Clock::time_point tw2 = Clock::now();
        bool drafted = true;
        if constexpr (kSpec) {
            drafted = b.draft_next(T, a, e0, TB, from_sfx || from_grammar, hold, will_draft, after_launch);
            if (!drafted && b.draft_fatal()) return Flow::error;
        }
        if (!after_ran) after_launch();
        b.window_timing(T, a, from_sfx || from_grammar, round0, tw0, tw1, tw2);
        // the decode gap warnings: judge this window's gap since the last emit, and keep this slot's baselines
        rec.slot = slot_b < 0 ? 0 : slot_b;   // a plain solo GEN has no slot: the ConsoleStats mapping
        rec.site = "decode_window";
        rec.emitted = emitted;
        rec.emit_ms = emit_ms_w;
        rec.gap_ms = armed ? std::chrono::duration<double, std::milli>(emitted - prev_emit).count() : -1;
        rec.kv_ms = kv_ms;
        rec.idle_ms = runtime_.gap_idle_ms - idle0;
        rec.command_ms = 0;   // the solo request owns the command thread between its windows: nothing else ran
        rec.have_parts = have_parts;
        if (have_parts) rec.parts = parts_diff(wp1, wp0);
        rec.excluded = first_win || b.window_cold();
        if (runtime_.gaps.on_window(rec)) basalt::core::trace::mark(basalt::core::trace::Site::gap_over_bar, (int64_t) rec.gap_ms);
        runtime_.trace_on_gap(rec);   // --trace-gap-ms: a gap this long dumps the flight recorder
        prev_emit = emitted;
        idle0 = runtime_.gap_idle_ms;
        armed = true;
        if (!first_win) {
            runtime_.decode_busy_s += rec.window_ms / 1000;
            runtime_.decode_tokens += produced_n - sent0;
        }
        tier.finish();
        runtime_.stats_window(slot_b, T - 1 - e0, std::max(0, emit_a - e0), (int) (produced_n - sent0));
        runtime_.stats_lookups_end();
        runtime_.stats_tick();
        b.mark_after_window();
        if (!commit_ok) {
            std::printf("ERR %s\n", cerr.c_str());
            return Flow::error;
        }
        if (!tier.ok()) {
            std::printf("ERR an adaptive refill failed\n");
            return Flow::error;
        }
        if (!drafted) {
            std::printf("ERR %s\n", runtime_.err.c_str());
            return Flow::error;
        }
        if constexpr (kSpec) {
            if (timed_round && !eos && !grammar_dead) b.observe_policy(from_sfx, from_grammar, n_neural, T, a, sfx_match, round0);
        }
        b.mark_loop_end();
        if ((dyn_cvec || think_ctrl_on) && !eos && !grammar_dead) {
            const int n_emitted = (int) (produced_n - sent0);
            for (int i = 0; i < n_emitted && e0 + i <= emit_a; ++i) {
                const int32_t tid = outv[(size_t) (e0 + i)];
                if (in_think && req_think_close > 0 && tid == req_think_close) in_think = false;
                else if (!in_think && req_code_fence > 0 && tid == req_code_fence) in_code = !in_code;
            }
            if (dyn_cvec) {
                float next_g1 = (!in_think && !in_code) ? 1.0f : 0.0f;
                if (next_g1 > 0.0f && req_cvec_margin > 0.0f && req_logprobs >= 2 && ppl == nullptr && n_emitted > 0 && emit_a >= e0) {
                    // Smooth Paper 5/8 Fisher-margin continuous damping (replaces binary 2-window toggle)
                    float min_m = 99.0f;
                    const int i_end = std::min(emit_a, e0 + n_emitted - 1);
                    for (int i = e0; i <= i_end; ++i) {
                        const float* row = lp_rows.data() + (size_t) (i - e0) * basalt::kernels::kLogprobStride;
                        int32_t id2 = -1;
                        std::memcpy(&id2, &row[4], sizeof id2);
                        const float lp1 = row[3], lp2 = row[5];
                        if (id2 >= 0 && std::isfinite(lp1) && std::isfinite(lp2)) min_m = std::min(min_m, lp1 - lp2);
                    }
                    const float lo = 0.5f * req_cvec_margin;
                    const float span = std::max(0.25f, 1.5f * req_cvec_margin);
                    const float g_inst = std::clamp((min_m - lo) / span, 0.0f, 1.0f);
                    // Fast attack on sudden low-margin syntax/factual tokens, smooth release on recovery
                    g1_env = (g_inst < g1_env) ? g_inst : (0.5f * g1_env + 0.5f * g_inst);
                    next_g1 = g1_env;
                } else if (next_g1 > 0.0f) {
                    g1_env = 1.0f;
                }
                if (std::fabs(next_g1 - live_cvec_gain) > 0.02f || (next_g1 == 0.0f && live_cvec_gain != 0.0f)) {
                    b.set_cvec_gain_live(next_g1);
                    live_cvec_gain = next_g1;
                }
            }
            if (think_ctrl_on) {
                const float next_g2 = in_think ? tc_next_gain2 : 0.0f;
                if (std::fabs(next_g2 - live_think_gain) > 0.01f || (next_g2 == 0.0f && live_think_gain != 0.0f)) {
                    b.set_think_gain_live(next_g2);
                    live_think_gain = next_g2;
                }
            }
        }
        if (run_wb_isa && !eos && !grammar_dead) {
            if (p0_replay) {
                const auto choice = p0_schedule.at((size_t) produced_n);
                wb_next_bank = choice.first;
                wb_next_gain = choice.second;
            }
            if (p0_trace && wb_next_bank >= 0 && wb_next_gain != 0.0f)
                std::printf("P0_APPLY %lld %d %.9g\n", (long long) produced_n, wb_next_bank, (double) wb_next_gain);
            b.set_wb_bank_live(wb_next_bank, wb_next_gain);
            if (p0_trace) {
                p0_effective_bank = wb_next_gain == 0.0f ? -1 : wb_next_bank;
                p0_effective_gain = wb_next_bank < 0 ? 0.0f : wb_next_gain;
            }
        }
        if (fluid_on && !eos && !grammar_dead) {
            auto& fq = basalt::core::fluid_q8_manager();
            fq.total_wins.fetch_add(1, std::memory_order_relaxed);
            if (fq.step_active.load(std::memory_order_relaxed) != 0)
                fq.active_wins.fetch_add(1, std::memory_order_relaxed);
            if (req_fluid_margin_tau > 0.0f) {
                float win_min_m = 99.0f;
                const int n_em = (int) (produced_n - sent0);
                if (req_logprobs >= 2 && ppl == nullptr && n_em > 0 && emit_a >= e0) {
                    const int i_end = std::min(emit_a, e0 + n_em - 1);
                    for (int i = e0; i <= i_end; ++i) {
                        const float* row = lp_rows.data() + (size_t) (i - e0) * basalt::kernels::kLogprobStride;
                        int32_t id2 = -1;
                        std::memcpy(&id2, &row[4], sizeof id2);
                        const float lp1 = row[3], lp2 = row[5];
                        if (id2 >= 0 && std::isfinite(lp1) && std::isfinite(lp2)) win_min_m = std::min(win_min_m, lp1 - lp2);
                    }
                }
                const bool trig = (win_min_m < req_fluid_margin_tau) || (think_ctrl_on && tc_next_gain2 > 0.01f);
                if (trig) fluid_hold = 2;
                else if (fluid_hold > 0) --fluid_hold;
                fq.step_active.store(fluid_hold > 0 ? 1 : 0, std::memory_order_relaxed);
            }
        }
        if (eos) { finish = "stop"; break; }
        if (grammar_dead) { finish = "error"; break; }
        if (wb_handoff_now) { finish = "wb_handoff"; break; }
        b.shed_low();
        if (runtime_.halted()) { finish = "cancel"; break; }
        x = outv[(size_t) keep - 1];
        p += keep;
        b.stamp_loop_end();
    }
    if (gguard != nullptr)
        basalt::log::info("basalt grammar",
                          "%lld windows checked, %lld masked resamples, %lld drafts pruned, %lld forced, %.3f ms in grammar code (%.2f us/window)",
                          (long long) gguard->windows(), (long long) grammar_resamples,
                          (long long) gguard->drafts_pruned(), (long long) gguard->drafts_proposed(), gguard->ms(),
                          gguard->windows() > 0 ? gguard->ms() * 1000.0 / (double) gguard->windows() : 0.0);
    if (lp_summ) {
        auto q10_of = [](std::vector<float> v) -> float {
            if (v.empty()) return 10.0f;
            const size_t idx = (size_t) ((double) (v.size() - 1) * 0.10);
            std::nth_element(v.begin(), v.begin() + (ptrdiff_t) idx, v.end());
            return v[idx];
        };
        auto mean_of = [](const std::vector<float>& v, float defv) -> float {
            if (v.empty()) return defv;
            double s = 0.0;
            for (float x : v) s += (double) x;
            return (float) (s / (double) v.size());
        };
        std::vector<float> tail_m = summ_ans_m;
        if (tail_m.empty() && !summ_all_m.empty()) {
            const size_t take = std::min<size_t>(64, summ_all_m.size());
            tail_m.assign(summ_all_m.end() - (ptrdiff_t) take, summ_all_m.end());
        }
        std::printf("S %.4f %.4f %.4f %.4f\n",
                    (double) mean_of(tail_m, 10.0f), (double) q10_of(tail_m),
                    (double) mean_of(summ_ans_e, 0.0f), (double) q10_of(summ_all_m));
        std::fflush(stdout);
    }
    if (think_ctrl_on) {
        std::printf("N %.4f %.4f %.4f %d %d\n",
                    (double) tc_max_p_ema, (double) tc_max_rho, (double) tc_max_gain2, tc_active_steps, tc_sfx_hits);
        std::fflush(stdout);
    }
    if (fluid_on) {
        auto& fq = basalt::core::fluid_q8_manager();
        const int64_t prom = fq.promoted_entries.load(std::memory_order_relaxed);
        const int64_t tot = fq.total_entries.load(std::memory_order_relaxed);
        const int64_t aw = fq.active_wins.load(std::memory_order_relaxed);
        const int64_t tw = fq.total_wins.load(std::memory_order_relaxed);
        const double fms = (double) fq.fluid_us.load(std::memory_order_relaxed) / 1000.0;
        const int64_t ch = fq.cache_hits.load(std::memory_order_relaxed);
        const int64_t cm = fq.cache_misses.load(std::memory_order_relaxed);
        const double hr = (ch + cm > 0) ? (100.0 * (double) ch / (double) (ch + cm)) : 0.0;
        std::printf("F %lld %lld %lld %lld %.2f %.1f\n",
                    (long long) prom, (long long) tot, (long long) aw, (long long) tw, fms, hr);
        std::fflush(stdout);
        fq.clear_request();
    }
    if (run_wb_isa) {
        std::printf("%s\n", wb_vm.format_summary(wb_vm_us).c_str());
        std::fflush(stdout);
    }
    if (fb_on) {
        std::printf("B %lld %lld %lld %d %lld %d\n",
                    (long long) fb_soft_max, (long long) max_new, (long long) fb_hard_max,
                    fb_extensions, (long long) fb_ans_ext, fb_seen_close ? 1 : 0);
        std::fflush(stdout);
    }
    if (cg_breaks > 0)
        basalt::log::info("basalt cycle_guard", "escaped %lld exact 3-cycle attractors (penalty=%.1f)",
                          (long long) cg_breaks, (double) req_cycle_penalty);
    if (fast_lp) b.set_fast_lp(0);
    if (dyn_cvec) b.set_cvec_gain_live(want_cvec ? 1.0f : 0.0f);
    if (b.has_think_ctrl()) b.set_think_gain_live(0.0f);
    if (b.has_wb_bank()) b.set_wb_bank_live(-1, 0.0f);
    b.decode_end();
    if (trace_on) {
        struct BtrcHeader {
            char magic[8];
            int32_t n_tokens;
            int32_t n_layers;
            int32_t top_k;
            int32_t n_tap_layers;
            int32_t n_embd;
            int32_t flags;
            int32_t tap_layers[8];
        };
        static_assert(sizeof(BtrcHeader) == 64, "BTRC0001 header must be 64 bytes");
        BtrcHeader hdr{};
        std::memcpy(hdr.magic, "BTRC0001", 8);
        hdr.n_tokens = (int32_t) trace_token_ids.size();
        hdr.n_layers = trace_meta.n_layers;
        hdr.top_k = trace_meta.top_k;
        hdr.n_tap_layers = trace_meta.n_tap_layers;
        hdr.n_embd = trace_meta.n_embd;
        hdr.flags = 3;
        for (int i = 0; i < 8; ++i) hdr.tap_layers[i] = trace_meta.tap_layers[i];

        const size_t slash = req_trace_out.find_last_of("/\\");
        if (slash != std::string::npos && slash > 0) {
            basalt::platform::make_dirs(req_trace_out.substr(0, slash));
        }
        std::FILE* tf = basalt::platform::open_file_utf8(req_trace_out, "wb");
        uint64_t bytes_written = 0;
        bool write_ok = (tf != nullptr);
        if (write_ok) {
            write_ok = std::fwrite(&hdr, sizeof(hdr), 1, tf) == 1;
            if (write_ok) bytes_written += sizeof(hdr);
            if (write_ok && !trace_token_ids.empty()) {
                const size_t n1 = trace_token_ids.size();
                const size_t n2 = trace_route_ids.size();
                const size_t n3 = trace_route_w_fp16.size();
                const size_t n4 = trace_tap_res_fp16.size();
                write_ok = std::fwrite(trace_token_ids.data(), sizeof(int32_t), n1, tf) == n1 &&
                           std::fwrite(trace_route_ids.data(), sizeof(int32_t), n2, tf) == n2 &&
                           std::fwrite(trace_route_w_fp16.data(), sizeof(uint16_t), n3, tf) == n3 &&
                           std::fwrite(trace_tap_res_fp16.data(), sizeof(uint16_t), n4, tf) == n4;
                if (write_ok) {
                    bytes_written += (uint64_t) n1 * sizeof(int32_t) +
                                     (uint64_t) n2 * sizeof(int32_t) +
                                     (uint64_t) n3 * sizeof(uint16_t) +
                                     (uint64_t) n4 * sizeof(uint16_t);
                }
            }
            std::fclose(tf);
        }
        if (!write_ok) {
            std::printf("ERR trace_out: cannot write %s\n", req_trace_out.c_str());
            std::fflush(stdout);
            return Flow::error;
        }
        std::printf("TR %lld %llu %s\n", (long long) trace_token_ids.size(), (unsigned long long) bytes_written,
                    req_trace_out.c_str());
        if (trace_moe_on) {
            std::string moein_path = req_trace_out;
            if (moein_path.size() >= 7 && moein_path.compare(moein_path.size() - 7, 7, ".btrace") == 0) {
                moein_path.replace(moein_path.size() - 7, 7, ".moein");
            } else if (moein_path.size() >= 5 && moein_path.compare(moein_path.size() - 5, 5, ".btrc") == 0) {
                moein_path.replace(moein_path.size() - 5, 5, ".moein");
            } else {
                moein_path += ".moein";
            }
            const uint32_t n_tap_u = (uint32_t) (trace_meta.moe_n_tap_layers > 0 ? trace_meta.moe_n_tap_layers : trace_meta.n_tap_layers);
            const int32_t* moe_layers_ptr = trace_meta.moe_n_tap_layers > 0 ? trace_meta.moe_tap_layers : trace_meta.tap_layers;
            const uint32_t n_embd_u = (uint32_t) trace_meta.n_embd;
            const uint32_t n_tok_u = (uint32_t) (trace_moe_in_fp16.size() / std::max<size_t>(1, (size_t) n_tap_u * (size_t) n_embd_u));
            std::FILE* mf = basalt::platform::open_file_utf8(moein_path, "wb");
            uint64_t mbytes = 0;
            bool mok = (mf != nullptr);
            if (mok) {
                const uint32_t meta3[3] = {n_tap_u, n_embd_u, n_tok_u};
                mok = std::fwrite("BMOEIN01", 1, 8, mf) == 8 &&
                      std::fwrite(meta3, sizeof(uint32_t), 3, mf) == 3 &&
                      std::fwrite(moe_layers_ptr, sizeof(int32_t), n_tap_u, mf) == n_tap_u;
                if (mok) mbytes += 8 + 12 + (uint64_t) n_tap_u * sizeof(int32_t);
                if (mok && !trace_moe_in_fp16.empty()) {
                    const size_t nm = trace_moe_in_fp16.size();
                    mok = std::fwrite(trace_moe_in_fp16.data(), sizeof(uint16_t), nm, mf) == nm;
                    if (mok) mbytes += (uint64_t) nm * sizeof(uint16_t);
                }
                std::fclose(mf);
            }
            if (!mok) {
                std::printf("ERR moein_out: cannot write %s\n", moein_path.c_str());
                std::fflush(stdout);
                return Flow::error;
            }
            std::printf("MI %u %llu %s\n", n_tok_u, (unsigned long long) mbytes, moein_path.c_str());
        }
        std::fflush(stdout);
    }
    if (ppl != nullptr && !ppl->finish(runtime_.err)) {
        std::printf("ERR %s\n", runtime_.err.c_str());
        return Flow::error;
    }
    return Flow::proceed;
}

}  // namespace basalt::program::serve
