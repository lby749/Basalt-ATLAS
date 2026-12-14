// include/basalt/models/qwen4exp/decode/fluid_q8.hpp
// V12.3 Runtime Mixed & Dynamic Fluid-Precision Sidecar (FluidQ8) for Qwen4-35B-A3B.
//
// Zero overhead when BASALT_FLUID_Q8_DIRS is unset or per-request fluid_topm == 0.
// Supports:
//   - Static Heterogeneous Layer Mixed Precision (fluid_topm=8, fluid_mask=<subset>)
//   - Runtime Rank-Fluid Dynamic Precision (fluid_topm=1..2, fluid_mask=0xFFFFFFFFFF)
//   - Runtime Step-Fluid Uncertainty-Driven Dynamic Precision (fluid_margin_tau > 0)
//   - Full Native Q8_0 Routed-Expert Ceiling (fluid_topm=8, fluid_mask=0xFFFFFFFFFF)
//   - Optional bounded in-process RAM LRU cache (BASALT_FLUID_RAM_MB) to avoid cold disk faults.
#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <list>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace basalt::core {

class FluidQ8Manager {
public:
    static constexpr int kMaxLayers = 64;
    static constexpr int kExpertsPerLayer = 256;
    static constexpr int kIoThreads = 8;                 // 1 main + 7 persistent I/O workers for QD=8 parallel NVMe reads
    static constexpr size_t kExpertBytes = 3342336ULL;   // Q8_0: gate(512x2048)+up(512x2048)+down(2048x512)
    static constexpr size_t kLayerBytes = (size_t) kExpertsPerLayer * kExpertBytes;

    // Live per-request control knobs (atomics, zero lock on hot path)
    std::atomic<int> topm{0};                 // 0 = off, 1..8 = promote router ranks 0..topm-1 to Q8_0
    std::atomic<uint64_t> layer_mask{0};      // bit l = enable FluidQ8 on layer l
    std::atomic<int> step_active{1};          // 1 = active this window, 0 = sleeping at NVFP4

    // Per-request telemetry counters
    std::atomic<int64_t> promoted_entries{0};
    std::atomic<int64_t> total_entries{0};
    std::atomic<int64_t> active_wins{0};
    std::atomic<int64_t> total_wins{0};
    std::atomic<int64_t> cache_hits{0};
    std::atomic<int64_t> cache_misses{0};
    std::atomic<int64_t> fluid_us{0};

    static FluidQ8Manager& instance() {
        static FluidQ8Manager mgr;
        return mgr;
    }

    static bool env_configured() {
        const char* env = std::getenv("BASALT_FLUID_Q8_DIRS");
        return env != nullptr && env[0] != '\0';
    }

    void ensure_loaded() {
        std::call_once(init_once_, [this]() { init_from_env(); });
    }

    bool ready() const noexcept { return n_loaded_ > 0; }
    int num_layers_loaded() const noexcept { return n_loaded_; }

    bool has_layer(int64_t l) const noexcept {
        return l >= 0 && l < kMaxLayers && files_[(size_t) l].valid();
    }

    void reset_request(int req_topm, uint64_t req_mask, bool start_active) {
        if (req_topm > 0) ensure_loaded();
        promoted_entries.store(0, std::memory_order_relaxed);
        total_entries.store(0, std::memory_order_relaxed);
        active_wins.store(0, std::memory_order_relaxed);
        total_wins.store(0, std::memory_order_relaxed);
        cache_hits.store(0, std::memory_order_relaxed);
        cache_misses.store(0, std::memory_order_relaxed);
        fluid_us.store(0, std::memory_order_relaxed);
        layer_mask.store(req_topm > 0 ? req_mask : 0ULL, std::memory_order_relaxed);
        step_active.store(start_active ? 1 : 0, std::memory_order_relaxed);
        topm.store(req_topm, std::memory_order_relaxed);
    }

    void clear_request() {
        topm.store(0, std::memory_order_relaxed);
        layer_mask.store(0ULL, std::memory_order_relaxed);
        step_active.store(1, std::memory_order_relaxed);
    }

    // Single-expert fallback wrapper around resolve_batch.
    const uint8_t* blob(int64_t layer, int64_t expert) {
        const uint8_t* ptr = nullptr;
        return resolve_batch(layer, &expert, 1, &ptr) ? ptr : nullptr;
    }

    // V12.3 Fast-Path: lock-free batch victim reservation + QD=8 parallel multi-handle NVMe pread.
    // Caller must keep n_items <= lru_cap_ (e.g. ExpertPool::kMaxSplitMulti == 64 < 100 <= lru_cap_).
    bool resolve_batch(int64_t layer, const int64_t* experts, int n_items, const uint8_t** out_ptrs) {
        if (n_items <= 0) return true;
        if (layer < 0 || layer >= kMaxLayers) return false;
        const LayerFile& lf = files_[(size_t) layer];
        if (!lf.valid()) return false;

        struct MissJob {
            int64_t expert;
            uint32_t key;
            uint8_t* dst;
        };
        MissJob misses[128];
        int n_misses = 0;
        int64_t n_hits_batch = 0;
        bool pre_hit[128]{};

        {
            std::lock_guard<std::mutex> lk(lru_mu_);
            // Pass 1: pin all existing hits at the MRU front so none can be evicted during Pass 2.
            for (int i = 0; i < n_items; ++i) {
                const int64_t e = experts[i];
                if (e < 0 || e >= kExpertsPerLayer) return false;
                const uint32_t key = ((uint32_t) layer << 16) | (uint32_t) e;
                auto it = lru_map_.find(key);
                if (it != lru_map_.end()) {
                    lru_order_.splice(lru_order_.begin(), lru_order_, it->second.order_it);
                    out_ptrs[i] = lru_arena_.data() + (size_t) it->second.slot * kExpertBytes;
                    pre_hit[i] = true;
                    ++n_hits_batch;
                } else {
                    out_ptrs[i] = nullptr;
                    pre_hit[i] = false;
                }
            }
            // Pass 2: reserve victim slots for misses (deduplicating repeated expert IDs within the batch).
            for (int i = 0; i < n_items; ++i) {
                if (pre_hit[i]) continue;
                const int64_t e = experts[i];
                const uint32_t key = ((uint32_t) layer << 16) | (uint32_t) e;
                auto it = lru_map_.find(key);
                if (it != lru_map_.end()) {
                    out_ptrs[i] = lru_arena_.data() + (size_t) it->second.slot * kExpertBytes;
                    continue;
                }
                int slot = -1;
                if ((int) lru_map_.size() < lru_cap_) {
                    slot = (int) lru_map_.size();
                } else {
                    const uint32_t evict_key = lru_order_.back();
                    lru_order_.pop_back();
                    auto eit = lru_map_.find(evict_key);
                    slot = eit->second.slot;
                    lru_map_.erase(eit);
                }
                uint8_t* dst = lru_arena_.data() + (size_t) slot * kExpertBytes;
                lru_order_.push_front(key);
                lru_map_[key] = LruEntry{slot, lru_order_.begin()};
                out_ptrs[i] = dst;
                misses[n_misses++] = MissJob{e, key, dst};
            }
        }
        if (n_hits_batch > 0) cache_hits.fetch_add(n_hits_batch, std::memory_order_relaxed);
        if (n_misses > 0) cache_misses.fetch_add(n_misses, std::memory_order_relaxed);
        if (n_misses == 0) return true;

        bool ok = true;
        if (n_misses == 1 || io_workers_.empty()) {
            for (int m = 0; m < n_misses; ++m) {
                if (!pread_exact(lf, 0, (uint64_t) misses[m].expert * (uint64_t) kExpertBytes, misses[m].dst, kExpertBytes))
                    ok = false;
            }
        } else {
            // QD=8 parallel NVMe read across persistent I/O pool + calling thread using independent OS file handles
            const int n_workers_needed = std::min<int>((int) io_workers_.size(), n_misses - 1);
            batch_lf_ = &lf;
            batch_miss_e_.resize((size_t) n_misses);
            batch_miss_dst_.resize((size_t) n_misses);
            for (int m = 0; m < n_misses; ++m) {
                batch_miss_e_[(size_t) m] = misses[m].expert;
                batch_miss_dst_[(size_t) m] = misses[m].dst;
            }
            batch_n_ = n_misses;
            batch_active_threads_ = n_workers_needed + 1;
            batch_next_.store(0, std::memory_order_relaxed);
            batch_done_.store(0, std::memory_order_relaxed);
            batch_ok_.store(true, std::memory_order_relaxed);
            {
                std::lock_guard<std::mutex> lk(io_mu_);
                batch_workers_limit_ = n_workers_needed;
                ++batch_gen_;
            }
            io_cv_.notify_all();
            // Calling thread runs as handle slot 0
            run_io_slice(0);
            if (batch_done_.fetch_add(1, std::memory_order_acq_rel) + 1 < batch_active_threads_) {
                std::unique_lock<std::mutex> lk(io_mu_);
                io_done_cv_.wait(lk, [this]() {
                    return batch_done_.load(std::memory_order_acquire) >= batch_active_threads_;
                });
            }
            ok = batch_ok_.load(std::memory_order_acquire);
        }

        if (!ok) {
            std::lock_guard<std::mutex> lk(lru_mu_);
            for (int m = 0; m < n_misses; ++m) {
                auto it = lru_map_.find(misses[m].key);
                if (it != lru_map_.end()) {
                    lru_order_.erase(it->second.order_it);
                    lru_map_.erase(it);
                }
            }
        }
        return ok;
    }

private:
    struct LayerFile {
#ifdef _WIN32
        HANDLE handles[kIoThreads]{};
        LayerFile() {
            for (int i = 0; i < kIoThreads; ++i) handles[i] = INVALID_HANDLE_VALUE;
        }
        bool valid() const noexcept { return handles[0] != INVALID_HANDLE_VALUE; }
#else
        int fd = -1;
        bool valid() const noexcept { return fd >= 0; }
#endif
    };
    struct LruEntry {
        int slot;
        std::list<uint32_t>::iterator order_it;
    };

    LayerFile files_[kMaxLayers]{};
    int n_loaded_ = 0;
    std::once_flag init_once_;

    // Bounded fixed-RAM LRU arena (default 100 slots = 319 MiB; zero MapViewOfFile Working Set bloat)
    int lru_cap_ = 100;
    std::vector<uint8_t> lru_arena_;
    std::list<uint32_t> lru_order_;
    std::unordered_map<uint32_t, LruEntry> lru_map_;
    std::mutex lru_mu_;

    // Persistent 7-worker NVMe I/O pool (paired with calling thread = QD=8)
    std::vector<std::thread> io_workers_;
    std::mutex io_mu_;
    std::condition_variable io_cv_;
    std::condition_variable io_done_cv_;
    uint64_t batch_gen_ = 0;
    int batch_workers_limit_ = 0;
    bool io_stop_ = false;
    const LayerFile* batch_lf_ = nullptr;
    std::vector<int64_t> batch_miss_e_;
    std::vector<uint8_t*> batch_miss_dst_;
    int batch_n_ = 0;
    int batch_active_threads_ = 0;
    std::atomic<int> batch_next_{0};
    std::atomic<int> batch_done_{0};
    std::atomic<bool> batch_ok_{true};

    FluidQ8Manager() = default;
    ~FluidQ8Manager() {
        if (!io_workers_.empty()) {
            {
                std::lock_guard<std::mutex> lk(io_mu_);
                io_stop_ = true;
            }
            io_cv_.notify_all();
            for (auto& th : io_workers_) {
                if (th.joinable()) th.join();
            }
        }
        for (int l = 0; l < kMaxLayers; ++l) {
#ifdef _WIN32
            for (int h = 0; h < kIoThreads; ++h) {
                if (files_[l].handles[h] != INVALID_HANDLE_VALUE) {
                    CloseHandle(files_[l].handles[h]);
                    files_[l].handles[h] = INVALID_HANDLE_VALUE;
                }
            }
#else
            if (files_[l].fd >= 0) close(files_[l].fd);
#endif
        }
    }

    void run_io_slice(int handle_idx) {
        const LayerFile& lf = *batch_lf_;
        for (;;) {
            const int idx = batch_next_.fetch_add(1, std::memory_order_relaxed);
            if (idx >= batch_n_) break;
            if (!pread_exact(lf, handle_idx, (uint64_t) batch_miss_e_[(size_t) idx] * (uint64_t) kExpertBytes,
                             batch_miss_dst_[(size_t) idx], kExpertBytes)) {
                batch_ok_.store(false, std::memory_order_release);
            }
        }
    }

    void io_worker_loop(int worker_idx) {
        uint64_t seen_gen = 0;
        for (;;) {
            bool active = false;
            {
                std::unique_lock<std::mutex> lk(io_mu_);
                io_cv_.wait(lk, [&]() { return io_stop_ || batch_gen_ != seen_gen; });
                if (io_stop_) return;
                seen_gen = batch_gen_;
                active = (worker_idx < batch_workers_limit_);
            }
            if (!active) continue;
            run_io_slice(worker_idx + 1);
            if (batch_done_.fetch_add(1, std::memory_order_acq_rel) + 1 >= batch_active_threads_) {
                std::lock_guard<std::mutex> lk(io_mu_);
                io_done_cv_.notify_one();
            }
        }
    }

    static bool pread_exact(const LayerFile& lf, int handle_idx, uint64_t offset, uint8_t* dst, size_t nbytes) {
        size_t done = 0;
        while (done < nbytes) {
#ifdef _WIN32
            HANDLE hf = lf.handles[handle_idx % kIoThreads];
            if (hf == INVALID_HANDLE_VALUE) hf = lf.handles[0];
            OVERLAPPED ov{};
            const uint64_t cur = offset + done;
            ov.Offset = (DWORD) (cur & 0xFFFFFFFFULL);
            ov.OffsetHigh = (DWORD) (cur >> 32);
            DWORD got = 0;
            const DWORD want = (DWORD) std::min<size_t>(nbytes - done, 0x40000000ULL);
            if (!ReadFile(hf, dst + done, want, &got, &ov) || got == 0) return false;
            done += (size_t) got;
#else
            (void) handle_idx;
            const ssize_t got = pread(lf.fd, dst + done, nbytes - done, (off_t) (offset + done));
            if (got <= 0) return false;
            done += (size_t) got;
#endif
        }
        return true;
    }

    void init_from_env() {
        const char* env = std::getenv("BASALT_FLUID_Q8_DIRS");
        if (env == nullptr || env[0] == '\0') return;
        std::vector<std::string> dirs;
        std::string cur;
        for (const char* p = env; ; ++p) {
            if (*p == ';' || *p == ',' || *p == '\0') {
                if (!cur.empty()) dirs.push_back(cur);
                cur.clear();
                if (*p == '\0') break;
            } else {
                cur.push_back(*p);
            }
        }
        // Bounded RAM LRU arena (minimum 100 slots = 319 MiB > max 64 experts/batch; up to 6144 MiB)
        lru_cap_ = 100;
        if (const char* rmb = std::getenv("BASALT_FLUID_RAM_MB")) {
            const long long mb = std::atoll(rmb);
            if (mb >= 320 && mb <= 6144) {
                lru_cap_ = std::max(100, (int) ((mb * 1024ULL * 1024ULL) / kExpertBytes));
            }
        }
        lru_arena_.resize((size_t) lru_cap_ * kExpertBytes);
        lru_map_.reserve((size_t) lru_cap_ * 2);
        for (int l = 0; l < kMaxLayers; ++l) {
            char fname[32];
            std::snprintf(fname, sizeof fname, "layer_%02d.q8bin", l);
            for (const auto& d : dirs) {
                std::filesystem::path fp = std::filesystem::path(d) / fname;
                std::error_code ec;
                if (!std::filesystem::exists(fp, ec)) continue;
                if (std::filesystem::file_size(fp, ec) != kLayerBytes) continue;
                if (open_layer_file(l, fp.string())) {
                    ++n_loaded_;
                    break;
                }
            }
        }
        if (n_loaded_ > 0) {
            io_workers_.reserve(kIoThreads - 1);
            for (int w = 0; w < kIoThreads - 1; ++w) {
                io_workers_.emplace_back(&FluidQ8Manager::io_worker_loop, this, w);
            }
        }
        std::fprintf(stderr,
                     "basalt fluid_q8: opened %d layer sidecars via QD=%d parallel Standby-safe pread (lru_slots=%d, %.1f MiB)\n",
                     n_loaded_, kIoThreads, lru_cap_, (double) lru_arena_.size() / (1024.0 * 1024.0));
        std::fflush(stderr);
    }

    bool open_layer_file(int l, const std::string& path) {
#ifdef _WIN32
        for (int h = 0; h < kIoThreads; ++h) {
            HANDLE hf = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                    FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
            if (hf == INVALID_HANDLE_VALUE) {
                if (h == 0) return false;
                files_[l].handles[h] = INVALID_HANDLE_VALUE;
            } else {
                files_[l].handles[h] = hf;
            }
        }
        return true;
#else
        int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        files_[l].fd = fd;
        return true;
#endif
    }
};

inline FluidQ8Manager& fluid_q8_manager() { return FluidQ8Manager::instance(); }

}  // namespace basalt::core
