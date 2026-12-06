#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <cstdlib>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace xe2 {

// Complete per-rank hybrid state snapshot for Qwen4-35B-A3B at exact prefix length `len` (tokens [0..len-1]).
// Covers every mutable GPU buffer read by subsequent forward_batch / mtp_forward calls:
//   - Layer 1 PLE conv1d ring
//   - 30 GDN linear layers: recurrent S_state + conv_ring
//   - 10 QSA sparse-attention layers: k_cache[0..len-1], v_cache[0..len-1], idx_raw_k_ring, idx_k_pool[0..ceil(len/4)-1]
//   - Optional rank-0 MTP layer: k_cache, v_cache, idx_raw_k_ring, idx_k_pool
struct Q4RankSnapshot {
    int len = 0;
    bool has_mtp = false;
    std::vector<uint8_t> ple_conv_ring;
    std::vector<std::vector<uint8_t>> S_state;        // [num_layers] (non-empty for linear layers)
    std::vector<std::vector<uint8_t>> conv_ring;      // [num_layers]
    std::vector<std::vector<uint8_t>> k_cache;        // [num_layers] (non-empty for QSA layers)
    std::vector<std::vector<uint8_t>> v_cache;        // [num_layers]
    std::vector<std::vector<uint8_t>> idx_raw_k_ring; // [num_layers]
    std::vector<std::vector<uint8_t>> idx_k_pool;     // [num_layers]
    std::vector<uint8_t> mtp_k_cache;
    std::vector<uint8_t> mtp_v_cache;
    std::vector<uint8_t> mtp_idx_raw_k_ring;
    std::vector<uint8_t> mtp_idx_k_pool;

    size_t bytes() const {
        size_t tot = ple_conv_ring.size() + mtp_k_cache.size() + mtp_v_cache.size() +
                     mtp_idx_raw_k_ring.size() + mtp_idx_k_pool.size();
        for (const auto& v : S_state) tot += v.size();
        for (const auto& v : conv_ring) tot += v.size();
        for (const auto& v : k_cache) tot += v.size();
        for (const auto& v : v_cache) tot += v.size();
        for (const auto& v : idx_raw_k_ring) tot += v.size();
        for (const auto& v : idx_k_pool) tot += v.size();
        return tot;
    }
};

struct Q4PrefixEntry {
    std::vector<int32_t> tokens;
    bool has_mtp = false;
    bool has_dflash = false;
    // True when the capturing run had a vision context active, so gather_host_inputs filled
    // h_mrope_stage_ for every token and set mrope_step_active_. A text-only run leaves both alone.
    // Before the first image token compute_mrope_positions assigns pos_t/pos_h/pos_w the plain
    // sequential index, but the kernel still takes the mrope path, and the two are not proven
    // bit-identical. Entries therefore live in separate namespaces and find_best requires the flag
    // to match the restoring request. See tests/test_vision_prefix_cache.py (gate V3).
    bool mrope_active = false;
    // System-boundary split (Tier2CheckpointPlan) that was in force when this state was computed, 0 when
    // the captured rows were all processed as plain 64-row blocks. Restoring is only bit-exact for a
    // request that groups the GDN rows the same way below the restore point (q4_split_compatible).
    int split_len = 0;
    std::vector<Q4RankSnapshot> ranks;
    std::vector<std::vector<uint8_t>> df_k_cache; // [num_df_layers] when has_dflash
    std::vector<std::vector<uint8_t>> df_v_cache;
    uint64_t lru_tick = 0;
    size_t total_bytes = 0;

    void recompute_bytes() {
        size_t tot = tokens.size() * sizeof(int32_t);
        for (const auto& r : ranks) tot += r.bytes();
        for (const auto& v : df_k_cache) tot += v.size();
        for (const auto& v : df_v_cache) tot += v.size();
        total_bytes = tot;
    }
};

// Tracks the exact committed token sequence currently resident in a live GPU slot (Tier-1 zero-copy reuse).
struct Q4LiveSlotState {
    std::vector<int32_t> tokens;
    bool has_mtp = false;
    bool has_dflash = false;
    bool valid = false;
    uint64_t last_used_tick = 0;

    void invalidate() {
        tokens.clear();
        has_mtp = false;
        has_dflash = false;
        valid = false;
    }

    // Returns exact strict-prefix match length (always < prompt.size() so >= 1 fresh token runs for logits), or 0.
    int match_strict_prefix(const std::vector<int>& prompt, bool need_mtp, bool need_dflash) const {
        if (!valid || tokens.empty()) return 0;
        if (need_mtp && !has_mtp) return 0;
        if (need_dflash && !has_dflash) return 0;
        const size_t n = tokens.size();
        if (n >= prompt.size()) return 0;
        if (std::memcmp(tokens.data(), prompt.data(), n * sizeof(int32_t)) != 0) return 0;
        return (int)n;
    }
};

// ---------------------------------------------------------------------------
// Tier-2 mid-prompt checkpointing.
//
// A snapshot is restored as the START of a fresh prefill chunk, so it reproduces the run that produced
// it bit for bit only if it was also taken at the END of a chunk there, with the GDN linear-attention
// rows grouped the same way: the WY recurrence (M >= 64) works in 64-row chunks relative to the launch
// start. Every chunk cap in xe-serve is a multiple of 64, so chunk boundaries are invisible to a
// snapshot; the system boundary is not 64-aligned and has to be forced.
//
//   system checkpoint  S = the request's system prompt + tool definitions (http_server.cpp), when Tier-2
//                      is active and S >= 256: every prefill of that prompt ends a chunk exactly at S,
//                      cached or not, and the request that passes S first snapshots there. Two requests
//                      sharing the system prompt but diverging in the user turn then reuse the state at
//                      S, and the continuation is chunked like a cold run.
//   ladder checkpoint  prompts reaching 8192 tokens: at the first natural boundary at or past each
//                      8192 * 2^j rung (no forced split).
//   tail checkpoint    a request with a system boundary whose prompt does not end on a natural boundary:
//                      the last natural boundary >= 64 tokens before the end, so the next turn resumes
//                      from a boundary a cold run also has.
//
// "Natural" means 64-row aligned: a multiple of 64 before the system split, S + 64k after it
// (q4_natural_boundary). A run that itself started from a non-natural length (a live slot or a legacy
// end-of-prompt snapshot at an arbitrary n_prompt) groups its rows relative to that point, so nothing
// it captures is reproducible elsewhere: it takes no mid-prompt snapshot, and a request with a system
// boundary only restores natural-boundary entries. Requests without a system boundary keep the
// historical behaviour: any stored strict prefix may be restored.
// ---------------------------------------------------------------------------
class Q4PrefixCache;

inline bool q4_natural_boundary(int len, int split) {
    return (split > 0 && len >= split) ? ((len - split) % 64) == 0 : (len % 64) == 0;
}

struct Tier2CheckpointPlan {
    static constexpr int kMinSystemPrefix = 256;   // shorter system prefixes: no system checkpoint
    static constexpr int kTailMargin      = 64;    // the tail stays at least this far from the end
    static constexpr int64_t kLadderBase  = 8192;  // first ladder rung, doubling afterwards

    int n_prompt = 0;
    int system_len = 0;     // system boundary this request declares and its entries carry (0: none)
    int split_at = 0;       // boundary clamp_chunk_end forces (0: none)
    bool can_save = false;  // Tier-2 active and this run started on a natural boundary: snapshots are reproducible
    bool tail_on = false;
    int64_t next_ladder = 0;
    // Upper bound on any snapshot length this plan may store or restore. For a multimodal request this
    // is the position of the first <|image_pad|> token: state at or before that index was computed
    // without any vision embedding and is safe to reuse for any image, state at or after it is not.
    // INT_MAX when the request carries no image. 0 means fail closed (no reusable prefix at all).
    int vision_limit = std::numeric_limits<int>::max();

    static Tier2CheckpointPlan make(const Q4PrefixCache* cache, int n_prompt, int cached_tokens,
                                    int system_prefix_tokens, int first_image_pos = -1);

    // Diagnostic only: XE_TIER2_NO_CAPTURE keeps the forced chunk split but refuses every snapshot.
    // It separates "the split changed the numerics" from "the capture changed the numerics", which
    // XE_NO_TIER2_MID cannot do because it disables both at once.
    static bool captures_disabled() {
        static const bool v = (std::getenv("XE_TIER2_NO_CAPTURE") != nullptr);
        return v;
    }

    // End of the chunk that starts at `pos` when the caller's cap allows `max_end`.
    int clamp_chunk_end(int pos, int max_len) const {
        return (split_at > pos && pos + max_len > split_at) ? (split_at - pos) : max_len;
    }

    // The system split an entry captured at `len` must carry (0: its rows saw plain 64-row blocks).
    int split_len_for(int len) const { return (system_len > 0 && len >= system_len) ? system_len : 0; }

    // Whether the caller's end-of-prompt snapshot is worth storing: always for a request without a
    // system boundary (historical behaviour), otherwise only from a reproducible run onto a boundary.
    // Never past the vision boundary: a snapshot spanning an image must not be stored.
    bool keep_end_entry(int len) const {
        if (len > vision_limit) return false;
        if (captures_disabled()) return false;
        return system_len == 0 || (can_save && q4_natural_boundary(len, system_len));
    }

    // Snapshot length to take now that the non-last chunk ending at `len` has run (MTP / drafter
    // feed included), or 0. `chunk_cap` is the cap the next chunk would run under.
    int checkpoint_len(int len, int chunk_cap) {
        if (!can_save || len <= 0 || len >= n_prompt) return 0;
        if (len > vision_limit) return 0;
        if (captures_disabled()) return 0;
        if (split_at > 0 && len == split_at) return len;
        if (len >= next_ladder) {
            while (next_ladder <= len) next_ladder *= 2;
            return len;
        }
        if (tail_on && len < n_prompt - kTailMargin && (n_prompt - kTailMargin - len) < chunk_cap) return len;
        return 0;
    }
};

// May a request whose prefill runs with system split `req_split` (0: none) restore a state of
// `entry_len` tokens captured under `entry_split` and still be bit-exact against its own cold run?
//   same split, none:         yes, any length (historical end-of-prompt snapshots).
//   same system split:        only at a natural boundary of that split.
//   otherwise:                only a 64-row boundary inside the region both processed as plain blocks.
inline bool q4_split_compatible(int entry_len, int entry_split, int req_split) {
    if (entry_split == req_split) return req_split == 0 || q4_natural_boundary(entry_len, req_split);
    const auto plain_limit = [](int s) { return s > 0 ? (s & ~63) : std::numeric_limits<int>::max(); };
    return (entry_len % 64) == 0 && entry_len <= plain_limit(entry_split) && entry_len <= plain_limit(req_split);
}

class Q4PrefixCache {
    mutable std::mutex mu_;
    bool enabled_ = true;
    size_t max_bytes_ = 0;
    size_t cur_bytes_ = 0;
    uint64_t tick_ = 0;
    std::vector<std::shared_ptr<Q4PrefixEntry>> entries_;
    // Smallest prefix length whose snapshot exceeded max_bytes_, per (has_mtp, has_dflash).
    int min_rejected_len_[2][2] = {{std::numeric_limits<int>::max(), std::numeric_limits<int>::max()},
                                   {std::numeric_limits<int>::max(), std::numeric_limits<int>::max()}};

    void record_rejected(const Q4PrefixEntry& e) {
        int& m = min_rejected_len_[e.has_mtp ? 1 : 0][e.has_dflash ? 1 : 0];
        m = std::min(m, (int)e.tokens.size());
    }

public:
    uint64_t hits_live = 0;
    uint64_t hits_snap = 0;
    uint64_t misses = 0;
    uint64_t saved_tokens = 0;

    // Auto-select host-RAM LRU budget from /proc/meminfo MemAvailable:
    //   - < 8 GiB available -> 0 MiB (safe on 8-16 GB RAM hosts; Tier-1 live GPU slot reuse still stays ON!)
    //   - >= 8 GiB available -> min(4096 MiB, 25% of MemAvailable)
    static size_t auto_budget_bytes() {
        std::ifstream f("/proc/meminfo");
        std::string line;
        size_t avail_kb = 0;
        while (std::getline(f, line)) {
            if (line.rfind("MemAvailable:", 0) == 0) {
                unsigned long long kb = 0;
                if (std::sscanf(line.c_str() + 13, "%llu", &kb) == 1) avail_kb = (size_t)kb;
                break;
            }
        }
        size_t avail_bytes = avail_kb * 1024ULL;
        if (avail_bytes < (8ULL << 30)) return 0;
        size_t quarter = avail_bytes / 4;
        size_t cap = 4096ULL << 20;
        return std::min(quarter, cap);
    }

    Q4PrefixCache(bool enabled = true, int64_t budget_mb = -1) : enabled_(enabled) {
        if (!enabled_ || budget_mb == 0) return;
        max_bytes_ = auto_budget_bytes();
        if (budget_mb > 0) {
            const size_t requested_bytes = (size_t)budget_mb << 20;
            if (requested_bytes > max_bytes_) {
                std::fprintf(stderr, "[prefix-cache] Clamping --prefix-cache-mb %lld to %zu MiB for available RAM\n",
                             (long long)budget_mb, max_bytes_ >> 20);
            } else {
                max_bytes_ = requested_bytes;
            }
        }
    }

    bool enabled() const { return enabled_; }
    size_t max_bytes() const { return max_bytes_; }
    size_t cur_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return cur_bytes_;
    }
    size_t size() const {
        std::lock_guard<std::mutex> lk(mu_);
        return entries_.size();
    }

    bool should_save(int n_prompt, int matched_len) const {
        if (!enabled_ || max_bytes_ == 0) return false;
        if (n_prompt < 32) return false;
        return (n_prompt - matched_len) >= 16;
    }

    // False when a snapshot of this length (or a longer one) is known not to fit the budget: the
    // capture (a device sync plus a host copy) can be skipped.
    bool len_possible(int len, bool need_mtp, bool need_dflash) const {
        std::lock_guard<std::mutex> lk(mu_);
        return len < min_rejected_len_[need_mtp ? 1 : 0][need_dflash ? 1 : 0];
    }

    // Exact-key lookup: an entry whose first `len` tokens are `tokens` and whose flags match is stored.
    bool contains(const std::vector<int32_t>& tokens, int len, bool with_mtp, bool with_dflash) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (len <= 0 || (size_t)len > tokens.size()) return false;
        for (const auto& e : entries_) {
            if (e->has_mtp == with_mtp && e->has_dflash == with_dflash && (int)e->tokens.size() == len &&
                std::memcmp(e->tokens.data(), tokens.data(), (size_t)len * sizeof(int32_t)) == 0) {
                return true;
            }
        }
        return false;
    }

    // Longest stored entry whose tokens are a strict prefix of `prompt` and that `req_split` (the
    // request's Tier2CheckpointPlan::system_len, 0 when none) may restore bit-exactly.
    // `max_len` bounds the restorable prefix length. For a multimodal request that is the position of
    // the first <|image_pad|> token, so only state computed entirely before any vision embedding can
    // be restored. Pass std::numeric_limits<int>::max() for a text-only request.
    // `req_mrope` must match the capturing run's mode (Q4PrefixEntry::mrope_active).
    std::shared_ptr<const Q4PrefixEntry> find_best(const std::vector<int>& prompt,
                                                   bool need_mtp, bool need_dflash, int req_split = 0,
                                                   int max_len = std::numeric_limits<int>::max(),
                                                   bool req_mrope = false) {
        if (!enabled_ || max_bytes_ == 0 || prompt.size() < 2) return nullptr;
        std::lock_guard<std::mutex> lk(mu_);
        std::shared_ptr<Q4PrefixEntry> best;
        size_t best_len = 0;
        for (auto& e : entries_) {
            if (need_mtp && !e->has_mtp) continue;
            if (need_dflash && !e->has_dflash) continue;
            if (e->mrope_active != req_mrope) continue;
            const size_t n = e->tokens.size();
            if (n == 0 || n >= prompt.size() || n <= best_len) continue;
            if ((int)n > max_len) continue;
            if (!q4_split_compatible((int)n, e->split_len, req_split)) continue;
            if (std::memcmp(e->tokens.data(), prompt.data(), n * sizeof(int32_t)) == 0) {
                best_len = n;
                best = e;
            }
        }
        if (best) best->lru_tick = ++tick_;
        return best;
    }

    bool put(std::shared_ptr<Q4PrefixEntry> entry) {
        if (!enabled_ || max_bytes_ == 0 || !entry || entry->tokens.empty()) return false;
        entry->recompute_bytes();
        std::lock_guard<std::mutex> lk(mu_);
        if (entry->total_bytes > max_bytes_) {
            // Snapshot bytes only grow with the prefix length: a longer capture cannot fit either.
            record_rejected(*entry);
            return false;
        }
        // Replace existing entry with identical key (tokens, has_mtp, has_dflash, mrope mode)
        for (size_t i = 0; i < entries_.size(); ++i) {
            const auto& e = entries_[i];
            if (e->has_mtp == entry->has_mtp && e->has_dflash == entry->has_dflash &&
                e->mrope_active == entry->mrope_active &&
                e->tokens.size() == entry->tokens.size() &&
                std::memcmp(e->tokens.data(), entry->tokens.data(), e->tokens.size() * sizeof(int32_t)) == 0) {
                cur_bytes_ -= e->total_bytes;
                entries_.erase(entries_.begin() + (ptrdiff_t)i);
                break;
            }
        }
        // Evict LRU entries until entry fits within max_bytes_
        while (!entries_.empty() && cur_bytes_ + entry->total_bytes > max_bytes_) {
            size_t victim = 0;
            for (size_t i = 1; i < entries_.size(); ++i) {
                if (entries_[i]->lru_tick < entries_[victim]->lru_tick) victim = i;
            }
            cur_bytes_ -= entries_[victim]->total_bytes;
            entries_.erase(entries_.begin() + (ptrdiff_t)victim);
        }
        if (cur_bytes_ + entry->total_bytes > max_bytes_) return false;
        entry->lru_tick = ++tick_;
        cur_bytes_ += entry->total_bytes;
        entries_.push_back(std::move(entry));
        return true;
    }

    void clear() {
        std::lock_guard<std::mutex> lk(mu_);
        entries_.clear();
        cur_bytes_ = 0;
    }
};

inline Tier2CheckpointPlan Tier2CheckpointPlan::make(const Q4PrefixCache* cache, int n_prompt,
                                                     int cached_tokens, int system_prefix_tokens,
                                                     int first_image_pos) {
    Tier2CheckpointPlan p;
    p.n_prompt = n_prompt;
    // Set before every early return so a disabled cache still cannot store past the vision boundary.
    p.vision_limit = (first_image_pos < 0) ? std::numeric_limits<int>::max() : first_image_pos;
    // XE_NO_TIER2_MID keeps the pre-split numerics and the end-of-prompt-only snapshots of earlier
    // builds (parity A/B switch).
    static const bool disabled = (std::getenv("XE_NO_TIER2_MID") != nullptr);
    if (disabled || !cache || !cache->enabled() || cache->max_bytes() == 0 || n_prompt <= 0) return p;
    if (system_prefix_tokens >= kMinSystemPrefix && system_prefix_tokens < n_prompt) {
        p.system_len = system_prefix_tokens;
        if (cached_tokens < system_prefix_tokens) p.split_at = system_prefix_tokens;
    }
    p.can_save = q4_natural_boundary(cached_tokens, p.system_len);
    // A prompt that ends on a natural boundary is served by its own end-of-prompt snapshot.
    p.tail_on = p.can_save && p.system_len > 0 && (n_prompt > p.system_len + kTailMargin) && !q4_natural_boundary(n_prompt, p.system_len);
    p.next_ladder = p.can_save ? kLadderBase : 0;
    return p;
}

} // namespace xe2
