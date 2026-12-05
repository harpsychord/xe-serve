#pragma once
// ============================================================================
// Qwen4 KV prefix cache manager (ADR-008).
//
// Ties KvPrefixCache (host-side keying, bounded pool, LRU eviction —
// kv_prefix_cache.hpp) to the engine's device-state snapshot save/restore
// (Qwen4Engine::save_prefix_state / restore_prefix_state — qwen4_model.cpp,
// layout from qwen4_state_snapshot.hpp).
//
// Threading: every cache operation runs on the engine's single worker thread
// (Qwen4BatchScheduler::run_loop or the session runner). Lookup, restore,
// checkpoint insert, and eviction-driven frees are therefore never concurrent,
// so the pinned/in-use guard in KvPrefixCacheConfig is not needed for this
// wiring. Restore completes before the next insert can evict anything.
//
// TP: each rank owns its own KvPrefixCache and its own snapshot blocks (the
// engine state is sharded per rank; the MTP layer exists on rank 0 only).
// Ranks see an identical insert/lookup sequence (same token ids, same
// boundaries, driven by the same worker thread), so all ranks' caches stay in
// sync; the hit decision is host-side and applied per rank in restore().
//
// Fail-closed (ADR-008 §6): any per-rank miss, throw, or divergence during
// restore returns false and the caller resets and prefills from token 0; a
// save that fails on any rank inserts nothing on any rank. The cache can only
// ever change how much prefill is recomputed, never the output tokens.
//
// Checkpoint boundaries: multiples of the prefill chunk (64-aligned, validated
// by the caller). That keeps the GDN WY 64-token sub-chunk grouping and the
// MTP priming sequence identical to a full recompute. Checkpoints are taken
// after NON-LAST prefill chunks only: the last chunk's MTP priming consumes
// the generated first token, so its state is not a pure function of the
// prefix. Restoring stale MTP rows can cost draft acceptance but never tokens
// (MTP verification is exact).
//
// DFlash-2: the drafter's context rings / kv_i8 are NOT covered by the
// snapshot. Callers running the DFlash-2 drafter must not use the cache
// (run_qwen4_any skips it on that path; the batch scheduler never uses it).
// ============================================================================

#include "kv_prefix_cache.hpp"
#include "qwen4_model.hpp"
#include <cstdint>
#include <cstdio>
#include <memory>
#include <vector>

namespace xe2 {

// Per-rank engine pointers for a cache-managed engine surface.
inline std::vector<Qwen4Engine*> qwen4_kv_rank_ptrs(Qwen4Engine& e) { return { &e }; }
inline std::vector<Qwen4Engine*> qwen4_kv_rank_ptrs(Qwen4TPGroup& g) {
    std::vector<Qwen4Engine*> v;
    v.reserve(g.ranks_.size());
    for (auto& r : g.ranks_) v.push_back(r.get());
    return v;
}

struct Qwen4KvCacheMgr {
    bool enabled = false;
    size_t pool_tokens = 0;
    std::vector<std::unique_ptr<KvPrefixCache>> caches; // [tp rank]

    // tp_size: engine ranks. pool_tokens_in: bounded pool budget in cached
    // tokens (0 or < 16 disables). model_seed mixes model identity into every
    // block-chain hash.
    void init(int tp_size, size_t pool_tokens_in, uint64_t model_seed) {
        pool_tokens = pool_tokens_in;
        enabled = (pool_tokens_in >= 16) && tp_size >= 1;
        if (!enabled) return;
        caches.clear();
        caches.reserve((size_t)tp_size);
        for (int r = 0; r < tp_size; ++r) {
            KvPrefixCacheConfig cfg;
            cfg.block_size = 16; // divides every checkpoint boundary (multiples of 64)
            cfg.max_tokens = pool_tokens_in;
            cfg.model_seed = model_seed;
            caches.push_back(std::make_unique<KvPrefixCache>(cfg));
        }
        std::fprintf(stderr, "[kv-cache] enabled: pool=%zu tokens, block=16, ranks=%d\n",
                     pool_tokens, tp_size);
    }

    // Host-side hit decision: returns the cached token_end (> 0) or 0 on miss.
    // The caller must treat a hit of token_end >= prompt length as a miss (a
    // full-prompt hit leaves no forward pass to produce the first token).
    int lookup(const std::vector<int>& tokens) const {
        if (!enabled || caches.empty()) return 0;
        auto hit = caches[0]->lookup(tokens);
        return hit.has_value() ? (int)hit->token_end : 0;
    }

    // Restores the full rank state at the prefix boundary into the currently
    // selected slot(s); the caller selects the slot first. Also assigns each
    // rank's token_history_ to the prefix tokens. Returns false (fail-closed)
    // if any rank misses or throws; the caller must then reset and prefill
    // from token 0. A partially restored state is neutralized by that reset.
    template <typename EngineT>
    bool restore(EngineT& engine, const std::vector<int>& tokens, int token_end) {
        if (!enabled || token_end <= 0 || token_end > (int)tokens.size()) return false;
        auto ranks = qwen4_kv_rank_ptrs(engine);
        if (ranks.size() != caches.size()) return false;
        try {
            for (size_t r = 0; r < ranks.size(); ++r) {
                auto cp = caches[r]->lookup(tokens);
                if (!cp.has_value() || (int)cp->token_end != token_end) return false; // rank divergence
                ranks[r]->restore_prefix_state(cp->state_handle, token_end);
                ranks[r]->token_history_.assign(tokens.begin(), tokens.begin() + token_end);
            }
        } catch (...) {
            return false;
        }
        std::fprintf(stderr, "[kv-cache] hit: restored prefix token_end=%d | cache now %zu ckpts, %zu tokens\n",
                     token_end, caches[0]->checkpoint_count(), caches[0]->cached_tokens());
        return true;
    }

    // Saves the full state at the prefix boundary q (exactly q tokens consumed,
    // q a multiple of 64) and inserts it into every rank's cache. Frees blocks
    // that LRU eviction (or a rejected insert) returns. Fail-closed: a save
    // that throws on any rank inserts nothing; rank divergence after a partial
    // insert is resolved fail-closed at restore time.
    template <typename EngineT>
    void checkpoint(EngineT& engine, const std::vector<int>& tokens, int q) {
        if (!enabled || q <= 0 || q > (int)tokens.size() || (q % 64) != 0) return;
        auto ranks = qwen4_kv_rank_ptrs(engine);
        if (ranks.size() != caches.size()) return;
        std::vector<void*> blocks;
        std::vector<size_t> sizes;
        bool ok = true;
        try {
            for (auto* rk : ranks) {
                blocks.push_back(rk->save_prefix_state(q));
                sizes.push_back(rk->prefix_state_bytes(q));
            }
        } catch (...) {
            ok = false;
        }
        if (!ok) {
            for (size_t r = 0; r < blocks.size(); ++r) {
                try { ranks[r]->l0_.free_device(blocks[r]); } catch (...) {}
            }
            return;
        }
        size_t inserted = 0;
        try {
            for (size_t r = 0; r < ranks.size(); ++r) {
                std::vector<int> prefix(tokens.begin(), tokens.begin() + q);
                auto evicted = caches[r]->insert(std::move(prefix), blocks[r], sizes[r]);
                for (const auto& cp : evicted) {
                    if (cp.state_handle) ranks[r]->l0_.free_device(cp.state_handle);
                }
                inserted = r + 1;
            }
        } catch (...) {
            // Rank `inserted`'s insert failed: its block belongs to no cache, so
            // free it. Earlier ranks keep theirs (freed on their eviction). The
            // divergence is fail-closed at restore time.
            if (inserted < ranks.size() && blocks[inserted]) {
                try { ranks[inserted]->l0_.free_device(blocks[inserted]); } catch (...) {}
            }
            return;
        }
        std::fprintf(stderr, "[kv-cache] insert: q=%d, %.1f MiB/rank | cache now %zu ckpts, %zu/%zu tokens\n",
                     q, (double)sizes[0] / 1048576.0, caches[0]->checkpoint_count(),
                     caches[0]->cached_tokens(), pool_tokens);
    }
};

} // namespace xe2