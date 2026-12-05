#pragma once
// ============================================================================
// KV prefix cache — storage, keying, and eviction layer (ADR-008).
//
// xe-serve's OpenAI surface is stateless: every /v1/chat/completions call
// re-prefills the whole prompt, so a shared prefix (system prompt, tool defs,
// conversation history) is recomputed identically on every turn. This module
// adds server-side prefix caching with no API change.
//
// How it keys: the prompt's token ids are split into fixed-size blocks. Each
// block is identified by a 64-bit hash chained with its parent, so a block hash
// encodes the entire token prefix up to that block. Two prompts that share a
// prefix share a chain of block hashes. On a request we find the deepest cached
// block, restore the engine state the engine saved at that boundary, and
// prefill only the uncached suffix.
//
// Division of labor (see ADR-008 §3):
//   - THIS module owns keying, the bounded pool, LRU eviction, and longest-prefix
//     lookup. It never interprets or frees engine state: insert() hands back the
//     checkpoints it evicted (or rejected) and the engine frees their handles.
//   - The ENGINE (qwen4_model.cpp) owns saving/restoring its device state
//     (GDN S_state, QSA k/v, PLE, MTP, drafter). A checkpoint carries an opaque
//     state_handle the engine allocates and frees; the cache only holds it.
//
// STATUS: first increment. This file is self-contained and does not yet touch
// the request path. It has NOT been compiled in this workspace (no Level-Zero /
// ocloc here); it must be built and parity-tested on the target Intel Xe2 box.
// Verification gates are listed in ADR-008 §6-7 and KV_PREFILL_CACHING_REVIEW.md.
// ============================================================================

#include <cstdint>
#include <cstring>
#include <list>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <vector>

namespace xe2 {

struct KvPrefixCacheConfig {
    int      block_size = 16;        // tokens per block; prefix-match granularity
    size_t   max_tokens = 32768;     // bounded pool capacity, in cached tokens
    uint64_t model_seed = 0;         // mixes model identity into every chain hash
    int      max_concurrent_pins = 0;// TODO(ADR-008 §4): pinned/in-use guard
};

// One saved engine state at a block boundary.
struct KvPrefixCheckpoint {
    uint64_t         chain_hash   = 0; // hash chain through this block
    size_t           token_end    = 0; // absolute token index covered (exclusive)
    std::vector<int> prefix_tokens;    // full prefix token ids [0, token_end)
    void*            state_handle = nullptr; // engine-owned device state (opaque)
    size_t           state_bytes  = 0;
    bool             pinned       = false;    // never evict while a job uses it
};

class KvPrefixCache {
public:
    explicit KvPrefixCache(KvPrefixCacheConfig cfg) : cfg_(cfg) {}

    // Longest cached prefix for `tokens`. Returns the checkpoint whose block
    // covers the most tokens, verified against the stored prefix (guards hash
    // collisions). nullopt when nothing matches. Not const: a hit refreshes LRU.
    std::optional<KvPrefixCheckpoint> lookup(const std::vector<int>& tokens) {
        std::lock_guard<std::mutex> lk(mu_);
        const int B = cfg_.block_size;
        if (B <= 0 || tokens.empty()) return std::nullopt;

        const size_t n_full_blocks = tokens.size() / (size_t)B;
        uint64_t h = cfg_.model_seed;
        std::optional<KvPrefixCheckpoint> best;

        for (size_t b = 0; b < n_full_blocks; ++b) {
            h = hash_block(h, tokens.data() + (size_t)b * B, B);
            auto it = by_hash_.find(h);
            if (it == by_hash_.end()) continue;          // no cache at this block
            const KvPrefixCheckpoint& cp = it->second;
            if (cp.token_end != (b + 1) * (size_t)B) continue; // defensive
            if (!tokens_match(cp.prefix_tokens, tokens.data(), cp.token_end)) continue; // collision
            best = cp;                                   // keep going for a deeper match
            touch(h);                                   // LRU: this block is now newest
        }
        return best;
    }

    // Record a checkpoint after the engine has prefilled exactly `prefix_tokens`
    // and saved its state into `state_handle`. `token_end` must equal
    // prefix_tokens.size(). Replaces any checkpoint with the same chain hash.
    // Returns the checkpoints removed by replacement or LRU eviction: the caller
    // owns the device state and MUST free the returned state_handles (this module
    // never interprets or frees engine memory).
    std::vector<KvPrefixCheckpoint> insert(std::vector<int> prefix_tokens, void* state_handle, size_t state_bytes) {
        std::vector<KvPrefixCheckpoint> evicted;
        std::lock_guard<std::mutex> lk(mu_);
        const int B = cfg_.block_size;
        if (B <= 0 || prefix_tokens.empty() || prefix_tokens.size() % (size_t)B != 0) {
            // Rejected: hand the state back so the caller can free it.
            KvPrefixCheckpoint cp;
            cp.state_handle = state_handle;
            cp.state_bytes = state_bytes;
            evicted.push_back(std::move(cp));
            return evicted;
        }

        uint64_t h = cfg_.model_seed;
        for (size_t off = 0; off < prefix_tokens.size(); off += (size_t)B) {
            h = hash_block(h, prefix_tokens.data() + off, B);
        }
        const size_t token_end = prefix_tokens.size();

        // Replace existing entry for this hash, if any.
        auto existing = by_hash_.find(h);
        if (existing != by_hash_.end()) {
            cached_tokens_ -= existing->second.token_end;
            lru_.remove(existing->first);
            evicted.push_back(std::move(existing->second));
            by_hash_.erase(existing);
        }

        KvPrefixCheckpoint cp;
        cp.chain_hash   = h;
        cp.token_end    = token_end;
        cp.prefix_tokens = std::move(prefix_tokens);
        cp.state_handle = state_handle;
        cp.state_bytes  = state_bytes;
        cp.pinned       = false;

        by_hash_.emplace(h, cp);
        lru_.push_front(h);
        cached_tokens_ += token_end;

        evict_if_over_budget(evicted);
        return evicted;
    }

    size_t cached_tokens() const {
        std::lock_guard<std::mutex> lk(mu_);
        return cached_tokens_;
    }

    size_t checkpoint_count() const {
        std::lock_guard<std::mutex> lk(mu_);
        return by_hash_.size();
    }

    // Drop all bookkeeping. The engine is responsible for freeing any device
    // state the removed checkpoints pointed at.
    void clear() {
        std::lock_guard<std::mutex> lk(mu_);
        by_hash_.clear();
        lru_.clear();
        cached_tokens_ = 0;
    }

private:
    // FNV-1a-style block hash chained with the parent. Not cryptographic; a hit
    // is always verified against the stored prefix_tokens before use.
    static uint64_t hash_block(uint64_t parent, const int* toks, int n) {
        uint64_t h = parent ^ 0xcbf29ce484222325ULL;
        for (int i = 0; i < n; ++i) {
            h ^= (uint64_t)(uint32_t)toks[i];
            h *= 0x100000001B3ULL;
        }
        return h;
    }

    static bool tokens_match(const std::vector<int>& a, const int* b, size_t n) {
        return a.size() == n && std::memcmp(a.data(), b, n * sizeof(int)) == 0;
    }

    void touch(uint64_t h) { lru_.remove(h); lru_.push_front(h); }

    // LRU eviction: drop the least-recently-used unpinned checkpoint until under
    // the token budget. Evicted checkpoints are appended to `evicted` so the
    // caller (engine side) can free their device state; this module never frees
    // engine memory. Stops if everything remaining is pinned.
    void evict_if_over_budget(std::vector<KvPrefixCheckpoint>& evicted) {
        while (cached_tokens_ > cfg_.max_tokens && !lru_.empty()) {
            uint64_t victim = 0;
            bool found = false;
            for (auto it = lru_.rbegin(); it != lru_.rend(); ++it) { // LRU sits at the back
                auto entry = by_hash_.find(*it);
                if (entry == by_hash_.end()) continue;   // stale list entry
                if (entry->second.pinned) continue;      // never evict in-use
                victim = *it;
                found = true;
                break;
            }
            if (!found) break; // all remaining are pinned; stop rather than spin
            auto entry = by_hash_.find(victim);
            cached_tokens_ -= entry->second.token_end;
            evicted.push_back(std::move(entry->second));
            by_hash_.erase(entry);
            lru_.remove(victim);
        }
    }

    KvPrefixCacheConfig cfg_;
    std::unordered_map<uint64_t, KvPrefixCheckpoint> by_hash_;
    std::list<uint64_t> lru_;              // front = most recently used
    size_t cached_tokens_ = 0;
    mutable std::mutex mu_;
};

} // namespace xe2