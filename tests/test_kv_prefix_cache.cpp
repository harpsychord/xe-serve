#include "kv_prefix_cache.hpp"
#include "qwen4_state_snapshot.hpp"
#include <cassert>
#include <cstdio>
#include <vector>

int main() {
    using namespace xe2;

    KvPrefixCacheConfig cfg;
    cfg.block_size = 16;
    cfg.max_tokens = 64;
    cfg.model_seed = 0x5EEDBEEFULL;
    KvPrefixCache cache(cfg);

    std::vector<int> t16(16), t32(32);
    for (int i = 0; i < 32; ++i) t32[i] = i;
    for (int i = 0; i < 16; ++i) t16[i] = i;   // t32[0..15] == t16

    cache.insert(t16, (void*)0x1234, 1024);     // 16 tokens
    cache.insert(t32, (void*)0x5678, 2048);     // 32 tokens  (total 48)
    assert(cache.checkpoint_count() == 2);
    assert(cache.cached_tokens() == 48);

    auto hit32 = cache.lookup(t32);
    assert(hit32.has_value());
    assert(hit32->token_end == 32);
    assert(hit32->state_handle == (void*)0x5678);

    auto hit16 = cache.lookup(t16);
    assert(hit16.has_value());
    assert(hit16->token_end == 16);
    assert(hit16->state_handle == (void*)0x1234);

    std::vector<int> other(32, 42);
    assert(!cache.lookup(other).has_value());

    std::vector<int> p2(32); for (int i=0;i<32;++i) p2[i]=1000+i;
    auto evicted = cache.insert(p2, (void*)0x9abc, 2048);   // 48 + 32 = 80 > 64 -> evict
    assert(cache.cached_tokens() <= 64);
    // insert() must hand back every checkpoint it removed (replacement or LRU)
    // so the engine side can free the device state.
    size_t evicted_tokens = 0;
    for (const auto& cp : evicted) evicted_tokens += cp.token_end;
    assert(!evicted.empty());
    assert(cache.cached_tokens() + evicted_tokens == 80); // 48 held + 32 handed back

    // Snapshot size arithmetic (Qwen4-shaped dims, some GDN + one PLE + MTP).
    Qwen4SnapshotDims d;
    d.num_layers = 40; d.has_mtp = true; d.max_seq = 32768;
    bool is_linear[40] = {};
    bool is_ple[40] = {};
    is_linear[0] = is_linear[2] = is_linear[4] = true;
    is_ple[1] = true;
    size_t L = 2048;
    size_t bytes = qwen4_snapshot_bytes_for_layers(d, L, is_linear, is_ple);
    assert(bytes > 0);
    std::printf("snapshot bytes for L=%zu: %zu (%.2f MiB)\n", L, bytes, bytes/1048576.0);

    // Layout (single source of truth for the device block) must agree with the
    // size math, use 64-byte-aligned offsets, and never overlap.
    std::vector<uint8_t> il(40, 0), ip(40, 0);
    for (int l = 0; l < 40; ++l) { il[l] = is_linear[l] ? 1 : 0; ip[l] = is_ple[l] ? 1 : 0; }
    auto segs = qwen4_snapshot_layout(d, L, il, ip);
    size_t total = 0;
    for (const auto& s : segs) {
        assert(s.bytes > 0);
        assert((s.offset % 64) == 0);
        assert(s.offset >= total); // no overlap, in order
        total = s.offset + s.bytes;
    }
    assert(total == bytes);
    // Every layer must appear exactly once per component it owns.
    size_t n_gdn = 0, n_qsa = 0, n_ple = 0, n_mtp = 0, n_mtp_h = 0;
    for (const auto& s : segs) {
        if (s.layer == d.num_layers) { ++n_mtp; continue; }
        if (s.kind == kSnapMtpH) { ++n_mtp_h; continue; }
        if (il[s.layer]) { ++n_gdn; assert(s.kind == kSnapSState || s.kind == kSnapConvRing); }
        else if (s.kind == kSnapPleConvRing) { ++n_ple; }
        else { ++n_qsa; assert(s.kind >= kSnapKCache && s.kind <= kSnapIdxRawKRing); }
    }
    assert(n_gdn == 6);  // 3 GDN layers x 2 segments (S_state + conv_ring)
    assert(n_qsa == 148); // 37 non-GDN layers x 4 segments (k/v/pool/ring)
    assert(n_ple == 1);
    assert(n_mtp == 4);  // k/v/pool/ring for the MTP layer
    assert(n_mtp_h == 1);

    // An all-QSA, no-MTP layout: bytes must scale with L (K/V rows + pool grow).
    d.has_mtp = false;
    bool zl[40] = {}, zp[40] = {};
    size_t b1 = qwen4_snapshot_bytes_for_layers(d, 1024, zl, zp);
    size_t b2 = qwen4_snapshot_bytes_for_layers(d, 2048, zl, zp);
    assert(b2 > b1);
    std::printf("layout checks passed (%zu segments at L=%zu)\n", segs.size(), L);

    std::printf("ALL TESTS PASSED\n");
    return 0;
}

// ---------------------------------------------------------------------------
// Standalone build (this test needs NO Level-Zero / ocloc / GPU):
//   g++ -std=c++20 -Wall -Wextra -I src -o /tmp/kvc_test tests/test_kv_prefix_cache.cpp && /tmp/kvc_test
// It exercises KvPrefixCache (insert / longest-prefix lookup / LRU eviction)
// and the Qwen4 snapshot size arithmetic from qwen4_state_snapshot.hpp.
// The device save/restore path and the request-path wiring are NOT covered
// here; they require the target Intel Xe2 box (ADR-008 §6-7 gates).
// ---------------------------------------------------------------------------
