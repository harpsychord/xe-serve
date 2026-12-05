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
    cache.insert(p2, (void*)0x9abc, 2048);      // 48 + 32 = 80 > 64 -> evict
    assert(cache.cached_tokens() <= 64);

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
