#pragma once
// ============================================================================
// Qwen4 prefix-snapshot layout + save/restore scaffold (ADR-008).
//
// A prefix cache hit must restore the FULL engine state at the prefix boundary,
// not just KV (ADR-008 §3). This header computes, for a prefix of length L,
// exactly which device buffers a snapshot must carry and how many bytes it is.
// The sizes mirror Qwen4Engine::alloc_scratch_and_kv (qwen4_model.cpp) and
// Qwen4Engine::reset_state (qwen4_model.cpp:1290) field-for-field.
//
// STATUS: the layout/size math below is the single source of truth for the
// snapshot device-block layout. The device save/restore implementation lives in
// qwen4_model.cpp (Qwen4Engine::save_prefix_state / restore_prefix_state) and is
// wired into the request path by the Qwen4KvCacheMgr in qwen4_kv_cache_mgr.hpp.
// It has NOT been compiled or parity-tested in this workspace (no Level-Zero /
// ocloc here); verification gates are ADR-008 §6-7 on the target Intel Xe2 box.
//
// Open questions — resolution status (2026-12-05):
//   - GDN raw_qkv_save / ab_save: RESOLVED — verify-path scratch. They are only
//     written when save_flag=1 (a verify forward), and every commit reads them
//     right after the verify forward that wrote them; they are always overwritten
//     before any later use. Deliberately NOT in the snapshot.
//   - idx_k_pool: RESOLVED — rows are at ABSOLUTE group index (pos >> 2) and a
//     group straddling the chunk start falls back to idx_raw_k_ring[p & 63]
//     (qwen4_qsa_indexer_pool_groups_bf16). Rows [0..ceil(L/4)) plus the full
//     64-row ring are a pure function of the prefix. Rows past the prefix are
//     never read (score/top-k are causally masked by position — the same stale-row
//     invariant reset_state already relies on for k_cache/v_cache).
//   - Drafter: the MTP layer (mtp_layer_ KV/indexer buffers + d_mtp_h_) IS in the
//     snapshot. The DFlash-2 drafter context rings / kv_i8 are NOT covered here;
//     the cache wiring therefore skips any session running the DFlash-2 drafter
//     (the batch scheduler never uses DFlash-2 — it uses built-in MTP only).
// ============================================================================

#include <cstddef>
#include <cstdint>
#include <vector>

namespace xe2 {

// The subset of Qwen4 config / engine sizing needed to compute the snapshot
// layout. Mirrors fields used by alloc_scratch_and_kv.
struct Qwen4SnapshotDims {
    int num_layers        = 40;
    bool has_mtp          = false;
    int max_seq           = 32768;
    int gdn_hk_local      = 16;   // TP-sharded GDN K heads
    int gdn_hv_local      = 32;   // TP-sharded GDN V heads
    int qsa_hkv_local     = 2;    // TP-sharded QSA KV heads
    int head_dim          = 256;  // QSA head dim
    int num_kv_heads      = 2;    // full (unsharded) KV heads, for the MTP layer
    int max_decode_batch  = 8;
    int ple_layer_idx     = 1;
    static constexpr int kIndexerHeadDim = 128;
    static constexpr int kRawKRingRows   = 64;
    static constexpr int kConvRingRows    = 16;
    static constexpr int kPleConvRows     = 32;
    static constexpr int kPleConvCols     = 8192; // 4 * hidden_size (hidden 2048)
};

// Byte cost of one layer's contribution to a prefix snapshot of length L.
struct Qwen4LayerSnapshotBytes {
    size_t s_state       = 0; // GDN only: full cumulative recurrent state (FP32)
    size_t conv_ring     = 0; // GDN only: full rolling conv history (BF16)
    size_t k_cache       = 0; // QSA only: L * qsa_hkv_local * head_dim * 2 (BF16)
    size_t v_cache       = 0; // QSA only: same
    size_t idx_k_pool    = 0; // QSA only: ceil(L/4) * 128 * 2 (BF16)
    size_t idx_raw_k_ring= 0; // QSA only: full ring (64 * 128 * 2, BF16)
    size_t ple_conv_ring = 0; // PLE layer only: full (32 * 8192 * 2, BF16)
};

// Per-layer breakdown for a prefix of length L. `is_linear` selects GDN vs QSA;
// `is_ple` marks the PLE layer. MTP is handled separately (see total below).
inline Qwen4LayerSnapshotBytes qwen4_layer_snapshot_bytes(const Qwen4SnapshotDims& d,
                                                          size_t L,
                                                          bool is_linear,
                                                          bool is_ple) {
    Qwen4LayerSnapshotBytes b{};
    const size_t gdn_c_qkv = (size_t)(2 * d.gdn_hk_local + d.gdn_hv_local) * d.kIndexerHeadDim;
    if (is_linear) {
        b.s_state   = (size_t)d.gdn_hv_local * 128 * 128 * 4;         // FP32
        b.conv_ring = (size_t)d.kConvRingRows * gdn_c_qkv * 2;        // BF16
    } else {
        b.k_cache    = L * (size_t)d.qsa_hkv_local * d.head_dim * 2;  // BF16
        b.v_cache    = b.k_cache;
        b.idx_k_pool = ((L + 3) / 4) * (size_t)d.kIndexerHeadDim * 2; // BF16
        b.idx_raw_k_ring = (size_t)d.kRawKRingRows * d.kIndexerHeadDim * 2;
    }
    if (is_ple) {
        b.ple_conv_ring = (size_t)d.kPleConvRows * d.kPleConvCols * 2; // BF16
    }
    return b;
}

// Entry point: caller supplies the real per-layer classification (is_linear /
// has_ple come from layer_types, qwen4_model.cpp:850-852). Byte values are 0/1.
// This is the per-checkpoint cost; the bounded KvPrefixCache pool sizes itself
// against max_tokens using the per-token share derived from it. NOTE: the layout
// below adds 64-byte alignment padding and the MTP chained-hidden row; this
// function delegates to the layout so the two can never diverge.
inline size_t qwen4_snapshot_bytes_for_layers(const Qwen4SnapshotDims& d,
                                              size_t L,
                                              const bool* is_linear,   // [num_layers]
                                              const bool* is_ple);    // [num_layers]

// ----------------------------------------------------------------------------
// Device-block layout: one contiguous 64-byte-aligned allocation per checkpoint.
// Segment kinds map onto the engine's working buffers (see qwen4_model.cpp):
//   layer <  num_layers : layers_[layer] (the SELECTED slot's live buffers)
//   layer == num_layers : mtp_layer_ (rank 0 only; d.has_mtp carries that gate)
//   layer == -1         : engine-level buffer (kSnapMtpH -> d_mtp_h_)
// Row-carrying segments (k_cache/v_cache/idx_k_pool) copy rows [0..L) / [0..ceil(L/4));
// full-buffer segments (S_state, conv_ring, idx_raw_k_ring, ple_conv_ring) copy whole.
// ----------------------------------------------------------------------------
enum Qwen4SnapSegKind : int {
    kSnapSState      = 0, // GDN cumulative recurrent state (FP32, full)
    kSnapConvRing    = 1, // GDN rolling conv history (BF16, full)
    kSnapKCache      = 2, // position-indexed K rows [0..L) (BF16)
    kSnapVCache      = 3, // position-indexed V rows [0..L) (BF16)
    kSnapIdxKPool    = 4, // indexer compressed pool rows [0..ceil(L/4)) (BF16)
    kSnapIdxRawKRing = 5, // indexer raw-K ring (BF16, full 64-row buffer)
    kSnapPleConvRing = 6, // PLE conv ring (BF16, full)
    kSnapMtpH        = 7, // chained MTP hidden row (BF16, 8192 elems)
};

struct Qwen4SnapshotSegment {
    int    layer  = -1;
    int    kind   = 0;    // Qwen4SnapSegKind
    size_t offset = 0;    // byte offset within the device block (64-aligned)
    size_t bytes  = 0;
};

inline std::vector<Qwen4SnapshotSegment> qwen4_snapshot_layout(const Qwen4SnapshotDims& d,
                                                               size_t L,
                                                               const std::vector<uint8_t>& is_linear,
                                                               const std::vector<uint8_t>& is_ple) {
    std::vector<Qwen4SnapshotSegment> segs;
    size_t off = 0;
    auto push = [&](int layer, int kind, size_t bytes) {
        if (bytes == 0) return;
        off = (off + 63) & ~(size_t)63;
        segs.push_back(Qwen4SnapshotSegment{layer, kind, off, bytes});
        off += bytes;
    };
    const size_t idx_pool_bytes = ((L + 3) / 4) * (size_t)d.kIndexerHeadDim * 2;
    const size_t raw_ring_bytes = (size_t)d.kRawKRingRows * d.kIndexerHeadDim * 2;
    for (int l = 0; l < d.num_layers; ++l) {
        const bool linear = (l < (int)is_linear.size()) && is_linear[l] != 0;
        const bool ple    = (l < (int)is_ple.size()) && is_ple[l] != 0;
        if (linear) {
            push(l, kSnapSState,   (size_t)d.gdn_hv_local * 128 * 128 * 4);
            const size_t gdn_c_qkv = (size_t)(2 * d.gdn_hk_local + d.gdn_hv_local) * 128;
            push(l, kSnapConvRing, (size_t)d.kConvRingRows * gdn_c_qkv * 2);
        } else {
            const size_t kv = L * (size_t)d.qsa_hkv_local * d.head_dim * 2;
            push(l, kSnapKCache, kv);
            push(l, kSnapVCache, kv);
            push(l, kSnapIdxKPool, idx_pool_bytes);
            push(l, kSnapIdxRawKRing, raw_ring_bytes);
        }
        if (ple) push(l, kSnapPleConvRing, (size_t)d.kPleConvRows * d.kPleConvCols * 2);
    }
    if (d.has_mtp) {
        const size_t kv = L * (size_t)d.num_kv_heads * d.head_dim * 2; // MTP uses FULL KV heads
        push(d.num_layers, kSnapKCache, kv);
        push(d.num_layers, kSnapVCache, kv);
        push(d.num_layers, kSnapIdxKPool, idx_pool_bytes);
        push(d.num_layers, kSnapIdxRawKRing, raw_ring_bytes);
        push(-1, kSnapMtpH, 8192 * 2);
    }
    return segs;
}

inline size_t qwen4_snapshot_bytes_for_layers(const Qwen4SnapshotDims& d,
                                              size_t L,
                                              const bool* is_linear,
                                              const bool* is_ple) {
    std::vector<uint8_t> il((size_t)d.num_layers, 0), ip((size_t)d.num_layers, 0);
    for (int l = 0; l < d.num_layers; ++l) {
        il[l] = (is_linear && is_linear[l]) ? 1 : 0;
        ip[l] = (is_ple && is_ple[l]) ? 1 : 0;
    }
    const auto segs = qwen4_snapshot_layout(d, L, il, ip);
    if (segs.empty()) return 0;
    const Qwen4SnapshotSegment& last = segs.back();
    return last.offset + last.bytes;
}

// ----------------------------------------------------------------------------
// Save/restore interface (ADR-008 §3, §5). IMPLEMENTED in qwen4_model.cpp as
// Qwen4Engine::save_prefix_state / restore_prefix_state over the layout above.
//
// The engine wiring (Qwen4KvCacheMgr, qwen4_kv_cache_mgr.hpp) must, on a cache
// hit for a prefix of length L:
//   restore(block, L)  — d2d copy the snapshot back into the working buffers
//                        (S_state, conv_ring, k_cache[0..L], v_cache[0..L],
//                        idx_k_pool[0..ceil(L/4)], idx_raw_k_ring,
//                        ple_conv_ring, MTP layer + d_mtp_h_), and assign the
//                        caller's token_history_ to the prefix tokens, then
//                        prefill the suffix. Caller selects the slot first.
// and after prefill, at a checkpoint boundary:
//   save_prefix_state(L) — d2d copy the current state into a fresh device block
//                        and register it with KvPrefixCache.
//
// Both run on the engine's single worker thread with all outstanding GPU work
// synced (each method syncs before and after copying) and must be bit-exact:
// a restored prefix followed by the same suffix must reproduce, bit for bit,
// the tokens a full recompute would produce (ADR-008 §6). Checkpoint boundaries
// are multiples of the prefill chunk (64-aligned), which keeps the GDN WY
// sub-chunk grouping and the MTP priming sequence identical to a full run.
// ----------------------------------------------------------------------------

} // namespace xe2