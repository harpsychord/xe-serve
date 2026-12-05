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
// STATUS: scaffold. The layout/size math below is derived from the allocation
// code and is intended to be correct, but the save/restore device-copy path is
// NOT implemented here and has NOT been compiled or parity-tested in this
// workspace (no Level-Zero / ocloc here). Wiring lives in qwen4_model.cpp and
// must be verified on the target Intel Xe2 box against the ADR-008 §6-7 gates.
//
// Known open questions (do NOT treat as settled):
//   - GDN raw_qkv_save / ab_save are allocated at max_decode_batch_ and appear
//     to be per-step scratch. They are deliberately NOT included in the snapshot
//     below; confirm they are recomputed on the next forward pass and not part
//     of the restorable state before relying on that.
//   - idx_k_pool is indexed by position/4; the snapshot carries ceil(L/4) rows.
//     Confirm the indexer never reads a pooled row past the prefix.
//   - Drafter (DFlash-2) context rings / kv_i8 are separate from this layout and
//     must be snapshotted/restored alongside (ADR-008 §3), or speculative
//     acceptance breaks. Not covered here yet.
// ============================================================================

#include <cstddef>
#include <cstdint>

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
// has_ple come from layer_types, qwen4_model.cpp:850-852). Total device bytes a
// prefix snapshot of length L requires, all layers + MTP. This is the
// per-checkpoint cost; the bounded KvPrefixCache pool sizes itself against
// max_tokens using the per-token share derived from it.
inline size_t qwen4_snapshot_bytes_for_layers(const Qwen4SnapshotDims& d,
                                              size_t L,
                                              const bool* is_linear,   // [num_layers]
                                              const bool* is_ple) {    // [num_layers]
    size_t total = 0;
    for (int l = 0; l < d.num_layers; ++l) {
        const Qwen4LayerSnapshotBytes b =
            qwen4_layer_snapshot_bytes(d, L, is_linear[l] != 0, is_ple != nullptr && is_ple[l] != 0);
        total += b.s_state + b.conv_ring + b.k_cache + b.v_cache +
                 b.idx_k_pool + b.idx_raw_k_ring + b.ple_conv_ring;
    }
    if (d.has_mtp) {
        // MTP layer uses the FULL (unsharded) KV heads.
        total += L * (size_t)d.num_kv_heads * d.head_dim * 2;  // k_cache
        total += L * (size_t)d.num_kv_heads * d.head_dim * 2;  // v_cache
        total += ((L + 3) / 4) * (size_t)d.kIndexerHeadDim * 2; // idx_k_pool
        total += (size_t)d.kRawKRingRows * d.kIndexerHeadDim * 2; // idx_raw_k_ring
    }
    return total;
}

// ----------------------------------------------------------------------------
// Save/restore interface (ADR-008 §3, §5). NOT implemented in this scaffold.
//
// The engine wiring must, on a cache hit for a prefix of length L:
//   restore(qwen4_state_handle)  — d2d copy the snapshot back into the working
//                                  buffers (S_state, conv_ring, k_cache[0..L],
//                                  v_cache[0..L], idx_k_pool[0..L/4],
//                                  idx_raw_k_ring, ple_conv_ring, token_history,
//                                  MTP, drafter context), then prefill suffix.
// and after prefill, on insert:
//   save()                       — d2d copy the current state into a pool slot
//                                  and register it with KvPrefixCache.
//
// Both run under the engine's state-consistency lock and must be bit-exact:
// a restored prefix followed by the same suffix must reproduce, bit for bit,
// the tokens a full recompute would produce (ADR-008 §6).
// ----------------------------------------------------------------------------

} // namespace xe2