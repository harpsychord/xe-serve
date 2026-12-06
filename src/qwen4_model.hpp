#pragma once
// Native Qwen4-35B-A3B Xe2 Level-Zero Inference Engine (ADR-008)
// Supports XeBit4, XeBit3.6m, XeBit3, and R0 (BF16 dense) checkpoints,
// host-resident N-gram PLE (BF16 / INT8-row128 / INT4-Had128),
// Hyper-Connections (hc_count=4), Sigmoid-GDN (30L), QSA Sparse Attention (10L),
// 256-Expert MoE + Gated Shared Expert (40L), and Native Lossless MTP + XeBit4 Shadow Head.

#include "l0_runtime.hpp"
#include "qwen4_ngram.hpp"
#include "qwen4_prefix_cache.hpp"
#include "qwen4_loop_adapter.hpp"
#include "qwen4_vision.hpp"
#include "safetensors.hpp"
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace xe2 {

struct Qwen4Config {
    int hidden_size = 2048;
    int hc_count = 4;
    int hc_lowrank = 256;
    int num_layers = 40;
    int num_heads = 16;
    int num_kv_heads = 2;
    int head_dim = 256;
    int rotary_dim = 64;
    int vocab_size = 248320;
    float rms_norm_eps = 1e-6f;
    double rope_theta = 10000000.0;

    // GDN linear attention
    int gdn_num_k_heads = 16;
    int gdn_k_head_dim = 128;
    int gdn_num_v_heads = 32;
    int gdn_v_head_dim = 128;
    int gdn_conv_kernel = 4;

    // QSA sparse attention indexer
    int indexer_n_heads = 4;
    int indexer_kv_heads = 1;
    int indexer_head_dim = 128;
    int indexer_budget = 2048;
    int indexer_compress_ratio = 4;

    // MoE
    int num_experts = 256;
    int top_k = 8;
    int moe_intermediate_size = 512;
    int shared_expert_intermediate_size = 512;

    // PLE (0-based layer index; ple_layer_ids=[2] => layer 1)
    int ple_layer_idx = 1;
    int ple_embed_dim = 2048;
    int ple_conv_kernel = 4;
    int ngram_size = 3;
    int heads_per_ngram = 8;
    int eos_token_id = 248044;

    // MTP
    bool has_mtp = false;
    bool mtp_grouped_2048 = false; // vLLM qwen4_exp single 4*H RMSNorm (+4-5.6 pp MTP acceptance)
    int  mtp_pos_shift = 0;        // vLLM qwen4_exp unshifted RoPE position

    uint64_t had_seed = 101;
    std::vector<bool> is_linear;
};

struct Q4Linear {
    int bits = 16;            // 16 = BF16 [N, K], 4 = XeBit4, 3 = XeBit3, 8 = INT8 (see the two tags below)
    // bits == 8 storage tags, set by the loader and never inferred at launch (Q4MoE carries the same pair):
    //   (0, 0)   runtime row-INT8 VNNI of upload_bf16_rows_as_int8_vnni: q_pack = VNNI [N/16, K/32, 8, 16],
    //            d_row = [N]. Read by the fused VNNI HC kernels and qwen4_i8_gemm_xmx_fast (q4_is_vnni_row_i8).
    //   (128, 0) int8_g128 checkpoint tensor: q_pack = I8 [N, K] row-major, d_row = F32 [N, K/128].
    //   (0, 128) int8_had128 checkpoint tensor: q_pack = I8 [N, K] row-major (FWHT-128 folded), d_row = F32 [N].
    //   Both checkpoint tiers (q4_is_i8_tier) run on the qwen4_i8_tiers kernels; src/qwen4_i8_tiers.hpp owns the contract.
    int group_size = 0;
    int had_block = 0;
    void* bf16_w = nullptr;   // [N, K] BF16 (when bits==16)
    void* q_pack = nullptr;   // [K/8, N] or [3*(K/32), N] int32
    void* u_pack = nullptr;   // [K/64, N] uint16
    void* d_row  = nullptr;   // [N] fp32
    void* bias_corr = nullptr;// [N] fp32 or nullptr
    void* signs = nullptr;    // optional Hadamard signs offset (for TP row-slices!)
    int K = 0;
    int N = 0;
};

// Row-wise symmetric INT8 of BF16 rows [N, K] (host), packed VNNI [N/16, K/32, 8, 16] for the
// i8 DPAS kernels: bits = 8, q_pack = VNNI weights, d_row = per-row FP32 scale. N % 16 == 0, K % 32 == 0.
Q4Linear upload_bf16_rows_as_int8_vnni(L0Runtime& l0, const uint16_t* rows, int N, int K);

struct Q4MoE {
    int bits = 4;             // 4 = XeBit4, 3 = XeBit3, 8 = INT8 (group_size 128 / had_block 0 = int8_g128 only)
    int group_size = 0;       // same meaning as Q4Linear::group_size
    int had_block = 0;        // same meaning as Q4Linear::had_block
    void* q_pack = nullptr;
    void* u_pack = nullptr;
    void* d_row  = nullptr;
    void* bias_corr = nullptr;
    void* signs = nullptr;
    int E = 256;
    int K = 0;
    int N = 0;
};

// Checkpoint W8A16 INT8 tensor (int8_g128 or int8_had128): served by the qwen4_i8_tiers kernels.
inline bool q4_is_i8_tier(const Q4Linear& l) { return l.bits == 8 && (l.group_size != 0 || l.had_block != 0); }
inline bool q4_is_i8_tier(const Q4MoE& m)   { return m.bits == 8 && (m.group_size != 0 || m.had_block != 0); }
// Runtime row-INT8 VNNI weights: the only bits == 8 layout the fused VNNI HC kernels and
// qwen4_i8_gemm_xmx_fast read. A checkpoint INT8 tensor must never reach those kernels.
inline bool q4_is_vnni_row_i8(const Q4Linear& l) { return l.bits == 8 && l.group_size == 0 && l.had_block == 0; }

struct Q4HyperConn {
    void* hc_norm = nullptr;  // [4*H] BF16 (1+w)
    Q4Linear down_proj;       // [4*H -> 256]
    Q4Linear up_proj;         // [256 -> 4*H]
    void* inject_w = nullptr; // [4, 4*H] BF16 (nullptr for final mixer)
};

struct Q4LayerWeights {
    bool is_linear = false;
    Q4HyperConn attn_hc;
    Q4HyperConn mlp_hc;

    // PLE (only on layer 1)
    bool has_ple = false;
    void* ple_key_proj = nullptr;   // [4*H, 2048] BF16
    void* ple_val_proj = nullptr;   // [H, 2048] BF16
    void* ple_norm_key = nullptr;   // [4*H] BF16 (1+w)
    void* ple_norm_query = nullptr; // [4*H] BF16 (1+w)
    void* ple_norm_conv = nullptr;  // [4*H] BF16 (1+w)
    void* ple_conv1d_w = nullptr;   // [4*H, 4] BF16
    void* ple_conv_ring = nullptr;  // [32, 4*H] BF16

    // GDN linear attention
    Q4Linear in_proj_qkvz;          // fused [H -> 8192 + 4096]
    void* in_proj_ab_w = nullptr;   // fused [64, H] BF16 (a[0..31], b[32..63])
    Q4Linear gdn_out_proj;          // [4096 -> H]
    void* conv1d_w = nullptr;       // [8192, 4] BF16
    void* A_log = nullptr;          // [32] FP32
    void* dt_bias = nullptr;        // [32] FP32
    void* gdn_norm_w = nullptr;     // [128] BF16 (plain w!)
    void* S_state = nullptr;        // [32, 128, 128] FP32
    void* conv_ring = nullptr;      // [16, 8192] BF16
    void* raw_qkv_save = nullptr;   // [8, 8192] BF16
    void* ab_save = nullptr;        // [8, 64] BF16

    // QSA sparse attention
    Q4Linear qkv_gate_proj;         // fused [H -> 16*512 + 2*256 + 2*256 = 9216]
    Q4Linear attn_o_proj;           // [4096 -> H]
    void* q_norm = nullptr;         // [256] BF16 (1+w)
    void* k_norm = nullptr;         // [256] BF16 (1+w)
    void* idx_qk_w = nullptr;       // [640, H] BF16
    void* idx_q_ln = nullptr;       // [128] BF16 (1+w)
    void* idx_k_ln = nullptr;       // [128] BF16 (1+w)
    void* k_cache = nullptr;        // [max_seq, 2, 256] BF16
    void* v_cache = nullptr;        // [max_seq, 2, 256] BF16
    void* idx_raw_k_ring = nullptr; // [64, 128] BF16
    void* idx_k_pool = nullptr;     // [max_seq/4, 128] BF16

    // MoE + gated shared expert
    void* router_w = nullptr;       // [256, H] BF16
    void* sh_gate_w = nullptr;      // [H] BF16
    Q4Linear sh_gate_up;            // fused [H -> 1024]
    Q4Linear sh_down;               // [512 -> H]
    Q4MoE exp_gate_up;              // [256, H -> 1024]
    Q4MoE exp_down;                 // [256, 512 -> H]
};


struct Q4SlotState {
    void* ple_conv_ring = nullptr;
    std::vector<void*> S_state;        // [num_layers] (non-null for linear layers)
    std::vector<void*> conv_ring;      // [num_layers]
    std::vector<void*> raw_qkv_save;   // [num_layers]
    std::vector<void*> ab_save;        // [num_layers]
    std::vector<void*> k_cache;        // [num_layers] (non-null for QSA layers)
    std::vector<void*> v_cache;        // [num_layers]
    std::vector<void*> idx_raw_k_ring; // [num_layers]
    std::vector<void*> idx_k_pool;     // [num_layers]
    std::vector<int32_t> token_history;
    int mrope_delta = 0;
};

class Qwen4TPGroup;
class Qwen4DFlash2Drafter;

class Qwen4Engine {
    friend class Qwen4TPGroup;
    friend class Qwen4DFlash2Drafter;
public:
    L0Runtime& l0_;
    Qwen4Config cfg_;
    int max_seq_ = 32768;
    int max_batch_ = 1024;
    int max_decode_batch_ = 8;
    int max_splits_ = 128;
    bool use_graph_replay_ = true;
    bool use_dpas_m1_ = false;
    bool has_shadow_lm_head_ = false;
    int tp_rank_ = 0;
    int tp_size_ = 1;
    int gdn_hk_local_ = 16;
    int gdn_hv_local_ = 32;
    int qsa_hq_local_ = 16;
    int qsa_hkv_local_ = 2;
    int moe_i_local_ = 512;
    int vocab_start_ = 0;
    int vocab_local_ = 248320;
    bool tp_peer_p2p_ = false;

    // Host-resident embeddings (saves 1.02 GiB VRAM!) + Host-resident N-gram PLE table
    std::vector<uint16_t> h_embed_tokens_; // [vocab_size, 2048] BF16
    Qwen4NgramTable ngram_table_;
    std::vector<int32_t> token_history_;   // committed + active tokens for O(1) N-gram hashing

    // OpenCL Modules & Kernels
    ze_module_handle_t mod_ops_ = nullptr;
    ze_module_handle_t mod_gdn_ = nullptr;
    ze_module_handle_t mod_q4_  = nullptr;
    ze_module_handle_t mod_q4_128_  = nullptr;
    ze_module_handle_t mod_q4m_ = nullptr;
    ze_module_handle_t mod_q4m128_ = nullptr;
    ze_module_handle_t mod_dpas_ = nullptr;
    ze_module_handle_t mod_dec_  = nullptr;
    ze_module_handle_t mod_x3_   = nullptr;
    ze_module_handle_t mod_x3_128_ = nullptr;
    ze_module_handle_t mod_vis_ = nullptr;

    // W8A16 INT8 tiers (qwen4_i8_tiers.cl). Both modules load lazily, only when a checkpoint actually
    // ships an i8_weight tensor (load_i8_tier_kernels): XeBit3 / XeBit3.6m / XeBit4 never pay for them.
    // Decode kernels come from the 128-GRF build, prefill GEMMs from the 256-GRF build.
    ze_module_handle_t mod_i8_tiers_    = nullptr;
    ze_module_handle_t mod_i8_tiers128_ = nullptr;
    ze_kernel_handle_t k_i8_g128_dec_ = nullptr;   // qwen4_i8_g128_decode: int8_g128 dense, M = 1..16 (VNNI)
    ze_kernel_handle_t k_i8_row_dec_  = nullptr;   // qwen4_i8_row_decode:  int8_had128 dense, M = 1..16 (VNNI)
    ze_kernel_handle_t k_i8_g128_pre_ = nullptr;   // qwen4_i8_g128_prefill: int8_g128 dense, M > 16 (VNNI)
    ze_kernel_handle_t k_i8_row_pre_  = nullptr;   // qwen4_i8_row_prefill:  int8_had128 dense, M > 16 (VNNI)
    ze_kernel_handle_t k_i8_row_w8a8_pre_ = nullptr; // qwen4_i8_row_w8a8_prefill: W8A8 INT8 DPAS (314 TOPS)
    ze_kernel_handle_t k_actq8_rows_      = nullptr; // qwen4_actq8_rows: per-row BF16 -> INT8+scale
    ze_kernel_handle_t k_i8_moe_dec_  = nullptr;   // qwen4_i8_moe_decode:  routed experts, M = 1..8 (VNNI)
    ze_kernel_handle_t k_i8_moe_pre_  = nullptr;   // qwen4_i8_moe_prefill: routed experts, M > 8 (VNNI)
    ze_kernel_handle_t k_i8_moe_pre_t128_ = nullptr; // qwen4_i8_moe_prefill_tile128 (zero-A_slm, 0-barrier)
    ze_kernel_handle_t k_i8_silu_had_ = nullptr;   // qwen4_i8_silu_mul_had128: fused shared silu_mul + FWHT128
    ze_kernel_handle_t k_i8_lmh_row_  = nullptr;   // qwen4_i8_lm_head_row_w8a16: lossless BF16-act per-row VNNI lm_head
    ze_kernel_handle_t k_hc_down_w8a16_dec_sk_ = nullptr; // qwen4_hc_down_w8a16_dec_sk (128-GRF, 0-spill)
    ze_kernel_handle_t k_hc_up_w8a16_dec_f_    = nullptr; // qwen4_hc_up_w8a16_dec_f (128-GRF, 0-spill)
    ze_kernel_handle_t k_hc_down_w8a16_pre_    = nullptr; // qwen4_hc_down_w8a16_pre (256-GRF, 0-spill)
    ze_kernel_handle_t k_hc_up_w8a16_pre_      = nullptr; // qwen4_hc_up_w8a16_pre (256-GRF, 0-spill)
    bool use_w8a16_hc_ = true;
    std::string kernel_dir_;
    bool i8_tiers_needed_ = false;    // a loaded tensor is a checkpoint INT8 tier
    bool i8_tiers_loaded_ = false;
    bool has_i8_had128_ = false;      // at least one int8_had128 tensor: prefill needs d_i8_x_rot_

    // Kernels from qwen4_ops.cl
    ze_kernel_handle_t k_embed_rep4_ = nullptr;
    ze_kernel_handle_t k_hc_comb_norm_ = nullptr;
    ze_kernel_handle_t k_hc_comb_only_ = nullptr;
    ze_kernel_handle_t k_hc_silu_inj_ = nullptr;
    ze_kernel_handle_t k_hc_up_mix_ = nullptr;
    ze_kernel_handle_t k_hc_comb_norm_inj_ = nullptr;
    ze_kernel_handle_t k_hc_down_silu_inj_ = nullptr;
    ze_kernel_handle_t k_hc_up_mix_fused_  = nullptr;
    ze_kernel_handle_t k_hc_down_silu_inj_i8_ = nullptr;
    ze_kernel_handle_t k_hc_up_mix_fused_i8_  = nullptr;
    ze_kernel_handle_t k_i8_gemm_fast_        = nullptr;
    ze_kernel_handle_t k_lm_head_i8_gemv_     = nullptr;
    ze_kernel_handle_t k_idx_score_xmx_       = nullptr;
    ze_kernel_handle_t k_hc_comb_norm_q8_inj_ = nullptr;
    ze_kernel_handle_t k_hc_comb_norm_q8_inj_ar_ = nullptr;
    ze_kernel_handle_t k_hc_down_i8_xmx_silu_ = nullptr;
    ze_kernel_handle_t k_hc_up_i8_xmx_mix_    = nullptr;
    ze_kernel_handle_t k_gdn_conv_pre_        = nullptr;
    ze_kernel_handle_t k_gdn_conv_commit_     = nullptr;
    ze_kernel_handle_t k_hc_lr_actq8_         = nullptr;
    ze_kernel_handle_t k_hc_down_vnni_pre_    = nullptr;
    ze_kernel_handle_t k_hc_up_vnni_pre_      = nullptr;
    ze_kernel_handle_t k_hc_down_vnni_dec_    = nullptr;
    ze_kernel_handle_t k_hc_up_vnni_dec_      = nullptr;
    // XE_HC_FAST=1: split-K hc_down + early-load hc_up that also writes the FWHT-128 of its output for
    // the next XeBit4 consumer. XE_ATTN_PF=1: decode attention with a K/V prefetch ring.
    // XE_TOPK_FAST=1: per-lane top-5 chunk scan with an exact witness check. XE_ATTN_PF and XE_TOPK_FAST default on (=0 disables); XE_HC_FAST defaults off.
    bool hc_fast_   = false;
    bool attn_pf_   = true;
    bool topk_fast_ = true;
    ze_kernel_handle_t k_hc_down_vnni_dec_sk_ = nullptr;
    ze_kernel_handle_t k_hc_up_vnni_dec_f_    = nullptr;
    ze_kernel_handle_t k_topk64_s1_fast_      = nullptr;
    ze_kernel_handle_t k_topk64_s2_fast_      = nullptr;
    ze_kernel_handle_t k_lm_head_actq8_       = nullptr;
    ze_kernel_handle_t k_lm_head_i8_vnni_     = nullptr;
    ze_kernel_handle_t k_qsa_xmx_pre_v2_      = nullptr;
    ze_kernel_handle_t k_gdn_wy_prep_         = nullptr;
    ze_kernel_handle_t k_gdn_wy_recur_        = nullptr;
    ze_kernel_handle_t k_fwht128_bf16_        = nullptr;
    ze_kernel_handle_t k_moe_x4_gu_prerot_    = nullptr;
    ze_kernel_handle_t k_moe_x4_dn_red_       = nullptr;
    ze_kernel_handle_t k_moe_x4_gu_sh_    = nullptr;
    ze_kernel_handle_t k_moe_x4_dn_sh_    = nullptr;
    ze_kernel_handle_t k_moe_group_m8_    = nullptr;
    ze_kernel_handle_t k_moe_x4_gu_grp_   = nullptr;
    ze_kernel_handle_t k_moe_x4_dn_grp_   = nullptr;
    ze_kernel_handle_t k_moe_x4_dn_grp_routed_ = nullptr;
    ze_kernel_handle_t k_moe_x4_gu_bf16_xmx_grp_ = nullptr;
    ze_kernel_handle_t k_moe_x4_dn_bf16_xmx_grp_ = nullptr;
    bool moe_grp_verify_ = true;  // XE_MOE_GRP_VERIFY=0: M = 2..8 steps keep the per-pair _sh kernels
    int  moe_bf16_xmx_   = 0;     // XE_MOE_BF16_XMX: 0=off, 1=M=2..8, 2=M=1..8 native BF16 XMX grouped MoE
    ze_kernel_handle_t k_moe_x3_gu_prerot_    = nullptr;
    ze_kernel_handle_t k_moe_x3_dn_red_       = nullptr;
    ze_kernel_handle_t k_x4_dec_prerot_[9]    = {};
    ze_kernel_handle_t k_x4_dec_prerot_s16_[9] = {};
    ze_kernel_handle_t k_x4_dec_prerot_s8_[9]  = {};
    ze_kernel_handle_t k_bf16_gemv_s8_[9]      = {};
    ze_kernel_handle_t k_bf16_gemv_s16_[9]     = {};
    // Largest M routed through the per-row M-invariant decode kernels above (and the serial GDN step).
    // 8 (default): M=1..8 verify rows are bit-identical to M=1 serial steps. XE_VERIFY_MINV=0 -> 4 (v0.3.1 routing).
    int minv_m_max_ = 8;
    bool ple_fast_gemv_ = true;  // XE_PLE_FAST_GEMV (default 1): see launch_ple_linear
    bool use_xmx_dense_ = true; // XE_QWEN4_XMX_DENSE (default 1; =0 disables): native BF16 XMX DPAS on pre-rotated XeBit4 dense projections (M=1..16)
    ze_kernel_handle_t k_x4_bf16_dpas_m8_sk16_  = nullptr;
    ze_kernel_handle_t k_x4_bf16_dpas_m8_sk4_   = nullptr;
    ze_kernel_handle_t k_x4_bf16_dpas_m16_sk16_ = nullptr;
    ze_kernel_handle_t k_x4_bf16_dpas_m16_sk4_  = nullptr;
    ze_kernel_handle_t k_moe_w4a8_tile64_     = nullptr;
    ze_kernel_handle_t k_moe_w3a8_tile64_     = nullptr;
    ze_kernel_handle_t k_moe_gather_i8_       = nullptr;
    ze_kernel_handle_t k_moe_silu_actq8_      = nullptr;
    ze_kernel_handle_t k_moe_x4_gu_silu_      = nullptr;
    ze_kernel_handle_t k_moe_x3_gu_silu_      = nullptr;
    ze_kernel_handle_t k_tp_ar_small_         = nullptr;
    ze_kernel_handle_t k_tp_ar_scatter_       = nullptr;
    ze_kernel_handle_t k_tp_barrier_          = nullptr;
    ze_kernel_handle_t k_tp_ar_reduce_        = nullptr;
    ze_kernel_handle_t k_tp_rs_scatter_       = nullptr;
    ze_kernel_handle_t k_tp_rs_reduce_        = nullptr;
    ze_kernel_handle_t k_tp_ag_rows_          = nullptr;
    ze_kernel_handle_t k_bf16_lin_ = nullptr;
    ze_kernel_handle_t k_bf16_lin_xmx_ = nullptr;
    ze_kernel_handle_t k_bf16_gemm_fast_ = nullptr;
    ze_kernel_handle_t k_qsa_xmx_pre_    = nullptr;
    ze_kernel_handle_t k_bf16_gemv_m_    = nullptr;
    ze_kernel_handle_t k_router_from_lg_ = nullptr;
    ze_kernel_handle_t k_router_group_m8_ = nullptr;
    ze_kernel_handle_t k_lm_head_gemv_   = nullptr;
    ze_kernel_handle_t k_ple_gate_norm_ = nullptr;
    ze_kernel_handle_t k_ple_conv_add_ = nullptr;
    ze_kernel_handle_t k_gdn_norm_sig_ = nullptr;
    ze_kernel_handle_t k_gdn_norm_had_ = nullptr;
    ze_kernel_handle_t k_attn_gate_had_= nullptr;
    ze_kernel_handle_t k_gdn_prep_qkab_= nullptr;
    ze_kernel_handle_t k_gdn_step_pipe_= nullptr;
    ze_kernel_handle_t k_gdn_step_m8_  = nullptr;
    ze_kernel_handle_t k_gdn_conv_m8_  = nullptr;
    bool use_gdn_fast_m8_ = true; // XE_GDN_FAST_M8 (default 1; =0 disables): 128-GRF bit-exact SLM GDN recurrence + 2D conv for M=2..16
    ze_kernel_handle_t k_idx_qk_prep_ = nullptr;
    ze_kernel_handle_t k_idx_pool_ = nullptr;
    ze_kernel_handle_t k_idx_score_ = nullptr;
    ze_kernel_handle_t k_idx_topk512_ = nullptr;
    ze_kernel_handle_t k_qsa_sparse_s1_ = nullptr;
    ze_kernel_handle_t k_qsa_tile8_union_  = nullptr;
    ze_kernel_handle_t k_qsa_sparse_pre8_  = nullptr;
    ze_kernel_handle_t k_router_topk8_ = nullptr;
    ze_kernel_handle_t k_moe_red_sh_ = nullptr;
    ze_kernel_handle_t k_mtp_pre_norms_ = nullptr;
    ze_kernel_handle_t k_mtp_add_emb_ = nullptr;
    ze_kernel_handle_t k_bf16_to_f32_ = nullptr;

    // Reused kernels from qwen3_gdn.cl, xe2_ops.cl, hf_int4_kernels.cl, xebit3_kernels.cl, qwen4_moe_kernels.cl
    ze_kernel_handle_t k_gdn_conv_ = nullptr;
    ze_kernel_handle_t k_gdn_step_ = nullptr;
    ze_kernel_handle_t k_qkv_gate_rope_ = nullptr;
    ze_kernel_handle_t k_qkv_gate_mrope_ = nullptr;
    ze_kernel_handle_t k_attn_gate_mul_ = nullptr;
    ze_kernel_handle_t k_attn_dec_s1_ = nullptr;
    ze_kernel_handle_t k_attn_dec_s2_ = nullptr;
    ze_kernel_handle_t k_attn_pre_ = nullptr;
    ze_kernel_handle_t k_silu_mul_ = nullptr;
    ze_kernel_handle_t k_lm_head_ = nullptr;
    ze_kernel_handle_t k_lm_head_xmx_ = nullptr;
    ze_kernel_handle_t k_argmax_s1_ = nullptr;
    ze_kernel_handle_t k_argmax_s2_ = nullptr;
    ze_kernel_handle_t k_topk_s1_ = nullptr;
    ze_kernel_handle_t k_topk_s2_ = nullptr;
    ze_kernel_handle_t k_topk64_s1_ = nullptr;
    ze_kernel_handle_t k_topk64_s2_ = nullptr;

    // Dense XeBit4 / XeBit3 kernels
    ze_kernel_handle_t k_dec128_[9]{};
    ze_kernel_handle_t k_fwht128_actq_ = nullptr;
    ze_kernel_handle_t k_fwht128_actq16_ = nullptr;
    ze_kernel_handle_t k_dpas_m8_sk4_128_ = nullptr;
    ze_kernel_handle_t k_dpas_m16_sk4_128_ = nullptr;
    ze_kernel_handle_t k_dpas_m32_sk4_ = nullptr;
    ze_kernel_handle_t k_dpas_m64_ = nullptr;
    ze_kernel_handle_t k_dpas_m128_wg8_ = nullptr;
    ze_kernel_handle_t k_dpas_m128_ = nullptr;
    ze_kernel_handle_t k_x3_dec128_m1_ = nullptr;
    ze_kernel_handle_t k_x3_dpas_m8_128_ = nullptr;
    ze_kernel_handle_t k_x3_dpas_m16_128_ = nullptr;
    ze_kernel_handle_t k_x3_dpas_m32_ = nullptr;
    ze_kernel_handle_t k_x3_dpas_m64_ = nullptr;
    ze_kernel_handle_t k_x3_dpas_m128_wg8_ = nullptr;
    ze_kernel_handle_t k_x3_dpas_m128_ = nullptr;

    // MoE kernels (XeBit4 + XeBit3 M=1..8 M-invariant AND W4A8/W3A8 32-tok prefill!)
    ze_kernel_handle_t k_moe_x4_pair_ = nullptr;
    ze_kernel_handle_t k_moe_x3_pair_ = nullptr;
    ze_kernel_handle_t k_moe_bzero_ = nullptr;
    ze_kernel_handle_t k_moe_bcount_ = nullptr;
    ze_kernel_handle_t k_moe_bscan32_ = nullptr;
    ze_kernel_handle_t k_moe_bucket_slm_   = nullptr;
    ze_kernel_handle_t k_moe_gather_bf16_  = nullptr;
    ze_kernel_handle_t k_silu_mul_vec_     = nullptr;
    ze_kernel_handle_t k_moe_w4a8_tile128_ = nullptr;
    ze_kernel_handle_t k_moe_bscatter_ = nullptr;
    ze_kernel_handle_t k_moe_actq8_ = nullptr;
    ze_kernel_handle_t k_moe_w4a8_dpas_ = nullptr;
    ze_kernel_handle_t k_moe_w3a8_dpas_ = nullptr;

    std::unordered_map<int, void*> signs_by_k_;
    void* lm_head_bf16_ = nullptr;   // [V, 2048] BF16 (exact target!)
    void* lm_head_i8_w_  = nullptr;
    void* lm_head_i8_sc_ = nullptr;
    bool use_int8_hc_    = true;
    bool use_int8_lmh_   = true;
    int  draft_vocab_n_  = 32768;
    Q4Linear lm_head_draft_;         // [2048 -> V] XeBit4 shadow draft head (lossless MTP!)
    Q4HyperConn final_mixer_;
    void* d_inv_freq_ = nullptr;
    void* d_dummy_ = nullptr;
    std::vector<Q4LayerWeights> layers_;
    // Optional Looped-Qwen4-35B-A3B extra pass states (16*(T-1) instances aliasing layers_[12..27] weights)
    std::vector<Q4LayerWeights> loop_pass_layers_;
    Q4LoopGpuWeights loop_;
    ze_module_handle_t mod_loop_ = nullptr;
    ze_kernel_handle_t k_loop_entry_prep_  = nullptr;
    ze_kernel_handle_t k_loop_mixer_prep_  = nullptr;
    ze_kernel_handle_t k_loop_lr_down_     = nullptr;
    ze_kernel_handle_t k_loop_lr_up_       = nullptr;
    ze_kernel_handle_t k_loop_entry_fin_   = nullptr;
    ze_kernel_handle_t k_loop_mixer_fin_   = nullptr;
    void* d_loop_anchor_ = nullptr; // [max_batch_, 8192] BF16
    void* d_loop_sp_     = nullptr; // [max_batch_, 8192] BF16
    void* d_loop_cat_    = nullptr; // [max_batch_, 16384] F32
    void* d_loop_u128_   = nullptr; // [max_batch_, 128] F32
    void* d_loop_delta_  = nullptr; // [max_batch_, 8192] F32
    void* d_loop_rms_a_  = nullptr; // [max_batch_, 4] F32
    void* d_loop_rms_ns_ = nullptr; // [max_batch_, 4] F32
    int total_state_layers() const { return cfg_.num_layers + (int)loop_pass_layers_.size(); }
    Q4LayerWeights& state_layer(int idx) { return idx < cfg_.num_layers ? layers_[idx] : loop_pass_layers_[idx - cfg_.num_layers]; }
    const Q4LayerWeights& state_layer(int idx) const { return idx < cfg_.num_layers ? layers_[idx] : loop_pass_layers_[idx - cfg_.num_layers]; }

    // Native MTP layer weights & states
    void* mtp_pre_emb_norm_ = nullptr;
    void* mtp_pre_hid_norm_ = nullptr;
    Q4Linear mtp_fc_emb_;
    Q4Linear mtp_fc_hid_;
    Q4LayerWeights mtp_layer_;
    Q4HyperConn mtp_mixer_;

    // Reusable Device Scratch Arena
    void* d_positions_ = nullptr;
    void* d_mrope_pos_ = nullptr;   // [max_batch_, 3] I32 (T, H, W) M-RoPE positions
    void* d_emb_in_ = nullptr;      // [M, 2048] BF16 (H2D from host embed lookup)
    void* d_ple_in_ = nullptr;      // [M, 2048] BF16 (H2D from host N-gram gather)
    void* d_hc_state_ = nullptr;    // [M, 8192] BF16
    void* d_hc_norm_ = nullptr;
    void* d_hc_norm_i8_ = nullptr;
    void* d_hc_norm_sx_ = nullptr;
    void* d_hc_lr_i8_   = nullptr; // [M, 256] INT8
    void* d_hc_lr_sx_   = nullptr; // [M] FP32
    void* d_hc_dn_part_ = nullptr; // XE_HC_FAST: [hc_lowrank/16, 16, 8, 16] FP32 split-K partials
    void* d_hc_cnt_     = nullptr; // XE_HC_FAST: [hc_lowrank/16 + H/128] arrival counters (zeroed once)
    void* d_lm_xi8_     = nullptr; // [max_decode_batch_, H] INT8
    void* d_lm_sx_      = nullptr; // [max_decode_batch_] FP32
    void* d_moe_x_rot_  = nullptr;
    void* d_dense_x_rot_= nullptr; // [8, 8192] BF16 pre-rotated dense decode input // [max_decode_batch_, H] BF16 (pre-rotated once!)
    void* d_moe_act_rot_= nullptr; // [max_decode_batch_ * 8, 512] BF16 (pre-rotated once!)
    // General --tp N peer-store AllReduce buffers
    void* d_tp_recv_       = nullptr; // [2 * tp_size * max_batch * H] BF16
    void* d_tp_flags_      = nullptr; // [tp_size] atomic_uint
    void* d_tp_epoch_      = nullptr; // [1] uint
    void* d_tp_err_        = nullptr; // [1] uint
    void* d_tp_peer_bufs_  = nullptr; // [tp_size] uint64_t device ptrs
    void* d_tp_peer_flags_ = nullptr; // [tp_size] uint64_t device ptrs
    void* d_tp_peer_mixed_ = nullptr; // [tp_size] uint64_t: peer d_mixed_
    void* d_tp_peer_state_ = nullptr; // [tp_size] uint64_t: peer d_hc_state_
    int   tp_slot_stride_  = 0;       // max_batch * H ushorts
    int   tp_large_slot_   = 0;
    std::vector<Q4SlotState> slots_;
    int active_slot_ = 0;
    std::vector<void*> tp_peer_recv_host_;
    ze_command_list_handle_t transient_cl_ = nullptr;
    ze_command_list_handle_t pending_cl_   = nullptr;
    bool last_used_recorded_               = false;
    bool last_commit_recorded_             = false;
    uint64_t stage_seq_                    = 0; // newest deferred submission that reads h_pos_stage_ (commit graph)
    std::unordered_map<uint64_t, ze_command_list_handle_t> graph_tp_prefill_;
    std::unordered_map<uint64_t, ze_command_list_handle_t> graph_multi_slot_;     // [M, 8192] BF16
    void* d_hc_lr_ = nullptr;       // [M, 256]  BF16
    void* d_hc_up_ = nullptr;       // [M, 8192] BF16
    void* d_hc_inj_ = nullptr;
    void* d_hc_partial_inj_ = nullptr;      // [M, 4]    FP32
    void* d_mixed_ = nullptr;       // [M, 2048] BF16
    void* d_blk_out_ = nullptr;     // [M, 2048] BF16
    void* d_h_pre_mixer_ = nullptr; // [max_decode_batch_, 8192] BF16 (fed to MTP step 0!)
    void* d_mtp_h_ = nullptr;       // [max_decode_batch_, 8192] BF16 (chained MTP state!)
    void* d_mtp_en_ = nullptr;      // [max_decode_batch_, 2048] BF16
    void* d_mtp_hn_ = nullptr;      // [max_decode_batch_, 8192] BF16
    void* d_mtp_fe_ = nullptr;      // [max_decode_batch_, 2048] BF16

    // PLE scratch
    void* d_ple_key_ = nullptr;     // [M, 8192] BF16
    void* d_ple_val_ = nullptr;     // [M, 2048] BF16
    void* d_ple_gv_ = nullptr;      // [M, 8192] BF16
    void* d_ple_gvn_ = nullptr;     // [M, 8192] BF16

    // GDN scratch
    void* d_qkvz_ = nullptr;        // [M, 12288] BF16
    void* d_qkv_conv_ = nullptr;    // [M, 8192]  BF16
    void* d_ab_ = nullptr;          // [M, 64]    BF16
    void* d_gdn_o_ = nullptr;       // [M, 4096]  BF16
    void* d_gdn_y_ = nullptr;       // [M, 4096]  BF16
    void* d_gdn_qn_   = nullptr;
    void* d_gdn_kn_   = nullptr;
    void* d_gdn_dec_  = nullptr;
    void* d_gdn_bet_  = nullptr;
    void* d_wy_w_     = nullptr; // [Hv_local, M, 128] BF16
    void* d_wy_u_     = nullptr; // [Hv_local, M, 128] BF16
    void* d_wy_kd_    = nullptr; // [Hv_local, M, 128] BF16
    void* d_wy_qd_    = nullptr; // [Hv_local, M, 128] BF16
    void* d_wy_qk_    = nullptr; // [Hv_local, ceil(M/64), 64, 64] BF16
    void* d_wy_gend_  = nullptr; // [Hv_local, ceil(M/64)] FP32

    // QSA scratch
    void* d_qkv_gate_ = nullptr;    // [M, 9216] BF16
    void* d_q_ = nullptr;           // [M, 4096] BF16
    void* d_gate_ = nullptr;        // [M, 4096] BF16
    void* d_attn_out_ = nullptr;    // [M, 4096] BF16
    void* d_mid_o_ = nullptr;       // [max_batch_, 16, max_splits_, 256] -> wait: sized for decode/sparse!
    void* d_mid_ml_ = nullptr;
    void* d_idx_qk_ = nullptr;      // [M, 640] BF16
    void* d_idx_q_ = nullptr;       // [M, 512] BF16
    void* d_idx_scores_ = nullptr;  // [max_batch_, max_seq_/4] FP32 (capped cleanly)
    void* d_idx_sel_ = nullptr;     // [max_batch_, 512] I32
    void* d_qsa_union_g_    = nullptr;
    void* d_qsa_union_mask_ = nullptr;
    void* d_qsa_union_cnt_  = nullptr;

    // MoE scratch
    void* d_router_logits_ = nullptr;
    void* d_topk_ids_ = nullptr;    // [M, 8] I32
    void* d_topk_w_ = nullptr;      // [M, 8] FP32
    void* d_sh_gate_ = nullptr;     // [M] FP32
    void* d_sh_gu_ = nullptr;       // [M, 1024] BF16
    void* d_sh_act_ = nullptr;      // [M, 512]  BF16
    void* d_sh_out_ = nullptr;      // [M, 2048] BF16
    void* d_exp_gu_ = nullptr;      // [M*8, 1024] BF16
    void* d_exp_act_ = nullptr;     // [M*8, 512]  BF16
    void* d_exp_out_ = nullptr;     // [M*8, 2048] BF16
    void* d_moe_counts_ = nullptr;  // [257] I32
    void* d_moe_perm_ = nullptr;    // [M*8] I32
    void* d_moe_tiles_ = nullptr;   // [max_tiles*3] I32
    void* d_moe_grp_ = nullptr;     // [3 * 64] I32 unique-expert groups (qwen4_moe_group_m8)
    void* d_moe_ntiles_ = nullptr;  // [16] I32
    void* d_moe_xi8_ = nullptr;     // [M*8, 2048] I8
    void* d_moe_sx_ = nullptr;      // [M*8] FP32

    // Dense DPAS scratch
    void* d_xi8_ = nullptr;         // [2*M, 8192] I8
    void* d_sx_ = nullptr;          // [M] FP32
    void* d_ci32_dummy_ = nullptr;
    // int8_had128 prefill (M > 16) rotations: [max_batch_, 8192] BF16 (4 * max_batch_ rows of K = 2048 for
    // mtp_fc_hid). Only allocated for a checkpoint that ships int8_had128 tensors.
    void* d_i8_x_rot_ = nullptr;

    // LM head & top-K scratch
    void* d_logits_ = nullptr;
    void* d_draft_logits_bf16_ = nullptr;      // [max_decode_batch_, V] FP32
    void* d_wg_max_val_ = nullptr;
    void* d_wg_max_idx_ = nullptr;
    void* d_out_tok_ = nullptr;
    void* d_topk_part_val_ = nullptr;
    void* d_topk_part_idx_ = nullptr;
    void* d_topk_wit_val_  = nullptr; // XE_TOPK_FAST: [max_decode_batch_, 128] chunk witnesses
    void* d_topk_wit_idx_  = nullptr;
    void* d_topk_val_ = nullptr;
    void* d_topk_idx_ = nullptr;
    int num_lm_wg_ = 0;

    // Pinned host staging buffers
    uint16_t* h_emb_stage_ = nullptr; // [max_batch_, 2048] BF16
    uint16_t* h_ple_stage_ = nullptr; // [max_batch_, 2048] BF16
    int*      h_pos_stage_ = nullptr; // [max_batch_] I32
    int*      h_mrope_stage_ = nullptr; // [max_batch_ * 3] I32
    Qwen4VisionContext vision_ctx_;
    bool      mrope_step_active_ = false;
    int*      h_out_tok_ = nullptr;   // [max_decode_batch_] I32
    float*    h_topk_val_ = nullptr;  // [max_decode_batch_ * 64] FP32
    int*      h_topk_idx_ = nullptr;  // [max_decode_batch_ * 64] I32
    bool      topk_ready_ = false;
    bool      profile_enabled_ = false;

    // Recorded Level-Zero graphs (6 depth buckets: <128, <2051 dense; <8K, <32K, <64K, >=64K sparse)
    // [slot][M][bucket][compute_topk]: greedy steps replay a graph without the top-64 pass.
    ze_command_list_handle_t graph_m1_[8][6][2]{};
    ze_command_list_handle_t graph_verify_[8][9][6][2]{};
    ze_command_list_handle_t graph_commit_[8][9]{};
    ze_command_list_handle_t graph_mtp1_[6]{};
    ze_command_list_handle_t graph_mtp0_[9][6] = {};
    bool imm_dirty_ = false;

    Qwen4Engine(L0Runtime& l0, const std::string& kernel_dir, const std::string& model_dir,
                const std::string& ngram_path = "", int max_seq = 32768, int max_batch = 1024,
                int tp_rank = 0, int tp_size = 1, const SafetensorsStore* shared_st = nullptr);

    void setup_tp_peers(const std::vector<void*>& peer_recv_ptrs,
                        const std::vector<void*>& peer_flag_ptrs,
                        const std::vector<void*>& peer_mixed_ptrs,
                        const std::vector<void*>& peer_state_ptrs,
                        bool use_peer_p2p);
    void enqueue_tp_allreduce(void* buf, int M);
    void tp_reduce_scatter_rows(void* buf, int M);
    void tp_all_gather_rows(void* src, void* peer_table, int M, int row_elems);
    void copy_host_stage_from(const Qwen4Engine& src, int M);
    void prepare_forward_batch_cl(int M, int bucket, bool compute_lm_head, bool is_verify);
    void submit_prepared_forward_cl();
    void submit_forward_batch_async(int M, int bucket, bool compute_lm_head, bool is_verify);
    void finish_forward_batch_sync(int M, bool compute_lm_head, bool is_verify, int* out_next_tokens, float* dump_last_logits);
    void submit_commit_async(int n_commit);
    void finish_commit_sync();
    uint32_t read_tp_err() const;
    void reset_tp_sync_state();

    void attach_loop_adapter(const std::string& kernel_dir, const std::string& loop_dir, int loop_depth);
    void warmup_graphs(int max_verify_m, bool include_topk);
    bool has_loop_adapter() const { return loop_.enabled; }
    int loop_depth() const { return loop_.num_passes; }
    const std::string& loop_sha256() const { return loop_.sha256; }
    bool loop_zero_gates() const { return loop_.zero_gates; }
    void reset_state();
    void set_vision_context(const Qwen4VisionContext& ctx);
    void clear_vision_context();
    // True while a multimodal context is installed, i.e. gather_host_inputs will fill h_mrope_stage_
    // and set mrope_step_active_. Used to namespace prefix-cache entries (Q4PrefixEntry::mrope_active).
    bool vision_context_active() const { return vision_ctx_.active(); }
    size_t rank_snapshot_bytes(int len, bool include_mtp) const;
    size_t prefix_snapshot_bytes(int len, bool include_mtp) const;
    Q4RankSnapshot capture_rank_snapshot(int len, bool include_mtp);
    void restore_rank_snapshot(const Q4RankSnapshot& snap, const std::vector<int32_t>& tokens);
    std::shared_ptr<Q4PrefixEntry> capture_prefix_entry(const std::vector<int32_t>& tokens, bool include_mtp);
    void restore_prefix_entry(const Q4PrefixEntry& entry);
    // Tier-2 mid-prompt checkpoint: the snapshot capture_prefix_entry takes at the end of a prompt, at the
    // exact interior prefix prompt[0 .. len) (0 < len < prompt.size()) instead. Restoring it and prefilling
    // from `len` continues the same chunk sequence a cold prefill that splits at `len` runs, so the result
    // is bit-identical to that cold run.
    std::shared_ptr<Q4PrefixEntry> capture_prefix_prefix(const std::vector<int32_t>& prompt, int len, bool include_mtp);
    void init_slot_pool(int max_slots);
    void select_slot(int slot_id);
    void reset_slot(int slot_id);
    void forward_slots_batch(const int* slot_ids, const int* tok_ids, const int* positions, int M,
                             int* out_next_tokens, bool compute_topk = true);
    void enqueue_multi_slot_step_body(const int* slot_ids, const int* positions, int M, bool compute_topk);
    void gather_multi_slot_host_inputs(const int* slot_ids, const int* tok_ids, const int* positions, int M);
    void submit_multi_slot_async(const int* slot_ids, const int* positions, int M, bool compute_topk);
    void finish_multi_slot_sync(int M, int* out_next_tokens);

    // Forward a batch of M tokens starting at positions[0] (must be contiguous!).
    // Updates token_history_ automatically when !is_verify; for verify, caller commits via commit_accepted().
    // compute_topk=false skips the GPU top-64 (greedy callers); read_topk_logits then recomputes it.
    void forward_batch(const int* tok_ids, const int* positions, int M,
                       int* out_next_tokens, bool compute_lm_head = true,
                       float* dump_last_logits = nullptr, bool is_verify = false,
                       bool compute_topk = true);

    // Commit n_commit accepted tokens (1 <= n_commit <= M_verify) onto GDN S_state, GDN conv_ring, PLE ring, and token_history_!
    // defer (XE_ASYNC_COMMIT): a commit that replays its graph is left in flight; the next sync of the replay
    // queue completes it, and the next write to the host stage waits for it. Without graph replay it runs eagerly.
    void commit_verify(const int* tok_ids, int pos0, int n_commit, bool defer = false);
    // Waits for every deferred replay-queue submission (session end).
    void drain_deferred() { l0_.drain_deferred(); }

    // Native MTP step (M >= 1 for step 0 feeding accepted tokens, M=1 for chained draft steps 1..K-1)
    // Uses XeBit4 shadow lm_head for fast drafting (~0.99 ms/step) while target stays exact BF16!
    void mtp_forward(const int* tok_ids, const int* positions, int M, bool from_target_h,
                     int* out_next_tok, bool compute_lm_head = true, bool compute_topk = true);

    void read_topk_logits(int rows, int K, float* out_val, int* out_idx);
    void read_all_logits(float* dst, int rows) {
        l0_.d2h(dst, d_logits_, (size_t)rows * cfg_.vocab_size * sizeof(float));
        l0_.sync();
    }
    // Full-vocab FP32 logits of ONE row of the most recent LM-head result (row < M), without copying
    // the other rows. Rows are vocab_local_-strided, exactly as topk_f32_stage1 indexes them.
    void read_logits_row(int row, float* dst);

    // DFlash-2 drafter context (TP rank 0): after the attention HC of layer L+1, copy the HC-mixed rows
    // d_mixed_ [M, H] into tap slot j of dflash_taps_ [n_taps][max_batch_][H] BF16 for target layer
    // target_layer_ids[j] (feat_tap=1). Must run before the first forward so every recorded graph copies taps.
    void enable_dflash_taps(const std::vector<int>& target_layer_ids);
    void* dflash_taps_ = nullptr;
    std::vector<int> dflash_tap_slot_; // [num_layers]: slot copied after layer l's attention HC, -1 = none

private:
    void load_kernels(const std::string& kernel_dir);
    void load_i8_tier_kernels();
    void load_config_and_weights(const std::string& model_dir, const std::string& ngram_path, const SafetensorsStore* shared_st = nullptr);
    void alloc_scratch_and_kv();
    void gather_host_inputs(const int* tok_ids, int pos0, int M, bool commit_hist);
    void launch_bf16_linear(void* x, void* w, void* out, int M, int N, int K);
    void launch_ple_linear(void* x, void* w, void* out, int M, int N, int K);
    void launch_linear(const Q4Linear& lin, void* x, void* out, int M, void* x_prerot = nullptr);
    // launch_linear's W8A16 INT8 tier path (q4_is_i8_tier): rotates x itself for int8_had128 unless x_prerot
    // already holds FWHT128(signs * x). M <= 16 decode, M > 16 prefill. K % 128 == 0, N % 16 == 0.
    void launch_i8_tier_linear(const Q4Linear& lin, void* x, void* out, int M, void* x_prerot);
    // Returns rot_out when the INT8 decode HC also wrote FWHT-128(rot_signs * mixed_out) there, else nullptr.
    void* launch_hc(const Q4HyperConn& hc, void* hc_state, void* prev_blk, void* prev_inj,
                    bool has_prev, void* mixed_out, void* inj_out, int M, bool ar_in = false,
                    void* rot_out = nullptr, void* rot_signs = nullptr);
    void launch_moe(const Q4LayerWeights& lw, void* x, void* out, int M, bool x_rot_ready = false);
    // launch_linear's XeBit4 decode path, which reads x FWHT-128-rotated (from x_prerot or its own rotation).
    bool linear_takes_prerot(const Q4Linear& lin, int M) const {
        if (q4_is_i8_tier(lin) && lin.had_block == 128) {
            return M >= 1 && M <= 16 && (lin.K & 127) == 0 && lin.K <= 8192;
        }
        return lin.bits == 4 && M >= 1 && M <= minv_m_max_ && !use_dpas_m1_ && (lin.K & 127) == 0 && lin.K <= 8192;
    }
    // XE_HC_FAST: signs of the rotation the attention HC should fuse (the block's first XeBit4 linear), or nullptr.
    void* attn_hc_rot_signs(const Q4LayerWeights& lw, int M) const {
        const Q4Linear& first = lw.is_linear ? lw.in_proj_qkvz : lw.qkv_gate_proj;
        if (!hc_fast_ || !linear_takes_prerot(first, M) || first.K != cfg_.hidden_size) return nullptr;
        return first.signs ? first.signs : signs_by_k_.at(first.K);
    }
    // XE_HC_FAST: signs of the rotation launch_moe applies to x (into d_moe_x_rot_), or nullptr.
    void* mlp_hc_rot_signs(const Q4LayerWeights& lw, int M) const {
        const Q4MoE& eg = lw.exp_gate_up;
        if (!hc_fast_ || M > max_decode_batch_ || !(eg.bits == 4 || eg.bits == 3) || eg.K != cfg_.hidden_size) return nullptr;
        return eg.signs ? eg.signs : signs_by_k_.at(eg.K);
    }
    int depth_bucket(int pos_max) const {
        if (pos_max < 128)   return 0;
        if (pos_max < 2051)  return 1;
        if (pos_max < 8192)  return 2;
        if (pos_max < 32768) return 3;
        if (pos_max < 65536) return 4;
        return 5;
    }
    int bucket_splits(int b) const { return (b == 0) ? 1 : ((b == 1) ? 8 : 16); }
    int bucket_score_stride(int b) const {
        int max_g = (max_seq_ + 3) / 4;
        static const int caps[6] = {512, 512, 2048, 8192, 16384, 262144};
        int s = std::min(caps[b], max_g);
        return std::max(s, 1);
    }
    void launch_qsa(const Q4LayerWeights& lw, void* x, void* out, int M, int bucket, void* x_prerot = nullptr);
    void enqueue_lm_head(void* h_final, int M, bool use_shadow_draft, bool compute_topk);
    void launch_loop_entry(int pass_idx, void* A, void* S_prev, void* out_bf16, int rows);
    void launch_loop_mixer(int pass_idx, int mixer_idx, void* X_inout, void* S_prev, int rows);
    void enqueue_step_body(int M, int bucket, bool compute_lm_head, bool is_verify, bool compute_topk);
    void enqueue_commit_body(int n_commit);
    void enqueue_mtp_body(int M, int bucket, bool from_target_h, bool compute_lm_head, bool compute_topk);
    ze_command_list_handle_t get_or_record_m1_graph(int bucket, bool compute_topk);
    ze_command_list_handle_t get_or_record_verify_graph(int M, int bucket, bool compute_topk);
    ze_command_list_handle_t get_or_record_commit_graph(int n_commit);
    ze_command_list_handle_t get_or_record_mtp1_graph(int bucket);
    ze_command_list_handle_t get_or_record_mtp0_graph(int M, int bucket);
};


// =========================================================================
// General Multi-GPU Tensor Parallelism Coordinator (--tp N, verified live on TP=2)
// Exposes the exact same interface as Qwen4Engine so run_qwen4_session works verbatim!
// =========================================================================
class Qwen4TPGroup {
public:
    std::vector<std::unique_ptr<L0Runtime>> l0s_;
    std::vector<std::unique_ptr<Qwen4Engine>> ranks_;
    Qwen4Config cfg_;
    int tp_size_ = 1;
    int max_seq_ = 32768;
    bool use_graph_replay_ = true;
    bool peer_p2p_ = false;
    bool last_was_mtp_ = false;
    std::vector<float> h_merged_topk_val_;
    std::vector<int>   h_merged_topk_idx_;

    Qwen4TPGroup(const std::vector<int>& device_indices,
                 bool force_spirv,
                 const std::string& kernel_dir,
                 const std::string& model_dir,
                 const std::string& ngram_path = "",
                 int max_seq = 32768,
                 int max_batch = 1024);

    ~Qwen4TPGroup();
    void set_use_graph_replay(bool v);
    void attach_loop_adapter(const std::string& kernel_dir, const std::string& loop_dir, int loop_depth);
    void warmup_graphs(int max_verify_m, bool include_topk);
    void check_tp_errors();
    void reset_state();
    void set_vision_context(const Qwen4VisionContext& ctx);
    void clear_vision_context();
    size_t prefix_snapshot_bytes(int len, bool include_mtp) const;
    std::shared_ptr<Q4PrefixEntry> capture_prefix_entry(const std::vector<int32_t>& tokens, bool include_mtp);
    void restore_prefix_entry(const Q4PrefixEntry& entry);
    // Tier-2 mid-prompt checkpoint: the snapshot capture_prefix_entry takes at the end of a prompt, at the
    // exact interior prefix prompt[0 .. len) (0 < len < prompt.size()) instead. Restoring it and prefilling
    // from `len` continues the same chunk sequence a cold prefill that splits at `len` runs, so the result
    // is bit-identical to that cold run.
    std::shared_ptr<Q4PrefixEntry> capture_prefix_prefix(const std::vector<int32_t>& prompt, int len, bool include_mtp);
    void init_slot_pool(int max_slots);
    void select_slot(int slot_id);
    void reset_slot(int slot_id);
    void forward_slots_batch(const int* slot_ids, const int* tok_ids, const int* positions, int M,
                             int* out_next_tokens, bool compute_topk = true);
    void forward_batch(const int* tok_ids, const int* positions, int M,
                       int* out_next_tokens, bool compute_lm_head = true,
                       float* dump_last_logits = nullptr, bool is_verify = false,
                       bool compute_topk = true);
    // defer: every rank whose commit replays its graph leaves it in flight. Rank 0's completes under the
    // drafter's next queue sync; each rank waits for its own before its host stage is rewritten (next forward).
    void commit_verify(const int* tok_ids, int pos0, int n_commit, bool defer = false);
    void drain_deferred() { for (auto& rk : ranks_) rk->drain_deferred(); }
    void mtp_forward(const int* tok_ids, const int* positions, int M,
                     bool from_target_h, int* out_next_token,
                     bool compute_lm_head = true, bool compute_topk = true);
    void read_topk_logits(int M, int K, float* out_vals, int* out_idxs);
    void read_all_logits(float* dst, int rows);
    void read_logits_row(int row, float* dst);
};

} // namespace xe2
