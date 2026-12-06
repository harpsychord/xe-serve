#include "qwen4_model.hpp"
#include "hadamard_signs.hpp"
#include "json_mini.hpp"
#include "qwen4_i8_tiers.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <mutex>
#include <thread>

namespace xe2 {

namespace {

// Fail-closed 0/1 switch: unset -> dflt, "0" / "1" -> that value, anything else throws.
bool env_switch(const char* name, bool dflt) {
    const char* e = std::getenv(name);
    if (!e) return dflt;
    const std::string v(e);
    if (v != "0" && v != "1") throw std::runtime_error(std::string(name) + " must be 0 or 1 (got '" + v + "')");
    return v == "1";
}

inline float bf16_to_f32_host(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_to_bf16_host(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t)((u + 0x7FFFu + lsb) >> 16);
}

// In-place 128-point orthonormal Sylvester FWHT on CPU float[128]
void fwht128_cpu(float* a) {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += 2 * len) {
            for (int j = 0; j < len; ++j) {
                float u = a[i + j], v = a[i + j + len];
                a[i + j] = u + v;
                a[i + j + len] = u - v;
            }
        }
    }
    const float inv = 0.08838834764831845f; // 1/sqrt(128)
    for (int i = 0; i < 128; ++i) a[i] *= inv;
}

void* upload_bf16(L0Runtime& l0, const SafetensorsStore& st, const std::string& name, size_t expected_elems) {
    const auto& tv = st.get(name);
    if (tv.dtype != "BF16") {
        throw std::runtime_error("Fail-closed dtype mismatch for " + name + ": expected BF16, got " + tv.dtype);
    }
    size_t elems = 1;
    for (int64_t s : tv.shape) elems *= (size_t)s;
    if (elems != expected_elems || tv.nbytes != expected_elems * 2) {
        throw std::runtime_error("Fail-closed shape/size mismatch for " + name);
    }
    void* dev = l0.alloc_device(tv.nbytes, 64);
    l0.h2d(dev, tv.data, tv.nbytes);
    return dev;
}

void* upload_bf16_folded_had128(L0Runtime& l0, const SafetensorsStore& st, const std::string& name, int N, int K) {
    const auto& tv = st.get(name);
    if (tv.dtype != "BF16" || tv.nbytes != (size_t)N * K * 2) {
        throw std::runtime_error("Fail-closed shape/dtype mismatch for folded Had128 " + name);
    }
    const uint16_t* src = reinterpret_cast<const uint16_t*>(tv.data);
    std::vector<uint16_t> dst((size_t)N * K);
    float tmp[128];
    for (int n = 0; n < N; ++n) {
        for (int k0 = 0; k0 < K; k0 += 128) {
            for (int j = 0; j < 128; ++j) tmp[j] = bf16_to_f32_host(src[(size_t)n * K + k0 + j]);
            fwht128_cpu(tmp);
            for (int j = 0; j < 128; ++j) dst[(size_t)n * K + k0 + j] = f32_to_bf16_host(tmp[j]);
        }
    }
    void* dev = l0.alloc_device(dst.size() * 2, 64);
    l0.h2d(dev, dst.data(), dst.size() * 2);
    l0.sync();
    return dev;
}

void* upload_as_f32(L0Runtime& l0, const SafetensorsStore& st, const std::string& name, size_t expected_elems) {
    const auto& tv = st.get(name);
    size_t elems = 1;
    for (int64_t s : tv.shape) elems *= (size_t)s;
    if (elems != expected_elems) {
        throw std::runtime_error("Fail-closed elem count mismatch for " + name);
    }
    std::vector<float> tmp(expected_elems);
    if (tv.dtype == "F32") {
        std::memcpy(tmp.data(), tv.data, tv.nbytes);
    } else if (tv.dtype == "BF16") {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(tv.data);
        for (size_t i = 0; i < expected_elems; ++i) tmp[i] = bf16_to_f32_host(src[i]);
    } else {
        throw std::runtime_error("Fail-closed unsupported dtype for " + name + ": " + tv.dtype);
    }
    void* dev = l0.alloc_device(expected_elems * sizeof(float), 64);
    l0.h2d(dev, tmp.data(), expected_elems * sizeof(float));
    l0.sync();
    return dev;
}

void* upload_fused_bf16_rows(L0Runtime& l0, const SafetensorsStore& st,
                             const std::vector<std::string>& names, int K, int expected_N) {
    std::vector<uint16_t> buf((size_t)expected_N * K);
    int n_off = 0;
    for (const auto& nm : names) {
        const auto& tv = st.get(nm);
        if (tv.dtype != "BF16" || tv.shape.size() != 2 || tv.shape[1] != K) {
            throw std::runtime_error("Fail-closed fused BF16 shape/dtype mismatch: " + nm);
        }
        int rn = (int)tv.shape[0];
        std::memcpy(buf.data() + (size_t)n_off * K, tv.data, tv.nbytes);
        n_off += rn;
    }
    if (n_off != expected_N) {
        throw std::runtime_error("Fail-closed fused BF16 total N mismatch");
    }
    void* dev = l0.alloc_device(buf.size() * 2, 64);
    l0.h2d(dev, buf.data(), buf.size() * 2);
    l0.sync();
    return dev;
}

// W8A16 INT8 tier loaders: defined with the other sliced loaders below (after ColSliceSpec).
Q4Linear load_i8_linear(L0Runtime& l0, const SafetensorsStore& st, const std::vector<std::string>& prefixes,
                        int expected_K, int expected_N, const i8tiers::I8TierTable& i8);
Q4MoE load_i8_moe(L0Runtime& l0, const SafetensorsStore& st, const std::string& prefix, int E, int K, int N,
                  const i8tiers::I8TierTable& i8);

// Loads a single or vertically-fused linear (auto-detects BF16 vs XeBit4 vs XeBit3 vs W8A16 INT8, fail-closed!)
// A fused group either ships .i8_weight for every part or for none of them.
Q4Linear load_q4_linear(L0Runtime& l0, const SafetensorsStore& st,
                        const std::vector<std::string>& prefixes, int expected_K, int expected_N,
                        const i8tiers::I8TierTable& i8) {
    Q4Linear lin;
    lin.K = expected_K;
    lin.N = expected_N;

    int n_i8 = 0;
    for (const auto& p : prefixes) n_i8 += st.has(p + ".i8_weight") ? 1 : 0;
    if (n_i8 > 0) {
        if (n_i8 != (int)prefixes.size()) {
            throw std::runtime_error("Fail-closed: fused projection group mixes .i8_weight with another storage at " + prefixes[0]);
        }
        return load_i8_linear(l0, st, prefixes, expected_K, expected_N, i8);
    }

    bool has_packed = st.has(prefixes[0] + ".q_pack");
    bool has_bf16   = st.has(prefixes[0] + ".weight");
    if (!has_packed && !has_bf16) {
        throw std::runtime_error("Fail-closed: missing both .q_pack and .weight for " + prefixes[0]);
    }
    if (!has_packed) {
        lin.bits = 16;
        std::vector<std::string> wnames;
        for (const auto& p : prefixes) wnames.push_back(p + ".weight");
        lin.bf16_w = upload_fused_bf16_rows(l0, st, wnames, expected_K, expected_N);
        return lin;
    }

    const auto& q0 = st.get(prefixes[0] + ".q_pack");
    if (q0.dtype != "I32" || q0.shape.size() != 2) {
        throw std::runtime_error("Fail-closed q_pack dtype/rank for " + prefixes[0]);
    }
    int64_t r0 = q0.shape[0];
    int bits = 0;
    if (r0 == expected_K / 8) bits = 4;
    else if (r0 == 3 * (expected_K / 32)) bits = 3;
    else throw std::runtime_error("Fail-closed unknown q_pack row count for " + prefixes[0]);
    lin.bits = bits;

    int q_rows = (int)r0;
    int u_rows = expected_K / 64;
    std::vector<int32_t> q_all((size_t)q_rows * expected_N);
    std::vector<uint16_t> u_all((size_t)u_rows * expected_N);
    std::vector<float> d_all((size_t)expected_N);
    bool any_bc = false;
    for (const auto& p : prefixes) {
        if (st.has(p + ".bias_corr")) any_bc = true;
    }
    std::vector<float> bc_all(any_bc ? (size_t)expected_N : 0, 0.0f);

    int n_off = 0;
    for (const auto& p : prefixes) {
        const auto& tvq = st.get(p + ".q_pack");
        const auto& tvu = st.get(p + ".u_pack");
        const auto& tvd = st.get(p + ".d_row");
        if (tvq.shape[0] != q_rows || tvu.shape[0] != u_rows || tvd.shape[0] != tvq.shape[1]) {
            throw std::runtime_error("Fail-closed packed tensor mismatch for " + p);
        }
        int rn = (int)tvq.shape[1];
        const int32_t* sq = reinterpret_cast<const int32_t*>(tvq.data);
        const uint16_t* su = reinterpret_cast<const uint16_t*>(tvu.data);
        for (int r = 0; r < q_rows; ++r) {
            std::memcpy(q_all.data() + (size_t)r * expected_N + n_off, sq + (size_t)r * rn, (size_t)rn * 4);
        }
        for (int r = 0; r < u_rows; ++r) {
            std::memcpy(u_all.data() + (size_t)r * expected_N + n_off, su + (size_t)r * rn, (size_t)rn * 2);
        }
        std::memcpy(d_all.data() + n_off, tvd.data, (size_t)rn * 4);
        if (st.has(p + ".bias_corr")) {
            const auto& tvb = st.get(p + ".bias_corr");
            if (tvb.dtype != "F32" || tvb.shape.size() != 1 || tvb.shape[0] != rn) {
                throw std::runtime_error("Fail-closed bias_corr shape/dtype mismatch for " + p);
            }
            std::memcpy(bc_all.data() + n_off, tvb.data, (size_t)rn * 4);
        }
        n_off += rn;
    }
    if (n_off != expected_N) {
        throw std::runtime_error("Fail-closed fused packed linear N mismatch on " + prefixes[0]);
    }
    lin.q_pack = l0.alloc_device(q_all.size() * 4, 64);
    lin.u_pack = l0.alloc_device(u_all.size() * 2, 64);
    lin.d_row  = l0.alloc_device(d_all.size() * 4, 64);
    if (any_bc) lin.bias_corr = l0.alloc_device(bc_all.size() * 4, 64);
    l0.h2d(lin.q_pack, q_all.data(), q_all.size() * 4);
    l0.h2d(lin.u_pack, u_all.data(), u_all.size() * 2);
    l0.h2d(lin.d_row,  d_all.data(), d_all.size() * 4);
    if (any_bc) l0.h2d(lin.bias_corr, bc_all.data(), bc_all.size() * 4);
    l0.sync();
    return lin;
}

Q4MoE load_q4_moe(L0Runtime& l0, const SafetensorsStore& st, const std::string& prefix, int E, int K, int N,
                  const i8tiers::I8TierTable& i8) {
    if (st.has(prefix + ".i8_weight")) return load_i8_moe(l0, st, prefix, E, K, N, i8);
    Q4MoE m;
    m.E = E; m.K = K; m.N = N;
    const auto& tvq = st.get(prefix + ".q_pack");
    const auto& tvu = st.get(prefix + ".u_pack");
    const auto& tvd = st.get(prefix + ".d_row");
    if (tvq.dtype != "I32" || tvq.shape.size() != 3 || tvq.shape[0] != E || tvq.shape[2] != N) {
        throw std::runtime_error("Fail-closed MoE q_pack shape/dtype for " + prefix);
    }
    if (tvq.shape[1] == K / 8) m.bits = 4;
    else if (tvq.shape[1] == 3 * (K / 32)) m.bits = 3;
    else throw std::runtime_error("Fail-closed MoE q_pack rows for " + prefix);
    if (tvu.shape.size() != 3 || tvu.shape[0] != E || tvu.shape[1] != K / 64 || tvu.shape[2] != N) {
        throw std::runtime_error("Fail-closed MoE u_pack shape for " + prefix);
    }
    if (tvd.dtype != "F32" || tvd.shape.size() != 2 || tvd.shape[0] != E || tvd.shape[1] != N) {
        throw std::runtime_error("Fail-closed MoE d_row shape for " + prefix);
    }
    m.q_pack = l0.alloc_device(tvq.nbytes, 64);
    m.u_pack = l0.alloc_device(tvu.nbytes, 64);
    m.d_row  = l0.alloc_device(tvd.nbytes, 64);
    l0.h2d(m.q_pack, tvq.data, tvq.nbytes);
    l0.h2d(m.u_pack, tvu.data, tvu.nbytes);
    l0.h2d(m.d_row,  tvd.data, tvd.nbytes);
    if (st.has(prefix + ".bias_corr")) {
        const auto& tvb = st.get(prefix + ".bias_corr");
        if (tvb.dtype != "F32" || tvb.shape.size() != 2 || tvb.shape[0] != E || tvb.shape[1] != N) {
            throw std::runtime_error("Fail-closed MoE bias_corr shape/dtype for " + prefix);
        }
        m.bias_corr = l0.alloc_device(tvb.nbytes, 64);
        l0.h2d(m.bias_corr, tvb.data, tvb.nbytes);
    }
    l0.sync();
    return m;
}

static void quantize_bf16_to_int8_rows(const uint16_t* src, int N, int K,
                                       std::vector<int8_t>& out_q, std::vector<float>& out_sc) {
    out_q.resize((size_t)N * K);
    out_sc.resize((size_t)N);
    int nthr = std::min(8, std::max(1, N / 64));
    std::vector<std::thread> threads;
    threads.reserve(nthr);
    for (int t = 0; t < nthr; ++t) {
        int r0 = (int)((int64_t)t * N / nthr);
        int r1 = (int)((int64_t)(t + 1) * N / nthr);
        threads.emplace_back([&, r0, r1]() {
            for (int r = r0; r < r1; ++r) {
                const uint16_t* row = src + (size_t)r * K;
                float amax = 0.0f;
                for (int k = 0; k < K; ++k) {
                    uint32_t u = (uint32_t)row[k] << 16;
                    float v; std::memcpy(&v, &u, 4);
                    float a = std::fabs(v);
                    if (a > amax) amax = a;
                }
                float sc = std::max(amax, 1e-12f) / 127.0f;
                float inv = 1.0f / sc;
                out_sc[r] = sc;
                int8_t* dst = out_q.data() + (size_t)r * K;
                for (int k = 0; k < K; ++k) {
                    uint32_t u = (uint32_t)row[k] << 16;
                    float v; std::memcpy(&v, &u, 4);
                    int q = (int)std::lrintf(v * inv);
                    if (q > 127) q = 127;
                    else if (q < -127) q = -127;
                    dst[k] = (int8_t)q;
                }
            }
        });
    }
    for (auto& th : threads) th.join();
}

static std::vector<uint32_t> pack_i8_to_vnni(const int8_t* src, int N, int K) {
    // Pack [N, K] row-major INT8 -> [N/16, K/32, 8, 16] uint32 for intel_sub_group_block_read8 + DPAS
    if ((N & 15) != 0 || (K & 31) != 0) {
        throw std::runtime_error("pack_i8_to_vnni requires N%16==0 and K%32==0");
    }
    int nb_tot = N >> 4;
    int kb_tot = K >> 5;
    std::vector<uint32_t> dst((size_t)nb_tot * kb_tot * 128);
    for (int nb = 0; nb < nb_tot; ++nb) {
        for (int kb = 0; kb < kb_tot; ++kb) {
            uint32_t* out = dst.data() + ((size_t)nb * kb_tot + kb) * 128;
            for (int c = 0; c < 16; ++c) {
                const uint32_t* row = reinterpret_cast<const uint32_t*>(src + (size_t)(nb * 16 + c) * K + kb * 32);
                for (int r = 0; r < 8; ++r) {
                    out[r * 16 + c] = row[r];
                }
            }
        }
    }
    return dst;
}

static Q4Linear load_bf16_as_int8_linear(L0Runtime& l0, const SafetensorsStore& st, const std::string& key, int K, int N) {
    const auto& tv = st.get(key);
    if (tv.dtype != "BF16" || tv.nbytes != (size_t)N * K * 2) {
        throw std::runtime_error("Fail-closed BF16->INT8 shape/dtype mismatch for " + key);
    }
    return upload_bf16_rows_as_int8_vnni(l0, reinterpret_cast<const uint16_t*>(tv.data), N, K);
}


struct ColSliceSpec {
    std::string prefix;
    int col_start;
    int col_len;
};

// ===========================================================================
// W8A16 INT8 tier tensors (XeBit4.9 / 5.5 / 6.2 / 8.3). src/qwen4_i8_tiers.hpp owns the contract:
// every INT8 loader resolves the module's tier from config.json (I8TierTable::resolve throws when it is
// not declared), checks the full tensor against that declaration and the geometry the engine drives it
// with, and refuses a module that ships a second storage or a bias_corr next to its i8_weight.
// Device layout == checkpoint layout: q_pack = I8 rows, d_row = FP32 scales (both sliced, never repacked).
// ===========================================================================
i8tiers::TensorInfo i8_tensor_info(const TensorView& tv) {
    return i8tiers::TensorInfo{tv.dtype, tv.shape, tv.nbytes};
}

void i8_reject_sidecars(const SafetensorsStore& st, const std::string& p) {
    for (const char* leaf : {".weight", ".q_pack", ".u_pack", ".d_row", ".bias_corr"}) {
        if (st.has(p + leaf)) {
            throw std::runtime_error("Fail-closed: " + p + ".i8_weight conflicts with " + p + leaf +
                                     " (a W8A16 INT8 module ships .i8_weight + .i8_scale only)");
        }
    }
}

// Validates <p>.i8_weight / .i8_scale against config.json and (E, K, N); returns both tensors.
std::pair<const TensorView*, const TensorView*> i8_checked(const SafetensorsStore& st, const std::string& p,
                                                            const i8tiers::I8TierTable& i8, bool is_moe,
                                                            int E, int K, int N) {
    if (!st.has(p + ".i8_scale")) throw std::runtime_error("Fail-closed: " + p + " ships .i8_weight but no .i8_scale");
    const TensorView& tw = st.get(p + ".i8_weight");
    const TensorView& ts = st.get(p + ".i8_scale");
    const std::string err = i8tiers::i8_validate_module(i8.resolve(p), i8_tensor_info(tw), i8_tensor_info(ts),
                                                        is_moe, E, K, N);
    if (!err.empty()) throw std::runtime_error("Fail-closed INT8 tensor " + p + ": " + err);
    return {&tw, &ts};
}

// The fused loaders learn each part's N from its own header; K must match the geometry up front.
int i8_part_rows(const TensorView& tw, const std::string& p, int K) {
    if (tw.shape.size() != 2 || tw.shape[1] != K) {
        throw std::runtime_error("Fail-closed INT8 tensor " + p + ": i8_weight must be [N, " + std::to_string(K) +
                                 "] (got " + i8tiers::i8_shape_str(tw.shape) + ")");
    }
    return (int)tw.shape[0];
}

void i8_same_tier(const i8tiers::I8TierTable& i8, const i8tiers::Meta& meta, const std::string& p) {
    if (!meta.same(i8.resolve(p))) {
        throw std::runtime_error("Fail-closed: mismatched INT8 tiers inside one fused projection group at " + p);
    }
}

// Uploads a host-staged shard and returns only once both copies completed, so the caller's vectors can go.
Q4Linear i8_upload_linear(L0Runtime& l0, const int8_t* w, size_t w_bytes, const float* s, size_t s_bytes,
                          const i8tiers::Meta& meta, int K, int N) {
    (void)w_bytes;
    Q4Linear lin;
    lin.bits = 8;
    lin.group_size = meta.group_size;
    lin.had_block = meta.had_block;
    lin.K = K;
    lin.N = N;
    auto qv = pack_i8_to_vnni(w, N, K);
    lin.q_pack = l0.alloc_device(qv.size() * sizeof(uint32_t), 64);
    lin.d_row  = l0.alloc_device(s_bytes, 64);
    l0.h2d(lin.q_pack, qv.data(), qv.size() * sizeof(uint32_t));
    l0.h2d(lin.d_row,  s, s_bytes);
    l0.sync();
    return lin;
}

void i8_upload_moe(L0Runtime& l0, Q4MoE& m, const int8_t* w, size_t w_bytes, const float* s, size_t s_bytes) {
    (void)w_bytes;
    if ((m.N & 15) != 0 || (m.K & 31) != 0) {
        throw std::runtime_error("i8_upload_moe VNNI repack requires N%16==0 and K%32==0");
    }
    const size_t nb_tot = (size_t)(m.N >> 4);
    const size_t kb_tot = (size_t)(m.K >> 5);
    const size_t exp_u32 = nb_tot * kb_tot * 128u;
    std::vector<uint32_t> qv((size_t)m.E * exp_u32);
    for (int e = 0; e < m.E; ++e) {
        const int8_t* src = w + (size_t)e * m.N * m.K;
        uint32_t* dst_e = qv.data() + (size_t)e * exp_u32;
        for (size_t nb = 0; nb < nb_tot; ++nb) {
            for (size_t kb = 0; kb < kb_tot; ++kb) {
                uint32_t* out = dst_e + (nb * kb_tot + kb) * 128u;
                for (int c = 0; c < 16; ++c) {
                    const uint32_t* row = reinterpret_cast<const uint32_t*>(src + (nb * 16u + (size_t)c) * (size_t)m.K + kb * 32u);
                    for (int r = 0; r < 8; ++r) {
                        out[r * 16 + c] = row[r];
                    }
                }
            }
        }
    }
    m.q_pack = l0.alloc_device(qv.size() * sizeof(uint32_t), 64);
    m.d_row  = l0.alloc_device(s_bytes, 64);
    l0.h2d(m.q_pack, qv.data(), qv.size() * sizeof(uint32_t));
    l0.h2d(m.d_row,  s, s_bytes);
    l0.sync(); // Keep the caller's staging vectors alive until both async DMA uploads finish.
}

// Whole (TP = 1) linear, or a vertical concat of whole parts (in_proj_qkv | in_proj_z, gate | up, ...).
Q4Linear load_i8_linear(L0Runtime& l0, const SafetensorsStore& st, const std::vector<std::string>& prefixes,
                        int expected_K, int expected_N, const i8tiers::I8TierTable& i8) {
    i8tiers::Meta meta;
    std::vector<const TensorView*> ws(prefixes.size(), nullptr), ss(prefixes.size(), nullptr);
    std::vector<int> ns(prefixes.size(), 0);
    for (size_t i = 0; i < prefixes.size(); ++i) {
        const std::string& p = prefixes[i];
        i8_reject_sidecars(st, p);
        const i8tiers::Meta m = i8.resolve(p);
        if (i == 0) meta = m;
        else i8_same_tier(i8, meta, p);
        const TensorView& tw = st.get(p + ".i8_weight");
        ns[i] = i8_part_rows(tw, p, expected_K);
        const auto tvs = i8_checked(st, p, i8, /*is_moe=*/false, 0, expected_K, ns[i]);
        ws[i] = tvs.first;
        ss[i] = tvs.second;
    }
    int n_tot = 0;
    for (int n : ns) n_tot += n;
    if (n_tot != expected_N) throw std::runtime_error("Fail-closed fused INT8 linear N mismatch on " + prefixes[0]);
    const int sw = i8tiers::i8_is_g128(meta) ? expected_K / i8tiers::kGroup : 1; // scale entries per row
    std::vector<int8_t> w_all((size_t)expected_N * expected_K);
    std::vector<float>  s_all((size_t)expected_N * sw);
    int n_off = 0;
    for (size_t i = 0; i < prefixes.size(); ++i) {
        i8tiers::i8_copy_rows(reinterpret_cast<const int8_t*>(ws[i]->data), ns[i], expected_K, 0, ns[i],
                              w_all.data() + (size_t)n_off * expected_K);
        i8tiers::i8_copy_rows(reinterpret_cast<const float*>(ss[i]->data), ns[i], sw, 0, ns[i],
                              s_all.data() + (size_t)n_off * sw);
        n_off += ns[i];
    }
    return i8_upload_linear(l0, w_all.data(), w_all.size(), s_all.data(), s_all.size() * sizeof(float),
                            meta, expected_K, expected_N);
}

// Column-parallel shard (output rows) of one linear, or of several parts / sub-slices concatenated.
// Weight rows and scale rows share the leading N axis, so one row range serves both.
Q4Linear load_i8_linear_col_slices(L0Runtime& l0, const SafetensorsStore& st,
                                   const std::vector<ColSliceSpec>& specs, int expected_K,
                                   const i8tiers::I8TierTable& i8) {
    i8tiers::Meta meta;
    std::vector<const TensorView*> ws(specs.size(), nullptr), ss(specs.size(), nullptr);
    std::vector<int> fulls(specs.size(), 0);
    int total_N = 0;
    for (size_t i = 0; i < specs.size(); ++i) {
        const ColSliceSpec& sp = specs[i];
        i8_reject_sidecars(st, sp.prefix);
        const i8tiers::Meta m = i8.resolve(sp.prefix);
        if (i == 0) meta = m;
        else i8_same_tier(i8, meta, sp.prefix);
        fulls[i] = i8_part_rows(st.get(sp.prefix + ".i8_weight"), sp.prefix, expected_K);
        const auto tvs = i8_checked(st, sp.prefix, i8, /*is_moe=*/false, 0, expected_K, fulls[i]);
        ws[i] = tvs.first;
        ss[i] = tvs.second;
        total_N += sp.col_len;
    }
    const int sw = i8tiers::i8_is_g128(meta) ? expected_K / i8tiers::kGroup : 1;
    std::vector<int8_t> w_all((size_t)total_N * expected_K);
    std::vector<float>  s_all((size_t)total_N * sw);
    int n_off = 0;
    for (size_t i = 0; i < specs.size(); ++i) {
        const ColSliceSpec& sp = specs[i];
        if (sp.col_start < 0 || sp.col_len <= 0 || sp.col_start + sp.col_len > fulls[i]) {
            throw std::runtime_error("Fail-closed INT8 col-slice out of bounds: " + sp.prefix);
        }
        i8tiers::i8_copy_rows(reinterpret_cast<const int8_t*>(ws[i]->data), fulls[i], expected_K, sp.col_start, sp.col_len,
                              w_all.data() + (size_t)n_off * expected_K);
        i8tiers::i8_copy_rows(reinterpret_cast<const float*>(ss[i]->data), fulls[i], sw, sp.col_start, sp.col_len,
                              s_all.data() + (size_t)n_off * sw);
        n_off += sp.col_len;
    }
    return i8_upload_linear(l0, w_all.data(), w_all.size(), s_all.data(), s_all.size() * sizeof(float),
                            meta, expected_K, total_N);
}

// Row-parallel shard (K range [k_start, +k_len), 128-aligned) of one linear: weight columns and, for
// int8_g128, the matching scale columns. int8_had128 keeps its single per-row scale untouched because
// the FWHT-128 blocks are K-independent (the caller offsets `signs` by k_start).
Q4Linear load_i8_linear_row_slice(L0Runtime& l0, const SafetensorsStore& st, const std::string& p,
                                  int full_K, int k_start, int k_len, int expected_N,
                                  const i8tiers::I8TierTable& i8) {
    i8_reject_sidecars(st, p);
    const auto tvs = i8_checked(st, p, i8, /*is_moe=*/false, 0, full_K, expected_N);
    const i8tiers::Meta meta = i8.resolve(p);
    const int8_t* w = reinterpret_cast<const int8_t*>(tvs.first->data);
    const float*  s = reinterpret_cast<const float*>(tvs.second->data);
    const int sw = i8tiers::i8_is_g128(meta) ? k_len / i8tiers::kGroup : 1;
    std::vector<int8_t> w_all((size_t)expected_N * k_len);
    std::vector<float>  s_all((size_t)expected_N * sw);
    i8tiers::i8_copy_k_slice_i8(w, expected_N, full_K, k_start, k_len, w_all.data());
    if (i8tiers::i8_is_g128(meta)) i8tiers::i8_copy_k_slice_scale(s, expected_N, full_K, k_start, k_len, s_all.data());
    else                           std::memcpy(s_all.data(), s, (size_t)expected_N * sizeof(float));
    return i8_upload_linear(l0, w_all.data(), w_all.size(), s_all.data(), s_all.size() * sizeof(float),
                            meta, k_len, expected_N);
}

Q4MoE load_i8_moe(L0Runtime& l0, const SafetensorsStore& st, const std::string& prefix, int E, int K, int N,
                  const i8tiers::I8TierTable& i8) {
    i8_reject_sidecars(st, prefix);
    const auto tvs = i8_checked(st, prefix, i8, /*is_moe=*/true, E, K, N);
    const i8tiers::Meta meta = i8.resolve(prefix);
    Q4MoE m;
    m.bits = 8;
    m.group_size = meta.group_size;
    m.had_block = meta.had_block;
    m.E = E;
    m.K = K;
    m.N = N;
    i8_upload_moe(l0, m, reinterpret_cast<const int8_t*>(tvs.first->data), tvs.first->nbytes,
                  reinterpret_cast<const float*>(tvs.second->data), tvs.second->nbytes);
    return m;
}

// TP shard of the routed experts, the same geometry as load_q4_moe_tp:
//   is_gate_up: gate[r*I_loc .. +I_loc] | up[I_full + r*I_loc .. +I_loc] along N -> N_local = 2*I_loc
//   down:       K range [r*k_loc, +k_loc) (128-aligned, so whole groups) -> K_local = k_loc
Q4MoE load_i8_moe_tp(L0Runtime& l0, const SafetensorsStore& st, const std::string& prefix,
                     int E, int full_K, int full_N, int tp_rank, int tp_size, bool is_gate_up,
                     const i8tiers::I8TierTable& i8) {
    if (tp_size == 1) return load_i8_moe(l0, st, prefix, E, full_K, full_N, i8);
    i8_reject_sidecars(st, prefix);
    const auto tvs = i8_checked(st, prefix, i8, /*is_moe=*/true, E, full_K, full_N);
    const i8tiers::Meta meta = i8.resolve(prefix);
    const int G = full_K / i8tiers::kGroup;
    const int8_t* w = reinterpret_cast<const int8_t*>(tvs.first->data);
    const float*  s = reinterpret_cast<const float*>(tvs.second->data);

    Q4MoE m;
    m.bits = 8;
    m.group_size = meta.group_size;
    m.had_block = meta.had_block;
    m.E = E;
    if (is_gate_up) {
        const int I_full = full_N / 2;
        const int I_loc  = i8tiers::i8_shard_len(I_full, tp_size);
        const int n_loc  = 2 * I_loc;
        m.K = full_K;
        m.N = n_loc;
        std::vector<int8_t> wo((size_t)E * n_loc * full_K);
        std::vector<float>  so((size_t)E * n_loc * G);
        for (int e = 0; e < E; ++e) {
            i8tiers::i8_copy_gate_up_rows(w + (size_t)e * full_N * full_K, full_N, I_full, I_loc, tp_rank, full_K,
                                          wo.data() + (size_t)e * n_loc * full_K);
            i8tiers::i8_copy_gate_up_rows(s + (size_t)e * full_N * G, full_N, I_full, I_loc, tp_rank, G,
                                          so.data() + (size_t)e * n_loc * G);
        }
        i8_upload_moe(l0, m, wo.data(), wo.size(), so.data(), so.size() * sizeof(float));
    } else {
        const int k_loc = i8tiers::i8_shard_len(full_K, tp_size);
        const int k0    = tp_rank * k_loc;
        const int gl    = k_loc / i8tiers::kGroup;
        m.K = k_loc;
        m.N = full_N;
        std::vector<int8_t> wo((size_t)E * full_N * k_loc);
        std::vector<float>  so((size_t)E * full_N * gl);
        for (int e = 0; e < E; ++e) {
            i8tiers::i8_copy_k_slice_i8(w + (size_t)e * full_N * full_K, full_N, full_K, k0, k_loc,
                                        wo.data() + (size_t)e * full_N * k_loc);
            i8tiers::i8_copy_k_slice_scale(s + (size_t)e * full_N * G, full_N, full_K, k0, k_loc,
                                           so.data() + (size_t)e * full_N * gl);
        }
        i8_upload_moe(l0, m, wo.data(), wo.size(), so.data(), so.size() * sizeof(float));
    }
    return m;
}

// Column-parallel sliced loader (supports BF16, XeBit4, XeBit3, W8A16 INT8, arbitrary concatenated sub-slices!)
Q4Linear load_q4_linear_col_slices(L0Runtime& l0, const SafetensorsStore& st,
                                   const std::vector<ColSliceSpec>& specs, int expected_K,
                                   const i8tiers::I8TierTable& i8) {
    int total_N = 0;
    for (const auto& sp : specs) total_N += sp.col_len;
    Q4Linear lin;
    lin.K = expected_K;
    lin.N = total_N;

    int n_i8 = 0;
    for (const auto& sp : specs) n_i8 += st.has(sp.prefix + ".i8_weight") ? 1 : 0;
    if (n_i8 > 0) {
        if (n_i8 != (int)specs.size()) {
            throw std::runtime_error("Fail-closed: fused column-slice group mixes .i8_weight with another storage at " + specs[0].prefix);
        }
        return load_i8_linear_col_slices(l0, st, specs, expected_K, i8);
    }

    bool has_packed = st.has(specs[0].prefix + ".q_pack");
    if (!has_packed) {
        lin.bits = 16;
        std::vector<uint16_t> buf((size_t)total_N * expected_K);
        int n_off = 0;
        for (const auto& sp : specs) {
            const auto& tv = st.get(sp.prefix + ".weight");
            if (tv.dtype != "BF16" || tv.shape.size() != 2 || tv.shape[1] != expected_K)
                throw std::runtime_error("Fail-closed BF16 col-slice mismatch: " + sp.prefix);
            const uint16_t* src = reinterpret_cast<const uint16_t*>(tv.data);
            std::memcpy(buf.data() + (size_t)n_off * expected_K,
                        src + (size_t)sp.col_start * expected_K,
                        (size_t)sp.col_len * expected_K * 2);
            n_off += sp.col_len;
        }
        lin.bf16_w = l0.alloc_device(buf.size() * 2, 64);
        l0.h2d(lin.bf16_w, buf.data(), buf.size() * 2);
        l0.sync();
        return lin;
    }

    const auto& q0 = st.get(specs[0].prefix + ".q_pack");
    int q_rows = (int)q0.shape[0];
    int u_rows = expected_K / 64;
    if (q_rows == expected_K / 8) lin.bits = 4;
    else if (q_rows == 3 * (expected_K / 32)) lin.bits = 3;
    else throw std::runtime_error("Fail-closed unknown q_pack rows for " + specs[0].prefix);

    std::vector<int32_t>  q_all((size_t)q_rows * total_N);
    std::vector<uint16_t> u_all((size_t)u_rows * total_N);
    std::vector<float>    d_all((size_t)total_N);
    bool any_bc = false;
    for (const auto& sp : specs) {
        if (st.has(sp.prefix + ".bias_corr")) any_bc = true;
    }
    std::vector<float> bc_all(any_bc ? (size_t)total_N : 0, 0.0f);

    int n_off = 0;
    for (const auto& sp : specs) {
        const auto& tvq = st.get(sp.prefix + ".q_pack");
        const auto& tvu = st.get(sp.prefix + ".u_pack");
        const auto& tvd = st.get(sp.prefix + ".d_row");
        int full_N = (int)tvq.shape[1];
        if (sp.col_start < 0 || sp.col_start + sp.col_len > full_N)
            throw std::runtime_error("Fail-closed col-slice out of bounds: " + sp.prefix);
        const int32_t*  sq = reinterpret_cast<const int32_t*>(tvq.data);
        const uint16_t* su = reinterpret_cast<const uint16_t*>(tvu.data);
        const float*    sd = reinterpret_cast<const float*>(tvd.data);
        for (int r = 0; r < q_rows; ++r) {
            std::memcpy(q_all.data() + (size_t)r * total_N + n_off,
                        sq + (size_t)r * full_N + sp.col_start, (size_t)sp.col_len * 4);
        }
        for (int r = 0; r < u_rows; ++r) {
            std::memcpy(u_all.data() + (size_t)r * total_N + n_off,
                        su + (size_t)r * full_N + sp.col_start, (size_t)sp.col_len * 2);
        }
        std::memcpy(d_all.data() + n_off, sd + sp.col_start, (size_t)sp.col_len * 4);
        if (st.has(sp.prefix + ".bias_corr")) {
            const auto& tvb = st.get(sp.prefix + ".bias_corr");
            if (tvb.dtype != "F32" || tvb.shape.size() != 1 || tvb.shape[0] != full_N) {
                throw std::runtime_error("Fail-closed col-slice bias_corr shape/dtype: " + sp.prefix);
            }
            const float* sb = reinterpret_cast<const float*>(tvb.data);
            std::memcpy(bc_all.data() + n_off, sb + sp.col_start, (size_t)sp.col_len * 4);
        }
        n_off += sp.col_len;
    }
    lin.q_pack = l0.alloc_device(q_all.size() * 4, 64);
    lin.u_pack = l0.alloc_device(u_all.size() * 2, 64);
    lin.d_row  = l0.alloc_device(d_all.size() * 4, 64);
    if (any_bc) lin.bias_corr = l0.alloc_device(bc_all.size() * 4, 64);
    l0.h2d(lin.q_pack, q_all.data(), q_all.size() * 4);
    l0.h2d(lin.u_pack, u_all.data(), u_all.size() * 2);
    l0.h2d(lin.d_row,  d_all.data(), d_all.size() * 4);
    if (any_bc) l0.h2d(lin.bias_corr, bc_all.data(), bc_all.size() * 4);
    l0.sync();
    return lin;
}

// Row-parallel sliced loader (slices K at 128-element Had128 boundaries!)
Q4Linear load_q4_linear_row_slice(L0Runtime& l0, const SafetensorsStore& st,
                                  const std::string& prefix, int full_K, int k_start, int k_len, int expected_N,
                                  const i8tiers::I8TierTable& i8) {
    if ((k_start % 128) != 0 || (k_len % 128) != 0 || k_start + k_len > full_K)
        throw std::runtime_error("Fail-closed row-slice K not 128-aligned: " + prefix);
    Q4Linear lin;
    lin.K = k_len;
    lin.N = expected_N;
    if (st.has(prefix + ".i8_weight")) {
        return load_i8_linear_row_slice(l0, st, prefix, full_K, k_start, k_len, expected_N, i8);
    }
    if (!st.has(prefix + ".q_pack")) {
        lin.bits = 16;
        const auto& tv = st.get(prefix + ".weight");
        const uint16_t* src = reinterpret_cast<const uint16_t*>(tv.data);
        std::vector<uint16_t> buf((size_t)expected_N * k_len);
        for (int n = 0; n < expected_N; ++n) {
            std::memcpy(buf.data() + (size_t)n * k_len, src + (size_t)n * full_K + k_start, (size_t)k_len * 2);
        }
        lin.bf16_w = l0.alloc_device(buf.size() * 2, 64);
        l0.h2d(lin.bf16_w, buf.data(), buf.size() * 2);
        l0.sync();
        return lin;
    }
    const auto& tvq = st.get(prefix + ".q_pack");
    const auto& tvu = st.get(prefix + ".u_pack");
    const auto& tvd = st.get(prefix + ".d_row");
    int full_q_rows = (int)tvq.shape[0];
    int q_r0 = 0, q_rlen = 0;
    if (full_q_rows == full_K / 8) { lin.bits = 4; q_r0 = k_start / 8; q_rlen = k_len / 8; }
    else if (full_q_rows == 3 * (full_K / 32)) { lin.bits = 3; q_r0 = 3 * (k_start / 32); q_rlen = 3 * (k_len / 32); }
    else throw std::runtime_error("Fail-closed unknown q_pack rows for row-slice " + prefix);
    int u_r0 = k_start / 64, u_rlen = k_len / 64;

    const int32_t*  sq = reinterpret_cast<const int32_t*>(tvq.data) + (size_t)q_r0 * expected_N;
    const uint16_t* su = reinterpret_cast<const uint16_t*>(tvu.data) + (size_t)u_r0 * expected_N;
    size_t q_bytes = (size_t)q_rlen * expected_N * 4;
    size_t u_bytes = (size_t)u_rlen * expected_N * 2;
    lin.q_pack = l0.alloc_device(q_bytes, 64);
    lin.u_pack = l0.alloc_device(u_bytes, 64);
    lin.d_row  = l0.alloc_device(tvd.nbytes, 64);
    l0.h2d(lin.q_pack, sq, q_bytes);
    l0.h2d(lin.u_pack, su, u_bytes);
    l0.h2d(lin.d_row,  tvd.data, tvd.nbytes);
    if (st.has(prefix + ".bias_corr")) {
        const auto& tvb = st.get(prefix + ".bias_corr");
        if (tvb.dtype != "F32" || tvb.shape.size() != 1 || tvb.shape[0] != expected_N) {
            throw std::runtime_error("Fail-closed row-slice bias_corr shape/dtype: " + prefix);
        }
        // Only the k_start==0 rank adds bias_corr so TP all-reduce sums it exactly once.
        if (k_start == 0) {
            lin.bias_corr = l0.alloc_device(tvb.nbytes, 64);
            l0.h2d(lin.bias_corr, tvb.data, tvb.nbytes);
        }
    }
    l0.sync();
    return lin;
}

// TP-MoE sliced loader:
//   is_gate_up=true:  slices gate[r*I_loc .. +I_loc] and up[I_full + r*I_loc .. +I_loc] along N -> N_local = 2*I_loc
//   is_gate_up=false: slices [r*I_loc .. +I_loc] along K (128-aligned!) -> K_local = I_loc
Q4MoE load_q4_moe_tp(L0Runtime& l0, const SafetensorsStore& st, const std::string& prefix,
                     int E, int full_K, int full_N, int tp_rank, int tp_size, bool is_gate_up,
                     const i8tiers::I8TierTable& i8) {
    if (tp_size == 1) return load_q4_moe(l0, st, prefix, E, full_K, full_N, i8);
    if (st.has(prefix + ".i8_weight")) {
        return load_i8_moe_tp(l0, st, prefix, E, full_K, full_N, tp_rank, tp_size, is_gate_up, i8);
    }
    const auto& tvq = st.get(prefix + ".q_pack");
    const auto& tvu = st.get(prefix + ".u_pack");
    const auto& tvd = st.get(prefix + ".d_row");
    int full_q_rows = (int)tvq.shape[1];
    int full_u_rows = full_K / 64;
    int bits = (full_q_rows == full_K / 8) ? 4 : (full_q_rows == 3 * (full_K / 32) ? 3 : 0);
    if (bits == 0) throw std::runtime_error("Fail-closed MoE TP bits for " + prefix);

    const int32_t*  sq = reinterpret_cast<const int32_t*>(tvq.data);
    const uint16_t* su = reinterpret_cast<const uint16_t*>(tvu.data);
    const float*    sd = reinterpret_cast<const float*>(tvd.data);

    Q4MoE m;
    m.bits = bits; m.E = E;
    if (is_gate_up) {
        int I_full = full_N / 2;
        int I_loc  = I_full / tp_size;
        int n_loc  = 2 * I_loc;
        int g0 = tp_rank * I_loc;
        int u0 = I_full + tp_rank * I_loc;
        m.K = full_K; m.N = n_loc;
        std::vector<int32_t>  qo((size_t)E * full_q_rows * n_loc);
        std::vector<uint16_t> uo((size_t)E * full_u_rows * n_loc);
        std::vector<float>    do_((size_t)E * n_loc);
        for (int e = 0; e < E; ++e) {
            for (int r = 0; r < full_q_rows; ++r) {
                const int32_t* sr = sq + ((size_t)e * full_q_rows + r) * full_N;
                int32_t*       dr = qo.data() + ((size_t)e * full_q_rows + r) * n_loc;
                std::memcpy(dr,         sr + g0, (size_t)I_loc * 4);
                std::memcpy(dr + I_loc, sr + u0, (size_t)I_loc * 4);
            }
            for (int r = 0; r < full_u_rows; ++r) {
                const uint16_t* sr = su + ((size_t)e * full_u_rows + r) * full_N;
                uint16_t*       dr = uo.data() + ((size_t)e * full_u_rows + r) * n_loc;
                std::memcpy(dr,         sr + g0, (size_t)I_loc * 2);
                std::memcpy(dr + I_loc, sr + u0, (size_t)I_loc * 2);
            }
            const float* sf = sd + (size_t)e * full_N;
            float*       df = do_.data() + (size_t)e * n_loc;
            std::memcpy(df,         sf + g0, (size_t)I_loc * 4);
            std::memcpy(df + I_loc, sf + u0, (size_t)I_loc * 4);
        }
        m.q_pack = l0.alloc_device(qo.size() * 4, 64);
        m.u_pack = l0.alloc_device(uo.size() * 2, 64);
        m.d_row  = l0.alloc_device(do_.size() * 4, 64);
        std::vector<float> bo_;
        if (st.has(prefix + ".bias_corr")) {
            const auto& tvb = st.get(prefix + ".bias_corr");
            if (tvb.dtype != "F32" || tvb.shape.size() != 2 || tvb.shape[0] != E || tvb.shape[1] != full_N) {
                throw std::runtime_error("Fail-closed TP MoE bias_corr shape/dtype: " + prefix);
            }
            const float* sb = reinterpret_cast<const float*>(tvb.data);
            bo_.resize((size_t)E * n_loc);
            for (int e = 0; e < E; ++e) {
                const float* sf = sb + (size_t)e * full_N;
                float* df = bo_.data() + (size_t)e * n_loc;
                std::memcpy(df,         sf + g0, (size_t)I_loc * 4);
                std::memcpy(df + I_loc, sf + u0, (size_t)I_loc * 4);
            }
            m.bias_corr = l0.alloc_device(bo_.size() * 4, 64);
        }
        l0.h2d(m.q_pack, qo.data(), qo.size() * 4);
        l0.h2d(m.u_pack, uo.data(), uo.size() * 2);
        l0.h2d(m.d_row,  do_.data(), do_.size() * 4);
        if (m.bias_corr) l0.h2d(m.bias_corr, bo_.data(), bo_.size() * 4);
        l0.sync(); // Keep qo, uo, do_, bo_ alive until async DMA uploads finish.
    } else {
        int k_loc  = full_K / tp_size;
        int k0     = tp_rank * k_loc;
        int q_r0   = (bits == 4) ? (k0 / 8) : (3 * (k0 / 32));
        int q_rlen = (bits == 4) ? (k_loc / 8) : (3 * (k_loc / 32));
        int u_r0   = k0 / 64, u_rlen = k_loc / 64;
        m.K = k_loc; m.N = full_N;
        std::vector<int32_t>  qo((size_t)E * q_rlen * full_N);
        std::vector<uint16_t> uo((size_t)E * u_rlen * full_N);
        for (int e = 0; e < E; ++e) {
            std::memcpy(qo.data() + (size_t)e * q_rlen * full_N,
                        sq + ((size_t)e * full_q_rows + q_r0) * full_N,
                        (size_t)q_rlen * full_N * 4);
            std::memcpy(uo.data() + (size_t)e * u_rlen * full_N,
                        su + ((size_t)e * full_u_rows + u_r0) * full_N,
                        (size_t)u_rlen * full_N * 2);
        }
        m.q_pack = l0.alloc_device(qo.size() * 4, 64);
        m.u_pack = l0.alloc_device(uo.size() * 2, 64);
        m.d_row  = l0.alloc_device(tvd.nbytes, 64);
        if (st.has(prefix + ".bias_corr")) {
            const auto& tvb = st.get(prefix + ".bias_corr");
            if (tvb.dtype != "F32" || tvb.shape.size() != 2 || tvb.shape[0] != E || tvb.shape[1] != full_N) {
                throw std::runtime_error("Fail-closed TP MoE down bias_corr shape/dtype: " + prefix);
            }
            if (tp_rank == 0) {
                m.bias_corr = l0.alloc_device(tvb.nbytes, 64);
                l0.h2d(m.bias_corr, tvb.data, tvb.nbytes);
            }
        }
        l0.h2d(m.q_pack, qo.data(), qo.size() * 4);
        l0.h2d(m.u_pack, uo.data(), uo.size() * 2);
        l0.h2d(m.d_row,  tvd.data, tvd.nbytes);
        l0.sync(); // Keep qo, uo alive until async DMA uploads finish.
    }
    return m;
}

void* upload_bf16_row_slices(L0Runtime& l0, const SafetensorsStore& st,
                             const std::vector<ColSliceSpec>& specs, int row_width) {
    int total_rows = 0;
    for (const auto& sp : specs) total_rows += sp.col_len;
    std::vector<uint16_t> buf((size_t)total_rows * row_width);
    int off = 0;
    for (const auto& sp : specs) {
        const auto& tv = st.get(sp.prefix);
        const uint16_t* src = reinterpret_cast<const uint16_t*>(tv.data);
        std::memcpy(buf.data() + (size_t)off * row_width,
                    src + (size_t)sp.col_start * row_width,
                    (size_t)sp.col_len * row_width * 2);
        off += sp.col_len;
    }
    void* dev = l0.alloc_device(buf.size() * 2, 64);
    l0.h2d(dev, buf.data(), buf.size() * 2);
    l0.sync();
    return dev;
}

void* upload_as_f32_slice(L0Runtime& l0, const SafetensorsStore& st, const std::string& name, int start, int len) {
    const auto& tv = st.get(name);
    std::vector<float> tmp((size_t)len);
    if (tv.dtype == "F32") {
        std::memcpy(tmp.data(), reinterpret_cast<const float*>(tv.data) + start, (size_t)len * 4);
    } else {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(tv.data) + start;
        for (int i = 0; i < len; ++i) tmp[i] = bf16_to_f32_host(src[i]);
    }
    void* dev = l0.alloc_device((size_t)len * 4, 64);
    l0.h2d(dev, tmp.data(), (size_t)len * 4);
    l0.sync();
    return dev;
}

Q4Linear load_bf16_as_int8_linear_slice(L0Runtime& l0, const SafetensorsStore& st,
                                        const std::string& key, int K, int row_start, int row_len) {
    const auto& tv = st.get(key);
    if (tv.dtype != "BF16") throw std::runtime_error("Fail-closed BF16->INT8 slice dtype for " + key);
    const uint16_t* src = reinterpret_cast<const uint16_t*>(tv.data) + (size_t)row_start * K;
    return upload_bf16_rows_as_int8_vnni(l0, src, row_len, K);
}

static Q4Linear load_q4_linear_sliced(L0Runtime& l0, const SafetensorsStore& st, const std::string& p, int K, int full_N, int slice_N) {
    const auto& tvq = st.get(p + ".q_pack");
    const auto& tvu = st.get(p + ".u_pack");
    const auto& tvd = st.get(p + ".d_row");
    int q_rows = K / 8;
    int u_rows = K / 64;
    if (tvq.shape[0] != q_rows || tvq.shape[1] != full_N || slice_N > full_N) {
        throw std::runtime_error("Fail-closed sliced linear mismatch for " + p);
    }
    std::vector<int32_t> q_sl((size_t)q_rows * slice_N);
    std::vector<uint16_t> u_sl((size_t)u_rows * slice_N);
    const int32_t* sq = reinterpret_cast<const int32_t*>(tvq.data);
    const uint16_t* su = reinterpret_cast<const uint16_t*>(tvu.data);
    for (int r = 0; r < q_rows; ++r) std::memcpy(q_sl.data() + (size_t)r * slice_N, sq + (size_t)r * full_N, (size_t)slice_N * 4);
    for (int r = 0; r < u_rows; ++r) std::memcpy(u_sl.data() + (size_t)r * slice_N, su + (size_t)r * full_N, (size_t)slice_N * 2);
    Q4Linear lin;
    lin.bits = 4; lin.K = K; lin.N = slice_N;
    lin.q_pack = l0.alloc_device(q_sl.size() * 4, 64);
    lin.u_pack = l0.alloc_device(u_sl.size() * 2, 64);
    lin.d_row  = l0.alloc_device((size_t)slice_N * 4, 64);
    if (st.has(p + ".bias_corr")) {
        const auto& tvb = st.get(p + ".bias_corr");
        if (tvb.dtype != "F32" || tvb.shape.size() != 1 || tvb.shape[0] != full_N) {
            throw std::runtime_error("Fail-closed sliced bias_corr shape/dtype for " + p);
        }
        lin.bias_corr = l0.alloc_device((size_t)slice_N * 4, 64);
        l0.h2d(lin.bias_corr, tvb.data, (size_t)slice_N * 4);
    }
    l0.h2d(lin.q_pack, q_sl.data(), q_sl.size() * 4);
    l0.h2d(lin.u_pack, u_sl.data(), u_sl.size() * 2);
    l0.h2d(lin.d_row,  tvd.data, (size_t)slice_N * 4);
    l0.sync();
    return lin;
}

Q4HyperConn load_hc(L0Runtime& l0, const SafetensorsStore& st, const std::string& pfx,
                    int hc_dim, int hc_lr, bool has_inject, bool use_int8_hc,
                    const i8tiers::I8TierTable& i8) {
    Q4HyperConn hc;
    hc.hc_norm   = upload_bf16(l0, st, pfx + ".hc_norm.weight", (size_t)hc_dim);
    if (use_int8_hc && st.has(pfx + ".input_mix_weight_down.weight") && st.has(pfx + ".input_mix_weight_up.weight")) {
        hc.down_proj = load_bf16_as_int8_linear(l0, st, pfx + ".input_mix_weight_down.weight", hc_dim, hc_lr);
        hc.up_proj   = load_bf16_as_int8_linear(l0, st, pfx + ".input_mix_weight_up.weight",   hc_lr,  hc_dim);
    } else {
        // BF16 / XeBit4 / XeBit3, or a checkpoint INT8 tier: the generic launch_hc path serves it.
        hc.down_proj = load_q4_linear(l0, st, {pfx + ".input_mix_weight_down"}, hc_dim, hc_lr, i8);
        hc.up_proj   = load_q4_linear(l0, st, {pfx + ".input_mix_weight_up"},   hc_lr,  hc_dim, i8);
    }
    if (has_inject) {
        hc.inject_w = upload_bf16(l0, st, pfx + ".block_inject_weight.weight", (size_t)4 * hc_dim);
    }
    return hc;
}

} // namespace

Q4Linear upload_bf16_rows_as_int8_vnni(L0Runtime& l0, const uint16_t* rows, int N, int K) {
    std::vector<int8_t> q;
    std::vector<float> sc;
    quantize_bf16_to_int8_rows(rows, N, K, q, sc);
    Q4Linear lin;
    lin.bits = 8;
    lin.group_size = 0;  // runtime row-INT8 VNNI: no checkpoint tier tag (q4_is_vnni_row_i8)
    lin.had_block = 0;
    lin.K = K;
    lin.N = N;
    auto qv = pack_i8_to_vnni(q.data(), N, K);
    lin.q_pack = l0.alloc_device(qv.size() * sizeof(uint32_t), 64);
    lin.d_row  = l0.alloc_device(sc.size() * sizeof(float), 64);
    l0.h2d(lin.q_pack, qv.data(), qv.size() * sizeof(uint32_t));
    l0.h2d(lin.d_row,  sc.data(), sc.size() * sizeof(float));
    l0.sync();
    return lin;
}

Qwen4Engine::Qwen4Engine(L0Runtime& l0, const std::string& kernel_dir, const std::string& model_dir,
                         const std::string& ngram_path, int max_seq, int max_batch,
                         int tp_rank, int tp_size, const SafetensorsStore* shared_st)
    : l0_(l0), max_seq_(max_seq), max_batch_(max_batch), tp_rank_(tp_rank), tp_size_(tp_size), kernel_dir_(kernel_dir) {
    if (max_batch_ < 8) max_batch_ = 8;
    if (max_batch_ > 2048) max_batch_ = 2048;
    load_kernels(kernel_dir);
    load_config_and_weights(model_dir, ngram_path, shared_st);
    if (i8_tiers_needed_) load_i8_tier_kernels();
    alloc_scratch_and_kv();
    profile_enabled_ = (std::getenv("XE_SERVE_PROFILE") != nullptr);
    if (profile_enabled_) use_graph_replay_ = false;
    reset_state();
}

void Qwen4Engine::load_kernels(const std::string& kdir) {
    hc_fast_   = env_switch("XE_HC_FAST", false);
    attn_pf_   = env_switch("XE_ATTN_PF", true);
    topk_fast_ = env_switch("XE_TOPK_FAST", true);
    mod_ops_    = l0_.load_module(kdir, "xe2_ops", "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
    mod_gdn_    = l0_.load_module(kdir, "qwen3_gdn", "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
    mod_q4_     = l0_.load_module(kdir, "qwen4_ops", "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
    mod_q4_128_ = l0_.load_module(kdir, "qwen4_ops_decode128", "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt");
    mod_q4m_    = l0_.load_module(kdir, "qwen4_moe_kernels", "-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread");
    mod_q4m128_ = l0_.load_module(kdir, "qwen4_moe_kernels_decode128", "-cl-std=CL3.0 -cl-mad-enable");
    mod_dpas_   = l0_.load_module(kdir, "hf_int4_kernels", "-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread");
    mod_dec_    = l0_.load_module(kdir, "hf_int4_kernels_decode128", "-cl-std=CL3.0 -cl-mad-enable");
    mod_x3_     = l0_.load_module(kdir, "xebit3_kernels", "-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread");
    mod_x3_128_ = l0_.load_module(kdir, "xebit3_kernels_decode128", "-cl-std=CL3.0 -cl-mad-enable");

    // Qwen4-specific kernels
    k_embed_rep4_   = l0_.get_kernel(mod_q4_, "qwen4_embed_repeat4_bf16");
    k_hc_comb_norm_ = l0_.get_kernel(mod_q4_, "qwen4_hc_combine_grouped_rmsnorm_bf16");
    k_hc_comb_only_ = l0_.get_kernel(mod_q4_, "qwen4_hc_combine_only_bf16");
    k_hc_silu_inj_  = l0_.get_kernel(mod_q4_, "qwen4_hc_silu_and_inject_bf16");
    k_hc_up_mix_    = l0_.get_kernel(mod_q4_, "qwen4_hc_up_gate_mix_bf16");
    k_hc_comb_norm_inj_ = l0_.get_kernel(mod_q4_128_, "qwen4_hc_comb_norm_inj_bf16");
    k_hc_down_silu_inj_ = l0_.get_kernel(mod_q4_128_, "qwen4_hc_down_silu_inj_bf16");
    k_hc_up_mix_fused_  = l0_.get_kernel(mod_q4_128_, "qwen4_hc_up_mix_fused_bf16");
    k_hc_down_silu_inj_i8_ = l0_.get_kernel(mod_q4_128_, "qwen4_hc_down_silu_inj_i8");
    k_hc_up_mix_fused_i8_  = l0_.get_kernel(mod_q4_128_, "qwen4_hc_up_mix_fused_i8");
    k_i8_gemm_fast_        = l0_.get_kernel(mod_q4_, "qwen4_i8_gemm_xmx_fast");
    k_lm_head_i8_gemv_     = l0_.get_kernel(mod_q4_128_, "qwen4_lm_head_i8_gemv_m");
    k_idx_score_xmx_       = l0_.get_kernel(mod_q4_,     "qwen4_qsa_indexer_score_xmx_bf16");
    k_hc_comb_norm_q8_inj_ = l0_.get_kernel(mod_q4_128_, "qwen4_hc_comb_norm_actq8_inj_bf16");
    k_hc_comb_norm_q8_inj_ar_ = l0_.get_kernel(mod_q4_128_, "qwen4_hc_comb_norm_actq8_inj_ar_bf16");
    k_hc_down_i8_xmx_silu_ = l0_.get_kernel(mod_q4_,     "qwen4_hc_down_i8_xmx_silu");
    k_hc_up_i8_xmx_mix_    = l0_.get_kernel(mod_q4_,     "qwen4_hc_up_i8_xmx_mix");
    k_gdn_conv_pre_        = l0_.get_kernel(mod_q4_128_, "qwen4_gdn_conv_silu_prefill_bf16");
    k_gdn_conv_commit_     = l0_.get_kernel(mod_q4_128_, "qwen4_gdn_conv_commit_ring_bf16");
    k_hc_lr_actq8_         = l0_.get_kernel(mod_q4_128_, "qwen4_hc_lr_actq8");
    k_hc_down_vnni_pre_    = l0_.get_kernel(mod_q4_,     "qwen4_hc_down_i8_vnni_pre");
    k_hc_up_vnni_pre_      = l0_.get_kernel(mod_q4_,     "qwen4_hc_up_i8_vnni_pre");
    k_hc_down_vnni_dec_    = l0_.get_kernel(mod_q4_128_, "qwen4_hc_down_i8_vnni_dec");
    k_hc_up_vnni_dec_      = l0_.get_kernel(mod_q4_128_, "qwen4_hc_up_i8_vnni_dec");
    k_lm_head_actq8_       = l0_.get_kernel(mod_q4_128_, "qwen4_lm_head_actq8");
    k_lm_head_i8_vnni_     = l0_.get_kernel(mod_q4_128_, "qwen4_lm_head_i8_vnni_dpas");
    k_topk64_s1_           = l0_.get_kernel(mod_q4_128_, "qwen4_topk64_s1");
    k_topk64_s2_           = l0_.get_kernel(mod_q4_128_, "qwen4_topk64_s2");
    if (hc_fast_) {
        k_hc_down_vnni_dec_sk_ = l0_.get_kernel(mod_q4_128_, "qwen4_hc_down_i8_vnni_dec_sk");
        k_hc_up_vnni_dec_f_    = l0_.get_kernel(mod_q4_128_, "qwen4_hc_up_i8_vnni_dec_f");
    }
    if (topk_fast_) {
        k_topk64_s1_fast_ = l0_.get_kernel(mod_q4_128_, "qwen4_topk64_s1_fast");
        k_topk64_s2_fast_ = l0_.get_kernel(mod_q4_128_, "qwen4_topk64_s2_fast");
    }
    k_qsa_xmx_pre_v2_      = l0_.get_kernel(mod_q4_,     "qwen4_qsa_xmx_prefill_v2");
    k_gdn_wy_prep_         = l0_.get_kernel(mod_q4_,     "qwen4_gdn_wy_prep_c64");
    k_gdn_wy_recur_        = l0_.get_kernel(mod_q4_,     "qwen4_gdn_wy_recur_c64");
    k_fwht128_bf16_        = l0_.get_kernel(mod_q4m128_, "qwen4_fwht128_bf16");
    k_moe_x4_gu_prerot_    = l0_.get_kernel(mod_q4m128_, "qwen4_moe_x4_gu_silu_prerot");
    k_moe_x4_dn_red_       = l0_.get_kernel(mod_q4m128_, "qwen4_moe_x4_down_red_prerot");
    k_moe_x4_gu_sh_        = l0_.get_kernel(mod_q4m128_, "qwen4_moe_x4_gu_silu_prerot_sh");
    k_moe_x4_dn_sh_        = l0_.get_kernel(mod_q4m128_, "qwen4_moe_x4_down_red_prerot_sh");
    k_moe_group_m8_        = l0_.get_kernel(mod_q4m128_, "qwen4_moe_group_m8");
    k_moe_x4_gu_grp_       = l0_.get_kernel(mod_q4m128_, "qwen4_moe_x4_gu_silu_prerot_grp");
    k_moe_x4_dn_grp_       = l0_.get_kernel(mod_q4m128_, "qwen4_moe_x4_down_red_prerot_grp");
    k_moe_x4_dn_grp_routed_= l0_.get_kernel(mod_q4m128_, "qwen4_moe_x4_down_red_prerot_grp_routed");
    k_moe_x4_gu_bf16_xmx_grp_ = l0_.get_kernel(mod_q4m128_, "qwen4_moe_x4_gu_silu_bf16_xmx_grp");
    k_moe_x4_dn_bf16_xmx_grp_ = l0_.get_kernel(mod_q4m128_, "qwen4_moe_x4_down_bf16_xmx_grp");
    k_moe_x3_gu_prerot_    = l0_.get_kernel(mod_q4m128_, "qwen4_moe_x3_gu_silu_prerot");
    k_moe_x3_dn_red_       = l0_.get_kernel(mod_q4m128_, "qwen4_moe_x3_down_red_prerot");
    moe_grp_verify_ = env_switch("XE_MOE_GRP_VERIFY", true);
    minv_m_max_     = env_switch("XE_VERIFY_MINV", true) ? 8 : 4;
    {
        // Both legacy switches keep every M <= 8 BF16 GEMV of N > 1024 on qwen4_bf16_gemv_m: follow them.
        const bool ple_fast_ok = (minv_m_max_ == 8) && std::getenv("XE_NO_BF16_FAST") == nullptr;
        ple_fast_gemv_ = env_switch("XE_PLE_FAST_GEMV", ple_fast_ok);
        if (ple_fast_gemv_ && !ple_fast_ok) {
            throw std::runtime_error("XE_PLE_FAST_GEMV=1 conflicts with XE_VERIFY_MINV=0 / XE_NO_BF16_FAST (fail-closed)");
        }
    }
    use_xmx_dense_  = env_switch("XE_QWEN4_XMX_DENSE", true);
    k_x4_bf16_dpas_m8_sk16_  = l0_.get_kernel(mod_q4_128_, "qwen4_x4_bf16_dpas_m8_sk16_n1");
    k_x4_bf16_dpas_m8_sk4_   = l0_.get_kernel(mod_q4_128_, "qwen4_x4_bf16_dpas_m8_sk4_n2");
    k_x4_bf16_dpas_m16_sk16_ = l0_.get_kernel(mod_q4_128_, "qwen4_x4_bf16_dpas_m16_sk16_n1");
    k_x4_bf16_dpas_m16_sk4_  = l0_.get_kernel(mod_q4_128_, "qwen4_x4_bf16_dpas_m16_sk4_n2");
    if (const char* bx = std::getenv("XE_MOE_BF16_XMX")) {
        const std::string v(bx);
        if (v != "0" && v != "1" && v != "2")
            throw std::runtime_error("XE_MOE_BF16_XMX must be 0, 1, or 2 (got '" + v + "')");
        moe_bf16_xmx_ = std::stoi(v);
    }
    for (int m = 1; m <= 8; ++m) {
        k_x4_dec_prerot_[m]     = l0_.get_kernel(mod_q4m128_, "qwen4_x4_dec_prerot_m" + std::to_string(m));
        k_x4_dec_prerot_s16_[m] = l0_.get_kernel(mod_q4m128_, "qwen4_x4_dec_prerot_s16_m" + std::to_string(m));
        k_x4_dec_prerot_s8_[m]  = l0_.get_kernel(mod_q4m128_, "qwen4_x4_dec_prerot_s8_m" + std::to_string(m));
        k_bf16_gemv_s8_[m]      = l0_.get_kernel(mod_q4_128_, "qwen4_bf16_gemv_s8_m" + std::to_string(m));
        k_bf16_gemv_s16_[m]     = l0_.get_kernel(mod_q4_128_, "qwen4_bf16_gemv_s16_m" + std::to_string(m));
    }
    k_moe_w4a8_tile64_     = l0_.get_kernel(mod_q4m_,    "qwen4_moe_w4a8_dpas_tile64_bf16");
    k_moe_w4a8_tile128_    = l0_.get_kernel(mod_q4m_,    "qwen4_moe_w4a8_dpas_tile128_bf16");
    k_moe_bucket_slm_      = l0_.get_kernel(mod_q4m128_, "qwen4_moe_bucket_slm");
    k_moe_gather_bf16_     = l0_.get_kernel(mod_q4m128_, "qwen4_moe_gather_bf16");
    k_silu_mul_vec_        = l0_.get_kernel(mod_q4m128_, "qwen4_silu_mul_vec_bf16");
    k_moe_w3a8_tile64_     = l0_.get_kernel(mod_q4m_,    "qwen4_moe_w3a8_dpas_tile64_bf16");
    k_moe_gather_i8_       = l0_.get_kernel(mod_q4m128_, "qwen4_moe_gather_i8");
    k_moe_silu_actq8_      = l0_.get_kernel(mod_q4m128_, "qwen4_moe_silu_actq8_had128");
    k_moe_x4_gu_silu_      = l0_.get_kernel(mod_q4m128_, "qwen4_moe_x4_gate_up_silu_pair_had128");
    k_moe_x3_gu_silu_      = l0_.get_kernel(mod_q4m128_, "qwen4_moe_x3_gate_up_silu_pair_had128");
    k_tp_ar_small_         = l0_.get_kernel(mod_q4_128_, "qwen4_tp_ar_small_bf16");
    k_tp_ar_scatter_       = l0_.get_kernel(mod_q4_128_, "qwen4_tp_ar_large_scatter_bf16");
    k_tp_barrier_          = l0_.get_kernel(mod_q4_128_, "qwen4_tp_barrier_peer");
    k_tp_ar_reduce_        = l0_.get_kernel(mod_q4_128_, "qwen4_tp_ar_large_reduce_bf16");
    k_tp_rs_scatter_       = l0_.get_kernel(mod_q4_128_, "qwen4_tp_rs_scatter_rows_bf16");
    k_tp_rs_reduce_        = l0_.get_kernel(mod_q4_128_, "qwen4_tp_rs_reduce_rows_bf16");
    k_tp_ag_rows_          = l0_.get_kernel(mod_q4_128_, "qwen4_tp_ag_rows_bf16");
    k_bf16_lin_     = l0_.get_kernel(mod_q4_, "qwen4_bf16_linear");
    k_bf16_lin_xmx_ = l0_.get_kernel(mod_q4_, "qwen4_bf16_linear_xmx_bf16");
    k_bf16_gemm_fast_ = l0_.get_kernel(mod_q4_, "qwen4_bf16_gemm_xmx_fast");
    k_qsa_xmx_pre_    = l0_.get_kernel(mod_q4_, "qwen4_qsa_xmx_prefill");
    k_bf16_gemv_m_  = l0_.get_kernel(mod_q4_, "qwen4_bf16_gemv_m");
    k_router_from_lg_= l0_.get_kernel(mod_q4_128_, "qwen4_router_topk8_from_logits");
    k_router_group_m8_= l0_.get_kernel(mod_q4_128_, "qwen4_router_topk8_group_m8");
    k_lm_head_gemv_ = l0_.get_kernel(mod_ops_, "lm_head_bf16_gemv_softcap");
    k_ple_gate_norm_= l0_.get_kernel(mod_q4_, "qwen4_ple_gate_norm_bf16");
    k_ple_conv_add_ = l0_.get_kernel(mod_q4_, "qwen4_ple_dilated_conv_add_bf16");
    k_gdn_norm_sig_ = l0_.get_kernel(mod_q4_128_, "qwen4_gdn_norm_sigmoid_gate_bf16");
    k_gdn_norm_had_ = l0_.get_kernel(mod_q4_128_, "qwen4_gdn_norm_sigmoid_gate_had128_bf16");
    k_attn_gate_had_= l0_.get_kernel(mod_q4_128_, "qwen4_attn_gate_mul_had128_bf16");
    k_gdn_prep_qkab_= l0_.get_kernel(mod_q4_128_, "qwen4_gdn_prep_qkab_f32");
    k_gdn_step_pipe_= l0_.get_kernel(mod_q4_128_, "qwen4_gdn_step_pipelined_f32");
    k_gdn_step_m8_  = l0_.get_kernel(mod_q4_128_, "qwen4_gdn_step_m8_f32");
    k_gdn_conv_m8_  = l0_.get_kernel(mod_q4_128_, "qwen4_gdn_conv_silu_m8_bf16");
    use_gdn_fast_m8_ = env_switch("XE_GDN_FAST_M8", true);
    k_idx_qk_prep_  = l0_.get_kernel(mod_q4_, "qwen4_qsa_indexer_qk_prep_bf16");
    k_idx_pool_     = l0_.get_kernel(mod_q4_, "qwen4_qsa_indexer_pool_groups_bf16");
    k_idx_score_    = l0_.get_kernel(mod_q4_, "qwen4_qsa_indexer_score_f32");
    k_idx_topk512_  = l0_.get_kernel(mod_q4_, "qwen4_qsa_topk512_select");
    k_qsa_sparse_s1_= l0_.get_kernel(mod_q4_128_, "qwen4_qsa_sparse_attn_stage1");
    k_qsa_tile8_union_ = l0_.get_kernel(mod_q4_, "qwen4_qsa_tile8_union");
    k_qsa_sparse_pre8_ = l0_.get_kernel(mod_q4_, "qwen4_qsa_sparse_prefill_tile8");
    k_router_topk8_ = l0_.get_kernel(mod_q4_, "qwen4_router_topk8_bf16");
    k_moe_red_sh_   = l0_.get_kernel(mod_q4_, "qwen4_moe_reduce_add_shared_bf16");
    k_mtp_pre_norms_= l0_.get_kernel(mod_q4_, "qwen4_mtp_pre_fc_norms_bf16");
    k_mtp_add_emb_  = l0_.get_kernel(mod_q4_, "qwen4_mtp_add_fc_embed_bf16");
    k_bf16_to_f32_  = l0_.get_kernel(mod_q4_, "qwen4_bf16_to_f32");

    // Reused GDN & Attention & LM head kernels
    k_gdn_conv_     = l0_.get_kernel(mod_gdn_, "qwen3_gdn_conv_silu_bf16");
    k_gdn_step_     = l0_.get_kernel(mod_gdn_, "qwen3_gdn_step_f32");
    k_qkv_gate_rope_= l0_.get_kernel(mod_gdn_, "qwen3_qkv_gate_norm_rope_store_bf16");
    mod_vis_        = l0_.load_module(kdir, "qwen4_vision");
    k_qkv_gate_mrope_= l0_.get_kernel(mod_vis_, "qwen4_qkv_gate_norm_mrope_store_bf16");
    k_attn_gate_mul_= l0_.get_kernel(mod_gdn_, "qwen3_attn_gate_mul_bf16");
    k_attn_dec_s1_  = l0_.get_kernel(mod_ops_, "attn_gqa_bf16_d256");
    if (attn_pf_) k_attn_dec_s1_ = l0_.get_kernel(mod_ops_, "attn_gqa_bf16_d256_pf");
    k_attn_dec_s2_  = l0_.get_kernel(mod_ops_, "attn_gqa_bf16_stage2");
    k_attn_pre_     = l0_.get_kernel(mod_ops_, "attn_prefill_gqa_bf16_d256");
    k_silu_mul_     = l0_.get_kernel(mod_ops_, "silu_mul_bf16");
    k_lm_head_      = l0_.get_kernel(mod_ops_, "lm_head_bf16_gemv_softcap");
    k_lm_head_xmx_  = l0_.get_kernel(mod_ops_, "lm_head_bf16_xmx_f32");
    k_argmax_s1_    = l0_.get_kernel(mod_ops_, "argmax_f32_stage1");
    k_argmax_s2_    = l0_.get_kernel(mod_ops_, "argmax_reduce_stage2");
    k_topk_s1_      = l0_.get_kernel(mod_ops_, "topk_f32_stage1");
    k_topk_s2_      = l0_.get_kernel(mod_ops_, "topk_f32_stage2");

    // Dense XeBit4 / XeBit3
    for (int m = 1; m <= 8; ++m) {
        k_dec128_[m] = l0_.get_kernel(mod_dec_, "hf_decode_fused_m" + std::to_string(m));
    }
    k_fwht128_actq_   = l0_.get_kernel(mod_dec_,  "fused_fwht128_actq");
    k_fwht128_actq16_ = l0_.get_kernel(mod_dec_,  "fused_fwht128_actq16");
    k_dpas_m8_sk4_128_= l0_.get_kernel(mod_dec_, "hf_dpas_m8_sk4");
    k_dpas_m16_sk4_128_= l0_.get_kernel(mod_dec_, "hf_dpas_m16_sk4");
    k_dpas_m32_sk4_   = l0_.get_kernel(mod_dpas_, "hf_dpas_m32_sk4");
    k_dpas_m64_       = l0_.get_kernel(mod_dpas_, "hf_dpas_m64_n16_wg16");
    k_dpas_m128_wg8_  = l0_.get_kernel(mod_dpas_, "hf_dpas_m128_n16_wg8");
    k_dpas_m128_      = l0_.get_kernel(mod_dpas_, "hf_dpas_m128_n16");

    k_x3_dec128_m1_   = l0_.get_kernel(mod_x3_128_, "xebit3_decode_fused_m1");
    k_x3_dpas_m8_128_ = l0_.get_kernel(mod_x3_128_, "xebit3_dpas_m8_sk4");
    k_x3_dpas_m16_128_= l0_.get_kernel(mod_x3_128_, "xebit3_dpas_m16_sk4");
    k_x3_dpas_m32_    = l0_.get_kernel(mod_x3_, "xebit3_dpas_m32_sk4");
    k_x3_dpas_m64_    = l0_.get_kernel(mod_x3_, "xebit3_dpas_m64_n16_wg16");
    k_x3_dpas_m128_wg8_= l0_.get_kernel(mod_x3_, "xebit3_dpas_m128_n16_wg8");
    k_x3_dpas_m128_   = l0_.get_kernel(mod_x3_, "xebit3_dpas_m128_n16");

    // MoE kernels (128-GRF 0-spill for M=1..8 AND 32-tok W4A8/W3A8 XMX DPAS prefill!)
    k_moe_x4_pair_   = l0_.get_kernel(mod_dec_, "hf_moe_pair_had128_bf16");
    k_moe_x3_pair_   = l0_.get_kernel(mod_q4m128_, "qwen4_moe_xebit3_pair_had128_bf16");
    k_moe_bzero_     = l0_.get_kernel(mod_dpas_, "hf_moe_bucket_zero");
    k_moe_bcount_    = l0_.get_kernel(mod_dpas_, "hf_moe_bucket_count");
    k_moe_bscan32_   = l0_.get_kernel(mod_q4m128_, "qwen4_moe_bucket_scan_par");
    k_moe_bscatter_  = l0_.get_kernel(mod_dpas_, "hf_moe_bucket_scatter");
    k_moe_actq8_     = l0_.get_kernel(mod_q4m128_, "qwen4_moe_actq8_scatter_had128");
    k_moe_w4a8_dpas_ = l0_.get_kernel(mod_q4m_, "qwen4_moe_w4a8_dpas_tile_bf16");
    k_moe_w3a8_dpas_ = l0_.get_kernel(mod_q4m_, "qwen4_moe_w3a8_dpas_tile_bf16");
}

// W8A16 INT8 tier kernels (kernels/qwen4_i8_tiers.cl). Runs once, and only after the weights proved the
// checkpoint ships i8_weight tensors (load_config_and_weights): XeBit3 / XeBit3.6m / XeBit4 checkpoints
// never load or JIT these modules. Decode kernels come from the 128-GRF build, prefill GEMMs from the
// 256-GRF build, matching kernels/build_all.sh.
void Qwen4Engine::load_i8_tier_kernels() {
    if (i8_tiers_loaded_) return;
    mod_i8_tiers_    = l0_.load_module(kernel_dir_, "qwen4_i8_tiers",
                                       "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread -ze-opt-large-register-file");
    mod_i8_tiers128_ = l0_.load_module(kernel_dir_, "qwen4_i8_tiers_decode128",
                                       "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt");
    k_i8_g128_dec_ = l0_.get_kernel(mod_i8_tiers128_, "qwen4_i8_g128_decode");
    k_i8_row_dec_  = l0_.get_kernel(mod_i8_tiers128_, "qwen4_i8_row_decode");
    k_i8_moe_dec_  = l0_.get_kernel(mod_i8_tiers128_, "qwen4_i8_moe_decode");
    k_i8_silu_had_ = l0_.get_kernel(mod_i8_tiers128_, "qwen4_i8_silu_mul_had128");
    k_i8_lmh_row_          = l0_.get_kernel(mod_i8_tiers128_, "qwen4_i8_lm_head_row_w8a16");
    k_hc_down_w8a16_dec_sk_= l0_.get_kernel(mod_i8_tiers128_, "qwen4_hc_down_w8a16_dec_sk");
    k_hc_up_w8a16_dec_f_   = l0_.get_kernel(mod_i8_tiers128_, "qwen4_hc_up_w8a16_dec_f");
    k_hc_down_w8a16_pre_   = l0_.get_kernel(mod_i8_tiers_,    "qwen4_hc_down_w8a16_pre");
    k_hc_up_w8a16_pre_     = l0_.get_kernel(mod_i8_tiers_,    "qwen4_hc_up_w8a16_pre");
    k_i8_g128_pre_ = l0_.get_kernel(mod_i8_tiers_,    "qwen4_i8_g128_prefill");
    k_i8_row_pre_      = l0_.get_kernel(mod_i8_tiers_,    "qwen4_i8_row_prefill");
    k_i8_row_w8a8_pre_ = l0_.get_kernel(mod_i8_tiers_,    "qwen4_i8_row_w8a8_prefill");
    k_actq8_rows_      = l0_.get_kernel(mod_q4_128_,      "qwen4_actq8_rows");
    k_i8_moe_pre_      = l0_.get_kernel(mod_i8_tiers_,    "qwen4_i8_moe_prefill");
    k_i8_moe_pre_t128_ = l0_.get_kernel(mod_i8_tiers_,    "qwen4_i8_moe_prefill_tile128");
    i8_tiers_loaded_ = true;
    if (tp_rank_ == 0) {
        std::fprintf(stderr, "[Qwen4] W8A16 INT8 tier kernels loaded (qwen4_i8_tiers: decode128 + 256-GRF prefill; %s)\n",
                     has_i8_had128_ ? "int8_had128 activation rotation on" : "int8_g128 only");
    }
}

void Qwen4Engine::load_config_and_weights(const std::string& model_dir, const std::string& ngram_path, const SafetensorsStore* shared_st) {
    auto t0 = std::chrono::steady_clock::now();
    std::ifstream ifs(model_dir + "/config.json");
    if (!ifs) throw std::runtime_error("Cannot open " + model_dir + "/config.json");
    std::string cfg_txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    JsonVal root = JsonParser::parse(cfg_txt);
    const JsonVal& tc = root.has("text_config") ? root.at("text_config") : root;
    // W8A16 INT8 tier declarations for the .i8_weight modules (src/qwen4_i8_tiers.hpp). Empty for every
    // XeBit3 / XeBit3.6m / XeBit4 checkpoint, where no loader ever consults it.
    const i8tiers::I8TierTable i8tab = i8tiers::I8TierTable::from_config(
        root.has("quantization_config") ? root.at("quantization_config") : JsonVal());

    cfg_.hidden_size = (int)tc.at("hidden_size").as_int();
    cfg_.hc_count = tc.has("hc_count") ? (int)tc.at("hc_count").as_int() : 4;
    cfg_.hc_lowrank = tc.has("hc_lowrank") ? (int)tc.at("hc_lowrank").as_int() : 256;
    cfg_.num_layers = (int)tc.at("num_hidden_layers").as_int();
    cfg_.num_heads = (int)tc.at("num_attention_heads").as_int();
    cfg_.num_kv_heads = (int)tc.at("num_key_value_heads").as_int();
    cfg_.head_dim = (int)tc.at("head_dim").as_int();
    cfg_.vocab_size = (int)tc.at("vocab_size").as_int();
    cfg_.rms_norm_eps = (float)tc.at("rms_norm_eps").as_double();
    cfg_.num_experts = (int)tc.at("num_experts").as_int();
    cfg_.top_k = (int)tc.at("num_experts_per_tok").as_int();
    cfg_.moe_intermediate_size = (int)tc.at("moe_intermediate_size").as_int();
    cfg_.shared_expert_intermediate_size = (int)tc.at("shared_expert_intermediate_size").as_int();
    if (tc.has("rope_parameters") && tc.at("rope_parameters").has("rope_theta")) {
        cfg_.rope_theta = tc.at("rope_parameters").at("rope_theta").as_double();
    }
    if (tc.has("eos_token_id")) {
        const auto& ev = tc.at("eos_token_id");
        cfg_.eos_token_id = (ev.type == JsonVal::Array) ? (int)ev.arr[0].as_int() : (int)ev.as_int();
    }
    if (root.has("quantization_config") && root.at("quantization_config").has("had_seed")) {
        cfg_.had_seed = (uint64_t)root.at("quantization_config").at("had_seed").as_int();
    }
    cfg_.is_linear.resize(cfg_.num_layers, false);
    const auto& lts = tc.at("layer_types").arr;
    for (int i = 0; i < cfg_.num_layers; ++i) cfg_.is_linear[i] = (lts[i].as_str() == "linear_attention");

    if (cfg_.hidden_size != 2048 || cfg_.hc_count != 4 || cfg_.head_dim != 256 ||
        cfg_.num_experts != 256 || cfg_.top_k != 8) {
        throw std::runtime_error("Fail-closed: unexpected Qwen4-35B-A3B geometry");
    }
    if (tp_size_ < 1 || tp_rank_ < 0 || tp_rank_ >= tp_size_ ||
        (cfg_.gdn_num_k_heads % tp_size_) != 0 || (cfg_.gdn_num_v_heads % tp_size_) != 0 ||
        (cfg_.num_heads % tp_size_) != 0 || (cfg_.moe_intermediate_size % (tp_size_ * 128)) != 0) {
        throw std::runtime_error("Fail-closed: --tp " + std::to_string(tp_size_) +
                                 " must divide GDN heads (16/32), Q heads (16), and MoE I/128 (4) -> supported: 1, 2, 4");
    }
    gdn_hk_local_  = cfg_.gdn_num_k_heads / tp_size_;
    gdn_hv_local_  = cfg_.gdn_num_v_heads / tp_size_;
    qsa_hq_local_  = cfg_.num_heads / tp_size_;
    qsa_hkv_local_ = std::max(1, cfg_.num_kv_heads / tp_size_);
    moe_i_local_   = cfg_.moe_intermediate_size / tp_size_;
    {
        int chunk_v = ((cfg_.vocab_size + tp_size_ - 1) / tp_size_ + 127) & ~127;
        vocab_start_ = std::min(tp_rank_ * chunk_v, cfg_.vocab_size);
        vocab_local_ = std::min(chunk_v, cfg_.vocab_size - vocab_start_);
    }

    // Load host-resident flat N-gram PLE table (auto-discover if path omitted)
    std::string ng_p = ngram_path;
    if (ng_p.empty()) {
        for (const char* cand : {"ngram_int8_row128.bin", "ngram_lm4_row128.bin", "ngram_bf16.bin", "ngram_int4_had128.bin"}) {
            std::string full = model_dir + "/" + cand;
            std::ifstream tf(full);
            if (tf.good()) { ng_p = full; break; }
        }
    }
    if (ng_p.empty()) {
        throw std::runtime_error("Fail-closed: no host N-gram table found in " + model_dir +
                                 " (pass --ngram-table <path>)");
    }
    if (tp_rank_ == 0) {
        ngram_table_.load(ng_p, /*require_mlock=*/true);
    } else {
        ngram_table_.format = Qwen4NgramTable::peek_format(ng_p);
    }

    // Precompute Hadamard signs for every K width (all multiples of 128, including TP=4 K=128!)
    for (int K : {128, 256, 512, 2048, 4096, 8192}) {
        std::string exp_sha;
        if (root.has("quantization_config") && root.at("quantization_config").has("hadamard_sign_sha256")) {
            const auto& shas = root.at("quantization_config").at("hadamard_sign_sha256");
            std::string ks = std::to_string(K);
            if (shas.has(ks) && shas.at(ks).type == JsonVal::String) exp_sha = shas.at(ks).as_str();
        }
        auto s = make_hadamard_signs(K, cfg_.had_seed, exp_sha, /*require_sha256=*/!exp_sha.empty());
        void* ds = l0_.alloc_device(s.size(), 64);
        l0_.h2d(ds, s.data(), s.size());
        l0_.sync(); // Keep loop-local s alive until async DMA upload completes.
        signs_by_k_[K] = ds;
    }

    // RoPE inv_freq [32] for rotary_dim=64, theta=1e7
    std::vector<float> inv_freq(32);
    for (int i = 0; i < 32; ++i) {
        inv_freq[i] = (float)(1.0 / std::pow(cfg_.rope_theta, (double)(2 * i) / 64.0));
    }
    d_inv_freq_ = l0_.alloc_device(32 * sizeof(float), 64);
    l0_.h2d(d_inv_freq_, inv_freq.data(), 32 * sizeof(float));
    l0_.sync(); // Keep inv_freq alive until async DMA upload completes.
    d_dummy_ = l0_.alloc_device(64, 64);

    SafetensorsStore local_st;
    if (shared_st == nullptr) local_st.open_dir(model_dir);
    const SafetensorsStore& st = shared_st ? *shared_st : local_st;

    // Host-resident embed_tokens [vocab_size, 2048] BF16 (Rank 0 only in TP mode!)
    if (tp_rank_ == 0) {
        const auto& emb_tv = st.get("model.language_model.embed_tokens.weight");
        if (emb_tv.dtype != "BF16" || emb_tv.nbytes != (size_t)cfg_.vocab_size * cfg_.hidden_size * 2) {
            throw std::runtime_error("Fail-closed embed_tokens shape/dtype mismatch");
        }
        h_embed_tokens_.resize((size_t)cfg_.vocab_size * cfg_.hidden_size);
        std::memcpy(h_embed_tokens_.data(), emb_tv.data, emb_tv.nbytes);
    }

    use_int8_hc_  = (std::getenv("XE_BF16_HC")  == nullptr);
    use_w8a16_hc_ = use_int8_hc_ && (std::getenv("XE_LEGACY_W8A8_HC") == nullptr);
    if (use_w8a16_hc_) i8_tiers_needed_ = true;
    use_int8_lmh_ = (std::getenv("XE_BF16_LMH") == nullptr);
    if (const char* dv = std::getenv("XE_DRAFT_VOCAB")) {
        int v = std::atoi(dv);
        draft_vocab_n_ = (v > 0 && v < cfg_.vocab_size) ? v : cfg_.vocab_size;
    } else {
        draft_vocab_n_ = std::min(32768, cfg_.vocab_size);
    }

    // Vocab-Parallel target lm_head on GPU (Rank r holds [vocab_start_ .. vocab_start_ + vocab_local_))
    if (use_int8_lmh_) {
        auto lmi = load_bf16_as_int8_linear_slice(l0_, st, "lm_head.weight", cfg_.hidden_size, vocab_start_, vocab_local_);
        lm_head_i8_w_  = lmi.q_pack;
        lm_head_i8_sc_ = lmi.d_row;
        if (std::getenv("XE_LEGACY_W8A8_LMH") == nullptr) i8_tiers_needed_ = true;
    } else {
        lm_head_bf16_ = upload_bf16_row_slices(l0_, st, {{"lm_head.weight", vocab_start_, vocab_local_}}, cfg_.hidden_size);
    }

    // Lossless Slim XeBit4 shadow draft lm_head (Rank 0 only in TP mode -> 0 exchanges during draft!)
    const bool no_mtp = (std::getenv("XE_NO_MTP") != nullptr);
    if (!no_mtp && tp_rank_ == 0 && st.has("lm_head_draft.q_pack")) {
        if (draft_vocab_n_ < cfg_.vocab_size) {
            lm_head_draft_ = load_q4_linear_sliced(l0_, st, "lm_head_draft", cfg_.hidden_size, cfg_.vocab_size, draft_vocab_n_);
        } else {
            lm_head_draft_ = load_q4_linear(l0_, st, {"lm_head_draft"}, cfg_.hidden_size, cfg_.vocab_size, i8tab);
        }
        has_shadow_lm_head_ = true;
    }

    // Final HC mixer
    final_mixer_ = load_hc(l0_, st, "model.language_model.hyper_connection_mixer", 8192, 256, false, use_int8_hc_, i8tab);

    // 40 Decoder Layers
    layers_.resize(cfg_.num_layers);
    const int H = cfg_.hidden_size;
    for (int l = 0; l < cfg_.num_layers; ++l) {
        if (l > 0 && tp_size_ == 1) st.drop_pages();
        auto& lw = layers_[l];
        lw.is_linear = cfg_.is_linear[l];
        std::string lp = "model.language_model.layers." + std::to_string(l);

        lw.attn_hc = load_hc(l0_, st, lp + ".attn_hyper_connection", 8192, 256, true, use_int8_hc_, i8tab);
        lw.mlp_hc  = load_hc(l0_, st, lp + ".mlp_hyper_connection",  8192, 256, true, use_int8_hc_, i8tab);

        if (l == cfg_.ple_layer_idx) {
            lw.has_ple = true;
            bool fold_had128 = (ngram_table_.format == Qwen4NgramFormat::INT4_HAD128_ROW128);
            if (fold_had128) {
                lw.ple_key_proj = upload_bf16_folded_had128(l0_, st, lp + ".ple.key_proj.weight",   8192, 2048);
                lw.ple_val_proj = upload_bf16_folded_had128(l0_, st, lp + ".ple.value_proj.weight", 2048, 2048);
            } else {
                lw.ple_key_proj = upload_bf16(l0_, st, lp + ".ple.key_proj.weight",   (size_t)8192 * 2048);
                lw.ple_val_proj = upload_bf16(l0_, st, lp + ".ple.value_proj.weight", (size_t)2048 * 2048);
            }
            lw.ple_norm_key   = upload_bf16(l0_, st, lp + ".ple.norm_key.weight",   8192);
            lw.ple_norm_query = upload_bf16(l0_, st, lp + ".ple.norm_query.weight", 8192);
            lw.ple_norm_conv  = upload_bf16(l0_, st, lp + ".ple.norm_conv.weight",  8192);
            lw.ple_conv1d_w   = upload_bf16(l0_, st, lp + ".ple.conv1d.weight",     (size_t)8192 * 4);
        }

        if (lw.is_linear) {
            if (tp_size_ == 1) {
                lw.in_proj_qkvz = load_q4_linear(l0_, st, {lp + ".linear_attn.in_proj_qkv", lp + ".linear_attn.in_proj_z"}, H, 12288, i8tab);
                lw.in_proj_ab_w = upload_fused_bf16_rows(l0_, st, {lp + ".linear_attn.in_proj_a.weight", lp + ".linear_attn.in_proj_b.weight"}, H, 64);
                lw.gdn_out_proj = load_q4_linear(l0_, st, {lp + ".linear_attn.out_proj"}, 4096, H, i8tab);
                lw.conv1d_w     = upload_bf16(l0_, st, lp + ".linear_attn.conv1d.weight", (size_t)8192 * 4);
                lw.A_log        = upload_as_f32(l0_, st, lp + ".linear_attn.A_log", 32);
                lw.dt_bias      = upload_as_f32(l0_, st, lp + ".linear_attn.dt_bias", 32);
            } else {
                int qk_loc = gdn_hk_local_ * 128; // 1024 @ TP=2
                int vz_loc = gdn_hv_local_ * 128; // 2048 @ TP=2
                int q0 = tp_rank_ * qk_loc;
                int k0 = 2048 + tp_rank_ * qk_loc;
                int v0 = 4096 + tp_rank_ * vz_loc;
                int z0 = tp_rank_ * vz_loc;
                lw.in_proj_qkvz = load_q4_linear_col_slices(l0_, st, {
                    {lp + ".linear_attn.in_proj_qkv", q0, qk_loc},
                    {lp + ".linear_attn.in_proj_qkv", k0, qk_loc},
                    {lp + ".linear_attn.in_proj_qkv", v0, vz_loc},
                    {lp + ".linear_attn.in_proj_z",   z0, vz_loc},
                }, H, i8tab);
                lw.in_proj_ab_w = upload_bf16_row_slices(l0_, st, {
                    {lp + ".linear_attn.in_proj_a.weight", tp_rank_ * gdn_hv_local_, gdn_hv_local_},
                    {lp + ".linear_attn.in_proj_b.weight", tp_rank_ * gdn_hv_local_, gdn_hv_local_},
                }, H);
                lw.gdn_out_proj = load_q4_linear_row_slice(l0_, st, lp + ".linear_attn.out_proj", 4096, z0, vz_loc, H, i8tab);
                lw.gdn_out_proj.signs = static_cast<char*>(signs_by_k_.at(4096)) + z0;
                lw.conv1d_w     = upload_bf16_row_slices(l0_, st, {
                    {lp + ".linear_attn.conv1d.weight", q0, qk_loc},
                    {lp + ".linear_attn.conv1d.weight", k0, qk_loc},
                    {lp + ".linear_attn.conv1d.weight", v0, vz_loc},
                }, 4);
                lw.A_log        = upload_as_f32_slice(l0_, st, lp + ".linear_attn.A_log",   tp_rank_ * gdn_hv_local_, gdn_hv_local_);
                lw.dt_bias      = upload_as_f32_slice(l0_, st, lp + ".linear_attn.dt_bias", tp_rank_ * gdn_hv_local_, gdn_hv_local_);
            }
            lw.gdn_norm_w   = upload_bf16(l0_, st, lp + ".linear_attn.norm.weight", 128);
        } else {
            if (tp_size_ == 1) {
                lw.qkv_gate_proj = load_q4_linear(l0_, st, {lp + ".self_attn.q_proj", lp + ".self_attn.k_proj", lp + ".self_attn.v_proj"}, H, 9216, i8tab);
                lw.attn_o_proj   = load_q4_linear(l0_, st, {lp + ".self_attn.o_proj"}, 4096, H, i8tab);
            } else {
                int q_start = tp_rank_ * qsa_hq_local_ * 512;
                int q_len   = qsa_hq_local_ * 512;
                int kv_head_start = (tp_rank_ * cfg_.num_kv_heads) / tp_size_;
                int kv_start = kv_head_start * 256;
                int kv_len   = qsa_hkv_local_ * 256;
                lw.qkv_gate_proj = load_q4_linear_col_slices(l0_, st, {
                    {lp + ".self_attn.q_proj", q_start,  q_len},
                    {lp + ".self_attn.k_proj", kv_start, kv_len},
                    {lp + ".self_attn.v_proj", kv_start, kv_len},
                }, H, i8tab);
                lw.attn_o_proj = load_q4_linear_row_slice(l0_, st, lp + ".self_attn.o_proj",
                                                          4096, tp_rank_ * qsa_hq_local_ * 256, qsa_hq_local_ * 256, H, i8tab);
                lw.attn_o_proj.signs = static_cast<char*>(signs_by_k_.at(4096)) + tp_rank_ * qsa_hq_local_ * 256;
            }
            lw.q_norm        = upload_bf16(l0_, st, lp + ".self_attn.q_norm.weight", 256);
            lw.k_norm        = upload_bf16(l0_, st, lp + ".self_attn.k_norm.weight", 256);
            lw.idx_qk_w      = upload_bf16(l0_, st, lp + ".self_attn.indexer.index_qk_proj.weight", (size_t)640 * H);
            lw.idx_q_ln      = upload_bf16(l0_, st, lp + ".self_attn.indexer.q_layernorm.weight", 128);
            lw.idx_k_ln      = upload_bf16(l0_, st, lp + ".self_attn.indexer.k_layernorm.weight", 128);
        }

        lw.router_w    = upload_fused_bf16_rows(l0_, st, {lp + ".mlp.gate.weight", lp + ".mlp.shared_expert_gate.weight"}, H, 257);
        lw.sh_gate_w   = lw.router_w; // fused as row 256!
        if (tp_size_ == 1) {
            lw.sh_gate_up  = load_q4_linear(l0_, st, {lp + ".mlp.shared_expert.gate_proj", lp + ".mlp.shared_expert.up_proj"}, H, 1024, i8tab);
            lw.sh_down     = load_q4_linear(l0_, st, {lp + ".mlp.shared_expert.down_proj"}, 512, H, i8tab);
        } else {
            lw.sh_gate_up  = load_q4_linear_col_slices(l0_, st, {
                {lp + ".mlp.shared_expert.gate_proj", tp_rank_ * moe_i_local_, moe_i_local_},
                {lp + ".mlp.shared_expert.up_proj",   tp_rank_ * moe_i_local_, moe_i_local_},
            }, H, i8tab);
            lw.sh_down     = load_q4_linear_row_slice(l0_, st, lp + ".mlp.shared_expert.down_proj",
                                                      512, tp_rank_ * moe_i_local_, moe_i_local_, H, i8tab);
            lw.sh_down.signs = static_cast<char*>(signs_by_k_.at(512)) + tp_rank_ * moe_i_local_;
        }
        lw.exp_gate_up = load_q4_moe_tp(l0_, st, lp + ".mlp.experts.gate_up_proj", 256, H, 1024, tp_rank_, tp_size_, true, i8tab);
        lw.exp_down    = load_q4_moe_tp(l0_, st, lp + ".mlp.experts.down_proj",    256, 512, H,  tp_rank_, tp_size_, false, i8tab);
        if (tp_size_ > 1) lw.exp_down.signs = static_cast<char*>(signs_by_k_.at(512)) + tp_rank_ * moe_i_local_;
    }

    // Native MTP layer (Rank 0 only in TP mode -> 0 exchanges during draft!)
    if (!no_mtp && st.has("mtp.pre_fc_norm_embedding.weight")) {
        cfg_.has_mtp = true;
    }
    if (cfg_.has_mtp && tp_rank_ == 0) {
        mtp_pre_emb_norm_ = upload_bf16(l0_, st, "mtp.pre_fc_norm_embedding.weight", H);
        mtp_pre_hid_norm_ = upload_bf16(l0_, st, "mtp.pre_fc_norm_hidden.weight", 8192);
        mtp_fc_emb_       = load_q4_linear(l0_, st, {"mtp.fc_embedding"}, H, H, i8tab);
        mtp_fc_hid_       = load_q4_linear(l0_, st, {"mtp.fc_hidden"}, H, H, i8tab);
        mtp_mixer_        = load_hc(l0_, st, "mtp.hyper_connection_mixer", 8192, 256, false, use_int8_hc_, i8tab);

        std::string mp = "mtp.layers.0";
        mtp_layer_.is_linear     = false;
        mtp_layer_.attn_hc       = load_hc(l0_, st, mp + ".attn_hyper_connection", 8192, 256, true, use_int8_hc_, i8tab);
        mtp_layer_.mlp_hc        = load_hc(l0_, st, mp + ".mlp_hyper_connection",  8192, 256, true, use_int8_hc_, i8tab);
        mtp_layer_.qkv_gate_proj = load_q4_linear(l0_, st, {mp + ".self_attn.q_proj", mp + ".self_attn.k_proj", mp + ".self_attn.v_proj"}, H, 9216, i8tab);
        mtp_layer_.attn_o_proj   = load_q4_linear(l0_, st, {mp + ".self_attn.o_proj"}, 4096, H, i8tab);
        mtp_layer_.q_norm        = upload_bf16(l0_, st, mp + ".self_attn.q_norm.weight", 256);
        mtp_layer_.k_norm        = upload_bf16(l0_, st, mp + ".self_attn.k_norm.weight", 256);
        mtp_layer_.idx_qk_w      = upload_bf16(l0_, st, mp + ".self_attn.indexer.index_qk_proj.weight", (size_t)640 * H);
        mtp_layer_.idx_q_ln      = upload_bf16(l0_, st, mp + ".self_attn.indexer.q_layernorm.weight", 128);
        mtp_layer_.idx_k_ln      = upload_bf16(l0_, st, mp + ".self_attn.indexer.k_layernorm.weight", 128);
        mtp_layer_.router_w      = upload_fused_bf16_rows(l0_, st, {mp + ".mlp.gate.weight", mp + ".mlp.shared_expert_gate.weight"}, H, 257);
        mtp_layer_.sh_gate_w     = mtp_layer_.router_w; // fused as row 256!
        mtp_layer_.sh_gate_up    = load_q4_linear(l0_, st, {mp + ".mlp.shared_expert.gate_proj", mp + ".mlp.shared_expert.up_proj"}, H, 1024, i8tab);
        mtp_layer_.sh_down       = load_q4_linear(l0_, st, {mp + ".mlp.shared_expert.down_proj"}, 512, H, i8tab);
        mtp_layer_.exp_gate_up   = load_q4_moe(l0_, st, mp + ".mlp.experts.gate_up_proj", 256, H, 1024, i8tab);
        mtp_layer_.exp_down      = load_q4_moe(l0_, st, mp + ".mlp.experts.down_proj",    256, 512, H, i8tab);
    }

    // W8A16 INT8 tier kernels load after this function (constructor) and only if a tensor above needed them.
    {
        const auto note_lin = [this](const Q4Linear& l) {
            if (!q4_is_i8_tier(l)) return;
            i8_tiers_needed_ = true;
            if (l.had_block != 0) has_i8_had128_ = true;
        };
        const auto note_moe = [this](const Q4MoE& m) { if (q4_is_i8_tier(m)) i8_tiers_needed_ = true; };
        const auto note_layer = [&](const Q4LayerWeights& lw) {
            note_lin(lw.attn_hc.down_proj); note_lin(lw.attn_hc.up_proj);
            note_lin(lw.mlp_hc.down_proj);  note_lin(lw.mlp_hc.up_proj);
            note_lin(lw.in_proj_qkvz); note_lin(lw.gdn_out_proj);
            note_lin(lw.qkv_gate_proj); note_lin(lw.attn_o_proj);
            note_lin(lw.sh_gate_up); note_lin(lw.sh_down);
            note_moe(lw.exp_gate_up); note_moe(lw.exp_down);
        };
        for (const auto& lw : layers_) note_layer(lw);
        note_layer(mtp_layer_);
        note_lin(mtp_fc_emb_); note_lin(mtp_fc_hid_);
        note_lin(final_mixer_.down_proj); note_lin(final_mixer_.up_proj);
        note_lin(lm_head_draft_);
    }

    auto t1 = std::chrono::steady_clock::now();
    double dt = std::chrono::duration<double>(t1 - t0).count();
    std::fprintf(stderr, "[Qwen4] Loaded 40L (dense=%db, moe=%d/%db, hc=%db, lmh=%db, mtp=%s, draftV=%d) in %.2fs | VRAM weights=%.2f GiB\n",
                 layers_[0].in_proj_qkvz.bits, layers_[0].exp_gate_up.bits, layers_[0].exp_down.bits,
                 use_int8_hc_ ? 8 : 16, use_int8_lmh_ ? 8 : 16, cfg_.has_mtp ? "yes" : "no", has_shadow_lm_head_ ? lm_head_draft_.N : 0,
                 dt, (double)l0_.alloc_device_bytes_ / (1024.0 * 1024.0 * 1024.0));
}

void Qwen4Engine::alloc_scratch_and_kv() {
    const int M = max_batch_;
    const int H = cfg_.hidden_size;
    const int P_max = M * cfg_.top_k;

    // Layer states & KV caches (sharded per rank in --tp N mode!)
    size_t kv_per_qsa_local = (size_t)max_seq_ * qsa_hkv_local_ * cfg_.head_dim * 2;
    size_t kv_per_qsa_full  = (size_t)max_seq_ * cfg_.num_kv_heads * cfg_.head_dim * 2;
    size_t kpool_bytes = (size_t)((max_seq_ + 3) / 4) * 128 * 2;
    size_t gdn_c_qkv   = (size_t)(2 * gdn_hk_local_ + gdn_hv_local_) * 128;
    for (auto& lw : layers_) {
        if (lw.has_ple) {
            lw.ple_conv_ring = l0_.alloc_device(32ULL * 8192 * 2, 64);
        }
        if (lw.is_linear) {
            lw.S_state      = l0_.alloc_device((size_t)gdn_hv_local_ * 128 * 128 * 4, 64);
            lw.conv_ring    = l0_.alloc_device(16ULL * gdn_c_qkv * 2, 64);
            lw.raw_qkv_save = l0_.alloc_device((size_t)max_decode_batch_ * gdn_c_qkv * 2, 64);
            lw.ab_save      = l0_.alloc_device((size_t)max_decode_batch_ * (2 * gdn_hv_local_) * 2, 64);
        } else {
            lw.k_cache        = l0_.alloc_device(kv_per_qsa_local, 64);
            lw.v_cache        = l0_.alloc_device(kv_per_qsa_local, 64);
            lw.idx_raw_k_ring = l0_.alloc_device(64ULL * 128 * 2, 64);
            lw.idx_k_pool     = l0_.alloc_device(kpool_bytes, 64);
        }
    }
    if (cfg_.has_mtp && tp_rank_ == 0) {
        mtp_layer_.k_cache        = l0_.alloc_device(kv_per_qsa_full, 64);
        mtp_layer_.v_cache        = l0_.alloc_device(kv_per_qsa_full, 64);
        mtp_layer_.idx_raw_k_ring = l0_.alloc_device(64ULL * 128 * 2, 64);
        mtp_layer_.idx_k_pool     = l0_.alloc_device(kpool_bytes, 64);
    }
    if (tp_size_ > 1) {
        tp_slot_stride_ = M * H;
        d_tp_recv_       = l0_.alloc_device_peer((size_t)2 * tp_size_ * tp_slot_stride_ * 2, 64);
        d_tp_flags_      = l0_.alloc_device_peer((size_t)tp_size_ * sizeof(uint32_t), 64);
        d_tp_epoch_      = l0_.alloc_device(64, 64);
        d_tp_err_        = l0_.alloc_host(64, 64);
        d_tp_peer_bufs_  = l0_.alloc_device((size_t)tp_size_ * sizeof(uint64_t), 64);
        d_tp_peer_flags_ = l0_.alloc_device((size_t)tp_size_ * sizeof(uint64_t), 64);
        d_tp_peer_mixed_ = l0_.alloc_device((size_t)tp_size_ * sizeof(uint64_t), 64);
        d_tp_peer_state_ = l0_.alloc_device((size_t)tp_size_ * sizeof(uint64_t), 64);
        l0_.memset_zero(d_tp_flags_, (size_t)tp_size_ * sizeof(uint32_t));
        l0_.memset_zero(d_tp_epoch_, 64);
        std::memset(d_tp_err_, 0, 64);
    }

    // Static reusable activation arena
    d_positions_   = l0_.alloc_device((size_t)M * sizeof(int), 64);
    d_mrope_pos_   = l0_.alloc_device((size_t)M * 3u * sizeof(int), 64);
    d_emb_in_      = l0_.alloc_device((size_t)M * H * 2, 64);
    d_ple_in_      = l0_.alloc_device((size_t)M * H * 2, 64);
    // d_hc_state_ / d_mixed_ are all-gather targets written by peer ranks under TP (setup_tp_peers).
    d_hc_state_    = (tp_size_ > 1) ? l0_.alloc_device_peer((size_t)M * 8192 * 2, 64)
                                    : l0_.alloc_device((size_t)M * 8192 * 2, 64);
    d_hc_norm_     = l0_.alloc_device((size_t)M * 8192 * 2, 64);
    d_hc_norm_i8_  = l0_.alloc_device((size_t)M * 8192, 64);
    d_hc_norm_sx_  = l0_.alloc_device((size_t)M * 4 * sizeof(float), 64);
    d_hc_lr_i8_    = l0_.alloc_device((size_t)M * 256, 64);
    d_hc_lr_sx_    = l0_.alloc_device((size_t)M * sizeof(float), 64);
    d_lm_xi8_      = l0_.alloc_device((size_t)max_decode_batch_ * H, 64);
    d_lm_sx_       = l0_.alloc_device((size_t)max_decode_batch_ * sizeof(float), 64);
    d_moe_x_rot_   = l0_.alloc_device((size_t)max_decode_batch_ * H * 2, 64);
    d_dense_x_rot_ = l0_.alloc_device((size_t)std::max(max_decode_batch_, 16) * 8192 * 2, 64);
    d_moe_act_rot_ = l0_.alloc_device((size_t)max_decode_batch_ * (cfg_.top_k + 1) * 512 * 2, 64);
    // int8_had128 prefill rotation target ([max_batch_, 8192] BF16); absent for every other checkpoint.
    if (has_i8_had128_) d_i8_x_rot_ = l0_.alloc_device((size_t)M * 8192 * 2, 64);
    d_hc_lr_       = l0_.alloc_device((size_t)M * 256 * 2, 64);
    d_hc_up_       = l0_.alloc_device((size_t)M * 8192 * 2, 64);
    d_hc_inj_      = l0_.alloc_device((size_t)M * 4 * sizeof(float), 64);
    d_hc_partial_inj_ = l0_.alloc_device((size_t)M * 16 * sizeof(float), 64);
    if (hc_fast_ || use_w8a16_hc_) {
        const size_t n_dn = (size_t)cfg_.hc_lowrank / 16, n_up = (size_t)H / 128;
        d_hc_dn_part_ = l0_.alloc_device(n_dn * 16 * 8 * 16 * sizeof(float), 64);
        d_hc_cnt_     = l0_.alloc_device((n_dn + n_up) * sizeof(uint32_t), 64);
        l0_.memset_zero(d_hc_cnt_, (n_dn + n_up) * sizeof(uint32_t));
    }
    d_mixed_       = (tp_size_ > 1) ? l0_.alloc_device_peer((size_t)M * H * 2, 64)
                                    : l0_.alloc_device((size_t)M * H * 2, 64);
    d_blk_out_     = l0_.alloc_device((size_t)M * H * 2, 64);
    d_h_pre_mixer_ = l0_.alloc_device((size_t)M * 8192 * 2, 64);
    d_mtp_h_       = l0_.alloc_device((size_t)max_decode_batch_ * 8192 * 2, 64);
    d_mtp_en_      = l0_.alloc_device((size_t)M * H * 2, 64);
    d_mtp_hn_      = l0_.alloc_device((size_t)M * 8192 * 2, 64);
    d_mtp_fe_      = l0_.alloc_device((size_t)M * H * 2, 64);

    d_ple_key_     = l0_.alloc_device((size_t)M * 8192 * 2, 64);
    d_ple_val_     = l0_.alloc_device((size_t)M * H * 2, 64);
    d_ple_gv_      = l0_.alloc_device((size_t)M * 8192 * 2, 64);
    d_ple_gvn_     = l0_.alloc_device((size_t)M * 8192 * 2, 64);

    d_qkvz_        = l0_.alloc_device((size_t)M * 12288 * 2, 64);
    d_qkv_conv_    = l0_.alloc_device((size_t)M * 8192 * 2, 64);
    d_ab_          = l0_.alloc_device((size_t)M * 64 * 2, 64);
    d_gdn_o_       = l0_.alloc_device((size_t)M * 4096 * 2, 64);
    d_gdn_y_       = l0_.alloc_device((size_t)M * 4096 * 2, 64);
    d_gdn_qn_      = l0_.alloc_device((size_t)M * 16 * 128 * sizeof(float), 64);
    d_gdn_kn_      = l0_.alloc_device((size_t)M * 16 * 128 * sizeof(float), 64);
    d_gdn_dec_     = l0_.alloc_device((size_t)M * 32 * sizeof(float), 64);
    d_gdn_bet_     = l0_.alloc_device((size_t)M * 32 * sizeof(float), 64);
    int max_wy_chunks = (M + 63) / 64;
    size_t wy_m_pad = (size_t)max_wy_chunks * 64;
    d_wy_w_        = l0_.alloc_device((size_t)gdn_hv_local_ * wy_m_pad * 128 * 2, 64);
    d_wy_u_        = l0_.alloc_device((size_t)gdn_hv_local_ * wy_m_pad * 128 * 2, 64);
    d_wy_kd_       = l0_.alloc_device((size_t)gdn_hv_local_ * wy_m_pad * 128 * 2, 64);
    d_wy_qd_       = l0_.alloc_device((size_t)gdn_hv_local_ * wy_m_pad * 128 * 2, 64);
    d_wy_qk_       = l0_.alloc_device((size_t)gdn_hv_local_ * max_wy_chunks * 64 * 64 * 2, 64);
    d_wy_gend_     = l0_.alloc_device((size_t)gdn_hv_local_ * max_wy_chunks * sizeof(float), 64);

    d_qkv_gate_    = l0_.alloc_device((size_t)M * 9216 * 2, 64);
    d_q_           = l0_.alloc_device((size_t)M * 4096 * 2, 64);
    d_gate_        = l0_.alloc_device((size_t)M * 4096 * 2, 64);
    d_attn_out_    = l0_.alloc_device((size_t)M * 4096 * 2, 64);

    // Mid_o sized to cover max(8*16*128, M*16*1) * 256 * 4 = 16 MiB!
    size_t mid_slots = std::max((size_t)max_decode_batch_ * 16 * max_splits_, (size_t)M * 16);
    d_mid_o_       = l0_.alloc_device(mid_slots * 256 * sizeof(float), 64);
    d_mid_ml_      = l0_.alloc_device(mid_slots * 2 * sizeof(float), 64);

    d_idx_qk_      = l0_.alloc_device((size_t)M * 640 * 2, 64);
    d_idx_q_       = l0_.alloc_device((size_t)M * 512 * 2, 64);
    // Indexer scores buffer: [M, max_seq_/4] FP32 (at M=1024, max_seq=32K -> 32 MiB; cap stride dynamically for huge seq)
    size_t max_groups = (size_t)((max_seq_ + 3) / 4);
    d_idx_scores_  = l0_.alloc_device((size_t)std::min(M, 128) * max_groups * sizeof(float), 64);
    d_idx_sel_     = l0_.alloc_device((size_t)M * 512 * sizeof(int), 64);
    size_t n_qsa_tiles = (size_t)((M + 7) / 8);
    d_qsa_union_g_    = l0_.alloc_device(n_qsa_tiles * 4096 * sizeof(int), 64);
    d_qsa_union_mask_ = l0_.alloc_device(n_qsa_tiles * 4096 * sizeof(uint8_t), 64);
    d_qsa_union_cnt_  = l0_.alloc_device(n_qsa_tiles * sizeof(int), 64);

    // MoE scratch
    d_router_logits_ = l0_.alloc_device((size_t)M * (cfg_.num_experts + 1) * 2, 64);
    d_topk_ids_    = l0_.alloc_device((size_t)P_max * sizeof(int), 64);
    d_topk_w_      = l0_.alloc_device((size_t)P_max * sizeof(float), 64);
    d_sh_gate_     = l0_.alloc_device((size_t)M * sizeof(float), 64);
    d_sh_gu_       = l0_.alloc_device((size_t)M * 1024 * 2, 64);
    d_sh_act_      = l0_.alloc_device((size_t)M * 512 * 2, 64);
    d_sh_out_      = l0_.alloc_device((size_t)M * H * 2, 64);
    d_exp_gu_      = l0_.alloc_device((size_t)P_max * 1024 * 2, 64);
    d_exp_act_     = l0_.alloc_device((size_t)(P_max + M) * 512 * 2, 64);
    d_exp_out_     = l0_.alloc_device((size_t)P_max * H * 2, 64);
    d_moe_counts_  = l0_.alloc_device(257 * sizeof(int), 64);
    d_moe_perm_    = l0_.alloc_device((size_t)P_max * sizeof(int), 64);
    int max_tiles  = P_max / 32 + 257;
    d_moe_tiles_   = l0_.alloc_device((size_t)max_tiles * 3 * sizeof(int), 64);
    d_moe_grp_     = l0_.alloc_device(3 * 64 * sizeof(int), 64);
    d_moe_ntiles_  = l0_.alloc_device(64, 64);
    d_moe_xi8_     = l0_.alloc_device((size_t)P_max * H, 64);
    d_moe_sx_      = l0_.alloc_device((size_t)P_max * sizeof(float), 64);

    // Dense DPAS scratch
    d_xi8_         = l0_.alloc_device((size_t)2 * M * 8192, 64);
    d_sx_          = l0_.alloc_device((size_t)M * sizeof(float), 64);
    d_ci32_dummy_  = l0_.alloc_device(64, 64);

    // LM head & top-K
    num_lm_wg_       = 128;
    d_logits_        = l0_.alloc_device((size_t)max_decode_batch_ * cfg_.vocab_size * sizeof(float), 64);
    d_draft_logits_bf16_ = l0_.alloc_device((size_t)cfg_.vocab_size * sizeof(uint16_t), 64);
    size_t max_lm_wg = (size_t)std::max(num_lm_wg_, (cfg_.vocab_size + 7) / 8);
    d_wg_max_val_    = l0_.alloc_device((size_t)max_decode_batch_ * max_lm_wg * sizeof(float), 64);
    d_wg_max_idx_    = l0_.alloc_device((size_t)max_decode_batch_ * max_lm_wg * sizeof(int), 64);
    d_out_tok_       = l0_.alloc_device((size_t)max_decode_batch_ * sizeof(int), 64);
    d_topk_part_val_ = l0_.alloc_device((size_t)max_decode_batch_ * 128 * 64 * sizeof(float), 64);
    d_topk_part_idx_ = l0_.alloc_device((size_t)max_decode_batch_ * 128 * 64 * sizeof(int), 64);
    if (topk_fast_) {
        d_topk_wit_val_ = l0_.alloc_device((size_t)max_decode_batch_ * 128 * sizeof(float), 64);
        d_topk_wit_idx_ = l0_.alloc_device((size_t)max_decode_batch_ * 128 * sizeof(int), 64);
    }
    d_topk_val_      = l0_.alloc_device((size_t)max_decode_batch_ * 64 * sizeof(float), 64);
    d_topk_idx_      = l0_.alloc_device((size_t)max_decode_batch_ * 64 * sizeof(int), 64);

    // Pinned host staging
    h_emb_stage_ = static_cast<uint16_t*>(l0_.alloc_host((size_t)M * H * 2, 64));
    h_ple_stage_ = static_cast<uint16_t*>(l0_.alloc_host((size_t)M * H * 2, 64));
    h_pos_stage_ = static_cast<int*>(l0_.alloc_host((size_t)M * sizeof(int), 64));
    h_mrope_stage_ = static_cast<int*>(l0_.alloc_host((size_t)M * 3u * sizeof(int), 64));
    h_out_tok_   = static_cast<int*>(l0_.alloc_host((size_t)max_decode_batch_ * sizeof(int), 64));
    h_topk_val_  = static_cast<float*>(l0_.alloc_host((size_t)max_decode_batch_ * 64 * sizeof(float), 64));
    h_topk_idx_  = static_cast<int*>(l0_.alloc_host((size_t)max_decode_batch_ * 64 * sizeof(int), 64));

    std::fprintf(stderr, "[Qwen4] Total VRAM allocated (weights + KV@%d + M=%d arena): %.2f GiB\n",
                 max_seq_, max_batch_, (double)l0_.alloc_device_bytes_ / (1024.0 * 1024.0 * 1024.0));
}

void Qwen4Engine::set_vision_context(const Qwen4VisionContext& ctx) {
    vision_ctx_ = ctx;
    if (!slots_.empty() && active_slot_ >= 0 && active_slot_ < (int)slots_.size()) {
        slots_[active_slot_].mrope_delta = ctx.mrope_delta;
    }
}

void Qwen4Engine::clear_vision_context() {
    vision_ctx_ = Qwen4VisionContext{};
    mrope_step_active_ = false;
    if (!slots_.empty() && active_slot_ >= 0 && active_slot_ < (int)slots_.size()) {
        slots_[active_slot_].mrope_delta = 0;
    }
}

void Qwen4Engine::reset_state() {
    clear_vision_context();
    token_history_.clear();
    for (int i = 0; i < total_state_layers(); ++i) {
        auto& lw = state_layer(i);
        if (lw.has_ple) l0_.memset_zero(lw.ple_conv_ring, 32ULL * 8192 * 2);
        if (lw.is_linear) {
            size_t gdn_c_qkv = (size_t)(2 * gdn_hk_local_ + gdn_hv_local_) * 128;
            l0_.memset_zero(lw.S_state,   (size_t)gdn_hv_local_ * 128 * 128 * 4);
            l0_.memset_zero(lw.conv_ring, 16ULL * gdn_c_qkv * 2);
        } else {
            l0_.memset_zero(lw.idx_raw_k_ring, 64ULL * 128 * 2);
        }
    }
    if (cfg_.has_mtp && tp_rank_ == 0) {
        l0_.memset_zero(mtp_layer_.idx_raw_k_ring, 64ULL * 128 * 2);
    }
    l0_.sync();
    imm_dirty_ = false;
}

namespace {

struct RankSnapshotSizes {
    static constexpr size_t ple = 32ULL * 8192 * 2;
    static constexpr size_t idx_ring = 64ULL * 128 * 2;
    const size_t state, conv, kv, idx_pool, mtp_kv;
    const bool has_mtp;

    RankSnapshotSizes(const Qwen4Engine& engine, int len, bool include_mtp)
        : state((size_t)engine.gdn_hv_local_ * 128 * 128 * 4),
          conv(16ULL * (2 * engine.gdn_hk_local_ + engine.gdn_hv_local_) * 128 * 2),
          kv((size_t)len * engine.qsa_hkv_local_ * 256 * 2),
          idx_pool(((size_t)len + 3) / 4 * 128 * 2),
          mtp_kv((size_t)len * engine.cfg_.num_kv_heads * 256 * 2),
          has_mtp(include_mtp && engine.cfg_.has_mtp && engine.tp_rank_ == 0) {}
};

} // namespace

size_t Qwen4Engine::rank_snapshot_bytes(int len, bool include_mtp) const {
    const RankSnapshotSizes sizes(*this, len, include_mtp);
    size_t bytes = 0;
    bool has_ple = false;
    const int n_layers = total_state_layers();
    for (int l = 0; l < n_layers; ++l) {
        const auto& layer = state_layer(l);
        has_ple |= layer.has_ple;
        bytes += layer.is_linear ? sizes.state + sizes.conv : 2 * sizes.kv + sizes.idx_ring + sizes.idx_pool;
    }
    if (has_ple) bytes += sizes.ple;
    if (sizes.has_mtp) bytes += 2 * sizes.mtp_kv + sizes.idx_ring + sizes.idx_pool;
    return bytes;
}

size_t Qwen4Engine::prefix_snapshot_bytes(int len, bool include_mtp) const {
    return (size_t)len * sizeof(int32_t) + rank_snapshot_bytes(len, include_mtp);
}

Q4RankSnapshot Qwen4Engine::capture_rank_snapshot(int len, bool include_mtp) {
    if (len <= 0 || len > max_seq_) {
        throw std::runtime_error("capture_rank_snapshot: len out of range");
    }
    l0_.drain_deferred();
    l0_.sync();
    imm_dirty_ = false;

    const RankSnapshotSizes sizes(*this, len, include_mtp);
    Q4RankSnapshot snap;
    snap.len = len;
    snap.has_mtp = sizes.has_mtp;
    const int n_layers = total_state_layers();
    snap.S_state.resize(n_layers);
    snap.conv_ring.resize(n_layers);
    snap.k_cache.resize(n_layers);
    snap.v_cache.resize(n_layers);
    snap.idx_raw_k_ring.resize(n_layers);
    snap.idx_k_pool.resize(n_layers);

    for (int l = 0; l < n_layers; ++l) {
        const auto& lw = state_layer(l);
        if (lw.has_ple) {
            snap.ple_conv_ring.resize(sizes.ple);
            l0_.d2h(snap.ple_conv_ring.data(), lw.ple_conv_ring, snap.ple_conv_ring.size());
        }
        if (lw.is_linear) {
            snap.S_state[l].resize(sizes.state);
            snap.conv_ring[l].resize(sizes.conv);
            l0_.d2h(snap.S_state[l].data(), lw.S_state, sizes.state);
            l0_.d2h(snap.conv_ring[l].data(), lw.conv_ring, sizes.conv);
        } else {
            snap.k_cache[l].resize(sizes.kv);
            snap.v_cache[l].resize(sizes.kv);
            snap.idx_raw_k_ring[l].resize(sizes.idx_ring);
            snap.idx_k_pool[l].resize(sizes.idx_pool);
            l0_.d2h(snap.k_cache[l].data(), lw.k_cache, sizes.kv);
            l0_.d2h(snap.v_cache[l].data(), lw.v_cache, sizes.kv);
            l0_.d2h(snap.idx_raw_k_ring[l].data(), lw.idx_raw_k_ring, sizes.idx_ring);
            l0_.d2h(snap.idx_k_pool[l].data(), lw.idx_k_pool, sizes.idx_pool);
        }
    }
    if (snap.has_mtp) {
        snap.mtp_k_cache.resize(sizes.mtp_kv);
        snap.mtp_v_cache.resize(sizes.mtp_kv);
        snap.mtp_idx_raw_k_ring.resize(sizes.idx_ring);
        snap.mtp_idx_k_pool.resize(sizes.idx_pool);
        l0_.d2h(snap.mtp_k_cache.data(), mtp_layer_.k_cache, sizes.mtp_kv);
        l0_.d2h(snap.mtp_v_cache.data(), mtp_layer_.v_cache, sizes.mtp_kv);
        l0_.d2h(snap.mtp_idx_raw_k_ring.data(), mtp_layer_.idx_raw_k_ring, sizes.idx_ring);
        l0_.d2h(snap.mtp_idx_k_pool.data(), mtp_layer_.idx_k_pool, sizes.idx_pool);
    }
    l0_.sync();
    return snap;
}

void Qwen4Engine::restore_rank_snapshot(const Q4RankSnapshot& snap, const std::vector<int32_t>& tokens) {
    if (snap.len <= 0 || snap.len > max_seq_ || (int)tokens.size() != snap.len) {
        throw std::runtime_error("restore_rank_snapshot: invalid snapshot length");
    }
    l0_.drain_deferred();
    token_history_ = tokens;
    // All source buffers belong to caller-owned `snap` and are synchronized by l0_.sync() below.
    auto upload_vec = [&](void* dst, const std::vector<uint8_t>& src) {
        if (!src.empty()) {
            const void* ptr = src.data();
            l0_.h2d(dst, ptr, src.size());
        }
    };
    const int n_layers = total_state_layers();
    if ((int)snap.S_state.size() != n_layers) {
        throw std::runtime_error("restore_rank_snapshot: layer count mismatch");
    }
    for (int l = 0; l < n_layers; ++l) {
        auto& lw = state_layer(l);
        if (lw.has_ple) upload_vec(lw.ple_conv_ring, snap.ple_conv_ring);
        if (lw.is_linear) {
            upload_vec(lw.S_state, snap.S_state[l]);
            upload_vec(lw.conv_ring, snap.conv_ring[l]);
        } else {
            upload_vec(lw.k_cache, snap.k_cache[l]);
            upload_vec(lw.v_cache, snap.v_cache[l]);
            upload_vec(lw.idx_raw_k_ring, snap.idx_raw_k_ring[l]);
            upload_vec(lw.idx_k_pool, snap.idx_k_pool[l]);
        }
    }
    if (cfg_.has_mtp && tp_rank_ == 0) {
        if (snap.has_mtp) {
            upload_vec(mtp_layer_.k_cache, snap.mtp_k_cache);
            upload_vec(mtp_layer_.v_cache, snap.mtp_v_cache);
            upload_vec(mtp_layer_.idx_raw_k_ring, snap.mtp_idx_raw_k_ring);
            upload_vec(mtp_layer_.idx_k_pool, snap.mtp_idx_k_pool);
        } else {
            l0_.memset_zero(mtp_layer_.idx_raw_k_ring, 64ULL * 128 * 2);
        }
    }
    l0_.sync();
    imm_dirty_ = false;
}

std::shared_ptr<Q4PrefixEntry> Qwen4Engine::capture_prefix_entry(const std::vector<int32_t>& tokens, bool include_mtp) {
    auto entry = std::make_shared<Q4PrefixEntry>();
    entry->tokens = tokens;
    entry->has_mtp = (include_mtp && cfg_.has_mtp);
    // Namespace the entry by the position path the capturing run used (see Q4PrefixEntry::mrope_active).
    entry->mrope_active = vision_ctx_.active();
    entry->ranks.resize(1);
    entry->ranks[0] = capture_rank_snapshot((int)tokens.size(), include_mtp);
    entry->recompute_bytes();
    return entry;
}

void Qwen4Engine::restore_prefix_entry(const Q4PrefixEntry& entry) {
    if (entry.ranks.size() != 1) {
        throw std::runtime_error("restore_prefix_entry: rank count mismatch");
    }
    restore_rank_snapshot(entry.ranks[0], entry.tokens);
}

// Tier-2 mid-prompt checkpoint: the state after exactly the first `len` prompt tokens, the snapshot
// capture_prefix_entry takes for a prompt of that length. Call it right after the prefill chunk ending at
// `len` and its MTP feed completed; qwen4_prefix_cache.hpp says which `len` reproduce bit-exactly.
std::shared_ptr<Q4PrefixEntry> Qwen4Engine::capture_prefix_prefix(const std::vector<int32_t>& prompt, int len,
                                                                  bool include_mtp) {
    if (len <= 0 || len >= (int)prompt.size()) {
        throw std::runtime_error("capture_prefix_prefix: len must be a strict prefix length");
    }
    return capture_prefix_entry(std::vector<int32_t>(prompt.begin(), prompt.begin() + len), include_mtp);
}

void Qwen4Engine::gather_host_inputs(const int* tok_ids, int pos0, int M, bool commit_hist) {
    l0_.wait_submission(stage_seq_); // a deferred commit graph still reads h_pos_stage_
    // Ensure token_history_ holds [0 .. pos0 + M - 1]
    if ((int)token_history_.size() < pos0 + M) token_history_.resize((size_t)(pos0 + M), cfg_.eos_token_id);
    const bool use_vis = vision_ctx_.active();
    mrope_step_active_ = use_vis;
    for (int m = 0; m < M; ++m) {
        int tid = tok_ids[m];
        if (tid < 0 || tid >= cfg_.vocab_size) throw std::runtime_error("Token ID out of range");
        int pos = pos0 + m;
        token_history_[pos] = tid;
        const uint16_t* src_emb = h_embed_tokens_.data() + (size_t)tid * cfg_.hidden_size;
        if (!vision_ctx_.spans.empty()) {
            for (const auto& sp : vision_ctx_.spans) {
                if (pos >= sp.prompt_pos && pos < sp.prompt_pos + sp.num_tokens && sp.embeds_bf16) {
                    src_emb = sp.embeds_bf16 + (size_t)(pos - sp.prompt_pos) * cfg_.hidden_size;
                    break;
                }
            }
        }
        std::memcpy(h_emb_stage_ + (size_t)m * cfg_.hidden_size,
                    src_emb,
                    (size_t)cfg_.hidden_size * 2);
        h_pos_stage_[m] = pos;
        if (use_vis) {
            if (pos >= 0 && pos < (int)vision_ctx_.pos_t.size()) {
                h_mrope_stage_[m * 3 + 0] = vision_ctx_.pos_t[(size_t)pos];
                h_mrope_stage_[m * 3 + 1] = vision_ctx_.pos_h[(size_t)pos];
                h_mrope_stage_[m * 3 + 2] = vision_ctx_.pos_w[(size_t)pos];
            } else {
                int rp = pos + vision_ctx_.mrope_delta;
                h_mrope_stage_[m * 3 + 0] = rp;
                h_mrope_stage_[m * 3 + 1] = rp;
                h_mrope_stage_[m * 3 + 2] = rp;
            }
        }
    }
    ngram_table_.gather_batch(token_history_.data(), pos0, M, h_ple_stage_);
    if (!commit_hist) {
        token_history_.resize((size_t)pos0);
    }
}

void Qwen4Engine::launch_bf16_linear(void* x, void* w, void* out, int M, int N, int K) {
    static const bool disable_bf16_fast = (std::getenv("XE_NO_BF16_FAST") != nullptr);
    if (!disable_bf16_fast && M >= 1 && M <= minv_m_max_ && (K & 127) == 0) {
        if (N <= 128 && K >= 2048) {
            l0_.launch(k_bf16_gemv_s16_[M], (uint32_t)N, 1, 1, 256, 1, 1, x, w, out, N, K);
            return;
        }
        if (N <= 1024 && K >= 1024) {
            l0_.launch(k_bf16_gemv_s8_[M], (uint32_t)N, 1, 1, 128, 1, 1, x, w, out, N, K);
            return;
        }
    }
    if (M <= 8 && (K % 8) == 0) {
        l0_.launch(k_bf16_gemv_m_, (uint32_t)N, 1, 1, 64, 1, 1,
                   x, w, out, M, N, K);
    } else if (M > 8 && (K % 32) == 0) {
        l0_.launch(k_bf16_gemm_fast_, (uint32_t)((N + 63) / 64), (uint32_t)((M + 63) / 64), 1, 128, 1, 1,
                   x, w, out, M, N, K);
    } else {
        l0_.launch(k_bf16_lin_, (uint32_t)((N + 15) / 16), (uint32_t)M, 1, 128, 1, 1,
                   x, w, out, N, K);
    }
}

// PLE key / value projections (N = 8192 / 2048, K = 2048). launch_bf16_linear sends N > 1024 to qwen4_bf16_gemv_m
// (4 subgroups per row). XE_PLE_FAST_GEMV=1 (default) runs M = 1..8 on qwen4_bf16_gemv_s8_m{M} instead: one work-group
// of 8 subgroups per output row, any N, K % 128 == 0. Its per-row K order is the same for every M, so verify rows still
// equal serial rows; it is not gemv_m's order, so PLE output bits differ from XE_PLE_FAST_GEMV=0.
void Qwen4Engine::launch_ple_linear(void* x, void* w, void* out, int M, int N, int K) {
    if (ple_fast_gemv_ && M >= 1 && M <= 8 && (K & 127) == 0) {
        l0_.launch(k_bf16_gemv_s8_[M], (uint32_t)N, 1, 1, 128, 1, 1, x, w, out, N, K);
        return;
    }
    launch_bf16_linear(x, w, out, M, N, K);
}

void Qwen4Engine::launch_linear(const Q4Linear& lin, void* x, void* out, int M, void* x_prerot) {
    if (q4_is_i8_tier(lin)) {
        launch_i8_tier_linear(lin, x, out, M, x_prerot);
        return;
    }
    if (lin.bits == 16) {
        launch_bf16_linear(x, lin.bf16_w, out, M, lin.N, lin.K);
        return;
    }
    if (lin.bits == 8) {
        l0_.launch(k_i8_gemm_fast_, (uint32_t)((lin.N + 63) / 64), (uint32_t)((M + 63) / 64), 1, 128, 1, 1,
                   x, lin.q_pack, lin.d_row, out, M, lin.N, lin.K);
        return;
    }
    void* signs = lin.signs ? lin.signs : signs_by_k_.at(lin.K);
    if (lin.bits == 3) {
        if (M == 1 && !use_dpas_m1_) {
            l0_.launch(k_x3_dec128_m1_, (uint32_t)((lin.N + 31) / 32), 1, 1, 128, 1, 1,
                       x, signs, lin.q_pack, lin.u_pack, lin.d_row, lin.bias_corr, out, lin.N, lin.K);
            return;
        }
        if (M <= 8) {
            l0_.launch(k_fwht128_actq16_, (uint32_t)M, 1, 1, 256, 1, 1, x, signs, d_xi8_, d_sx_, lin.K);
            int M2 = 2 * M, dump2 = 2;
            ze_kernel_handle_t k = (M2 <= 8) ? k_x3_dpas_m8_128_ : k_x3_dpas_m16_128_;
            l0_.launch(k, (uint32_t)((lin.N + 31) / 32), 1, 1, 128, 1, 1,
                       d_xi8_, lin.q_pack, lin.u_pack, d_sx_, lin.d_row, lin.bias_corr, out, d_ci32_dummy_, M2, lin.N, lin.K, dump2);
            return;
        }
        l0_.launch(k_fwht128_actq_, (uint32_t)M, 1, 1, 256, 1, 1, x, signs, d_xi8_, d_sx_, lin.K);
        ze_kernel_handle_t k; int sg_m, wg_n; bool sk4 = (M <= 32);
        if (M <= 16)            { k = k_x3_dpas_m16_128_; sg_m = 16;  wg_n = 2; }
        else if (M <= 32)       { k = k_x3_dpas_m32_;     sg_m = 32;  wg_n = 2; }
        else if (M <= 64)       { k = k_x3_dpas_m64_;     sg_m = 64;  wg_n = 16; }
        else if (lin.N <= 5120) { k = k_x3_dpas_m128_wg8_;sg_m = 128; wg_n = 8; }
        else                    { k = k_x3_dpas_m128_;    sg_m = 128; wg_n = 16; }
        uint32_t lx = sk4 ? 128u : (uint32_t)(wg_n * 16);
        int dump0 = 0;
        l0_.launch(k, (uint32_t)((lin.N + wg_n * 16 - 1) / (wg_n * 16)), (uint32_t)((M + sg_m - 1) / sg_m), 1, lx, 1, 1,
                   d_xi8_, lin.q_pack, lin.u_pack, d_sx_, lin.d_row, lin.bias_corr, out, d_ci32_dummy_, M, lin.N, lin.K, dump0);
        return;
    }

    // XeBit4 (bits == 4)
    if (use_xmx_dense_ && M >= 1 && M <= 16 && (lin.N & 3) == 0 && (lin.K & 127) == 0 && lin.K <= 8192) {
        void* xr = x_prerot;
        if (!xr) {
            l0_.launch(k_fwht128_bf16_, (uint32_t)(lin.K / 128), (uint32_t)M, 1, 16, 1, 1,
                       x, signs, d_dense_x_rot_, lin.K);
            xr = d_dense_x_rot_;
        }
        const bool use_sk16 = (lin.N <= 4096 && lin.K >= 2048);
        if (M <= 8) {
            if (use_sk16) {
                l0_.launch(k_x4_bf16_dpas_m8_sk16_, (uint32_t)((lin.N + 15) / 16), 1u, 1u, 256u, 1u, 1u,
                           xr, lin.q_pack, lin.u_pack, lin.d_row, lin.bias_corr, out, M, lin.N, lin.K);
            } else {
                l0_.launch(k_x4_bf16_dpas_m8_sk4_, (uint32_t)((lin.N + 31) / 32), 1u, 1u, 128u, 1u, 1u,
                           xr, lin.q_pack, lin.u_pack, lin.d_row, lin.bias_corr, out, M, lin.N, lin.K);
            }
        } else {
            if (use_sk16) {
                l0_.launch(k_x4_bf16_dpas_m16_sk16_, (uint32_t)((lin.N + 15) / 16), 1u, 1u, 256u, 1u, 1u,
                           xr, lin.q_pack, lin.u_pack, lin.d_row, lin.bias_corr, out, M, lin.N, lin.K);
            } else {
                l0_.launch(k_x4_bf16_dpas_m16_sk4_, (uint32_t)((lin.N + 31) / 32), 1u, 1u, 128u, 1u, 1u,
                           xr, lin.q_pack, lin.u_pack, lin.d_row, lin.bias_corr, out, M, lin.N, lin.K);
            }
        }
        return;
    }
    if (linear_takes_prerot(lin, M)) {
        void* xr = x_prerot;
        if (!xr) {
            l0_.launch(k_fwht128_bf16_, (uint32_t)(lin.K / 128), (uint32_t)M, 1, 16, 1, 1,
                       x, signs, d_dense_x_rot_, lin.K);
            xr = d_dense_x_rot_;
        }
        static const bool disable_dec_hiocc = (std::getenv("XE_NO_DEC_HIOCC") != nullptr);
        if (!disable_dec_hiocc && lin.N <= 4096 && lin.K >= 2048) {
            l0_.launch(k_x4_dec_prerot_s16_[M], (uint32_t)((lin.N + 15) / 16), 1, 1, 256, 1, 1,
                       xr, lin.q_pack, lin.u_pack, lin.d_row, lin.bias_corr, out, lin.N, lin.K);
        } else if (!disable_dec_hiocc && lin.K >= 1024) {
            l0_.launch(k_x4_dec_prerot_s8_[M], (uint32_t)((lin.N + 31) / 32), 1, 1, 128, 1, 1,
                       xr, lin.q_pack, lin.u_pack, lin.d_row, lin.bias_corr, out, lin.N, lin.K);
        } else {
            l0_.launch(k_x4_dec_prerot_[M], (uint32_t)((lin.N + 31) / 32), 1, 1, 64, 1, 1,
                       xr, lin.q_pack, lin.u_pack, lin.d_row, lin.bias_corr, out, lin.N, lin.K);
        }
        return;
    }
    if (M <= 8 && !use_dpas_m1_) {
        l0_.launch(k_dec128_[M], (uint32_t)((lin.N + 31) / 32), 1, 1, 128, 1, 1,
                   x, signs, lin.q_pack, lin.u_pack, lin.d_row, lin.bias_corr, out, lin.N, lin.K);
        return;
    }
    if (M <= 8) {
        // W4A16 16-bit balanced digit-split DPAS (128-GRF, exact M-invariant!)
        l0_.launch(k_fwht128_actq16_, (uint32_t)M, 1, 1, 256, 1, 1, x, signs, d_xi8_, d_sx_, lin.K);
        int M2 = 2 * M, dump2 = 2;
        ze_kernel_handle_t k = (M2 <= 8) ? k_dpas_m8_sk4_128_ : k_dpas_m16_sk4_128_;
        l0_.launch(k, (uint32_t)((lin.N + 31) / 32), 1, 1, 128, 1, 1,
                   d_xi8_, lin.q_pack, lin.u_pack, d_sx_, lin.d_row, lin.bias_corr, out, d_ci32_dummy_, M2, lin.N, lin.K, dump2);
        return;
    }
    // Prefill M > 8: single-pass W4A8 XMX DPAS!
    l0_.launch(k_fwht128_actq_, (uint32_t)M, 1, 1, 256, 1, 1, x, signs, d_xi8_, d_sx_, lin.K);
    ze_kernel_handle_t k; int sg_m, wg_n; bool sk4 = (M <= 32);
    if (M <= 16)            { k = k_dpas_m16_sk4_128_; sg_m = 16;  wg_n = 2; }
    else if (M <= 32)       { k = k_dpas_m32_sk4_;     sg_m = 32;  wg_n = 2; }
    else if (M <= 64)       { k = k_dpas_m64_;         sg_m = 64;  wg_n = 16; }
    else if (lin.N <= 5120) { k = k_dpas_m128_wg8_;    sg_m = 128; wg_n = 8; }
    else                    { k = k_dpas_m128_;        sg_m = 128; wg_n = 16; }
    uint32_t lx = sk4 ? 128u : (uint32_t)(wg_n * 16);
    int dump0 = 0;
    l0_.launch(k, (uint32_t)((lin.N + wg_n * 16 - 1) / (wg_n * 16)), (uint32_t)((M + sg_m - 1) / sg_m), 1, lx, 1, 1,
               d_xi8_, lin.q_pack, lin.u_pack, d_sx_, lin.d_row, lin.bias_corr, out, d_ci32_dummy_, M, lin.N, lin.K, dump0);
}

// W8A16 INT8 tier dense projection (int8_g128 / int8_had128). Activations stay BF16 end to end.
//   M <= 16: the M-invariant 128-GRF decode GEMV (rows past M read as zero, so verify rows equal M = 1).
//   M > 16:  qwen4_i8_g128_prefill (64x64 tile, the decode kernel's per-group DPAS chain), or for
//            int8_had128 qwen4_i8_gemm_xmx_fast, which reads the very same [N, K] + [N] storage with the
//            same single k-ascending DPAS chain as qwen4_i8_row_decode.
// int8_had128 feeds FWHT128(signs * x). A producer that already rotated this activation with the same
// signs and K (launch_moe's shared-expert prerot) hands it in as x_prerot and the rotation is skipped;
// int8_g128 never takes a rotated input, so x_prerot is ignored there.
void Qwen4Engine::launch_i8_tier_linear(const Q4Linear& lin, void* x, void* out, int M, void* x_prerot) {
    const i8tiers::Meta meta{lin.group_size, lin.had_block};
    if (!i8tiers::i8_is_known(meta)) {
        throw std::runtime_error("Fail-closed: INT8 tier projection carries tags (group_size=" +
                                 std::to_string(lin.group_size) + ", had_block=" + std::to_string(lin.had_block) + ")");
    }
    if (M < 1 || M > max_batch_) throw std::runtime_error("Qwen4Engine::launch_i8_tier_linear M out of range");
    if (lin.K <= 0 || lin.K % i8tiers::kGroup != 0 || lin.N <= 0 || lin.N % i8tiers::kColTile != 0) {
        throw std::runtime_error("Fail-closed: INT8 tier projection needs K % 128 == 0 and N % 16 == 0 (K=" +
                                 std::to_string(lin.K) + ", N=" + std::to_string(lin.N) + ")");
    }
    if (lin.K > 8192) throw std::runtime_error("Fail-closed: INT8 tier projection K > 8192");
    const bool had = i8tiers::i8_is_had128(meta);
    static const bool force_bf16_pre = (std::getenv("XE_I8_PREFILL_BF16") != nullptr &&
                                        std::string(std::getenv("XE_I8_PREFILL_BF16")) == "1");
    if (M > 16 && had && !force_bf16_pre && (lin.K & 63) == 0 && k_i8_row_w8a8_pre_ != nullptr && k_actq8_rows_ != nullptr) {
        // Wave 2B-2: W8A8 native INT8 DPAS (314 TOPS peak, 2x BF16!) on already-FWHT128-rotated dense activations!
        if (x_prerot) {
            l0_.launch(k_actq8_rows_, (uint32_t)M, 1, 1, 256, 1, 1, x_prerot, d_xi8_, d_sx_, lin.K);
        } else {
            l0_.launch(k_fwht128_actq_, (uint32_t)M, 1, 1, 256, 1, 1,
                       x, lin.signs ? lin.signs : signs_by_k_.at(lin.K), d_xi8_, d_sx_, lin.K);
        }
        const uint32_t gx = (uint32_t)((lin.N + 127) / 128), gy = (uint32_t)((M + 63) / 64);
        l0_.launch(k_i8_row_w8a8_pre_, gx, gy, 1, 128, 1, 1, d_xi8_, d_sx_, lin.q_pack, lin.d_row, out, M, lin.N, lin.K);
        return;
    }
    void* xr = (had && x_prerot) ? x_prerot : x;
    if (had && !x_prerot) {
        xr = d_i8_x_rot_;   // [max_batch_, 8192] BF16
        l0_.launch(k_fwht128_bf16_, (uint32_t)(lin.K / 128), (uint32_t)M, 1, 16, 1, 1,
                   x, lin.signs ? lin.signs : signs_by_k_.at(lin.K), xr, lin.K);
    }
    if (M <= 16) {
        const uint32_t gx = (uint32_t)((lin.N + 15) / 16), gy = (uint32_t)((M + 7) / 8);
        if (had) l0_.launch(k_i8_row_dec_, gx, gy, 1, 128, 1, 1, xr, lin.q_pack, lin.d_row, out, M, lin.N, lin.K);
        else     l0_.launch(k_i8_g128_dec_, gx, gy, 1, 128, 1, 1, xr, lin.q_pack, lin.d_row, out, M, lin.N, lin.K);
        return;
    }
    const uint32_t gx = (uint32_t)((lin.N + 127) / 128), gy = (uint32_t)((M + 63) / 64);
    if (had) l0_.launch(k_i8_row_pre_,  gx, gy, 1, 128, 1, 1, xr, lin.q_pack, lin.d_row, out, M, lin.N, lin.K);
    else     l0_.launch(k_i8_g128_pre_, gx, gy, 1, 128, 1, 1, xr, lin.q_pack, lin.d_row, out, M, lin.N, lin.K);
}

void* Qwen4Engine::launch_hc(const Q4HyperConn& hc, void* hc_state, void* prev_blk, void* prev_inj,
                             bool has_prev, void* mixed_out, void* inj_out, int M, bool ar_in,
                             void* rot_out, void* rot_signs) {
    int hp = has_prev ? 1 : 0;
    int hi = (hc.inject_w != nullptr && inj_out != nullptr) ? 1 : 0;
    // The fused HC paths below read the runtime row-INT8 VNNI layout; a checkpoint INT8 tier
    // (q4_is_i8_tier) takes the generic path through launch_linear instead.
    const bool dec_i8 = (M <= 8 && q4_is_vnni_row_i8(hc.down_proj) && q4_is_vnni_row_i8(hc.up_proj) &&
                         cfg_.hc_lowrank == 256);
    if (ar_in && !(dec_i8 && has_prev && prev_blk && tp_size_ > 1 && M <= max_decode_batch_)) {
        throw std::runtime_error("Fail-closed: fused TP all-reduce needs INT8 decode HC with previous block");
    }
    if (dec_i8) {
        // W8A16 VNNI Decode HC (default): lossless BF16 activations x per-row INT8 weights (0 extra VRAM,
        // 2x less HC bandwidth than BF16, Split-K4 L2 handoff + fused rot_out + fused TP=2 all-reduce).
        const bool w8a16 = (use_w8a16_hc_ && k_hc_down_w8a16_dec_sk_ != nullptr && k_hc_up_w8a16_dec_f_ != nullptr);
        if (ar_in) {
            // Note: k_hc_comb_norm_q8_inj_ar_ writes full lossless BF16 d_hc_norm_ in addition to d_hc_norm_i8_.
            l0_.launch(k_hc_comb_norm_q8_inj_ar_, 4u, (uint32_t)M, 1, 256, 1, 1,
                       hc_state, prev_blk, prev_inj ? prev_inj : d_dummy_,
                       hc.hc_norm, hi ? hc.inject_w : d_dummy_, d_hc_norm_, d_hc_norm_i8_, d_hc_norm_sx_,
                       d_hc_partial_inj_, cfg_.hidden_size, hp, hi, cfg_.rms_norm_eps,
                       d_tp_peer_bufs_, d_tp_peer_flags_, d_tp_epoch_, d_tp_err_,
                       tp_rank_, tp_size_, tp_slot_stride_);
        } else if (w8a16) {
            l0_.launch(k_hc_comb_norm_inj_, 4u, (uint32_t)M, 1, 256, 1, 1,
                       hc_state, prev_blk ? prev_blk : d_dummy_, prev_inj ? prev_inj : d_dummy_,
                       hc.hc_norm, hi ? hc.inject_w : d_dummy_, d_hc_norm_, d_hc_partial_inj_,
                       cfg_.hidden_size, hp, hi, cfg_.rms_norm_eps);
        } else {
            l0_.launch(k_hc_comb_norm_q8_inj_, 4u, (uint32_t)M, 1, 256, 1, 1,
                       hc_state, prev_blk ? prev_blk : d_dummy_, prev_inj ? prev_inj : d_dummy_,
                       hc.hc_norm, hi ? hc.inject_w : d_dummy_, d_hc_norm_, d_hc_norm_i8_, d_hc_norm_sx_,
                       d_hc_partial_inj_, cfg_.hidden_size, hp, hi, cfg_.rms_norm_eps);
        }
        void* ep_bump = ar_in ? d_tp_epoch_ : nullptr;
        if (w8a16) {
            const int n_dn = hc.down_proj.N / 16;
            void* up_cnt = static_cast<uint32_t*>(d_hc_cnt_) + cfg_.hc_lowrank / 16;
            const bool rot = (rot_out != nullptr && rot_signs != nullptr && (cfg_.hidden_size & 127) == 0);
            l0_.launch(k_hc_down_w8a16_dec_sk_, (uint32_t)(4 * n_dn), 1, 1, 256, 1, 1,
                       d_hc_norm_, hc.down_proj.q_pack, hc.down_proj.d_row,
                       d_hc_partial_inj_, d_hc_lr_, hi ? inj_out : d_dummy_,
                       M, hc.down_proj.N, hc.down_proj.K, hi, ep_bump, d_hc_dn_part_, d_hc_cnt_);
            l0_.launch(k_hc_up_w8a16_dec_f_, (uint32_t)(cfg_.hidden_size / 16), 1, 1, 64, 1, 1,
                       d_hc_lr_, hc.up_proj.q_pack, hc.up_proj.d_row,
                       d_hc_norm_, mixed_out, M, cfg_.hidden_size,
                       rot ? rot_signs : nullptr, rot ? rot_out : nullptr, up_cnt);
            return rot ? rot_out : nullptr;
        }
        if (hc_fast_) {
            const int n_dn = hc.down_proj.N / 16;
            void* up_cnt = static_cast<uint32_t*>(d_hc_cnt_) + cfg_.hc_lowrank / 16;
            const bool rot = (rot_out != nullptr && rot_signs != nullptr && (cfg_.hidden_size & 127) == 0);
            l0_.launch(k_hc_down_vnni_dec_sk_, (uint32_t)(4 * n_dn), 1, 1, 256, 1, 1,
                       d_hc_norm_i8_, d_hc_norm_sx_, hc.down_proj.q_pack, hc.down_proj.d_row,
                       d_hc_partial_inj_, d_hc_lr_, hi ? inj_out : d_dummy_,
                       M, hc.down_proj.N, hc.down_proj.K, hi, ep_bump, d_hc_dn_part_, d_hc_cnt_);
            l0_.launch(k_hc_up_vnni_dec_f_, (uint32_t)(cfg_.hidden_size / 16), 1, 1, 64, 1, 1,
                       d_hc_lr_, hc.up_proj.q_pack, hc.up_proj.d_row,
                       d_hc_norm_, mixed_out, M, cfg_.hidden_size,
                       rot ? rot_signs : nullptr, rot ? rot_out : nullptr, up_cnt);
            return rot ? rot_out : nullptr;
        }
        l0_.launch(k_hc_down_vnni_dec_, (uint32_t)(hc.down_proj.N / 16), 1, 1, 256, 1, 1,
                   d_hc_norm_i8_, d_hc_norm_sx_, hc.down_proj.q_pack, hc.down_proj.d_row,
                   d_hc_partial_inj_, d_hc_lr_, hi ? inj_out : d_dummy_,
                   M, hc.down_proj.N, hc.down_proj.K, hi, ep_bump);
        l0_.launch(k_hc_up_vnni_dec_, (uint32_t)(cfg_.hidden_size / 16), 1, 1, 64, 1, 1,
                   d_hc_lr_, hc.up_proj.q_pack, hc.up_proj.d_row,
                   d_hc_norm_, mixed_out, M, cfg_.hidden_size);
        return nullptr;
    }
    if (M <= 8 && hc.down_proj.bits == 16 && hc.up_proj.bits == 16 && cfg_.hc_lowrank == 256) {
        // Ultra-fast 3-kernel Fused HC (eliminates 160 launches/token + d_hc_up_ DRAM traffic!)
        l0_.launch(k_hc_comb_norm_inj_, 4u, (uint32_t)M, 1, 256, 1, 1,
                   hc_state, prev_blk ? prev_blk : d_dummy_, prev_inj ? prev_inj : d_dummy_,
                   hc.hc_norm, hi ? hc.inject_w : d_dummy_, d_hc_norm_, d_hc_partial_inj_,
                   cfg_.hidden_size, hp, hi, cfg_.rms_norm_eps);
        l0_.launch(k_hc_down_silu_inj_, (uint32_t)hc.down_proj.N, 1, 1, 64, 1, 1,
                   d_hc_norm_, hc.down_proj.bf16_w, d_hc_partial_inj_, d_hc_lr_,
                   hi ? inj_out : d_dummy_, M, hc.down_proj.N, hc.down_proj.K, hi);
        l0_.launch(k_hc_up_mix_fused_, (uint32_t)((cfg_.hidden_size + 15) / 16), 1, 1, 64, 1, 1,
                   d_hc_lr_, hc.up_proj.bf16_w, d_hc_norm_, mixed_out, M, cfg_.hidden_size);
        return nullptr;
    }
    if (M > 8 && q4_is_vnni_row_i8(hc.down_proj) && q4_is_vnni_row_i8(hc.up_proj) && cfg_.hc_lowrank == 256) {
        if (use_w8a16_hc_ && k_hc_down_w8a16_pre_ != nullptr && k_hc_up_w8a16_pre_ != nullptr) {
            // Wave 2B: M_sub=512 L2 sub-tiling keeps d_hc_norm_ (8.39 MB) hot in 24 MiB L2 between comb_norm, down & up!
            const int H = cfg_.hidden_size;
            const int m_sub = (M > 1024) ? 1024 : M;
            for (int m_off = 0; m_off < M; m_off += m_sub) {
                const int ms = std::min(m_sub, M - m_off);
                void* hs_s   = static_cast<uint16_t*>(hc_state) + (size_t)m_off * (4 * H);
                void* pb_s   = prev_blk ? (void*)(static_cast<uint16_t*>(prev_blk) + (size_t)m_off * H) : d_dummy_;
                void* pi_s   = prev_inj ? (void*)(static_cast<float*>(prev_inj) + (size_t)m_off * 4) : d_dummy_;
                void* mo_s   = static_cast<uint16_t*>(mixed_out) + (size_t)m_off * H;
                void* io_s   = (hi && inj_out) ? (void*)(static_cast<float*>(inj_out) + (size_t)m_off * 4) : d_dummy_;
                l0_.launch(k_hc_comb_norm_inj_, 4u, (uint32_t)ms, 1, 256, 1, 1,
                           hs_s, pb_s, pi_s, hc.hc_norm, hi ? hc.inject_w : d_dummy_,
                           d_hc_norm_, d_hc_partial_inj_, H, hp, hi, cfg_.rms_norm_eps);
                l0_.launch(k_hc_down_w8a16_pre_, (uint32_t)((hc.down_proj.N + 63) / 64), (uint32_t)((ms + 31) / 32), 1, 128, 1, 1,
                           d_hc_norm_, hc.down_proj.q_pack, hc.down_proj.d_row,
                           d_hc_partial_inj_, d_hc_lr_, io_s,
                           ms, hc.down_proj.N, hc.down_proj.K, hi);
                l0_.launch(k_hc_up_w8a16_pre_, (uint32_t)((H + 63) / 64), (uint32_t)((ms + 63) / 64), 1, 64, 1, 1,
                           d_hc_lr_, hc.up_proj.q_pack, hc.up_proj.d_row,
                           d_hc_norm_, mo_s, ms, H);
            }
            return nullptr;
        }
        // Legacy W8A8 Prefill HC (XE_LEGACY_W8A8_HC=1)
        l0_.launch(k_hc_comb_norm_q8_inj_, 4u, (uint32_t)M, 1, 256, 1, 1,
                   hc_state, prev_blk ? prev_blk : d_dummy_, prev_inj ? prev_inj : d_dummy_,
                   hc.hc_norm, hi ? hc.inject_w : d_dummy_, d_hc_norm_, d_hc_norm_i8_, d_hc_norm_sx_,
                   d_hc_partial_inj_, cfg_.hidden_size, hp, hi, cfg_.rms_norm_eps);
        l0_.launch(k_hc_down_vnni_pre_, (uint32_t)((hc.down_proj.N + 63) / 64), (uint32_t)((M + 63) / 64), 1, 128, 1, 1,
                   d_hc_norm_i8_, d_hc_norm_sx_, hc.down_proj.q_pack, hc.down_proj.d_row,
                   d_hc_partial_inj_, d_hc_lr_, hi ? inj_out : d_dummy_,
                   M, hc.down_proj.N, hc.down_proj.K, hi);
        l0_.launch(k_hc_lr_actq8_, (uint32_t)((M + 7) / 8), 1, 1, 128, 1, 1,
                   d_hc_lr_, d_hc_lr_i8_, d_hc_lr_sx_, M);
        l0_.launch(k_hc_up_vnni_pre_, (uint32_t)((cfg_.hidden_size + 63) / 64), (uint32_t)((M + 31) / 32), 1, 128, 1, 1,
                   d_hc_lr_i8_, d_hc_lr_sx_, hc.up_proj.q_pack, hc.up_proj.d_row,
                   d_hc_norm_, mixed_out, M, cfg_.hidden_size);
        return nullptr;
    }
    l0_.launch(k_hc_comb_norm_, 4u, (uint32_t)M, 1, 256, 1, 1,
               hc_state, prev_blk ? prev_blk : d_dummy_, prev_inj ? prev_inj : d_dummy_,
               hc.hc_norm, d_hc_norm_, cfg_.hidden_size, hp, cfg_.rms_norm_eps);
    launch_linear(hc.down_proj, d_hc_norm_, d_hc_lr_, M);
    l0_.launch(k_hc_silu_inj_, (uint32_t)M, 1, 1, 256, 1, 1,
               d_hc_lr_, d_hc_norm_, hi ? hc.inject_w : d_dummy_, hi ? inj_out : d_dummy_,
               8192, 256, hi);
    launch_linear(hc.up_proj, d_hc_lr_, d_hc_up_, M);
    l0_.launch(k_hc_up_mix_, (uint32_t)((cfg_.hidden_size + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
               d_hc_up_, d_hc_norm_, mixed_out, cfg_.hidden_size);
    return nullptr;
}

void Qwen4Engine::launch_qsa(const Q4LayerWeights& lw, void* x, void* out, int M, int bucket, void* x_prerot) {
    const int num_splits = bucket_splits(bucket);
    const bool use_sparse = (bucket >= 2);
    const int H = cfg_.hidden_size;
    const int Hq = lw.attn_o_proj.K / cfg_.head_dim;
    const int Hkv = (lw.qkv_gate_proj.N - Hq * 512) / 512;
    const int D = cfg_.head_dim;
    const int gqa = Hq / Hkv;
    if (M > max_decode_batch_ && gqa != 8) {
        throw std::runtime_error("Fail-closed: QSA XMX prefill requires Hq/Hkv == 8 (got " + std::to_string(gqa) + ")");
    }
    const float scale = 1.0f / std::sqrt((float)D);

    // 1. QKV+Gate projection + (1+w) QK-norm + partial RoPE + KV store
    launch_linear(lw.qkv_gate_proj, x, d_qkv_gate_, M, x_prerot);
    if (mrope_step_active_) {
        l0_.launch(k_qkv_gate_mrope_, (uint32_t)(Hq + Hkv), (uint32_t)M, 1, 128, 1, 1,
                   d_qkv_gate_, d_positions_, d_mrope_pos_, d_inv_freq_, lw.q_norm, lw.k_norm,
                   d_q_, d_gate_, lw.k_cache, lw.v_cache, Hq, Hkv, cfg_.rms_norm_eps);
    } else {
        l0_.launch(k_qkv_gate_rope_, (uint32_t)(Hq + Hkv), (uint32_t)M, 1, 128, 1, 1,
                   d_qkv_gate_, d_positions_, d_inv_freq_, lw.q_norm, lw.k_norm,
                   d_q_, d_gate_, lw.k_cache, lw.v_cache, Hq, Hkv, cfg_.rms_norm_eps);
    }

    // 2. Always maintain QSA Indexer compressed keys (even when pos < 2051!)
    // Pool first: k_idx_pool_ reads prior-chunk boundary keys from idx_raw_k_ring before k_idx_qk_prep_ overwrites it.
    launch_bf16_linear(x, lw.idx_qk_w, d_idx_qk_, M, 640, H);
    uint32_t pool_wgs = (uint32_t)((M + 3) / 4);
    l0_.launch(k_idx_pool_, pool_wgs, 1, 1, 64, 1, 1,
               d_idx_qk_, lw.idx_raw_k_ring, d_inv_freq_, lw.idx_k_ln, lw.idx_k_pool,
               d_positions_, M, cfg_.rms_norm_eps);
    l0_.launch(k_idx_qk_prep_, 5u, (uint32_t)M, 1, 64, 1, 1,
               d_idx_qk_, d_positions_, d_inv_freq_, lw.idx_q_ln, d_idx_q_, lw.idx_raw_k_ring, M, cfg_.rms_norm_eps);

    // 3. Attention: exact dense shortcut for pos_max < 2051, exact QSA sparse beyond!
    if (!use_sparse) {
        if (M > max_decode_batch_) {
            int sp0 = 0;
            l0_.launch(k_qsa_xmx_pre_v2_, (uint32_t)((M + 7) / 8), (uint32_t)Hkv, 1, 256, 1, 1,
                       d_q_, lw.k_cache, lw.v_cache, d_qsa_union_g_, d_qsa_union_mask_, d_qsa_union_cnt_,
                       d_positions_, d_attn_out_, M, Hq, Hkv, scale, sp0);
        } else {
            l0_.launch(k_attn_dec_s1_, (uint32_t)num_splits, (uint32_t)Hkv, (uint32_t)M,
                       (uint32_t)(gqa * 16), 1, 1,
                       d_q_, lw.k_cache, lw.v_cache, d_positions_,
                       d_mid_o_, d_mid_ml_, d_attn_out_,
                       Hq, Hkv, D, num_splits, 0, 0, scale);
            if (num_splits > 1) {
                l0_.launch(k_attn_dec_s2_, (uint32_t)Hq, (uint32_t)M, 1, 256, 1, 1,
                           d_mid_o_, d_mid_ml_, d_attn_out_, Hq, D, num_splits);
            }
        }
    } else {
        int score_stride = bucket_score_stride(bucket);
        // C4: tile indexer score+topk512 in 128-query tiles -> 16 MiB even at 128K context!
        for (int q0 = 0; q0 < M; q0 += 128) {
            int qm = std::min(128, M - q0);
            void* iq_tile  = static_cast<uint16_t*>(d_idx_q_) + (size_t)q0 * 512;
            void* pos_tile = static_cast<int*>(d_positions_) + q0;
            void* sel_tile = static_cast<int*>(d_idx_sel_) + (size_t)q0 * 512;
            if (M > max_decode_batch_ || score_stride >= 1024) {
                l0_.launch(k_idx_score_xmx_, (uint32_t)((score_stride + 63) / 64), (uint32_t)((qm + 15) / 16), 1, 128, 1, 1,
                           iq_tile, lw.idx_k_pool, pos_tile, d_idx_scores_, qm, score_stride);
            } else {
                l0_.launch(k_idx_score_, (uint32_t)((score_stride + 15) / 16), (uint32_t)qm, 1, 256, 1, 1,
                           iq_tile, lw.idx_k_pool, pos_tile, d_idx_scores_, score_stride);
            }
            l0_.launch(k_idx_topk512_, (uint32_t)qm, 1, 1, 256, 1, 1,
                       d_idx_scores_, pos_tile, sel_tile, score_stride);
        }
        if (M > max_decode_batch_) {
            uint32_t n_tiles = (uint32_t)((M + 7) / 8);
            l0_.launch(k_qsa_tile8_union_, n_tiles, 1, 1, 256, 1, 1,
                       d_idx_sel_, d_positions_, d_qsa_union_g_, d_qsa_union_mask_, d_qsa_union_cnt_, M);
            int sp1 = 1;
            l0_.launch(k_qsa_xmx_pre_v2_, n_tiles, (uint32_t)Hkv, 1, 256, 1, 1,
                       d_q_, lw.k_cache, lw.v_cache, d_qsa_union_g_, d_qsa_union_mask_, d_qsa_union_cnt_,
                       d_positions_, d_attn_out_, M, Hq, Hkv, scale, sp1);
        } else {
            int sp_splits = std::min(num_splits, 32);
            l0_.launch(k_qsa_sparse_s1_, (uint32_t)Hkv, (uint32_t)sp_splits, (uint32_t)M, 128, 1, 1,
                       d_q_, lw.k_cache, lw.v_cache, d_idx_sel_, d_positions_,
                       d_mid_o_, d_mid_ml_, Hq, Hkv, sp_splits, scale);
            l0_.launch(k_attn_dec_s2_, (uint32_t)Hq, (uint32_t)M, 1, 256, 1, 1,
                       d_mid_o_, d_mid_ml_, d_attn_out_, Hq, D, sp_splits);
        }
    }

    // 4. Output sigmoid gate + o_proj (Wave 4 D1-b: producer-side Had128 for XeBit4 M=1..minv_m_max_ / XMX dense M=1..16)
    const bool o_is_i8_had = q4_is_i8_tier(lw.attn_o_proj) && lw.attn_o_proj.had_block == 128;
    const int o_had_m_max = (o_is_i8_had && d_i8_x_rot_ != nullptr) ? max_batch_ : ((use_xmx_dense_ || o_is_i8_had) ? 16 : minv_m_max_);
    if (M >= 1 && M <= o_had_m_max && (o_is_i8_had || ((!use_dpas_m1_ || use_xmx_dense_) && lw.attn_o_proj.bits == 4)) &&
        ((Hq * D) & 127) == 0 && (Hq * D) == lw.attn_o_proj.K && std::getenv("XE_NO_D1B") == nullptr) {
        void* osigns = lw.attn_o_proj.signs ? lw.attn_o_proj.signs : signs_by_k_.at(lw.attn_o_proj.K);
        void* orot_dst = (M <= 16) ? d_dense_x_rot_ : d_i8_x_rot_;
        l0_.launch(k_attn_gate_had_, (uint32_t)((Hq * D) / 128), (uint32_t)M, 1, 16, 1, 1,
                   d_attn_out_, d_gate_, osigns, orot_dst, Hq * D);
        launch_linear(lw.attn_o_proj, d_attn_out_, out, M, orot_dst);
    } else {
        l0_.launch(k_attn_gate_mul_, (uint32_t)((Hq * D + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
                   d_attn_out_, d_gate_, Hq * D);
        launch_linear(lw.attn_o_proj, d_attn_out_, out, M);
    }
}

void Qwen4Engine::launch_moe(const Q4LayerWeights& lw, void* x, void* out, int M, bool x_rot_ready) {
    const int H = cfg_.hidden_size;
    const int I = lw.sh_down.K;
    const int P = M * cfg_.top_k;

    // 1. Wave 3B + W2: Fused 257-row Router + (when grouped MoE runs) Fused Top-8 + Group-M8 (-40 launches/step!)
    launch_bf16_linear(x, lw.router_w, d_router_logits_, M, cfg_.num_experts + 1, H);
    const bool fold_sh_cand = (std::getenv("XE_NO_MOE_SH_FOLD") == nullptr && M <= max_decode_batch_ && lw.exp_gate_up.bits == 4 && lw.exp_down.bits == 4 &&
        lw.sh_gate_up.bits == 4 && lw.sh_down.bits == 4 &&
        lw.sh_gate_up.K == lw.exp_gate_up.K && lw.sh_gate_up.N == lw.exp_gate_up.N &&
        lw.sh_down.K == lw.exp_down.K && lw.sh_down.N == lw.exp_down.N &&
        (lw.sh_gate_up.signs ? lw.sh_gate_up.signs : signs_by_k_.at(lw.sh_gate_up.K)) ==
        (lw.exp_gate_up.signs ? lw.exp_gate_up.signs : signs_by_k_.at(lw.exp_gate_up.K)) &&
        (lw.sh_down.signs ? lw.sh_down.signs : signs_by_k_.at(lw.sh_down.K)) ==
        (lw.exp_down.signs ? lw.exp_down.signs : signs_by_k_.at(lw.exp_down.K)));
    const bool routed_grp_x4 = (!fold_sh_cand && moe_grp_verify_ && cfg_.top_k == 8 && M >= 2 && M <= 8 &&
                                lw.exp_gate_up.bits == 4 && lw.exp_gate_up.K == H && lw.exp_gate_up.N == 2 * I);
    const bool will_group = (cfg_.top_k == 8) && (
        (fold_sh_cand && ((moe_bf16_xmx_ > 0 && M >= (moe_bf16_xmx_ >= 2 ? 1 : 2) && M <= 8) ||
                          (moe_grp_verify_ && M >= 2 && M <= 8))) ||
        routed_grp_x4
    );
    if (will_group) {
        l0_.launch(k_router_group_m8_, 1u, 1u, 1u, 128u, 1u, 1u,
                   d_router_logits_, d_topk_ids_, d_topk_w_, d_sh_gate_, d_moe_grp_, M, cfg_.num_experts);
    } else {
        l0_.launch(k_router_from_lg_, (uint32_t)M, 1, 1, 16, 1, 1,
                   d_router_logits_, x, lw.sh_gate_w, d_topk_ids_, d_topk_w_, d_sh_gate_, H);
    }

    const auto& eg = lw.exp_gate_up;
    const auto& ed = lw.exp_down;
    // W8A16 INT8 routed experts (int8_g128). The kernels index 8 expert slots per token.
    const bool eg_i8 = q4_is_i8_tier(eg);
    const bool ed_i8 = q4_is_i8_tier(ed);
    if ((eg_i8 || ed_i8) && cfg_.top_k != 8) {
        throw std::runtime_error("Fail-closed: INT8 tier routed experts need top_k == 8 (got " +
                                 std::to_string(cfg_.top_k) + ")");
    }
    void* eg_signs = eg.signs ? eg.signs : signs_by_k_.at(eg.K);
    void* sh_signs = lw.sh_gate_up.signs ? lw.sh_gate_up.signs : signs_by_k_.at(lw.sh_gate_up.K);

    // Wave 4 D1-a: Fold shared expert into routed MoE decode kernels (-160 launches/step!)
    void* ed_signs = ed.signs ? ed.signs : signs_by_k_.at(ed.K);
    void* sd_signs = lw.sh_down.signs ? lw.sh_down.signs : signs_by_k_.at(lw.sh_down.K);
    static const bool enable_sh_fold = (std::getenv("XE_NO_MOE_SH_FOLD") == nullptr);
    if (enable_sh_fold && M <= max_decode_batch_ &&
        eg.bits == 4 && ed.bits == 4 && lw.sh_gate_up.bits == 4 && lw.sh_down.bits == 4 &&
        lw.sh_gate_up.K == eg.K && lw.sh_gate_up.N == 2 * I &&
        lw.sh_down.K == ed.K && lw.sh_down.N == ed.N &&
        sh_signs == eg_signs && sd_signs == ed_signs) {
        const int R = P + M;
        const bool use_bf16_xmx =
            (moe_bf16_xmx_ == 2 && M >= 1 && M <= 8) ||
            (moe_bf16_xmx_ == 1 && M >= 2 && M <= 8);
        if (use_bf16_xmx && cfg_.top_k == 8 && (eg.K & 127) == 0 && (ed.K & 127) == 0) {
            if (!will_group) l0_.launch(k_moe_group_m8_, 1, 1, 1, 64, 1, 1, d_topk_ids_, d_moe_grp_, P, eg.E);
            l0_.launch(k_fwht128_bf16_, (uint32_t)(eg.K / 128), (uint32_t)M, 1, 16, 1, 1,
                       x, eg_signs, d_moe_x_rot_, eg.K);
            l0_.launch(k_moe_x4_gu_bf16_xmx_grp_, (uint32_t)((I + 15) / 16), (uint32_t)(P + 1), 1, 128, 1, 1,
                       d_moe_x_rot_, eg.q_pack, eg.u_pack, eg.d_row, eg.bias_corr,
                       lw.sh_gate_up.q_pack, lw.sh_gate_up.u_pack, lw.sh_gate_up.d_row, lw.sh_gate_up.bias_corr,
                       d_moe_grp_, d_exp_act_, I, eg.K, M);
            l0_.launch(k_fwht128_bf16_, (uint32_t)(ed.K / 128), (uint32_t)R, 1, 16, 1, 1,
                       d_exp_act_, ed_signs, d_moe_act_rot_, ed.K);
            l0_.launch(k_moe_x4_dn_bf16_xmx_grp_, (uint32_t)((ed.N + 15) / 16), 1, 1, 256, 1, 1,
                       d_moe_act_rot_, ed.q_pack, ed.u_pack, ed.d_row, ed.bias_corr,
                       lw.sh_down.q_pack, lw.sh_down.u_pack, lw.sh_down.d_row, lw.sh_down.bias_corr,
                       d_moe_grp_, d_topk_w_, d_sh_gate_, out, ed.N, ed.K, M);
            return;
        }
        // Any M = 2..8 step (verify, MTP, short prefill tails): one weight pass per unique routed
        // expert, with the same per-row FP32 chains as _sh.
        if (moe_grp_verify_ && M >= 2 && M <= 8 && cfg_.top_k == 8) {
            if (!will_group) l0_.launch(k_moe_group_m8_, 1, 1, 1, 64, 1, 1, d_topk_ids_, d_moe_grp_, P, eg.E);
            if (!x_rot_ready) l0_.launch(k_fwht128_bf16_, (uint32_t)(eg.K / 128), (uint32_t)M, 1, 16, 1, 1,
                                         x, eg_signs, d_moe_x_rot_, eg.K);
            l0_.launch(k_moe_x4_gu_grp_, (uint32_t)((I + 15) / 16), (uint32_t)(P + 1), 1, 128, 1, 1,
                       d_moe_x_rot_, eg.q_pack, eg.u_pack, eg.d_row, eg.bias_corr,
                       lw.sh_gate_up.q_pack, lw.sh_gate_up.u_pack, lw.sh_gate_up.d_row, lw.sh_gate_up.bias_corr,
                       d_moe_grp_, d_exp_act_, I, eg.K, M);
            l0_.launch(k_fwht128_bf16_, (uint32_t)(ed.K / 128), (uint32_t)R, 1, 16, 1, 1,
                       d_exp_act_, ed_signs, d_moe_act_rot_, ed.K);
            l0_.launch(k_moe_x4_dn_grp_, (uint32_t)((ed.N + 15) / 16), 1, 1, 256, 1, 1,
                       d_moe_act_rot_, ed.q_pack, ed.u_pack, ed.d_row, ed.bias_corr,
                       lw.sh_down.q_pack, lw.sh_down.u_pack, lw.sh_down.d_row, lw.sh_down.bias_corr,
                       d_moe_grp_, d_topk_w_, d_sh_gate_, out, ed.N, ed.K, M);
            return;
        }
        if (!x_rot_ready) l0_.launch(k_fwht128_bf16_, (uint32_t)(eg.K / 128), (uint32_t)M, 1, 16, 1, 1,
                                     x, eg_signs, d_moe_x_rot_, eg.K);
        l0_.launch(k_moe_x4_gu_sh_, (uint32_t)((I + 15) / 16), (uint32_t)R, 1, 64, 1, 1,
                   d_moe_x_rot_, eg.q_pack, eg.u_pack, eg.d_row, eg.bias_corr,
                   lw.sh_gate_up.q_pack, lw.sh_gate_up.u_pack, lw.sh_gate_up.d_row, lw.sh_gate_up.bias_corr,
                   d_topk_ids_, d_exp_act_, I, eg.K, eg.E, cfg_.top_k, P);
        l0_.launch(k_fwht128_bf16_, (uint32_t)(ed.K / 128), (uint32_t)R, 1, 16, 1, 1,
                   d_exp_act_, ed_signs, d_moe_act_rot_, ed.K);
        l0_.launch(k_moe_x4_dn_sh_, (uint32_t)((ed.N + 15) / 16), (uint32_t)M, 1, 128, 1, 1,
                   d_moe_act_rot_, ed.q_pack, ed.u_pack, ed.d_row, ed.bias_corr,
                   lw.sh_down.q_pack, lw.sh_down.u_pack, lw.sh_down.d_row, lw.sh_down.bias_corr,
                   d_topk_ids_, d_topk_w_, d_sh_gate_, out, ed.N, ed.K, ed.E, P);
        return;
    }

    // 2. Shared expert (Wave 3B: pre-rotate X ONCE for BOTH sh_gate_up AND routed MoE when M <= max_decode_batch_!)
    //    An int8_had128 shared expert reuses that rotation (same signs, same K); int8_g128 never takes one.
    void* shared_x_rot = nullptr;
    if (M <= max_decode_batch_ && (eg.bits == 4 || eg.bits == 3)) {
        if (!x_rot_ready) l0_.launch(k_fwht128_bf16_, (uint32_t)(eg.K / 128), (uint32_t)M, 1, 16, 1, 1,
                                     x, eg_signs, d_moe_x_rot_, eg.K);
        if (sh_signs == eg_signs && lw.sh_gate_up.K == eg.K) shared_x_rot = d_moe_x_rot_;
    }
    launch_linear(lw.sh_gate_up, x, d_sh_gu_, M, shared_x_rot);
    if (q4_is_i8_tier(lw.sh_down) && lw.sh_down.had_block == 128 && (I & 127) == 0 && k_i8_silu_had_) {
        void* shd_signs = lw.sh_down.signs ? lw.sh_down.signs : signs_by_k_.at(lw.sh_down.K);
        l0_.launch(k_i8_silu_had_, (uint32_t)(I / 128), (uint32_t)M, 1, 16, 1, 1, d_sh_gu_, shd_signs, d_sh_act_, I);
        launch_linear(lw.sh_down, d_sh_act_, d_sh_out_, M, d_sh_act_);
    } else {
        l0_.launch(k_silu_mul_, (uint32_t)((I + 255) / 256), (uint32_t)M, 1, 256, 1, 1, d_sh_gu_, d_sh_act_, I);
        launch_linear(lw.sh_down, d_sh_act_, d_sh_out_, M);
    }

    // W8A16 INT8 routed experts (int8_g128): BF16 activations in, no actq8 pass, no shared-expert fold.
    // XeBit5.5 / 6.2 pair an XeBit4 gate_up with an int8_g128 down_proj, XeBit8.3 is int8_g128 throughout.
    // Wave 2A: Grouped routed XeBit4 verify for INT8-shared tiers (XeBit4.9 & XeBit6.1 gate_up; +10-12% DFlash!)
    if (routed_grp_x4 && !eg_i8) {
        l0_.launch(k_moe_x4_gu_grp_, (uint32_t)((I + 15) / 16), (uint32_t)P, 1, 128, 1, 1,
                   d_moe_x_rot_, eg.q_pack, eg.u_pack, eg.d_row, eg.bias_corr,
                   d_dummy_, d_dummy_, d_dummy_, nullptr,
                   d_moe_grp_, d_exp_act_, I, eg.K, M);
        if (!ed_i8 && ed.bits == 4) {
            l0_.launch(k_fwht128_bf16_, (uint32_t)(ed.K / 128), (uint32_t)P, 1, 16, 1, 1,
                       d_exp_act_, ed_signs, d_moe_act_rot_, ed.K);
            l0_.launch(k_moe_x4_dn_grp_routed_, (uint32_t)((ed.N + 15) / 16), 1, 1, 256, 1, 1,
                       d_moe_act_rot_, ed.q_pack, ed.u_pack, ed.d_row, ed.bias_corr,
                       d_sh_out_, d_moe_grp_, d_topk_w_, d_sh_gate_, out, ed.N, ed.K, M);
            return;
        }
        if (ed_i8) {
            l0_.launch(k_i8_moe_dec_, (uint32_t)((ed.N + 15) / 16), (uint32_t)M, 1, 128, 1, 1,
                       d_exp_act_, ed.q_pack, ed.d_row, d_topk_ids_, d_topk_w_, d_sh_out_, d_sh_gate_, out,
                       M, ed.N, ed.K, ed.E, cfg_.top_k, 1);
            return;
        }
    }

    if (M <= max_decode_batch_ && (eg_i8 || ed_i8)) {
        if (eg_i8) {
            l0_.launch(k_i8_moe_dec_, (uint32_t)((I + 15) / 16), (uint32_t)P, 1, 64, 1, 1,
                       x, eg.q_pack, eg.d_row, d_topk_ids_, d_dummy_, d_dummy_, d_dummy_, d_exp_act_,
                       M, eg.N, eg.K, eg.E, cfg_.top_k, 0);
        } else {
            // d_moe_x_rot_ was already FWHT-128 rotated once above for the shared expert; reuse it!
            ze_kernel_handle_t kg = (eg.bits == 3) ? k_moe_x3_gu_prerot_ : k_moe_x4_gu_prerot_;
            l0_.launch(kg, (uint32_t)((I + 15) / 16), (uint32_t)P, 1, 64, 1, 1,
                       d_moe_x_rot_, eg.q_pack, eg.u_pack, eg.d_row, eg.bias_corr,
                       d_topk_ids_, d_exp_act_, I, eg.K, eg.E, cfg_.top_k);
        }
        if (ed_i8) {
            // down + weighted reduce + gated shared add: this launch writes `out` itself.
            l0_.launch(k_i8_moe_dec_, (uint32_t)((ed.N + 15) / 16), (uint32_t)M, 1, 128, 1, 1,
                       d_exp_act_, ed.q_pack, ed.d_row, d_topk_ids_, d_topk_w_, d_sh_out_, d_sh_gate_, out,
                       M, ed.N, ed.K, ed.E, cfg_.top_k, 1);
            return;
        }
        ze_kernel_handle_t kd = (ed.bits == 3) ? k_moe_x3_pair_ : k_moe_x4_pair_;
        int div1 = 1;
        l0_.launch(kd, (uint32_t)((ed.N + 31) / 32), (uint32_t)P, 1, 128, 1, 1,
                   d_exp_act_, ed_signs, ed.q_pack, ed.u_pack, ed.d_row, ed.bias_corr,
                   d_topk_ids_, d_exp_out_, ed.N, ed.K, ed.E, div1);
    } else if (M <= max_decode_batch_ && (eg.bits == 4 || eg.bits == 3) && (ed.bits == 4 || ed.bits == 3)) {
        ze_kernel_handle_t kg = (eg.bits == 3) ? k_moe_x3_gu_prerot_ : k_moe_x4_gu_prerot_;
        l0_.launch(kg, (uint32_t)((I + 15) / 16), (uint32_t)P, 1, 64, 1, 1,
                   d_moe_x_rot_, eg.q_pack, eg.u_pack, eg.d_row, eg.bias_corr,
                   d_topk_ids_, d_exp_act_, I, eg.K, eg.E, cfg_.top_k);
        l0_.launch(k_fwht128_bf16_, (uint32_t)(ed.K / 128), (uint32_t)P, 1, 16, 1, 1,
                   d_exp_act_, (ed.signs ? ed.signs : signs_by_k_.at(ed.K)), d_moe_act_rot_, ed.K);
        ze_kernel_handle_t kd = (ed.bits == 3) ? k_moe_x3_dn_red_ : k_moe_x4_dn_red_;
        l0_.launch(kd, (uint32_t)((ed.N + 15) / 16), (uint32_t)M, 1, 128, 1, 1,
                   d_moe_act_rot_, ed.q_pack, ed.u_pack, ed.d_row, ed.bias_corr,
                   d_topk_ids_, d_topk_w_, d_sh_out_, d_sh_gate_, out, ed.N, ed.K, ed.E);
        return;
    } else if (M <= max_decode_batch_) {
        // XeBit3 / mixed-precision decode path
        ze_kernel_handle_t kg = (eg.bits == 3) ? k_moe_x3_gu_silu_ : k_moe_x4_gu_silu_;
        l0_.launch(kg, (uint32_t)((I + 15) / 16), (uint32_t)P, 1, 128, 1, 1,
                   x, (eg.signs ? eg.signs : signs_by_k_.at(eg.K)), eg.q_pack, eg.u_pack, eg.d_row, eg.bias_corr,
                   d_topk_ids_, d_exp_act_, I, eg.K, eg.E, cfg_.top_k);
        ze_kernel_handle_t kd = (ed.bits == 3) ? k_moe_x3_pair_ : k_moe_x4_pair_;
        int div1 = 1;
        l0_.launch(kd, (uint32_t)((ed.N + 31) / 32), (uint32_t)P, 1, 128, 1, 1,
                   d_exp_act_, (ed.signs ? ed.signs : signs_by_k_.at(ed.K)), ed.q_pack, ed.u_pack, ed.d_row, ed.bias_corr,
                   d_topk_ids_, d_exp_out_, ed.N, ed.K, ed.E, div1);
    } else {
        // Wave 2B Prefill: Fused 4-in-1 SLM bucketing + Expert-Stationary Tile128 (W4A8 & Zero-A_slm INT8)!
        int E = cfg_.num_experts;
        int B = E + 1;
        const bool use_t128 = (M >= 256 && eg.bits != 3 && ed.bits != 3 &&
                               k_moe_w4a8_tile128_ != nullptr && (!eg_i8 && !ed_i8 ? true : (k_i8_moe_pre_t128_ != nullptr)));
        int tile_sz = use_t128 ? 128 : 64;
        int max_tiles = P / tile_sz + B;
        if (B <= 512 && k_moe_bucket_slm_ != nullptr) {
            l0_.launch(k_moe_bucket_slm_, 1u, 1u, 1u, 256u, 1u, 1u,
                       d_topk_ids_, d_moe_tiles_, d_moe_ntiles_, d_moe_perm_, E, P, tile_sz);
        } else {
            l0_.launch(k_moe_bzero_,    (uint32_t)((B + 15) / 16), 1, 1, 16, 1, 1, d_moe_counts_, B);
            l0_.launch(k_moe_bcount_,   (uint32_t)((P + 15) / 16), 1, 1, 16, 1, 1, d_topk_ids_, d_moe_counts_, E, P);
            l0_.launch(k_moe_bscan32_,  1, 1, 1, 256, 1, 1, d_moe_counts_, d_moe_tiles_, d_moe_ntiles_, B, tile_sz);
            l0_.launch(k_moe_bscatter_, (uint32_t)((P + 15) / 16), 1, 1, 16, 1, 1, d_topk_ids_, d_moe_counts_, d_moe_perm_, E, P);
        }

        // Contiguous sorted intermediate [P, 2*I] -> [P, I] eliminates 16x redundant Perm gathers on INT8 down_proj!
        const bool sorted_inter = (I == 512 || I == 256 || I == 128) && (use_t128 || (!eg_i8 && !ed_i8));
        void* gu_perm = sorted_inter ? nullptr : d_moe_perm_;

        if (eg_i8) {
            if (use_t128 && sorted_inter && eg.K <= H) {
                // Reuse d_exp_out_ ([P, H] BF16, free during gate_up!) as sorted BF16 input -> zero extra VRAM!
                l0_.launch(k_moe_gather_bf16_, (uint32_t)P, 1, 1, 128, 1, 1,
                           x, d_moe_perm_, d_exp_out_, eg.K, cfg_.top_k);
                l0_.launch(k_i8_moe_pre_t128_, (uint32_t)(max_tiles * ((eg.N + 127) / 128)), 1, 1, 128, 1, 1,
                           d_exp_out_, eg.q_pack, eg.d_row, gu_perm, d_moe_tiles_, d_moe_ntiles_, d_exp_gu_,
                           P, eg.N, eg.K, eg.E);
            } else {
                l0_.launch(k_i8_moe_pre_, (uint32_t)(max_tiles * ((eg.N + 127) / 128)), 1, 1, 128, 1, 1,
                           x, eg.q_pack, eg.d_row, d_moe_perm_, d_moe_tiles_, d_moe_ntiles_, d_exp_gu_,
                           eg.N, eg.K, eg.E, 3);
            }
        } else {
            l0_.launch(k_fwht128_actq_, (uint32_t)M, 1, 1, 256, 1, 1, x, (eg.signs ? eg.signs : signs_by_k_.at(eg.K)), d_xi8_, d_sx_, eg.K);
            l0_.launch(k_moe_gather_i8_, (uint32_t)P, 1, 1, 128, 1, 1,
                       d_xi8_, d_sx_, d_moe_perm_, d_moe_xi8_, d_moe_sx_, eg.K, cfg_.top_k);
            ze_kernel_handle_t kmg = (eg.bits == 3) ? k_moe_w3a8_tile64_ : (use_t128 ? k_moe_w4a8_tile128_ : k_moe_w4a8_tile64_);
            l0_.launch(kmg, (uint32_t)(max_tiles * ((eg.N + 127) / 128)), 1, 1, 128, 1, 1,
                       d_moe_xi8_, d_moe_sx_, eg.q_pack, eg.u_pack, eg.d_row, eg.bias_corr,
                       gu_perm, d_moe_tiles_, d_moe_ntiles_, d_exp_gu_, P, eg.N, eg.K, eg.E);
        }

        const bool fused_silu_q8 = sorted_inter && !ed_i8;
        if (fused_silu_q8) {
            l0_.launch(k_moe_silu_actq8_, (uint32_t)P, 1, 1, (uint32_t)(I / 8), 1, 1,
                       d_exp_gu_, (ed.signs ? ed.signs : signs_by_k_.at(ed.K)), gu_perm, d_moe_xi8_, d_moe_sx_, I);
        } else {
            if ((I & 7) == 0 && k_silu_mul_vec_ != nullptr) {
                uint32_t lsz = (uint32_t)std::min(256, std::max(16, (I / 8 + 15) & ~15));
                l0_.launch(k_silu_mul_vec_, (uint32_t)P, 1, 1, lsz, 1, 1, d_exp_gu_, d_exp_act_, I);
            } else {
                l0_.launch(k_silu_mul_, (uint32_t)((I + 255) / 256), (uint32_t)P, 1, 256, 1, 1, d_exp_gu_, d_exp_act_, I);
            }
            if (!ed_i8) {
                int div1 = 1;
                l0_.launch(k_moe_actq8_, (uint32_t)P, 1, 1, 128, 1, 1,
                           d_exp_act_, (ed.signs ? ed.signs : signs_by_k_.at(ed.K)), d_moe_perm_, d_moe_xi8_, d_moe_sx_, ed.K, div1);
            }
        }
        if (ed_i8) {
            if (use_t128 && sorted_inter) {
                l0_.launch(k_i8_moe_pre_t128_, (uint32_t)(max_tiles * ((ed.N + 127) / 128)), 1, 1, 128, 1, 1,
                           d_exp_act_, ed.q_pack, ed.d_row, d_moe_perm_, d_moe_tiles_, d_moe_ntiles_, d_exp_out_,
                           P, ed.N, ed.K, ed.E);
            } else {
                l0_.launch(k_i8_moe_pre_, (uint32_t)(max_tiles * ((ed.N + 127) / 128)), 1, 1, 128, 1, 1,
                           d_exp_act_, ed.q_pack, ed.d_row, d_moe_perm_, d_moe_tiles_, d_moe_ntiles_, d_exp_out_,
                           ed.N, ed.K, ed.E, 0);
            }
        } else {
            ze_kernel_handle_t kmd = (ed.bits == 3) ? k_moe_w3a8_tile64_ : (use_t128 ? k_moe_w4a8_tile128_ : k_moe_w4a8_tile64_);
            l0_.launch(kmd, (uint32_t)(max_tiles * ((ed.N + 127) / 128)), 1, 1, 128, 1, 1,
                       d_moe_xi8_, d_moe_sx_, ed.q_pack, ed.u_pack, ed.d_row, ed.bias_corr,
                       d_moe_perm_, d_moe_tiles_, d_moe_ntiles_, d_exp_out_, P, ed.N, ed.K, ed.E);
        }
    }

    // 4. Weighted reduce + gated shared add
    l0_.launch(k_moe_red_sh_, (uint32_t)((H + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
               d_exp_out_, d_topk_w_, d_sh_out_, d_sh_gate_, out, H);
}

void Qwen4Engine::enqueue_lm_head(void* h_final, int M, bool use_shadow_draft, bool compute_topk) {
    int eff_V = (use_shadow_draft && has_shadow_lm_head_ && M == 1) ? lm_head_draft_.N : vocab_local_;
    if (tp_size_ > 1 && !use_shadow_draft) compute_topk = true;
    if (use_shadow_draft && has_shadow_lm_head_ && M == 1) {
        eff_V = lm_head_draft_.N; // Slim 65,536 (or full 248,320) lossless XeBit4 shadow draft head!
        launch_linear(lm_head_draft_, h_final, d_draft_logits_bf16_, 1);
        l0_.launch(k_bf16_to_f32_, (uint32_t)((eff_V + 255) / 256), 1, 1, 256, 1, 1,
                   d_draft_logits_bf16_, d_logits_, eff_V);
        l0_.launch(k_argmax_s1_, (uint32_t)num_lm_wg_, 1u, 1, 256, 1, 1,
                   d_logits_, d_wg_max_val_, d_wg_max_idx_, eff_V, num_lm_wg_);
        l0_.launch(k_argmax_s2_, 1u, 1, 1, 256, 1, 1,
                   d_wg_max_val_, d_wg_max_idx_, d_out_tok_, num_lm_wg_);
    } else if (M <= 8 && use_int8_lmh_) {
        uint32_t nwg = (uint32_t)((eff_V + 127) / 128);
        if (k_i8_lmh_row_ && std::getenv("XE_LEGACY_W8A8_LMH") == nullptr) {
            l0_.launch(k_i8_lmh_row_, nwg, 1, 1, 128, 1, 1,
                       h_final, lm_head_i8_w_, lm_head_i8_sc_, d_logits_, d_wg_max_val_, d_wg_max_idx_,
                       M, eff_V, cfg_.hidden_size);
        } else {
            l0_.launch(k_lm_head_actq8_, (uint32_t)M, 1, 1, 256, 1, 1,
                       h_final, d_lm_xi8_, d_lm_sx_, cfg_.hidden_size);
            l0_.launch(k_lm_head_i8_vnni_, nwg, 1, 1, 128, 1, 1,
                       d_lm_xi8_, d_lm_sx_, lm_head_i8_w_, lm_head_i8_sc_, d_logits_, d_wg_max_val_, d_wg_max_idx_,
                       M, eff_V, cfg_.hidden_size);
        }
        l0_.launch(k_argmax_s2_, (uint32_t)M, 1, 1, 256, 1, 1,
                   d_wg_max_val_, d_wg_max_idx_, d_out_tok_, (int)nwg);
    } else if (M <= 8) {
        float softcap = 0.0f;
        uint32_t nwg = (uint32_t)((eff_V + 7) / 8);
        l0_.launch(k_lm_head_gemv_, nwg, 1, 1, 128, 1, 1,
                   h_final, lm_head_bf16_, d_logits_, d_wg_max_val_, d_wg_max_idx_,
                   M, eff_V, cfg_.hidden_size, softcap);
        l0_.launch(k_argmax_s2_, (uint32_t)M, 1, 1, 256, 1, 1,
                   d_wg_max_val_, d_wg_max_idx_, d_out_tok_, (int)nwg);
    } else {
        float softcap = 0.0f;
        uint32_t gx = (uint32_t)((eff_V + 127) / 128);
        uint32_t gy = (uint32_t)((M + 15) / 16);
        l0_.launch(k_lm_head_xmx_, gx, gy, 1, 64, 1, 1,
                   h_final, lm_head_bf16_, d_logits_, M, eff_V, cfg_.hidden_size, softcap);
        l0_.launch(k_argmax_s1_, (uint32_t)num_lm_wg_, (uint32_t)M, 1, 256, 1, 1,
                   d_logits_, d_wg_max_val_, d_wg_max_idx_, eff_V, num_lm_wg_);
        l0_.launch(k_argmax_s2_, (uint32_t)M, 1, 1, 256, 1, 1,
                   d_wg_max_val_, d_wg_max_idx_, d_out_tok_, num_lm_wg_);
    }
    if (compute_topk) {
        // qwen4_topk64_s1 lists 2048-logit chunks; d_topk_part_* hold 128 chunk lists per row.
        const int n_chunks = (eff_V + 2047) / 2048;
        if (n_chunks > 128) {
            throw std::runtime_error("Fail-closed: qwen4_topk64 covers 128 x 2048 logits, eff_V=" + std::to_string(eff_V));
        }
        if (topk_fast_) {
            l0_.launch(k_topk64_s1_fast_, (uint32_t)((n_chunks + 3) / 4), (uint32_t)M, 1, 64, 1, 1,
                       d_logits_, d_topk_part_val_, d_topk_part_idx_, d_topk_wit_val_, d_topk_wit_idx_, eff_V, n_chunks);
            l0_.launch(k_topk64_s2_fast_, 1u, (uint32_t)M, 1, 256, 1, 1,
                       d_topk_part_val_, d_topk_part_idx_, d_topk_wit_val_, d_topk_wit_idx_, d_logits_,
                       d_topk_val_, d_topk_idx_, eff_V, n_chunks, 64);
        } else {
            l0_.launch(k_topk64_s1_, (uint32_t)((n_chunks + 3) / 4), (uint32_t)M, 1, 64, 1, 1,
                       d_logits_, d_topk_part_val_, d_topk_part_idx_, eff_V, n_chunks);
            l0_.launch(k_topk64_s2_, 1u, (uint32_t)M, 1, 256, 1, 1,
                       d_topk_part_val_, d_topk_part_idx_, d_topk_val_, d_topk_idx_, n_chunks, 64);
        }
        l0_.d2h(h_topk_val_, d_topk_val_, (size_t)M * 64 * sizeof(float));
        l0_.d2h(h_topk_idx_, d_topk_idx_, (size_t)M * 64 * sizeof(int));
    }
}

void Qwen4Engine::attach_loop_adapter(const std::string& kernel_dir, const std::string& loop_dir, int loop_depth) {
    if (loop_depth <= 1) return;
    if (!slots_.empty()) {
        throw std::runtime_error("attach_loop_adapter must be called before init_slot_pool");
    }
    if (cfg_.num_layers != 40 || cfg_.hidden_size != 2048 || cfg_.hc_count != 4 ||
        cfg_.ple_layer_idx < 0 || cfg_.ple_layer_idx >= 12) {
        throw std::runtime_error("LoopAdapter: incompatible base Qwen4 geometry");
    }
    for (int l = 12; l < 28; ++l) {
        bool expect_qsa = (l == 15 || l == 19 || l == 23 || l == 27);
        if (layers_[l].is_linear == expect_qsa) {
            throw std::runtime_error("LoopAdapter: base core layer type mismatch at layer " + std::to_string(l));
        }
    }

    bool zero_gates = (std::getenv("XE_LOOP_ZERO_GATES") != nullptr &&
                       std::string(std::getenv("XE_LOOP_ZERO_GATES")) == "1");
    Q4LoopHostBundle host = load_qwen4_loop_bundle_host(loop_dir, loop_depth, zero_gates);

    const size_t kv_per_qsa_local = (size_t)max_seq_ * qsa_hkv_local_ * cfg_.head_dim * 2;
    const size_t kpool_bytes      = (size_t)((max_seq_ + 3) / 4) * 128 * 2;
    const size_t gdn_c_qkv        = (size_t)(2 * gdn_hk_local_ + gdn_hv_local_) * 128;
    const size_t M_scratch        = (size_t)max_batch_;
    size_t weight_bytes = host.entry_a_t.size() * 2 + host.entry_b_t.size() * 2 +
                          host.norm_a.size() * 4 + host.norm_s.size() * 4;
    for (int mi = 0; mi < 4; ++mi) {
        weight_bytes += host.mixers[mi].mix_a_t.size() * 2 + host.mixers[mi].mix_b_t.size() * 2 +
                        host.mixers[mi].norm.size() * 4;
    }
    for (int pi = 0; pi < loop_depth - 1; ++pi) {
        const auto& hg = host.extra_passes[(size_t)pi];
        weight_bytes += hg.gs_tanh.size() * 4 + hg.gm_tanh.size() * 4;
        for (int mi = 0; mi < 4; ++mi) {
            weight_bytes += hg.gamma_tanh[mi].size() * 4 + hg.one_plus_dkappa[mi].size() * 4;
        }
    }
    const size_t gdn_state_bytes = (size_t)gdn_hv_local_ * 128 * 128 * 4 + 16ULL * gdn_c_qkv * 2 +
                                   (size_t)max_decode_batch_ * gdn_c_qkv * 2 +
                                   (size_t)max_decode_batch_ * (2 * gdn_hv_local_) * 2;
    const size_t qsa_state_bytes = 2ULL * kv_per_qsa_local + 64ULL * 128 * 2 + kpool_bytes;
    const size_t extra_state_bytes = (size_t)(loop_depth - 1) * (12ULL * gdn_state_bytes + 4ULL * qsa_state_bytes);
    const size_t scratch_bytes = M_scratch * (8192ULL * 2 * 2 + 16384ULL * 4 + 128ULL * 4 + 8192ULL * 4 + 2ULL * 4 * 4);
    const size_t loop_vram_need = weight_bytes + extra_state_bytes + scratch_bytes;
    l0_.check_vram_budget(loop_vram_need, "--loop extra passes (lower --max-seq, or use --loop-depth 2)");
    const size_t vram_before_loop = l0_.alloc_device_bytes_;

    mod_loop_ = l0_.load_module(kernel_dir, "qwen4_loop", "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
    k_loop_entry_prep_ = l0_.get_kernel(mod_loop_, "qwen4_loop_entry_prep");
    k_loop_mixer_prep_ = l0_.get_kernel(mod_loop_, "qwen4_loop_mixer_prep");
    k_loop_lr_down_    = l0_.get_kernel(mod_loop_, "qwen4_loop_lr_down");
    k_loop_lr_up_      = l0_.get_kernel(mod_loop_, "qwen4_loop_lr_up");
    k_loop_entry_fin_  = l0_.get_kernel(mod_loop_, "qwen4_loop_entry_finalize");
    k_loop_mixer_fin_  = l0_.get_kernel(mod_loop_, "qwen4_loop_mixer_finalize");

    auto upload_raw = [&](const void* src, size_t nbytes) -> void* {
        void* dst = l0_.alloc_device(nbytes, 64);
        l0_.h2d(dst, src, nbytes);
        return dst;
    };

    loop_.enabled    = true;
    loop_.num_passes = host.num_passes;
    loop_.zero_gates = zero_gates;
    loop_.sha256     = host.sha256;
    loop_.entry_a_t  = upload_raw(host.entry_a_t.data(), host.entry_a_t.size() * 2);
    loop_.entry_b_t  = upload_raw(host.entry_b_t.data(), host.entry_b_t.size() * 2);
    loop_.norm_a     = upload_raw(host.norm_a.data(),    host.norm_a.size() * 4);
    loop_.norm_s     = upload_raw(host.norm_s.data(),    host.norm_s.size() * 4);
    for (int mi = 0; mi < 4; ++mi) {
        loop_.mixers[mi].mix_a_t = upload_raw(host.mixers[mi].mix_a_t.data(), host.mixers[mi].mix_a_t.size() * 2);
        loop_.mixers[mi].mix_b_t = upload_raw(host.mixers[mi].mix_b_t.data(), host.mixers[mi].mix_b_t.size() * 2);
        loop_.mixers[mi].norm    = upload_raw(host.mixers[mi].norm.data(),    host.mixers[mi].norm.size() * 4);
    }
    loop_.extra_passes.resize((size_t)(loop_depth - 1));
    for (int pi = 0; pi < loop_depth - 1; ++pi) {
        auto& pg = loop_.extra_passes[(size_t)pi];
        const auto& hg = host.extra_passes[(size_t)pi];
        pg.gs_tanh = upload_raw(hg.gs_tanh.data(), hg.gs_tanh.size() * 4);
        pg.gm_tanh = upload_raw(hg.gm_tanh.data(), hg.gm_tanh.size() * 4);
        for (int mi = 0; mi < 4; ++mi) {
            pg.gamma_tanh[mi]      = upload_raw(hg.gamma_tanh[mi].data(),      hg.gamma_tanh[mi].size() * 4);
            pg.one_plus_dkappa[mi] = upload_raw(hg.one_plus_dkappa[mi].data(), hg.one_plus_dkappa[mi].size() * 4);
        }
    }
    l0_.sync();

    // Allocate 16*(T-1) isolated extra-pass layer states aliasing read-only weights from layers_[12..27].
    loop_pass_layers_.clear();
    loop_pass_layers_.reserve((size_t)(loop_depth - 1) * 16u);
    for (int pi = 0; pi < loop_depth - 1; ++pi) {
        for (int l = 12; l < 28; ++l) {
            Q4LayerWeights lw = layers_[l]; // alias read-only weights
            lw.has_ple = false;
            lw.ple_conv_ring = nullptr;
            if (lw.is_linear) {
                lw.S_state      = l0_.alloc_device((size_t)gdn_hv_local_ * 128 * 128 * 4, 64);
                lw.conv_ring    = l0_.alloc_device(16ULL * gdn_c_qkv * 2, 64);
                lw.raw_qkv_save = l0_.alloc_device((size_t)max_decode_batch_ * gdn_c_qkv * 2, 64);
                lw.ab_save      = l0_.alloc_device((size_t)max_decode_batch_ * (2 * gdn_hv_local_) * 2, 64);
            } else {
                lw.k_cache        = l0_.alloc_device(kv_per_qsa_local, 64);
                lw.v_cache        = l0_.alloc_device(kv_per_qsa_local, 64);
                lw.idx_raw_k_ring = l0_.alloc_device(64ULL * 128 * 2, 64);
                lw.idx_k_pool     = l0_.alloc_device(kpool_bytes, 64);
            }
            loop_pass_layers_.push_back(lw);
        }
    }

    // Allocate per-token loop scratch buffers for up to max_batch_ rows.
    const size_t M = (size_t)max_batch_;
    d_loop_anchor_ = l0_.alloc_device(M * 8192ULL * 2ULL, 64);
    d_loop_sp_     = l0_.alloc_device(M * 8192ULL * 2ULL, 64);
    d_loop_cat_    = l0_.alloc_device(M * 16384ULL * 4ULL, 64);
    d_loop_u128_   = l0_.alloc_device(M * 128ULL * 4ULL, 64);
    d_loop_delta_  = l0_.alloc_device(M * 8192ULL * 4ULL, 64);
    d_loop_rms_a_  = l0_.alloc_device(M * 4ULL * 4ULL, 64);
    d_loop_rms_ns_ = l0_.alloc_device(M * 4ULL * 4ULL, 64);

    reset_state();
    if (tp_rank_ == 0) {
        const double delta_gib = (double)(l0_.alloc_device_bytes_ - vram_before_loop) / (1024.0 * 1024.0 * 1024.0);
        std::printf("[loop] enabled T=%d (core L12..27, +%zu extra layer states, sha256=%.12s, zero_gates=%s, +%.2f GiB VRAM -> total %.2f GiB)\n",
                    loop_.num_passes, loop_pass_layers_.size(), loop_.sha256.c_str(),
                    zero_gates ? "ON" : "off", delta_gib,
                    (double)l0_.alloc_device_bytes_ / (1024.0 * 1024.0 * 1024.0));
    }
}

void Qwen4Engine::launch_loop_entry(int pass_idx, void* A, void* S_prev, void* out_bf16, int rows) {
    const auto& pg = loop_.extra_passes[(size_t)pass_idx];
    const int K_entry = 16384;
    l0_.launch(k_loop_entry_prep_, 4u, (uint32_t)rows, 1, 256, 1, 1,
               A, S_prev, loop_.norm_a, loop_.norm_s,
               d_loop_cat_, d_loop_rms_a_, d_loop_rms_ns_, rows, cfg_.rms_norm_eps);
    l0_.launch(k_loop_lr_down_, 8u, (uint32_t)rows, 1, 256, 1, 1,
               d_loop_cat_, loop_.entry_a_t, d_loop_u128_, rows, K_entry);
    l0_.launch(k_loop_lr_up_, 32u, (uint32_t)rows, 1, 256, 1, 1,
               d_loop_u128_, loop_.entry_b_t, d_loop_delta_, rows);
    l0_.launch(k_loop_entry_fin_, 4u, (uint32_t)rows, 1, 256, 1, 1,
               A, d_loop_cat_, d_loop_delta_, d_loop_rms_a_, d_loop_rms_ns_,
               pg.gs_tanh, pg.gm_tanh, out_bf16, rows, cfg_.rms_norm_eps);
}

void Qwen4Engine::launch_loop_mixer(int pass_idx, int mixer_idx, void* X_inout, void* S_prev, int rows) {
    const auto& mx = loop_.mixers[(size_t)mixer_idx];
    const auto& pg = loop_.extra_passes[(size_t)pass_idx];
    const int K_mix = 8192;
    l0_.launch(k_loop_mixer_prep_, 4u, (uint32_t)rows, 1, 256, 1, 1,
               S_prev, mx.norm, d_loop_cat_, rows, cfg_.rms_norm_eps);
    l0_.launch(k_loop_lr_down_, 8u, (uint32_t)rows, 1, 256, 1, 1,
               d_loop_cat_, mx.mix_a_t, d_loop_u128_, rows, K_mix);
    l0_.launch(k_loop_lr_up_, 32u, (uint32_t)rows, 1, 256, 1, 1,
               d_loop_u128_, mx.mix_b_t, d_loop_delta_, rows);
    l0_.launch(k_loop_mixer_fin_, 4u, (uint32_t)rows, 1, 256, 1, 1,
               X_inout, d_loop_delta_, pg.one_plus_dkappa[mixer_idx], pg.gamma_tanh[mixer_idx],
               X_inout, rows, cfg_.rms_norm_eps);
}

void Qwen4Engine::enqueue_step_body(int M, int bucket, bool compute_lm_head, bool is_verify, bool compute_topk) {
    double t_ple_ms = 0, t_hc_ms = 0, t_gdn_ms = 0, t_qsa_ms = 0, t_moe_ms = 0, t_lmh_ms = 0;
    auto prof_mark = [&](double& acc, std::chrono::steady_clock::time_point& tp) {
        if (!profile_enabled_) return;
        l0_.sync();
        auto now = std::chrono::steady_clock::now();
        acc += std::chrono::duration<double, std::milli>(now - tp).count();
        tp = now;
    };
    auto tp = std::chrono::steady_clock::now();
    tp_large_slot_ = 0;
    const int H = cfg_.hidden_size;
    l0_.h2d(d_positions_, h_pos_stage_, (size_t)M * sizeof(int));
    if (mrope_step_active_) l0_.h2d(d_mrope_pos_, h_mrope_stage_, (size_t)M * 3u * sizeof(int));
    l0_.h2d(d_emb_in_,    h_emb_stage_, (size_t)M * H * 2);
    l0_.h2d(d_ple_in_,    h_ple_stage_, (size_t)M * H * 2);

    // 2. Broadcast [M, 2048] -> [M, 8192]
    l0_.launch(k_embed_rep4_, (uint32_t)((H + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
               d_emb_in_, d_hc_state_, H);

    int commit_flag = is_verify ? 0 : 1;
    int save_flag   = is_verify ? 1 : 0;

    // Wave 4 D2 (fused decode TP AR) & T1 (prefill sequence-parallel HC) — default ON for TP > 1!
    static const bool no_fused_ar = (std::getenv("XE_NO_TP_FUSED_AR") != nullptr);
    static const bool no_tp_sp    = (std::getenv("XE_NO_TP_SP") != nullptr);
    const bool i8_hc_ok = (!layers_.empty() && q4_is_vnni_row_i8(layers_[0].attn_hc.down_proj) &&
                           q4_is_vnni_row_i8(layers_[0].attn_hc.up_proj) && cfg_.hc_lowrank == 256);
    static const bool force_fused_ar_m8 = (std::getenv("XE_TP_FUSED_AR_M8") != nullptr);
    // Fused AR uses WG (0,0) to push M*2048 over P2P: optimal for M=1, +3.3ms/step slower at M>1.
    const bool fuse_ar  = !no_fused_ar && i8_hc_ok && tp_size_ > 1 && (M == 1 || (force_fused_ar_m8 && M <= max_decode_batch_));
    const bool sp       = !no_tp_sp && tp_size_ > 1 && M > max_decode_batch_ && (M / tp_size_) > 8;
    const int  sp_r0    = (M * tp_rank_) / tp_size_;
    const int  sp_rows  = (M * (tp_rank_ + 1)) / tp_size_ - sp_r0;
    const int  sp_start = std::max(cfg_.ple_layer_idx, 0);
    auto row_bf16 = [&](void* base, int row_elems) {
        return static_cast<void*>(static_cast<uint16_t*>(base) + (size_t)sp_r0 * row_elems); };
    auto row_f32 = [&](void* base, int row_elems) {
        return static_cast<void*>(static_cast<float*>(base) + (size_t)sp_r0 * row_elems); };
    auto sp_hc = [&](const Q4HyperConn& hc, bool hp) {
        if (hp) tp_reduce_scatter_rows(d_blk_out_, M);
        launch_hc(hc, row_bf16(d_hc_state_, 4 * H), row_bf16(d_blk_out_, H), row_f32(d_hc_inj_, 4), hp,
                  row_bf16(d_mixed_, H), row_f32(d_hc_inj_, 4), sp_rows);
        tp_all_gather_rows(d_mixed_, d_tp_peer_mixed_, M, H);
    };
    bool pending_ar = false;

    auto flush_hc = [&](bool sp_cur) {
        if (sp_cur) {
            tp_reduce_scatter_rows(d_blk_out_, M);
            l0_.launch(k_hc_comb_only_, (uint32_t)((H + 255) / 256), (uint32_t)sp_rows, 1, 256, 1, 1,
                       row_bf16(d_hc_state_, 4 * H), row_bf16(d_blk_out_, H), row_f32(d_hc_inj_, 4), H);
        } else {
            if (pending_ar) {
                enqueue_tp_allreduce(d_blk_out_, M);
                pending_ar = false;
            }
            l0_.launch(k_hc_comb_only_, (uint32_t)((H + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
                       d_hc_state_, d_blk_out_, d_hc_inj_, H);
        }
    };

    auto run_layer = [&](const Q4LayerWeights& lw, int l, bool has_prev, bool next_will_flush, bool allow_dflash_tap) {
        const bool sp_l = sp && l >= sp_start;
        if (l == cfg_.ple_layer_idx && has_prev) {
            l0_.launch(k_hc_comb_only_, (uint32_t)((H + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
                       d_hc_state_, d_blk_out_, d_hc_inj_, H);
            has_prev = false;

            // PLE Layer 1!
            launch_ple_linear(d_ple_in_, lw.ple_key_proj, d_ple_key_, M, 8192, 2048);
            launch_ple_linear(d_ple_in_, lw.ple_val_proj, d_ple_val_, M, 2048, 2048);
            l0_.launch(k_ple_gate_norm_, 4u, (uint32_t)M, 1, 256, 1, 1,
                       d_ple_key_, d_ple_val_, d_hc_state_, lw.ple_norm_key, lw.ple_norm_query, lw.ple_norm_conv,
                       d_ple_gv_, d_ple_gvn_, H, cfg_.rms_norm_eps);
            int commit_only_0 = 0;
            l0_.launch(k_ple_conv_add_, (uint32_t)((8192 + 255) / 256), 1, 1, 256, 1, 1,
                       d_ple_gv_, d_ple_gvn_, lw.ple_conv1d_w, lw.ple_conv_ring, d_hc_state_,
                       d_positions_, M, 8192, commit_flag, commit_only_0);
        }

        if (l == cfg_.ple_layer_idx) prof_mark(t_ple_ms, tp);
        // Attention HC (fuses previous layer MLP combine when l != 0 and l != ple_layer_idx).
        // attn_xr: d_mixed_ already FWHT-rotated for the block's first XeBit4 linear (XE_HC_FAST), or nullptr.
        void* attn_xr = nullptr;
        if (sp_l) sp_hc(lw.attn_hc, has_prev);
        else {
            void* rs = attn_hc_rot_signs(lw, M);
            attn_xr = launch_hc(lw.attn_hc, d_hc_state_, d_blk_out_, d_hc_inj_, has_prev, d_mixed_, d_hc_inj_, M,
                                pending_ar && has_prev, rs ? d_dense_x_rot_ : nullptr, rs);
        }
        pending_ar = false;
        if (allow_dflash_tap && !dflash_tap_slot_.empty() && dflash_tap_slot_[l] >= 0) {
            // DFlash-2 feature tap: full HC-mixed attention input rows of layer l (= target layer l-1, feat_tap=1).
            l0_.d2d(static_cast<uint16_t*>(dflash_taps_) + (size_t)dflash_tap_slot_[l] * max_batch_ * H,
                    d_mixed_, (size_t)M * H * 2);
        }

        prof_mark(t_hc_ms, tp);
        if (lw.is_linear) {
            int Hk = gdn_hk_local_, Hv = gdn_hv_local_, ab_stride = 2 * Hv;
            int c_qkv = (2 * Hk + Hv) * 128, in_stride = c_qkv + Hv * 128, z_off = c_qkv;
            launch_linear(lw.in_proj_qkvz, d_mixed_, d_qkvz_, M, attn_xr);
            launch_bf16_linear(d_mixed_, lw.in_proj_ab_w, d_ab_, M, ab_stride, H);
            bool conv_fused_ab = false;
            if (M > max_decode_batch_ && !save_flag) {
                int no_commit = 0;
                l0_.launch(k_gdn_conv_pre_, (uint32_t)((c_qkv + 255) / 256), (uint32_t)((M + 15) / 16), 1, 256, 1, 1,
                           d_qkvz_, lw.conv1d_w, lw.conv_ring, d_qkv_conv_, d_positions_,
                           M, c_qkv, in_stride, no_commit);
                if (commit_flag) {
                    l0_.launch(k_gdn_conv_commit_, (uint32_t)((c_qkv + 255) / 256), 3u, 1, 256, 1, 1,
                               d_qkvz_, lw.conv_ring, d_positions_, M, c_qkv, in_stride);
                }
            } else if (use_gdn_fast_m8_ && M >= 2 && M <= 12) {
                l0_.launch(k_gdn_conv_m8_, (uint32_t)((c_qkv + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
                           d_qkvz_, lw.conv1d_w, lw.conv_ring, d_qkv_conv_,
                           save_flag ? lw.raw_qkv_save : d_dummy_,
                           d_ab_, save_flag ? lw.ab_save : d_dummy_,
                           d_positions_, M, c_qkv, in_stride, ab_stride, commit_flag, save_flag);
                conv_fused_ab = true;
            } else {
                l0_.launch(k_gdn_conv_, (uint32_t)((c_qkv + 255) / 256), 1, 1, 256, 1, 1,
                           d_qkvz_, lw.conv1d_w, lw.conv_ring, d_qkv_conv_,
                           save_flag ? lw.raw_qkv_save : d_dummy_,
                           d_dummy_, d_positions_, M, c_qkv, in_stride, 0, 0, commit_flag, save_flag);
            }
            if (save_flag && !conv_fused_ab) {
                l0_.d2d(lw.ab_save, d_ab_, (size_t)M * ab_stride * 2);
            }
            int write_out = 1;
            if (M >= 64 && std::getenv("XE_NO_WY_GDN") == nullptr) {
                int n_chunks = (M + 63) / 64;
                l0_.launch(k_gdn_prep_qkab_, (uint32_t)M, (uint32_t)Hk, 1, 16, 1, 1,
                           d_qkv_conv_, d_ab_, lw.A_log, lw.dt_bias,
                           d_gdn_qn_, d_gdn_kn_, d_gdn_dec_, d_gdn_bet_, Hk, Hv, ab_stride);
                l0_.launch(k_gdn_wy_prep_, (uint32_t)n_chunks, (uint32_t)Hv, 1, 128, 1, 1,
                           d_qkv_conv_, d_gdn_qn_, d_gdn_kn_, d_gdn_dec_, d_gdn_bet_,
                           d_wy_w_, d_wy_u_, d_wy_kd_, d_wy_qd_, d_wy_qk_, d_wy_gend_,
                           M, Hk, Hv, n_chunks);
                l0_.launch(k_gdn_wy_recur_, 4u, (uint32_t)Hv, 1, 128, 1, 1,
                           d_wy_w_, d_wy_u_, d_wy_kd_, d_wy_qd_, d_wy_qk_, d_wy_gend_,
                           lw.S_state, d_gdn_o_, M, Hv, n_chunks, commit_flag, write_out);
            } else if (use_gdn_fast_m8_ && M >= 2 && M <= 16) {
                l0_.launch(k_gdn_step_m8_, (uint32_t)Hv, 8u, 1, 128, 1, 1,
                           d_qkv_conv_, d_ab_, lw.A_log, lw.dt_bias, lw.S_state, d_gdn_o_,
                           M, Hk, Hv, ab_stride, commit_flag, write_out);
            } else if (M >= 8 && M > minv_m_max_) {
                // Pipelined recurrence only above the M-invariant range: M <= minv_m_max_ runs the
                // serial step so verify rows match M=1 decode bit for bit.
                l0_.launch(k_gdn_prep_qkab_, (uint32_t)M, (uint32_t)Hk, 1, 16, 1, 1,
                           d_qkv_conv_, d_ab_, lw.A_log, lw.dt_bias,
                           d_gdn_qn_, d_gdn_kn_, d_gdn_dec_, d_gdn_bet_, Hk, Hv, ab_stride);
                l0_.launch(k_gdn_step_pipe_, (uint32_t)Hv, 4u, 1, 128, 1, 1,
                           d_qkv_conv_, d_gdn_qn_, d_gdn_kn_, d_gdn_dec_, d_gdn_bet_,
                           lw.S_state, d_gdn_o_, M, Hk, Hv, commit_flag, write_out);
            } else {
                l0_.launch(k_gdn_step_, (uint32_t)Hv, 16u, 1, 128, 1, 1,
                           d_qkv_conv_, d_ab_, lw.A_log, lw.dt_bias, lw.S_state, d_gdn_o_,
                           M, Hk, Hv, ab_stride, commit_flag, write_out);
            }
            const bool g_is_i8_had = q4_is_i8_tier(lw.gdn_out_proj) && lw.gdn_out_proj.had_block == 128;
            const int g_had_m_max = (g_is_i8_had && d_i8_x_rot_ != nullptr) ? max_batch_ : ((use_xmx_dense_ || g_is_i8_had) ? 16 : minv_m_max_);
            if (M >= 1 && M <= g_had_m_max && (g_is_i8_had || ((!use_dpas_m1_ || use_xmx_dense_) && lw.gdn_out_proj.bits == 4)) &&
                (Hv * 128) == lw.gdn_out_proj.K && std::getenv("XE_NO_D1B") == nullptr) {
                void* gsigns = lw.gdn_out_proj.signs ? lw.gdn_out_proj.signs : signs_by_k_.at(lw.gdn_out_proj.K);
                void* grot_dst = (M <= 16) ? d_dense_x_rot_ : d_i8_x_rot_;
                l0_.launch(k_gdn_norm_had_, (uint32_t)Hv, (uint32_t)M, 1, 128, 1, 1,
                           d_gdn_o_, d_qkvz_, lw.gdn_norm_w, gsigns, grot_dst, z_off, in_stride, Hv, cfg_.rms_norm_eps);
                launch_linear(lw.gdn_out_proj, d_gdn_y_, d_blk_out_, M, grot_dst);
            } else {
                l0_.launch(k_gdn_norm_sig_, (uint32_t)Hv, (uint32_t)M, 1, 128, 1, 1,
                           d_gdn_o_, d_qkvz_, lw.gdn_norm_w, d_gdn_y_, z_off, in_stride, Hv, cfg_.rms_norm_eps);
                launch_linear(lw.gdn_out_proj, d_gdn_y_, d_blk_out_, M);
            }
            if (fuse_ar) pending_ar = true; else if (!sp_l) enqueue_tp_allreduce(d_blk_out_, M);
            prof_mark(t_gdn_ms, tp);
        } else {
            launch_qsa(lw, d_mixed_, d_blk_out_, M, bucket, attn_xr);
            if (fuse_ar) pending_ar = true; else if (!sp_l) enqueue_tp_allreduce(d_blk_out_, M);
            prof_mark(t_qsa_ms, tp);
        }

        // MLP HC (fuses attention residual combine!) + MoE. mlp_xr: d_mixed_ rotated for the MoE (XE_HC_FAST).
        void* mlp_xr = nullptr;
        if (sp_l) sp_hc(lw.mlp_hc, true);
        else {
            void* rs = mlp_hc_rot_signs(lw, M);
            mlp_xr = launch_hc(lw.mlp_hc, d_hc_state_, d_blk_out_, d_hc_inj_, true, d_mixed_, d_hc_inj_, M, pending_ar,
                               rs ? d_moe_x_rot_ : nullptr, rs);
        }
        pending_ar = false;
        prof_mark(t_hc_ms, tp);
        launch_moe(lw, d_mixed_, d_blk_out_, M, mlp_xr != nullptr);
        const bool next_comb_norm = !next_will_flush;
        if (fuse_ar && next_comb_norm) pending_ar = true;
        else if (sp && (next_will_flush ? (l >= sp_start) : (l + 1 >= sp_start))) { /* reduce-scatter runs at flush or consumer */ }
        else enqueue_tp_allreduce(d_blk_out_, M);
        prof_mark(t_moe_ms, tp);
    };

    if (!loop_.enabled) {
        for (int l = 0; l < cfg_.num_layers; ++l) {
            bool next_flush = (l + 1 == cfg_.num_layers) || (l + 1 == cfg_.ple_layer_idx);
            run_layer(layers_[l], l, l > 0, next_flush, true);
        }
    } else {
        static const bool tap_last = (std::getenv("XE_LOOP_DFLASH_TAP_LAST") != nullptr &&
                                      std::string(std::getenv("XE_LOOP_DFLASH_TAP_LAST")) == "1");
        const int loop_rows = sp ? sp_rows : M;
        void* hc_slice      = sp ? row_bf16(d_hc_state_, 4 * H) : d_hc_state_;
        const size_t hc_bytes = (size_t)loop_rows * 8192ULL * 2ULL;

        // 1. Prelude L0..L11
        for (int l = 0; l < 12; ++l) {
            bool next_flush = (l + 1 == cfg_.ple_layer_idx) || (l == 11);
            run_layer(layers_[l], l, l > 0, next_flush, true);
        }
        flush_hc(sp);
        l0_.d2d(d_loop_anchor_, hc_slice, hc_bytes);

        // 2. Pass 0: core L12..L27 (stock layers_[12..27])
        for (int l = 12; l < 28; ++l) {
            bool next_flush = (l == 27);
            run_layer(layers_[l], l, l > 12, next_flush, !tap_last);
        }
        flush_hc(sp);
        l0_.d2d(d_loop_sp_, hc_slice, hc_bytes);

        // 3. Extra passes p = 1..T-1: isolated per-pass states + workspace entry + 4 mixers
        for (int p = 1; p < loop_.num_passes; ++p) {
            const int pi = p - 1;
            launch_loop_entry(pi, d_loop_anchor_, d_loop_sp_, hc_slice, loop_rows);
            bool has_prev_l = false;
            for (int k = 0; k < 16; ++k) {
                const int l = 12 + k;
                const int mi = Q4LoopGpuWeights::mixer_index(l);
                if (mi >= 0) {
                    if (has_prev_l) flush_hc(sp);
                    launch_loop_mixer(pi, mi, hc_slice, d_loop_sp_, loop_rows);
                    has_prev_l = false;
                }
                bool next_is_mixer = (l + 1 < 28) && (Q4LoopGpuWeights::mixer_index(l + 1) >= 0);
                bool next_flush = (l == 27) || next_is_mixer;
                bool tap_ok = tap_last && (p == loop_.num_passes - 1);
                run_layer(loop_pass_layers_[(size_t)pi * 16u + (size_t)k], l, has_prev_l, next_flush, tap_ok);
                has_prev_l = true;
            }
            flush_hc(sp);
            if (p + 1 < loop_.num_passes) {
                l0_.d2d(d_loop_sp_, hc_slice, hc_bytes);
            }
        }

        // 4. Coda L28..L39
        for (int l = 28; l < cfg_.num_layers; ++l) {
            bool next_flush = (l + 1 == cfg_.num_layers);
            run_layer(layers_[l], l, l > 28, next_flush, true);
        }
    }

    // Final layer MLP combine -> save pre-mixer residual for MTP if needed!
    if (sp) {
        tp_reduce_scatter_rows(d_blk_out_, M);
        l0_.launch(k_hc_comb_only_, (uint32_t)((H + 255) / 256), (uint32_t)sp_rows, 1, 256, 1, 1,
                   row_bf16(d_hc_state_, 4 * H), row_bf16(d_blk_out_, H), row_f32(d_hc_inj_, 4), H);
        tp_all_gather_rows(d_hc_state_, d_tp_peer_state_, M, 4 * H);
    } else {
        l0_.launch(k_hc_comb_only_, (uint32_t)((H + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
                   d_hc_state_, d_blk_out_, d_hc_inj_, H);
    }

    if (cfg_.has_mtp && tp_rank_ == 0) {
        l0_.d2d(d_h_pre_mixer_, d_hc_state_, (size_t)M * 8192 * 2);
    }

    if (!compute_lm_head) {
        if (profile_enabled_) {
            double tot = t_ple_ms + t_hc_ms + t_gdn_ms + t_qsa_ms + t_moe_ms;
            std::fprintf(stderr, "[PROFILE M=%d b=%d NO-LMH] tot=%.2fms | PLE=%.2f HC=%.2f GDN=%.2f QSA=%.2f MoE=%.2f\n",
                         M, bucket, tot, t_ple_ms, t_hc_ms, t_gdn_ms, t_qsa_ms, t_moe_ms);
        }
        return;
    }

    int lm_M = is_verify ? M : 1;
    void* src_hc = is_verify
                   ? d_hc_state_
                   : static_cast<void*>(static_cast<uint16_t*>(d_hc_state_) + (size_t)(M - 1) * 8192);

    // Final Hyper-Connection mixer -> [lm_M, 2048]
    launch_hc(final_mixer_, src_hc, nullptr, nullptr, false, d_mixed_, nullptr, lm_M);

    // Target lm_head (per-row INT8 by default; exact BF16 with --bf16-head / XE_BF16_LMH=1)
    enqueue_lm_head(d_mixed_, lm_M, /*use_shadow_draft=*/false, compute_topk);
    l0_.d2h(h_out_tok_, d_out_tok_, (size_t)lm_M * sizeof(int));
    prof_mark(t_lmh_ms, tp);
    if (profile_enabled_) {
        double tot = t_ple_ms + t_hc_ms + t_gdn_ms + t_qsa_ms + t_moe_ms + t_lmh_ms;
        std::fprintf(stderr, "[PROFILE M=%d b=%d] tot=%.2fms | PLE=%.2f HC=%.2f GDN=%.2f QSA=%.2f MoE=%.2f LMH=%.2f\n",
                     M, bucket, tot, t_ple_ms, t_hc_ms, t_gdn_ms, t_qsa_ms, t_moe_ms, t_lmh_ms);
    }
}

void Qwen4Engine::enable_dflash_taps(const std::vector<int>& target_layer_ids) {
    if (tp_rank_ != 0) throw std::runtime_error("DFlash taps are captured on TP rank 0 only");
    if (dflash_taps_ != nullptr) throw std::runtime_error("DFlash taps are already enabled");
    // Step graphs recorded before this call hold no tap copies: refuse rather than replay them.
    bool recorded = !graph_tp_prefill_.empty();
    for (auto& s : graph_m1_) for (auto& b : s) for (auto* cl : b) recorded = recorded || (cl != nullptr);
    for (auto& s : graph_verify_) for (auto& m : s) for (auto& b : m) for (auto* cl : b) recorded = recorded || (cl != nullptr);
    if (recorded) throw std::runtime_error("enable_dflash_taps must run before the first forward (step graphs already recorded)");
    std::vector<int> slot((size_t)cfg_.num_layers, -1);
    for (size_t j = 0; j < target_layer_ids.size(); ++j) {
        const int L = target_layer_ids[j];
        if (L < 0 || L + 1 >= cfg_.num_layers || slot[(size_t)L + 1] >= 0) {
            throw std::runtime_error("DFlash target layer out of range or duplicated: " + std::to_string(L));
        }
        slot[(size_t)L + 1] = (int)j;
    }
    const size_t bytes = target_layer_ids.size() * (size_t)max_batch_ * (size_t)cfg_.hidden_size * 2;
    l0_.check_vram_budget(bytes, "DFlash taps");
    dflash_taps_ = l0_.alloc_device(bytes, 64);
    l0_.memset_zero(dflash_taps_, bytes);
    l0_.sync();
    dflash_tap_slot_ = std::move(slot);
}

ze_command_list_handle_t Qwen4Engine::get_or_record_m1_graph(int bucket, bool compute_topk) {
    int s = active_slot_;
    auto& g = graph_m1_[s][bucket][compute_topk ? 1 : 0];
    if (g != nullptr) return g;
    auto cl = l0_.begin_record();
    enqueue_step_body(1, bucket, /*compute_lm_head=*/true, /*is_verify=*/false, compute_topk);
    l0_.end_record(cl);
    g = cl;
    return cl;
}

ze_command_list_handle_t Qwen4Engine::get_or_record_verify_graph(int M, int bucket, bool compute_topk) {
    int s = active_slot_;
    auto& g = graph_verify_[s][M][bucket][compute_topk ? 1 : 0];
    if (g != nullptr) return g;
    auto cl = l0_.begin_record();
    enqueue_step_body(M, bucket, /*compute_lm_head=*/true, /*is_verify=*/true, compute_topk);
    l0_.end_record(cl);
    g = cl;
    return cl;
}

void Qwen4Engine::warmup_graphs(int max_verify_m, bool include_topk) {
    if (!use_graph_replay_ || l0_.ts_enabled_) return;
    if (std::getenv("XE_NO_WARMUP_GRAPHS") != nullptr) return;
    auto t0 = std::chrono::steady_clock::now();
    const bool topk_greedy = (tp_size_ > 1);
    const int max_m = std::clamp(max_verify_m, 1, max_decode_batch_);
    const int max_b = (max_seq_ > 2051) ? 2 : ((max_seq_ > 512) ? 1 : 0);
    int n_rec = 0;
    for (int b = 0; b <= max_b; ++b) {
        get_or_record_m1_graph(b, topk_greedy);
        ++n_rec;
        if (include_topk && !topk_greedy) {
            get_or_record_m1_graph(b, true);
            ++n_rec;
        }
        for (int m = 2; m <= max_m; ++m) {
            get_or_record_verify_graph(m, b, topk_greedy);
            ++n_rec;
            if (include_topk && !topk_greedy) {
                get_or_record_verify_graph(m, b, true);
                ++n_rec;
            }
        }
    }
    for (int n = 1; n <= max_m; ++n) {
        get_or_record_commit_graph(n);
        ++n_rec;
    }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (tp_rank_ == 0) {
        std::fprintf(stderr, "[Qwen4] Pre-recorded %d replay graphs (M=1..%d, buckets=0..%d) in %.1f ms\n",
                     n_rec, max_m, max_b, ms);
    }
}

void Qwen4Engine::forward_batch(const int* tok_ids, const int* positions, int M,
                                int* out_next_tokens, bool compute_lm_head,
                                float* dump_last_logits, bool is_verify, bool compute_topk) {
    if (M < 1 || M > max_batch_) throw std::runtime_error("Qwen4Engine::forward_batch M out of range");
    int pos0 = positions[0];
    int pos_max = positions[M - 1];
    if (pos_max >= max_seq_) throw std::runtime_error("Position exceeds max_seq");

    // 1. Host embed + N-gram PLE gather (~1 us decode, ~100 us prefill!)
    gather_host_inputs(tok_ids, pos0, M, !is_verify);
    int bucket = depth_bucket(pos_max);
    // TP ranks always compute their local top-64: the group merges them for the argmax.
    const bool topk = compute_topk || tp_size_ > 1;

    if (use_graph_replay_ && !mrope_step_active_ && !l0_.ts_enabled_ && active_slot_ >= 0 && active_slot_ < 8 && compute_lm_head && M == 1 && !is_verify) {
        if (imm_dirty_) { l0_.sync(); imm_dirty_ = false; }
        l0_.execute_recorded(get_or_record_m1_graph(bucket, topk));
        topk_ready_ = topk;
        if (out_next_tokens) out_next_tokens[0] = h_out_tok_[0];
        if (dump_last_logits != nullptr) {
            l0_.d2h(dump_last_logits, d_logits_, (size_t)cfg_.vocab_size * sizeof(float));
            l0_.sync();
        }
        return;
    }
    if (use_graph_replay_ && !mrope_step_active_ && !l0_.ts_enabled_ && active_slot_ >= 0 && active_slot_ < 8 && compute_lm_head && is_verify && M >= 1 && M <= max_decode_batch_) {
        if (imm_dirty_) { l0_.sync(); imm_dirty_ = false; }
        l0_.execute_recorded(get_or_record_verify_graph(M, bucket, topk));
        topk_ready_ = topk;
        if (out_next_tokens) {
            for (int i = 0; i < M; ++i) out_next_tokens[i] = h_out_tok_[i];
        }
        if (dump_last_logits != nullptr) {
            void* last_lg = static_cast<float*>(d_logits_) + (size_t)(M - 1) * cfg_.vocab_size;
            l0_.d2h(dump_last_logits, last_lg, (size_t)cfg_.vocab_size * sizeof(float));
            l0_.sync();
        }
        return;
    }

    auto t_ts0 = std::chrono::steady_clock::now();
    if (l0_.ts_enabled_) l0_.ts_begin();
    enqueue_step_body(M, bucket, compute_lm_head, is_verify, topk);
    if (compute_lm_head && dump_last_logits != nullptr) {
        int lm_M = is_verify ? M : 1;
        void* last_lg = static_cast<float*>(d_logits_) + (size_t)(lm_M - 1) * cfg_.vocab_size;
        l0_.d2h(dump_last_logits, last_lg, (size_t)cfg_.vocab_size * sizeof(float));
    }
    l0_.sync();
    if (l0_.ts_enabled_) {
        double wms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ts0).count();
        char tag[96];
        std::snprintf(tag, sizeof(tag), "M=%d pos0=%d bkt=%d ver=%d", M, positions[0], bucket, is_verify ? 1 : 0);
        l0_.ts_dump(tag, wms);
        if (bucket >= 2 && M > max_decode_batch_) {
            int n_tiles = (M + 7) / 8;
            std::vector<int> uc(n_tiles);
            l0_.d2h(uc.data(), d_qsa_union_cnt_, (size_t)n_tiles * sizeof(int));
            l0_.sync();
            int umin = uc[0], umax = uc[0]; long usum = 0;
            for (int v : uc) { umin = std::min(umin, v); umax = std::max(umax, v); usum += v; }
            std::fprintf(stderr, "  [QSA-UNION last-layer] tiles=%d U_mean=%.1f U_min=%d U_max=%d\n",
                         n_tiles, (double)usum / n_tiles, umin, umax);
        }
    }
    imm_dirty_ = false;
    topk_ready_ = compute_lm_head && topk;
    if (compute_lm_head && out_next_tokens) {
        int lm_M = is_verify ? M : 1;
        for (int i = 0; i < lm_M; ++i) out_next_tokens[i] = h_out_tok_[i];
    }
}

void Qwen4Engine::enqueue_commit_body(int n_commit) {
    l0_.h2d(d_positions_, h_pos_stage_, (size_t)n_commit * sizeof(int));
    {
        const auto& lw = layers_[cfg_.ple_layer_idx];
        int commit_only_1 = 1;
        l0_.launch(k_ple_conv_add_, (uint32_t)((8192 + 255) / 256), 1, 1, 256, 1, 1,
                   d_dummy_, d_ple_gvn_, lw.ple_conv1d_w, lw.ple_conv_ring, d_dummy_,
                   d_positions_, n_commit, 8192, 1, commit_only_1);
    }
    int Hk = gdn_hk_local_, Hv = gdn_hv_local_, ab_stride = 2 * Hv, c_qkv = (2 * Hk + Hv) * 128, z0 = 0;
    int commit_ring = 1, save_raw = 0, commit_state = 1, write_out = 0;
    for (int li = 0; li < total_state_layers(); ++li) {
        const auto& lw = state_layer(li);
        if (!lw.is_linear) continue;
        if (use_gdn_fast_m8_ && n_commit >= 2 && n_commit <= 12) {
            l0_.launch(k_gdn_conv_m8_, (uint32_t)((c_qkv + 255) / 256), (uint32_t)n_commit, 1, 256, 1, 1,
                       lw.raw_qkv_save, lw.conv1d_w, lw.conv_ring, d_qkv_conv_, d_dummy_,
                       d_dummy_, d_dummy_, d_positions_, n_commit, c_qkv, c_qkv, z0, commit_ring, save_raw);
        } else {
            l0_.launch(k_gdn_conv_, (uint32_t)((c_qkv + 255) / 256), 1, 1, 256, 1, 1,
                       lw.raw_qkv_save, lw.conv1d_w, lw.conv_ring, d_qkv_conv_, d_dummy_, d_dummy_,
                       d_positions_, n_commit, c_qkv, c_qkv, z0, z0, commit_ring, save_raw);
        }
        if (use_gdn_fast_m8_ && n_commit >= 2 && n_commit <= 16) {
            l0_.launch(k_gdn_step_m8_, (uint32_t)Hv, 8u, 1, 128, 1, 1,
                       d_qkv_conv_, lw.ab_save, lw.A_log, lw.dt_bias, lw.S_state, d_gdn_o_,
                       n_commit, Hk, Hv, ab_stride, commit_state, write_out);
        } else {
            l0_.launch(k_gdn_step_, (uint32_t)Hv, 16u, 1, 128, 1, 1,
                       d_qkv_conv_, lw.ab_save, lw.A_log, lw.dt_bias, lw.S_state, d_gdn_o_,
                       n_commit, Hk, Hv, ab_stride, commit_state, write_out);
        }
    }
}

ze_command_list_handle_t Qwen4Engine::get_or_record_commit_graph(int n_commit) {
    int s = active_slot_;
    if (graph_commit_[s][n_commit] != nullptr) return graph_commit_[s][n_commit];
    auto cl = l0_.begin_record();
    enqueue_commit_body(n_commit);
    l0_.end_record(cl);
    graph_commit_[s][n_commit] = cl;
    return cl;
}

void Qwen4Engine::commit_verify(const int* tok_ids, int pos0, int n_commit, bool defer) {
    if (n_commit <= 0 || n_commit > max_decode_batch_) {
        throw std::runtime_error("commit_verify n_commit out of range");
    }
    gather_host_inputs(tok_ids, pos0, n_commit, /*commit_hist=*/true);
    if (use_graph_replay_ && !l0_.ts_enabled_ && active_slot_ >= 0 && active_slot_ < 8) {
        if (imm_dirty_) { l0_.sync(); imm_dirty_ = false; }
        ze_command_list_handle_t g = get_or_record_commit_graph(n_commit);
        if (defer) {
            l0_.submit_recorded(g);
            stage_seq_ = l0_.defer_last_submission();
        } else {
            l0_.execute_recorded(g);
        }
        return;
    }
    enqueue_commit_body(n_commit);
    l0_.sync();
    imm_dirty_ = false;
}

void Qwen4Engine::enqueue_mtp_body(int M, int bucket, bool from_target_h, bool compute_lm_head, bool compute_topk) {
    const int H = cfg_.hidden_size;
    l0_.h2d(d_positions_, h_pos_stage_, (size_t)M * sizeof(int));
    if (mrope_step_active_) l0_.h2d(d_mrope_pos_, h_mrope_stage_, (size_t)M * 3u * sizeof(int));
    l0_.h2d(d_emb_in_,    h_emb_stage_, (size_t)M * H * 2);

    void* h_src = from_target_h ? d_h_pre_mixer_ : d_mtp_h_;
    int grp = cfg_.mtp_grouped_2048 ? 1 : 0;
    l0_.launch(k_mtp_pre_norms_, (uint32_t)M, 1, 1, 256, 1, 1,
               d_emb_in_, h_src, mtp_pre_emb_norm_, mtp_pre_hid_norm_,
               d_mtp_en_, d_mtp_hn_, H, grp, cfg_.rms_norm_eps);
    launch_linear(mtp_fc_emb_, d_mtp_en_, d_mtp_fe_, M);
    launch_linear(mtp_fc_hid_, d_mtp_hn_, d_hc_state_, 4 * M);
    l0_.launch(k_mtp_add_emb_, (uint32_t)((H + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
               d_hc_state_, d_mtp_fe_, H);

    void* rs_a = attn_hc_rot_signs(mtp_layer_, M);
    void* xr_a = launch_hc(mtp_layer_.attn_hc, d_hc_state_, nullptr, nullptr, false, d_mixed_, d_hc_inj_, M, false,
                           rs_a ? d_dense_x_rot_ : nullptr, rs_a);
    launch_qsa(mtp_layer_, d_mixed_, d_blk_out_, M, bucket, xr_a);
    void* rs_m = mlp_hc_rot_signs(mtp_layer_, M);
    void* xr_m = launch_hc(mtp_layer_.mlp_hc, d_hc_state_, d_blk_out_, d_hc_inj_, true, d_mixed_, d_hc_inj_, M, false,
                           rs_m ? d_moe_x_rot_ : nullptr, rs_m);
    launch_moe(mtp_layer_, d_mixed_, d_blk_out_, M, xr_m != nullptr);
    l0_.launch(k_hc_comb_only_, (uint32_t)((H + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
               d_hc_state_, d_blk_out_, d_hc_inj_, H);
    void* last_hc = static_cast<uint16_t*>(d_hc_state_) + (size_t)(M - 1) * 8192;
    l0_.d2d(d_mtp_h_, last_hc, 8192 * 2);

    if (!compute_lm_head) return;

    launch_hc(mtp_mixer_, last_hc, nullptr, nullptr, false, d_mixed_, nullptr, 1);
    enqueue_lm_head(d_mixed_, 1, /*use_shadow_draft=*/true, compute_topk);
    l0_.d2h(h_out_tok_, d_out_tok_, sizeof(int));
}

ze_command_list_handle_t Qwen4Engine::get_or_record_mtp1_graph(int bucket) {
    if (graph_mtp1_[bucket] != nullptr) return graph_mtp1_[bucket];
    auto cl = l0_.begin_record();
    enqueue_mtp_body(1, bucket, /*from_target_h=*/false, /*compute_lm_head=*/true, /*compute_topk=*/true);
    l0_.end_record(cl);
    graph_mtp1_[bucket] = cl;
    return cl;
}

ze_command_list_handle_t Qwen4Engine::get_or_record_mtp0_graph(int M, int bucket) {
    if (graph_mtp0_[M][bucket] != nullptr) return graph_mtp0_[M][bucket];
    auto cl = l0_.begin_record();
    enqueue_mtp_body(M, bucket, /*from_target_h=*/true, /*compute_lm_head=*/true, /*compute_topk=*/true);
    l0_.end_record(cl);
    graph_mtp0_[M][bucket] = cl;
    return cl;
}

void Qwen4Engine::mtp_forward(const int* tok_ids, const int* positions, int M, bool from_target_h,
                              int* out_next_tok, bool compute_lm_head, bool compute_topk) {
    if (!cfg_.has_mtp || M < 1 || M > max_batch_) {
        throw std::runtime_error("mtp_forward invalid state/M");
    }
    l0_.wait_submission(stage_seq_); // a deferred commit graph still reads h_pos_stage_
    const int H = cfg_.hidden_size;
    const bool use_vis = vision_ctx_.active();
    mrope_step_active_ = use_vis;
    for (int m = 0; m < M; ++m) {
        const uint16_t* src_emb = h_embed_tokens_.data() + (size_t)tok_ids[m] * H;
        if (!vision_ctx_.spans.empty()) {
            int next_pos = positions[m] + 1;
            for (const auto& sp : vision_ctx_.spans) {
                if (next_pos >= sp.prompt_pos && next_pos < sp.prompt_pos + sp.num_tokens && sp.embeds_bf16) {
                    src_emb = sp.embeds_bf16 + (size_t)(next_pos - sp.prompt_pos) * H;
                    break;
                }
            }
        }
        std::memcpy(h_emb_stage_ + (size_t)m * H, src_emb, (size_t)H * 2);
        int mp = positions[m] + cfg_.mtp_pos_shift;
        if (mp < 0 || mp >= max_seq_) throw std::runtime_error("mtp_forward position exceeds max_seq");
        h_pos_stage_[m] = mp;
        if (use_vis) {
            if (mp >= 0 && mp < (int)vision_ctx_.pos_t.size()) {
                h_mrope_stage_[m * 3 + 0] = vision_ctx_.pos_t[(size_t)mp];
                h_mrope_stage_[m * 3 + 1] = vision_ctx_.pos_h[(size_t)mp];
                h_mrope_stage_[m * 3 + 2] = vision_ctx_.pos_w[(size_t)mp];
            } else {
                int rp = mp + vision_ctx_.mrope_delta;
                h_mrope_stage_[m * 3 + 0] = rp;
                h_mrope_stage_[m * 3 + 1] = rp;
                h_mrope_stage_[m * 3 + 2] = rp;
            }
        }
    }
    int bucket = depth_bucket(h_pos_stage_[M - 1]);
    if (use_graph_replay_ && !mrope_step_active_ && !from_target_h && M == 1 && compute_lm_head) {
        if (imm_dirty_) { l0_.sync(); imm_dirty_ = false; }
        l0_.execute_recorded(get_or_record_mtp1_graph(bucket));
        topk_ready_ = true;
        if (out_next_tok) *out_next_tok = h_out_tok_[0];
        return;
    }
    if (use_graph_replay_ && !mrope_step_active_ && from_target_h && M >= 1 && M <= max_decode_batch_ && compute_lm_head) {
        if (imm_dirty_) { l0_.sync(); imm_dirty_ = false; }
        l0_.execute_recorded(get_or_record_mtp0_graph(M, bucket));
        topk_ready_ = true;
        if (out_next_tok) *out_next_tok = h_out_tok_[0];
        return;
    }
    enqueue_mtp_body(M, bucket, from_target_h, compute_lm_head, compute_topk);
    l0_.sync();
    imm_dirty_ = false;
    topk_ready_ = (compute_lm_head && compute_topk);
    if (compute_lm_head && out_next_tok) *out_next_tok = h_out_tok_[0];
}

void Qwen4Engine::read_topk_logits(int rows, int K, float* out_val, int* out_idx) {
    if (K > 64) K = 64;
    if (topk_ready_ && K == 64) {
        std::memcpy(out_val, h_topk_val_, (size_t)rows * 64 * sizeof(float));
        std::memcpy(out_idx, h_topk_idx_, (size_t)rows * 64 * sizeof(int));
        return;
    }
    int nwg = 128, n_cand = nwg * K;
    l0_.launch(k_topk_s1_, (uint32_t)nwg, (uint32_t)rows, 1, 256, 1, 1,
               d_logits_, d_topk_part_val_, d_topk_part_idx_, cfg_.vocab_size, K, nwg);
    l0_.launch(k_topk_s2_, 1u, (uint32_t)rows, 1, 256, 1, 1,
               d_topk_part_val_, d_topk_part_idx_, d_topk_val_, d_topk_idx_, n_cand, K, cfg_.vocab_size);
    l0_.d2h(out_val, d_topk_val_, (size_t)rows * 64 * sizeof(float));
    l0_.d2h(out_idx, d_topk_idx_, (size_t)rows * 64 * sizeof(int));
    l0_.sync();
}

void Qwen4Engine::read_logits_row(int row, float* dst) {
    if (row < 0 || row >= max_decode_batch_)
        throw std::runtime_error("read_logits_row: row out of range");
    if (vocab_local_ <= 0)
        throw std::runtime_error("read_logits_row: rank has an empty vocab shard");
    const float* src = static_cast<const float*>(d_logits_) + (size_t)row * (size_t)vocab_local_;
    l0_.d2h(dst, src, (size_t)vocab_local_ * sizeof(float));
    l0_.sync();
}


void Qwen4Engine::setup_tp_peers(const std::vector<void*>& peer_recv_ptrs,
                                 const std::vector<void*>& peer_flag_ptrs,
                                 const std::vector<void*>& peer_mixed_ptrs,
                                 const std::vector<void*>& peer_state_ptrs,
                                 bool use_peer_p2p) {
    tp_peer_p2p_ = use_peer_p2p;
    tp_peer_recv_host_ = peer_recv_ptrs;
    ze_kernel_indirect_access_flags_t ind =
        ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE | ZE_KERNEL_INDIRECT_ACCESS_FLAG_HOST | ZE_KERNEL_INDIRECT_ACCESS_FLAG_SHARED;
    for (ze_kernel_handle_t k : {k_tp_ar_small_, k_tp_ar_scatter_, k_tp_barrier_, k_tp_ar_reduce_,
                                 k_tp_rs_scatter_, k_tp_rs_reduce_, k_tp_ag_rows_, k_hc_comb_norm_q8_inj_ar_}) {
        ze_check(zeKernelSetIndirectAccess(k, ind), "zeKernelSetIndirectAccess(tp)");
    }
    size_t recv_bytes  = (size_t)2 * tp_size_ * tp_slot_stride_ * 2;
    size_t flag_bytes  = (size_t)tp_size_ * sizeof(uint32_t);
    size_t mixed_bytes = (size_t)tp_slot_stride_ * 2;
    size_t state_bytes = (size_t)tp_slot_stride_ * 4 * 2;
    std::vector<uint64_t> rb(tp_size_), fb(tp_size_), mb(tp_size_), sb(tp_size_);
    for (int r = 0; r < tp_size_; ++r) {
        rb[r] = reinterpret_cast<uint64_t>(peer_recv_ptrs[r]);
        fb[r] = reinterpret_cast<uint64_t>(peer_flag_ptrs[r]);
        mb[r] = reinterpret_cast<uint64_t>(peer_mixed_ptrs[r]);
        sb[r] = reinterpret_cast<uint64_t>(peer_state_ptrs[r]);
        ze_check(zeContextMakeMemoryResident(l0_.context_, l0_.device_, peer_mixed_ptrs[r], mixed_bytes),
                 "zeContextMakeMemoryResident(peer_mixed)");
        ze_check(zeContextMakeMemoryResident(l0_.context_, l0_.device_, peer_state_ptrs[r], state_bytes),
                 "zeContextMakeMemoryResident(peer_state)");
        ze_check(zeContextMakeMemoryResident(l0_.context_, l0_.device_, peer_recv_ptrs[r], recv_bytes),
                 "zeContextMakeMemoryResident(peer_recv)");
        ze_check(zeContextMakeMemoryResident(l0_.context_, l0_.device_, peer_flag_ptrs[r], flag_bytes),
                 "zeContextMakeMemoryResident(peer_flags)");
    }
    l0_.h2d(d_tp_peer_bufs_,  rb.data(), (size_t)tp_size_ * sizeof(uint64_t));
    l0_.h2d(d_tp_peer_flags_, fb.data(), (size_t)tp_size_ * sizeof(uint64_t));
    l0_.h2d(d_tp_peer_mixed_, mb.data(), (size_t)tp_size_ * sizeof(uint64_t));
    l0_.h2d(d_tp_peer_state_, sb.data(), (size_t)tp_size_ * sizeof(uint64_t));
    l0_.sync();
}

void Qwen4Engine::tp_reduce_scatter_rows(void* buf, int M) {
    const int H = cfg_.hidden_size;
    const int max_rows = (M + tp_size_ - 1) / tp_size_;
    const uint32_t gx = (uint32_t)(((size_t)max_rows * H / 8 + 255) / 256);
    l0_.launch(k_tp_rs_scatter_, gx, 1u, 1u, 256u, 1u, 1u,
               buf, d_tp_peer_bufs_, d_tp_epoch_, tp_rank_, tp_size_, M, H, tp_slot_stride_);
    l0_.launch(k_tp_barrier_, 1u, 1u, 1u, 1u, 1u, 1u,
               d_tp_peer_flags_, d_tp_epoch_, d_tp_err_, tp_rank_, tp_size_);
    l0_.launch(k_tp_rs_reduce_, gx, 1u, 1u, 256u, 1u, 1u,
               buf, d_tp_peer_bufs_, d_tp_epoch_, tp_rank_, tp_size_, M, H, tp_slot_stride_);
}

void Qwen4Engine::tp_all_gather_rows(void* src, void* peer_table, int M, int row_elems) {
    const int max_rows = (M + tp_size_ - 1) / tp_size_;
    const uint32_t gx = (uint32_t)(((size_t)max_rows * row_elems / 8 + 255) / 256);
    l0_.launch(k_tp_ag_rows_, gx, 1u, 1u, 256u, 1u, 1u, src, peer_table, tp_rank_, tp_size_, M, row_elems);
    l0_.launch(k_tp_barrier_, 1u, 1u, 1u, 1u, 1u, 1u,
               d_tp_peer_flags_, d_tp_epoch_, d_tp_err_, tp_rank_, tp_size_);
}

void Qwen4Engine::enqueue_tp_allreduce(void* buf, int M) {
    if (tp_size_ <= 1) return;
    int n_elems = M * cfg_.hidden_size;
    if (M <= max_decode_batch_) {
        l0_.launch(k_tp_ar_small_, 1u, 1u, 1u, 256u, 1u, 1u,
                   buf, d_tp_peer_bufs_, d_tp_peer_flags_, d_tp_epoch_, d_tp_err_,
                   tp_rank_, tp_size_, n_elems, tp_slot_stride_);
    } else {
        int slot = (++tp_large_slot_) & 1;
        static const bool force_d2d = (std::getenv("XE_TP_D2D") != nullptr);
        static const bool force_sc  = (std::getenv("XE_TP_SCATTER") != nullptr);
        const bool use_sc = force_sc || (!force_d2d && M <= 1024);
        if (use_sc) {
            uint32_t n_vec_s = (uint32_t)(n_elems >> 3);
            uint32_t gx_s = (n_vec_s + 255u) / 256u;
            l0_.launch(k_tp_ar_scatter_, gx_s, 1u, 1u, 256u, 1u, 1u,
                       buf, d_tp_peer_bufs_, d_tp_epoch_, tp_rank_, tp_size_, n_elems, tp_slot_stride_);
        } else {
            size_t dst_off_bytes = ((size_t)(slot * tp_size_ + tp_rank_)) * (size_t)tp_slot_stride_ * 2;
            size_t copy_bytes = (size_t)n_elems * 2;
            for (int dst = 0; dst < tp_size_; ++dst) {
                if (dst == tp_rank_) continue;
                void* pdst = static_cast<uint8_t*>(tp_peer_recv_host_[dst]) + dst_off_bytes;
                l0_.d2d(pdst, buf, copy_bytes);
            }
        }
        l0_.launch(k_tp_barrier_, 1u, 1u, 1u, 1u, 1u, 1u,
                   d_tp_peer_flags_, d_tp_epoch_, d_tp_err_, tp_rank_, tp_size_);
        uint32_t n_vec = (uint32_t)(n_elems >> 3);
        uint32_t gx = (n_vec + 255u) / 256u;
        l0_.launch(k_tp_ar_reduce_, gx, 1u, 1u, 256u, 1u, 1u,
                   buf, d_tp_peer_bufs_, d_tp_epoch_, use_sc ? -1 : slot, tp_rank_, tp_size_, n_elems, tp_slot_stride_);
    }
}

void Qwen4Engine::copy_host_stage_from(const Qwen4Engine& src, int M) {
    l0_.wait_submission(stage_seq_); // a deferred commit graph still reads h_pos_stage_
    std::memcpy(h_pos_stage_, src.h_pos_stage_, (size_t)M * sizeof(int));
    std::memcpy(h_emb_stage_, src.h_emb_stage_, (size_t)M * cfg_.hidden_size * 2);
    std::memcpy(h_ple_stage_, src.h_ple_stage_, (size_t)M * cfg_.hidden_size * 2);
    mrope_step_active_ = src.mrope_step_active_;
    if (mrope_step_active_) {
        std::memcpy(h_mrope_stage_, src.h_mrope_stage_, (size_t)M * 3u * sizeof(int));
    }
}

void Qwen4Engine::prepare_forward_batch_cl(int M, int bucket, bool compute_lm_head, bool is_verify) {
    pending_cl_ = nullptr;
    last_used_recorded_ = false;
    if (use_graph_replay_ && !mrope_step_active_ && !l0_.ts_enabled_ && active_slot_ >= 0 && active_slot_ < 8 && compute_lm_head && !is_verify && M == 1) {
        if (imm_dirty_) { l0_.sync(); imm_dirty_ = false; }
        pending_cl_ = get_or_record_m1_graph(bucket, /*compute_topk=*/true);
        last_used_recorded_ = true;
        return;
    }
    if (use_graph_replay_ && !l0_.ts_enabled_ && active_slot_ >= 0 && active_slot_ < 8 && compute_lm_head && is_verify && M >= 1 && M <= max_decode_batch_) {
        if (imm_dirty_) { l0_.sync(); imm_dirty_ = false; }
        pending_cl_ = get_or_record_verify_graph(M, bucket, /*compute_topk=*/true);
        last_used_recorded_ = true;
        return;
    }
    if (tp_size_ > 1) {
        if (imm_dirty_) { l0_.sync(); imm_dirty_ = false; }
        // Bounded cache (P1-1): only cache standard chunk / decode sizes so remainder M never leaks CL memory!
        const bool cacheable = !mrope_step_active_ && slots_.empty() && (M == max_batch_ || M <= max_decode_batch_ || M == 512 || M == 1024 || M == 2048);
        if (cacheable) {
            uint64_t key = ((uint64_t)M << 16) | ((uint64_t)bucket << 4) | (compute_lm_head ? 2ULL : 0ULL) | (is_verify ? 1ULL : 0ULL);
            auto it = graph_tp_prefill_.find(key);
            if (it != graph_tp_prefill_.end()) {
                pending_cl_ = it->second;
                last_used_recorded_ = true;
                return;
            }
            if (graph_tp_prefill_.size() < 24) {
                ze_command_list_handle_t cl = l0_.begin_record();
                enqueue_step_body(M, bucket, compute_lm_head, is_verify, /*compute_topk=*/true);
                l0_.end_record(cl);
                graph_tp_prefill_[key] = cl;
                pending_cl_ = cl;
                last_used_recorded_ = true;
                return;
            }
        }
        transient_cl_ = l0_.begin_record();
        enqueue_step_body(M, bucket, compute_lm_head, is_verify, /*compute_topk=*/true);
        l0_.end_record(transient_cl_);
        pending_cl_ = transient_cl_;
        last_used_recorded_ = true;
        return;
    }
    enqueue_step_body(M, bucket, compute_lm_head, is_verify, /*compute_topk=*/true);
    imm_dirty_ = true;
}

void Qwen4Engine::submit_prepared_forward_cl() {
    if (pending_cl_ != nullptr) {
        l0_.submit_recorded(pending_cl_);
        pending_cl_ = nullptr;
    }
}

void Qwen4Engine::submit_forward_batch_async(int M, int bucket, bool compute_lm_head, bool is_verify) {
    prepare_forward_batch_cl(M, bucket, compute_lm_head, is_verify);
    submit_prepared_forward_cl();
}

void Qwen4Engine::finish_forward_batch_sync(int M, bool compute_lm_head, bool is_verify,
                                            int* out_next_tokens, float* dump_last_logits) {
    if (transient_cl_ != nullptr) {
        l0_.sync_queue();
        l0_.destroy_recorded(transient_cl_);
        transient_cl_ = nullptr;
    } else if (last_used_recorded_) {
        l0_.sync_queue();
    } else {
        l0_.sync();
        imm_dirty_ = false;
    }
    topk_ready_ = compute_lm_head;
    if (compute_lm_head && dump_last_logits != nullptr) {
        int lm_M = is_verify ? M : 1;
        void* last_lg = static_cast<float*>(d_logits_) + (size_t)(lm_M - 1) * vocab_local_;
        l0_.d2h(dump_last_logits + vocab_start_, last_lg, (size_t)vocab_local_ * sizeof(float));
        l0_.sync();
    }
    if (compute_lm_head && out_next_tokens != nullptr && tp_size_ == 1) {
        int lm_M = is_verify ? M : 1;
        for (int i = 0; i < lm_M; ++i) out_next_tokens[i] = h_out_tok_[i];
    }
}

void Qwen4Engine::submit_commit_async(int n_commit) {
    if (use_graph_replay_ && !l0_.ts_enabled_ && active_slot_ >= 0 && active_slot_ < 8) {
        if (imm_dirty_) { l0_.sync(); imm_dirty_ = false; }
        l0_.submit_recorded(get_or_record_commit_graph(n_commit));
        last_commit_recorded_ = true;
    } else {
        enqueue_commit_body(n_commit);
        imm_dirty_ = true;
        last_commit_recorded_ = false;
    }
}

void Qwen4Engine::finish_commit_sync() {
    if (last_commit_recorded_) l0_.sync_queue();
    else { l0_.sync(); imm_dirty_ = false; }
}

uint32_t Qwen4Engine::read_tp_err() const {
    if (!d_tp_err_) return 0u;
    return *static_cast<const volatile uint32_t*>(d_tp_err_);
}

void Qwen4Engine::reset_tp_sync_state() {
    if (tp_size_ <= 1) return;
    l0_.sync_queue();
    l0_.sync();
    imm_dirty_ = false;
    if (d_tp_flags_) l0_.memset_zero(d_tp_flags_, (size_t)tp_size_ * sizeof(uint32_t));
    if (d_tp_epoch_) l0_.memset_zero(d_tp_epoch_, 64);
    if (d_hc_cnt_)   l0_.memset_zero(d_hc_cnt_, ((size_t)cfg_.hc_lowrank / 16 + (size_t)cfg_.hidden_size / 128) * sizeof(uint32_t));
    if (d_tp_err_)   std::memset(d_tp_err_, 0, 64);
    tp_large_slot_ = 0;
    l0_.sync();
}

// =========================================================================
// Qwen4TPGroup Implementation
// =========================================================================
Qwen4TPGroup::Qwen4TPGroup(const std::vector<int>& device_indices,
                           bool force_spirv,
                           const std::string& kernel_dir,
                           const std::string& model_dir,
                           const std::string& ngram_path,
                           int max_seq,
                           int max_batch)
    : tp_size_((int)device_indices.size()), max_seq_(max_seq) {
    if (tp_size_ < 1) throw std::runtime_error("Qwen4TPGroup requires >= 1 device");
    l0s_.resize(tp_size_);
    for (int r = 0; r < tp_size_; ++r) {
        ze_context_handle_t shared_ctx = (r == 0) ? nullptr : l0s_[0]->context_;
        l0s_[r] = std::make_unique<L0Runtime>(device_indices[r], shared_ctx);
        if (force_spirv) l0s_[r]->force_spirv_ = true;
    }
    peer_p2p_ = true;
    for (int i = 0; i < tp_size_; ++i) {
        for (int j = 0; j < tp_size_; ++j) {
            if (i != j && !L0Runtime::can_access_peer(*l0s_[i], *l0s_[j])) {
                peer_p2p_ = false;
            }
        }
    }
    if (tp_size_ > 1 && !peer_p2p_) {
        throw std::runtime_error("Fail-closed: zeDeviceCanAccessPeer returned false across selected GPUs");
    }
    std::fprintf(stderr, "[Qwen4-TP%d] Shared L0 context initialized across %d GPUs (peer P2P=%s)\n",
                 tp_size_, tp_size_, peer_p2p_ ? "yes" : "no");

    SafetensorsStore shared_st;
    shared_st.open_dir(model_dir);

    ranks_.resize(tp_size_);
    std::vector<std::thread> loaders;
    std::exception_ptr load_err = nullptr;
    std::mutex err_mu;
    for (int r = 0; r < tp_size_; ++r) {
        loaders.emplace_back([&, r]() {
            try {
                ranks_[r] = std::make_unique<Qwen4Engine>(
                    *l0s_[r], kernel_dir, model_dir, ngram_path, max_seq, max_batch, r, tp_size_, &shared_st);
            } catch (...) {
                std::lock_guard<std::mutex> lk(err_mu);
                if (!load_err) load_err = std::current_exception();
            }
        });
    }
    for (auto& th : loaders) th.join();
    if (load_err) std::rethrow_exception(load_err);

    cfg_ = ranks_[0]->cfg_;
    if (tp_size_ > 1) {
        std::vector<void*> rbufs(tp_size_), fbufs(tp_size_), mbufs(tp_size_), sbufs(tp_size_);
        for (int r = 0; r < tp_size_; ++r) {
            rbufs[r] = ranks_[r]->d_tp_recv_;
            fbufs[r] = ranks_[r]->d_tp_flags_;
            mbufs[r] = ranks_[r]->d_mixed_;
            sbufs[r] = ranks_[r]->d_hc_state_;
        }
        for (int r = 0; r < tp_size_; ++r) {
            ranks_[r]->setup_tp_peers(rbufs, fbufs, mbufs, sbufs, peer_p2p_);
        }
    }
    h_merged_topk_val_.resize((size_t)ranks_[0]->max_decode_batch_ * 64);
    h_merged_topk_idx_.resize((size_t)ranks_[0]->max_decode_batch_ * 64);
}

Qwen4TPGroup::~Qwen4TPGroup() {
    ranks_.clear();
    for (int r = (int)l0s_.size() - 1; r >= 0; --r) {
        l0s_[r].reset();
    }
    l0s_.clear();
}

void Qwen4TPGroup::attach_loop_adapter(const std::string& kernel_dir, const std::string& loop_dir, int loop_depth) {
    if (loop_depth <= 1) return;
    for (auto& rk : ranks_) rk->attach_loop_adapter(kernel_dir, loop_dir, loop_depth);
}

void Qwen4TPGroup::set_use_graph_replay(bool v) {
    use_graph_replay_ = v;
    for (auto& rk : ranks_) rk->use_graph_replay_ = v;
}

void Qwen4TPGroup::warmup_graphs(int max_verify_m, bool include_topk) {
    if (!use_graph_replay_) return;
    if (std::getenv("XE_NO_WARMUP_GRAPHS") != nullptr) return;
    std::vector<std::thread> threads;
    threads.reserve(ranks_.size());
    for (auto& rk : ranks_) {
        threads.emplace_back([&rk, max_verify_m, include_topk]() {
            rk->warmup_graphs(max_verify_m, include_topk);
        });
    }
    for (auto& th : threads) th.join();
}

void Qwen4TPGroup::check_tp_errors() {
    if (tp_size_ <= 1) return;
    int bad_rank = -1;
    uint32_t bad_code = 0;
    for (int r = 0; r < tp_size_; ++r) {
        uint32_t e = ranks_[r]->read_tp_err();
        if (e != 0u) { bad_rank = r; bad_code = e; break; }
    }
    if (bad_rank >= 0) {
        for (int r = 0; r < tp_size_; ++r) ranks_[r]->reset_tp_sync_state();
        throw std::runtime_error("Fail-closed: TP peer barrier timeout on rank " +
                                 std::to_string(bad_rank) + " (err=" + std::to_string(bad_code) +
                                 "); TP sync state reset");
    }
}

void Qwen4TPGroup::set_vision_context(const Qwen4VisionContext& ctx) {
    ranks_[0]->set_vision_context(ctx);
    for (int r = 1; r < tp_size_; ++r) {
        Qwen4VisionContext peer_ctx;
        peer_ctx.mrope_delta = ctx.mrope_delta;
        ranks_[(size_t)r]->set_vision_context(peer_ctx);
    }
}

void Qwen4TPGroup::clear_vision_context() {
    for (auto& rk : ranks_) rk->clear_vision_context();
}

void Qwen4TPGroup::reset_state() {
    for (auto& rk : ranks_) rk->reset_state();
}

size_t Qwen4TPGroup::prefix_snapshot_bytes(int len, bool include_mtp) const {
    size_t bytes = (size_t)len * sizeof(int32_t);
    for (const auto& rank : ranks_) bytes += rank->rank_snapshot_bytes(len, include_mtp);
    return bytes;
}

std::shared_ptr<Q4PrefixEntry> Qwen4TPGroup::capture_prefix_entry(const std::vector<int32_t>& tokens, bool include_mtp) {
    auto entry = std::make_shared<Q4PrefixEntry>();
    entry->tokens = tokens;
    entry->has_mtp = (include_mtp && cfg_.has_mtp);
    entry->mrope_active = ranks_.empty() ? false : ranks_[0]->vision_context_active();
    entry->ranks.resize((size_t)tp_size_);
    std::vector<std::thread> ths;
    std::vector<std::exception_ptr> errs((size_t)tp_size_);
    ths.reserve((size_t)tp_size_);
    for (int r = 0; r < tp_size_; ++r) {
        ths.emplace_back([&, r]() {
            try {
                entry->ranks[(size_t)r] = ranks_[(size_t)r]->capture_rank_snapshot((int)tokens.size(), include_mtp && (r == 0));
            } catch (...) {
                errs[(size_t)r] = std::current_exception();
            }
        });
    }
    for (auto& t : ths) t.join();
    for (auto& e : errs) if (e) std::rethrow_exception(e);
    entry->recompute_bytes();
    return entry;
}

void Qwen4TPGroup::restore_prefix_entry(const Q4PrefixEntry& entry) {
    if ((int)entry.ranks.size() != tp_size_) {
        throw std::runtime_error("Qwen4TPGroup::restore_prefix_entry: rank count mismatch");
    }
    std::vector<std::thread> ths;
    std::vector<std::exception_ptr> errs((size_t)tp_size_);
    ths.reserve((size_t)tp_size_);
    for (int r = 0; r < tp_size_; ++r) {
        ths.emplace_back([&, r]() {
            try {
                ranks_[(size_t)r]->restore_rank_snapshot(entry.ranks[(size_t)r], entry.tokens);
            } catch (...) {
                errs[(size_t)r] = std::current_exception();
            }
        });
    }
    for (auto& t : ths) t.join();
    for (auto& e : errs) if (e) std::rethrow_exception(e);
    last_was_mtp_ = false;
}

std::shared_ptr<Q4PrefixEntry> Qwen4TPGroup::capture_prefix_prefix(const std::vector<int32_t>& prompt, int len,
                                                                    bool include_mtp) {
    if (len <= 0 || len >= (int)prompt.size()) {
        throw std::runtime_error("capture_prefix_prefix: len must be a strict prefix length");
    }
    return capture_prefix_entry(std::vector<int32_t>(prompt.begin(), prompt.begin() + len), include_mtp);
}

void Qwen4TPGroup::forward_batch(const int* tok_ids, const int* positions, int M,
                                 int* out_next_tokens, bool compute_lm_head,
                                 float* dump_last_logits, bool is_verify, bool compute_topk) {
    last_was_mtp_ = false;
    if (tp_size_ == 1) {
        ranks_[0]->forward_batch(tok_ids, positions, M, out_next_tokens, compute_lm_head, dump_last_logits, is_verify,
                                 compute_topk);
        return;
    }
    // tp_size_ > 1 ignores compute_topk: the argmax below comes from the per-rank top-64 lists.
    // 1. Gather host PLE + embeddings ONCE on Rank 0, copy tiny staging buffer to Ranks 1..N-1!
    ranks_[0]->gather_host_inputs(tok_ids, positions[0], M, /*commit_hist=*/!is_verify);
    for (int r = 1; r < tp_size_; ++r) {
        ranks_[r]->copy_host_stage_from(*ranks_[0], M);
    }
    int pos_max = positions[M - 1];
    int bucket  = ranks_[0]->depth_bucket(pos_max);

    // 2. Phase 1: record/prepare CLs on ALL ranks BEFORE submitting any rank (P1-2: zero barrier spin during recording!)
    for (int r = 0; r < tp_size_; ++r) {
        ranks_[r]->prepare_forward_batch_cl(M, bucket, compute_lm_head, is_verify);
    }
    // Phase 2: submit ALL ranks back-to-back asynchronously!
    for (int r = 0; r < tp_size_; ++r) {
        ranks_[r]->submit_prepared_forward_cl();
    }
    // 3. Synchronize all ranks and fail-closed on any TP barrier timeout (P0-2)
    for (int r = 0; r < tp_size_; ++r) {
        ranks_[r]->finish_forward_batch_sync(M, compute_lm_head, is_verify, nullptr, dump_last_logits);
    }
    check_tp_errors();
    if (!compute_lm_head) return;

    // 4. Merge N x 64 local top-K logits on host -> exact global top-64 AND exact global argmax!
    int lm_M = is_verify ? M : 1;
    std::vector<std::pair<float, int>> cand;
    cand.reserve((size_t)tp_size_ * 64);
    for (int m = 0; m < lm_M; ++m) {
        cand.clear();
        for (int r = 0; r < tp_size_; ++r) {
            const float* rv = ranks_[r]->h_topk_val_ + (size_t)m * 64;
            const int*   ri = ranks_[r]->h_topk_idx_ + (size_t)m * 64;
            int voff = ranks_[r]->vocab_start_;
            for (int k = 0; k < 64; ++k) {
                cand.emplace_back(rv[k], ri[k] + voff);
            }
        }
        std::partial_sort(cand.begin(), cand.begin() + 64, cand.end(),
                          [](const auto& a, const auto& b) {
                              if (a.first != b.first) return a.first > b.first;
                              return a.second < b.second;
                          });
        for (int k = 0; k < 64; ++k) {
            h_merged_topk_val_[(size_t)m * 64 + k] = cand[k].first;
            h_merged_topk_idx_[(size_t)m * 64 + k] = cand[k].second;
        }
        if (out_next_tokens) out_next_tokens[m] = cand[0].second;
    }
}

void Qwen4TPGroup::commit_verify(const int* tok_ids, int pos0, int n_commit, bool defer) {
    if (tp_size_ == 1) {
        ranks_[0]->commit_verify(tok_ids, pos0, n_commit, defer);
        return;
    }
    ranks_[0]->gather_host_inputs(tok_ids, pos0, n_commit, /*commit_hist=*/true);
    for (int r = 1; r < tp_size_; ++r) {
        ranks_[r]->copy_host_stage_from(*ranks_[0], n_commit);
    }
    for (int r = 0; r < tp_size_; ++r) ranks_[r]->submit_commit_async(n_commit);
    for (int r = 0; r < tp_size_; ++r) {
        Qwen4Engine& rk = *ranks_[r];
        if (defer && rk.last_commit_recorded_) rk.stage_seq_ = rk.l0_.defer_last_submission();
        else rk.finish_commit_sync();
    }
}

void Qwen4TPGroup::mtp_forward(const int* tok_ids, const int* positions, int M,
                               bool from_target_h, int* out_next_token,
                               bool compute_lm_head, bool compute_topk) {
    // Runs locally on Rank 0 with ZERO cross-GPU exchanges!
    last_was_mtp_ = true;
    ranks_[0]->mtp_forward(tok_ids, positions, M, from_target_h, out_next_token, compute_lm_head, compute_topk);
}

void Qwen4TPGroup::read_topk_logits(int M, int K, float* out_vals, int* out_idxs) {
    if (tp_size_ == 1 || last_was_mtp_) {
        ranks_[0]->read_topk_logits(M, K, out_vals, out_idxs);
        return;
    }
    for (int m = 0; m < M; ++m) {
        std::memcpy(out_vals + (size_t)m * K, h_merged_topk_val_.data() + (size_t)m * 64, (size_t)K * sizeof(float));
        std::memcpy(out_idxs + (size_t)m * K, h_merged_topk_idx_.data() + (size_t)m * 64, (size_t)K * sizeof(int));
    }
}

void Qwen4TPGroup::read_all_logits(float* dst, int rows) {
    if (tp_size_ == 1 || last_was_mtp_) {
        ranks_[0]->read_all_logits(dst, rows);
        return;
    }
    int V = cfg_.vocab_size;
    for (int r = 0; r < tp_size_; ++r) {
        int vs = ranks_[r]->vocab_start_, vl = ranks_[r]->vocab_local_;
        std::vector<float> tmp((size_t)rows * vl);
        ranks_[r]->l0_.d2h(tmp.data(), ranks_[r]->d_logits_, tmp.size() * sizeof(float));
        ranks_[r]->l0_.sync();
        for (int m = 0; m < rows; ++m) {
            std::memcpy(dst + (size_t)m * V + vs, tmp.data() + (size_t)m * vl, (size_t)vl * sizeof(float));
        }
    }
}

void Qwen4TPGroup::read_logits_row(int row, float* dst) {
    // Rows of the MTP draft head live on rank 0 and are full-vocab strided (same rule as read_all_logits).
    if (last_was_mtp_) {
        std::vector<float> tmp((size_t)(row + 1) * cfg_.vocab_size);
        read_all_logits(tmp.data(), row + 1);
        std::memcpy(dst, tmp.data() + (size_t)row * cfg_.vocab_size, (size_t)cfg_.vocab_size * sizeof(float));
        return;
    }
    if (tp_size_ == 1) {
        ranks_[0]->read_logits_row(row, dst);
        return;
    }
    for (int r = 0; r < tp_size_; ++r) {
        ranks_[r]->read_logits_row(row, dst + ranks_[r]->vocab_start_);
    }
}


// =========================================================================
// Multi-Slot Continuous Batching Pool (--max-concurrent C, TP=1 and --tp N)
// =========================================================================
void Qwen4Engine::init_slot_pool(int max_slots) {
    if (max_slots < 1) max_slots = 1;
    if (max_slots > 8) throw std::runtime_error("Fail-closed: Qwen4 slot pool supports at most 8 concurrent slots");
    if ((int)slots_.size() >= max_slots) return;

    int L = total_state_layers();
    size_t kv_per_qsa_local = (size_t)max_seq_ * qsa_hkv_local_ * cfg_.head_dim * 2;
    size_t kpool_bytes = (size_t)((max_seq_ + 3) / 4) * 128 * 2;
    size_t gdn_c_qkv   = (size_t)(2 * gdn_hk_local_ + gdn_hv_local_) * 128;

    int old_n = (int)slots_.size();
    slots_.resize(max_slots);

    // Slot 0 wraps the primary already-allocated buffers -> ZERO extra VRAM at C=1!
    if (old_n == 0) {
        auto& s0 = slots_[0];
        s0.S_state.resize(L, nullptr);
        s0.conv_ring.resize(L, nullptr);
        s0.raw_qkv_save.resize(L, nullptr);
        s0.ab_save.resize(L, nullptr);
        s0.k_cache.resize(L, nullptr);
        s0.v_cache.resize(L, nullptr);
        s0.idx_raw_k_ring.resize(L, nullptr);
        s0.idx_k_pool.resize(L, nullptr);
        for (int l = 0; l < L; ++l) {
            const auto& lw = state_layer(l);
            if (lw.has_ple) s0.ple_conv_ring = lw.ple_conv_ring;
            if (lw.is_linear) {
                s0.S_state[l]      = lw.S_state;
                s0.conv_ring[l]    = lw.conv_ring;
                s0.raw_qkv_save[l] = lw.raw_qkv_save;
                s0.ab_save[l]      = lw.ab_save;
            } else {
                s0.k_cache[l]        = lw.k_cache;
                s0.v_cache[l]        = lw.v_cache;
                s0.idx_raw_k_ring[l] = lw.idx_raw_k_ring;
                s0.idx_k_pool[l]     = lw.idx_k_pool;
            }
        }
        old_n = 1;
    }

    for (int s = old_n; s < max_slots; ++s) {
        auto& st = slots_[s];
        st.S_state.resize(L, nullptr);
        st.conv_ring.resize(L, nullptr);
        st.raw_qkv_save.resize(L, nullptr);
        st.ab_save.resize(L, nullptr);
        st.k_cache.resize(L, nullptr);
        st.v_cache.resize(L, nullptr);
        st.idx_raw_k_ring.resize(L, nullptr);
        st.idx_k_pool.resize(L, nullptr);
        for (int l = 0; l < L; ++l) {
            const auto& lw = state_layer(l);
            if (lw.has_ple) st.ple_conv_ring = l0_.alloc_device(32ULL * 8192 * 2, 64);
            if (lw.is_linear) {
                st.S_state[l]      = l0_.alloc_device((size_t)gdn_hv_local_ * 128 * 128 * 4, 64);
                st.conv_ring[l]    = l0_.alloc_device(16ULL * gdn_c_qkv * 2, 64);
                st.raw_qkv_save[l] = l0_.alloc_device((size_t)max_decode_batch_ * gdn_c_qkv * 2, 64);
                st.ab_save[l]      = l0_.alloc_device((size_t)max_decode_batch_ * (2 * gdn_hv_local_) * 2, 64);
            } else {
                st.k_cache[l]        = l0_.alloc_device(kv_per_qsa_local, 64);
                st.v_cache[l]        = l0_.alloc_device(kv_per_qsa_local, 64);
                st.idx_raw_k_ring[l] = l0_.alloc_device(64ULL * 128 * 2, 64);
                st.idx_k_pool[l]     = l0_.alloc_device(kpool_bytes, 64);
            }
        }
    }
    if (max_slots > 1 && l0_.total_vram_bytes_ > 0) {
        double used_gib = (double)l0_.alloc_device_bytes_ / (1024.0 * 1024.0 * 1024.0);
        double tot_gib  = (double)l0_.total_vram_bytes_  / (1024.0 * 1024.0 * 1024.0);
        if (used_gib > tot_gib - 0.5) {
            std::fprintf(stderr,
                "[Qwen4] WARNING: %d slots x max_seq=%d uses %.2f GiB on %.2f GiB GPU (PCIe spillover likely!). "
                "Reduce --max-seq (e.g. 16384 or 8192) or --max-concurrent, or use --tp 2.\n",
                max_slots, max_seq_, used_gib, tot_gib);
        }
    }
    if (max_slots > 1) {
        std::fprintf(stderr, "[Qwen4] Slot pool ready: %d concurrent slots (max_seq=%d, rank=%d/%d) | total VRAM=%.2f GiB\n",
                     max_slots, max_seq_, tp_rank_, tp_size_,
                     (double)l0_.alloc_device_bytes_ / (1024.0 * 1024.0 * 1024.0));
    }
}

void Qwen4Engine::select_slot(int slot_id) {
    if (slots_.empty()) init_slot_pool(1);
    if (slot_id < 0 || slot_id >= (int)slots_.size())
        throw std::runtime_error("select_slot out of range");
    if (slot_id == active_slot_) return;
    // Save active slot's host token history
    slots_[active_slot_].token_history = std::move(token_history_);
    active_slot_ = slot_id;
    auto& st = slots_[slot_id];
    token_history_ = std::move(st.token_history);
    vision_ctx_ = Qwen4VisionContext{};
    vision_ctx_.mrope_delta = st.mrope_delta;
    for (int l = 0; l < total_state_layers(); ++l) {
        auto& lw = state_layer(l);
        if (lw.has_ple) lw.ple_conv_ring = st.ple_conv_ring;
        if (lw.is_linear) {
            lw.S_state      = st.S_state[l];
            lw.conv_ring    = st.conv_ring[l];
            lw.raw_qkv_save = st.raw_qkv_save[l];
            lw.ab_save      = st.ab_save[l];
        } else {
            lw.k_cache        = st.k_cache[l];
            lw.v_cache        = st.v_cache[l];
            lw.idx_raw_k_ring = st.idx_raw_k_ring[l];
            lw.idx_k_pool     = st.idx_k_pool[l];
        }
    }
}

void Qwen4Engine::reset_slot(int slot_id) {
    select_slot(slot_id);
    reset_state();
}

void Qwen4Engine::gather_multi_slot_host_inputs(const int* slot_ids, const int* tok_ids,
                                                const int* positions, int M) {
    l0_.wait_submission(stage_seq_); // a deferred commit graph still reads h_pos_stage_
    const int H = cfg_.hidden_size;
    // Sync active_slot_'s token_history back before reading across slots
    if (!slots_.empty()) {
        slots_[active_slot_].token_history = token_history_;
    }
    for (int m = 0; m < M; ++m) {
        int s   = slot_ids[m];
        int tid = tok_ids[m];
        int pos = positions[m];
        h_pos_stage_[m] = pos;
        std::memcpy(h_emb_stage_ + (size_t)m * H,
                    h_embed_tokens_.data() + (size_t)tid * H, (size_t)H * 2);
        auto& hist = slots_[s].token_history;
        if ((int)hist.size() < pos) hist.resize(pos, cfg_.eos_token_id);
        if ((int)hist.size() == pos) hist.push_back(tid);
        else hist[pos] = tid;
        ngram_table_.gather_batch(hist.data(), pos, 1, h_ple_stage_ + (size_t)m * H);
    }
    bool any_mrope = false;
    for (int m = 0; m < M; ++m) {
        if (slots_[slot_ids[m]].mrope_delta != 0) { any_mrope = true; break; }
    }
    mrope_step_active_ = any_mrope;
    if (any_mrope) {
        for (int m = 0; m < M; ++m) {
            int rp = positions[m] + slots_[slot_ids[m]].mrope_delta;
            h_mrope_stage_[m * 3 + 0] = rp;
            h_mrope_stage_[m * 3 + 1] = rp;
            h_mrope_stage_[m * 3 + 2] = rp;
        }
    }
    if (!slots_.empty()) {
        token_history_ = slots_[active_slot_].token_history;
    }
}

void Qwen4Engine::enqueue_multi_slot_step_body(const int* slot_ids, const int* positions, int M, bool compute_topk) {
    const int H = cfg_.hidden_size;
    l0_.h2d(d_positions_, h_pos_stage_, (size_t)M * sizeof(int));
    if (mrope_step_active_) l0_.h2d(d_mrope_pos_, h_mrope_stage_, (size_t)M * 3u * sizeof(int));
    l0_.h2d(d_emb_in_,    h_emb_stage_, (size_t)M * H * 2);
    l0_.h2d(d_ple_in_,    h_ple_stage_, (size_t)M * H * 2);

    l0_.launch(k_embed_rep4_, (uint32_t)((H + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
               d_emb_in_, d_hc_state_, H);

    int commit1 = 1, save0 = 0, commit_only0 = 0;

    for (int l = 0; l < cfg_.num_layers; ++l) {
        const auto& lw = layers_[l];
        bool has_prev = (l > 0);
        if (l == cfg_.ple_layer_idx && has_prev) {
            l0_.launch(k_hc_comb_only_, (uint32_t)((H + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
                       d_hc_state_, d_blk_out_, d_hc_inj_, H);
            has_prev = false;

            launch_ple_linear(d_ple_in_, lw.ple_key_proj, d_ple_key_, M, 8192, 2048);
            launch_ple_linear(d_ple_in_, lw.ple_val_proj, d_ple_val_, M, 2048, 2048);
            l0_.launch(k_ple_gate_norm_, 4u, (uint32_t)M, 1, 256, 1, 1,
                       d_ple_key_, d_ple_val_, d_hc_state_, lw.ple_norm_key, lw.ple_norm_query, lw.ple_norm_conv,
                       d_ple_gv_, d_ple_gvn_, H, cfg_.rms_norm_eps);
            for (int m = 0; m < M; ++m) {
                void* gv_m  = static_cast<uint16_t*>(d_ple_gv_)   + (size_t)m * 8192;
                void* gvn_m = static_cast<uint16_t*>(d_ple_gvn_)  + (size_t)m * 8192;
                void* hc_m  = static_cast<uint16_t*>(d_hc_state_) + (size_t)m * 8192;
                void* pos_m = static_cast<int*>(d_positions_)     + m;
                l0_.launch(k_ple_conv_add_, (uint32_t)((8192 + 255) / 256), 1, 1, 256, 1, 1,
                           gv_m, gvn_m, lw.ple_conv1d_w, slots_[slot_ids[m]].ple_conv_ring, hc_m,
                           pos_m, 1, 8192, commit1, commit_only0);
            }
        }

        // Batched Attention HC across ALL M concurrent slots!
        void* rs_a = attn_hc_rot_signs(lw, M);
        void* xr_a = launch_hc(lw.attn_hc, d_hc_state_, d_blk_out_, d_hc_inj_, has_prev, d_mixed_, d_hc_inj_, M, false,
                               rs_a ? d_dense_x_rot_ : nullptr, rs_a);

        if (lw.is_linear) {
            int Hk = gdn_hk_local_, Hv = gdn_hv_local_, ab_stride = 2 * Hv;
            int c_qkv = (2 * Hk + Hv) * 128, in_stride = c_qkv + Hv * 128, z_off = c_qkv;
            // Batched in_proj across ALL M slots!
            launch_linear(lw.in_proj_qkvz, d_mixed_, d_qkvz_, M, xr_a);
            launch_bf16_linear(d_mixed_, lw.in_proj_ab_w, d_ab_, M, ab_stride, H);
            int write1 = 1;
            for (int m = 0; m < M; ++m) {
                auto& sl = slots_[slot_ids[m]];
                void* qkvz_m = static_cast<uint16_t*>(d_qkvz_)     + (size_t)m * in_stride;
                void* qkvc_m = static_cast<uint16_t*>(d_qkv_conv_) + (size_t)m * c_qkv;
                void* ab_m   = static_cast<uint16_t*>(d_ab_)       + (size_t)m * ab_stride;
                void* go_m   = static_cast<uint16_t*>(d_gdn_o_)    + (size_t)m * (Hv * 128);
                void* pos_m  = static_cast<int*>(d_positions_)     + m;
                l0_.launch(k_gdn_conv_, (uint32_t)((c_qkv + 255) / 256), 1, 1, 256, 1, 1,
                           qkvz_m, lw.conv1d_w, sl.conv_ring[l], qkvc_m, d_dummy_, d_dummy_,
                           pos_m, 1, c_qkv, in_stride, 0, 0, commit1, save0);
                l0_.launch(k_gdn_step_, (uint32_t)Hv, 16u, 1, 128, 1, 1,
                           qkvc_m, ab_m, lw.A_log, lw.dt_bias, sl.S_state[l], go_m,
                           1, Hk, Hv, ab_stride, commit1, write1);
            }
            // Batched norm_sigmoid_gate + out_proj + TP AllReduce across ALL M slots!
            l0_.launch(k_gdn_norm_sig_, (uint32_t)Hv, (uint32_t)M, 1, 128, 1, 1,
                       d_gdn_o_, d_qkvz_, lw.gdn_norm_w, d_gdn_y_, z_off, in_stride, Hv, cfg_.rms_norm_eps);
            launch_linear(lw.gdn_out_proj, d_gdn_y_, d_blk_out_, M);
            enqueue_tp_allreduce(d_blk_out_, M);
        } else {
            const int Hq = lw.attn_o_proj.K / cfg_.head_dim;
            const int Hkv = (lw.qkv_gate_proj.N - Hq * 512) / 512;
            const int D = cfg_.head_dim;
            const int gqa = Hq / Hkv;
            const float scale = 1.0f / std::sqrt((float)D);
            const int qkvg_stride = lw.qkv_gate_proj.N;

            // Batched QKV+Gate & Indexer QK projection across ALL M slots!
            launch_linear(lw.qkv_gate_proj, d_mixed_, d_qkv_gate_, M, xr_a);
            launch_bf16_linear(d_mixed_, lw.idx_qk_w, d_idx_qk_, M, 640, H);

            // Per-slot isolated KV store, indexer pool, and attention (supports mixed context depths!)
            for (int m = 0; m < M; ++m) {
                auto& sl = slots_[slot_ids[m]];
                int b_m = depth_bucket(positions[m]);
                int num_splits = bucket_splits(b_m);
                bool use_sparse = (b_m >= 2);
                void* qkvg_m = static_cast<uint16_t*>(d_qkv_gate_) + (size_t)m * qkvg_stride;
                void* q_m    = static_cast<uint16_t*>(d_q_)        + (size_t)m * (Hq * D);
                void* g_m    = static_cast<uint16_t*>(d_gate_)     + (size_t)m * (Hq * D);
                void* ao_m   = static_cast<uint16_t*>(d_attn_out_) + (size_t)m * (Hq * D);
                void* iqk_m  = static_cast<uint16_t*>(d_idx_qk_)   + (size_t)m * 640;
                void* iq_m   = static_cast<uint16_t*>(d_idx_q_)    + (size_t)m * 512;
                void* pos_m  = static_cast<int*>(d_positions_)     + m;

                if (mrope_step_active_) {
                    void* mr_m = static_cast<int*>(d_mrope_pos_) + (size_t)m * 3u;
                    l0_.launch(k_qkv_gate_mrope_, (uint32_t)(Hq + Hkv), 1u, 1, 128, 1, 1,
                               qkvg_m, pos_m, mr_m, d_inv_freq_, lw.q_norm, lw.k_norm,
                               q_m, g_m, sl.k_cache[l], sl.v_cache[l], Hq, Hkv, cfg_.rms_norm_eps);
                } else {
                    l0_.launch(k_qkv_gate_rope_, (uint32_t)(Hq + Hkv), 1u, 1, 128, 1, 1,
                               qkvg_m, pos_m, d_inv_freq_, lw.q_norm, lw.k_norm,
                               q_m, g_m, sl.k_cache[l], sl.v_cache[l], Hq, Hkv, cfg_.rms_norm_eps);
                }
                l0_.launch(k_idx_pool_, 1u, 1u, 1, 64, 1, 1,
                           iqk_m, sl.idx_raw_k_ring[l], d_inv_freq_, lw.idx_k_ln, sl.idx_k_pool[l],
                           pos_m, 1, cfg_.rms_norm_eps);
                l0_.launch(k_idx_qk_prep_, 5u, 1u, 1, 64, 1, 1,
                           iqk_m, pos_m, d_inv_freq_, lw.idx_q_ln, iq_m, sl.idx_raw_k_ring[l], 1, cfg_.rms_norm_eps);

                if (!use_sparse) {
                    l0_.launch(k_attn_dec_s1_, (uint32_t)num_splits, (uint32_t)Hkv, 1u,
                               (uint32_t)(gqa * 16), 1, 1,
                               q_m, sl.k_cache[l], sl.v_cache[l], pos_m,
                               d_mid_o_, d_mid_ml_, ao_m, Hq, Hkv, D, num_splits, 0, 0, scale);
                    if (num_splits > 1) {
                        l0_.launch(k_attn_dec_s2_, (uint32_t)Hq, 1u, 1, 256, 1, 1,
                                   d_mid_o_, d_mid_ml_, ao_m, Hq, D, num_splits);
                    }
                } else {
                    int score_stride = bucket_score_stride(b_m);
                    l0_.launch(k_idx_score_, (uint32_t)((score_stride + 15) / 16), 1u, 1, 256, 1, 1,
                               iq_m, sl.idx_k_pool[l], pos_m, d_idx_scores_, score_stride);
                    l0_.launch(k_idx_topk512_, 1u, 1u, 1, 256, 1, 1,
                               d_idx_scores_, pos_m, d_idx_sel_, score_stride);
                    int sp_splits = std::min(num_splits, 32);
                    l0_.launch(k_qsa_sparse_s1_, (uint32_t)Hkv, (uint32_t)sp_splits, 1u, 128, 1, 1,
                               q_m, sl.k_cache[l], sl.v_cache[l], d_idx_sel_, pos_m,
                               d_mid_o_, d_mid_ml_, Hq, Hkv, sp_splits, scale);
                    l0_.launch(k_attn_dec_s2_, (uint32_t)Hq, 1u, 1, 256, 1, 1,
                               d_mid_o_, d_mid_ml_, ao_m, Hq, D, sp_splits);
                }
            }
            // Batched output gate + o_proj + TP AllReduce across ALL M slots!
            l0_.launch(k_attn_gate_mul_, (uint32_t)((Hq * D + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
                       d_attn_out_, d_gate_, Hq * D);
            launch_linear(lw.attn_o_proj, d_attn_out_, d_blk_out_, M);
            enqueue_tp_allreduce(d_blk_out_, M);
        }

        // Batched MLP HC + Batched MoE + TP AllReduce across ALL M slots!
        void* rs_m = mlp_hc_rot_signs(lw, M);
        void* xr_m = launch_hc(lw.mlp_hc, d_hc_state_, d_blk_out_, d_hc_inj_, true, d_mixed_, d_hc_inj_, M, false,
                               rs_m ? d_moe_x_rot_ : nullptr, rs_m);
        launch_moe(lw, d_mixed_, d_blk_out_, M, xr_m != nullptr);
        enqueue_tp_allreduce(d_blk_out_, M);
    }

    // Final combine + Final Mixer + Batched LM Head across ALL M slots!
    l0_.launch(k_hc_comb_only_, (uint32_t)((H + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
               d_hc_state_, d_blk_out_, d_hc_inj_, H);
    launch_hc(final_mixer_, d_hc_state_, nullptr, nullptr, false, d_mixed_, nullptr, M);
    enqueue_lm_head(d_mixed_, M, /*use_shadow_draft=*/false, compute_topk);
    l0_.d2h(h_out_tok_, d_out_tok_, (size_t)M * sizeof(int));
}

void Qwen4Engine::submit_multi_slot_async(const int* slot_ids, const int* positions, int M, bool compute_topk) {
    if (use_graph_replay_ && !mrope_step_active_ && !l0_.ts_enabled_) {
        if (imm_dirty_) { l0_.sync(); imm_dirty_ = false; }
        // Pack (M, slot_ids[0..7], depth_buckets[0..7], compute_topk) into 64-bit cache key!
        uint64_t key = ((uint64_t)M << 60) | (compute_topk ? (1ULL << 59) : 0ULL);
        for (int m = 0; m < M; ++m) {
            key |= ((uint64_t)(slot_ids[m] & 7) << (m * 3));
            key |= ((uint64_t)(depth_bucket(positions[m]) & 7) << (24 + m * 3));
        }
        auto it = graph_multi_slot_.find(key);
        if (it != graph_multi_slot_.end()) {
            l0_.submit_recorded(it->second);
            return;
        }
        if (graph_multi_slot_.size() < 64) {
            ze_command_list_handle_t cl = l0_.begin_record();
            enqueue_multi_slot_step_body(slot_ids, positions, M, compute_topk);
            l0_.end_record(cl);
            graph_multi_slot_[key] = cl;
            l0_.submit_recorded(cl);
            return;
        }
    }
    if (tp_size_ > 1) {
        if (imm_dirty_) { l0_.sync(); imm_dirty_ = false; }
        transient_cl_ = l0_.begin_record();
        enqueue_multi_slot_step_body(slot_ids, positions, M, compute_topk);
        l0_.end_record(transient_cl_);
        l0_.submit_recorded(transient_cl_);
        return;
    }
    enqueue_multi_slot_step_body(slot_ids, positions, M, compute_topk);
    imm_dirty_ = true;
}

void Qwen4Engine::finish_multi_slot_sync(int M, int* out_next_tokens) {
    if (transient_cl_ != nullptr) {
        l0_.sync_queue();
        l0_.destroy_recorded(transient_cl_);
        transient_cl_ = nullptr;
    } else if ((use_graph_replay_ && !mrope_step_active_ && !l0_.ts_enabled_) || tp_size_ > 1) {
        l0_.sync_queue();
    } else {
        l0_.sync();
        imm_dirty_ = false;
    }
    topk_ready_ = true;
    if (out_next_tokens != nullptr && tp_size_ == 1) {
        for (int i = 0; i < M; ++i) out_next_tokens[i] = h_out_tok_[i];
    }
}

void Qwen4Engine::forward_slots_batch(const int* slot_ids, const int* tok_ids, const int* positions, int M,
                                      int* out_next_tokens, bool compute_topk) {
    if (M <= 0 || M > max_decode_batch_)
        throw std::runtime_error("forward_slots_batch M must be in 1..8 (chunk higher concurrency in batches of 8)");
    gather_multi_slot_host_inputs(slot_ids, tok_ids, positions, M);
    submit_multi_slot_async(slot_ids, positions, M, compute_topk);
    finish_multi_slot_sync(M, out_next_tokens);
}

void Qwen4TPGroup::init_slot_pool(int max_slots) {
    for (auto& rk : ranks_) rk->init_slot_pool(max_slots);
}

void Qwen4TPGroup::select_slot(int slot_id) {
    for (auto& rk : ranks_) rk->select_slot(slot_id);
}

void Qwen4TPGroup::reset_slot(int slot_id) {
    for (auto& rk : ranks_) rk->reset_slot(slot_id);
}

void Qwen4TPGroup::forward_slots_batch(const int* slot_ids, const int* tok_ids, const int* positions, int M,
                                       int* out_next_tokens, bool compute_topk) {
    last_was_mtp_ = false;
    if (tp_size_ == 1) {
        ranks_[0]->forward_slots_batch(slot_ids, tok_ids, positions, M, out_next_tokens, compute_topk);
        return;
    }
    ranks_[0]->gather_multi_slot_host_inputs(slot_ids, tok_ids, positions, M);
    for (int r = 1; r < tp_size_; ++r) ranks_[r]->copy_host_stage_from(*ranks_[0], M);
    for (int r = 0; r < tp_size_; ++r) ranks_[r]->submit_multi_slot_async(slot_ids, positions, M, true);
    for (int r = 0; r < tp_size_; ++r) ranks_[r]->finish_multi_slot_sync(M, nullptr);
    check_tp_errors();

    std::vector<std::pair<float, int>> cand;
    cand.reserve((size_t)tp_size_ * 64);
    for (int m = 0; m < M; ++m) {
        cand.clear();
        for (int r = 0; r < tp_size_; ++r) {
            const float* rv = ranks_[r]->h_topk_val_ + (size_t)m * 64;
            const int*   ri = ranks_[r]->h_topk_idx_ + (size_t)m * 64;
            int voff = ranks_[r]->vocab_start_;
            for (int k = 0; k < 64; ++k) cand.emplace_back(rv[k], ri[k] + voff);
        }
        std::partial_sort(cand.begin(), cand.begin() + 64, cand.end(),
                          [](const auto& a, const auto& b) {
                              if (a.first != b.first) return a.first > b.first;
                              return a.second < b.second;
                          });
        for (int k = 0; k < 64; ++k) {
            h_merged_topk_val_[(size_t)m * 64 + k] = cand[k].first;
            h_merged_topk_idx_[(size_t)m * 64 + k] = cand[k].second;
        }
        if (out_next_tokens) out_next_tokens[m] = cand[0].second;
    }
}

} // namespace xe2
