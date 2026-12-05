# ADR-008: KV Prefix Caching for the Qwen4-35B-A3B Hybrid Engine

- **Status:** Accepted — owner review (Harper Sanford), 2026-12-04
- **Date:** 2026-12-04
- **Last updated:** 2026-12-05
- **Scope:** Qwen4-35B-A3B hybrid engine on Intel Xe2. Cross-request reuse of prefill state for the stateless `/v1/chat/completions` API (prefix caching), with a bounded shared KV pool and eviction.
- **Basis:** `KV_PREFILL_CACHING_REVIEW.md` (repo root, 2026-12-04), which this ADR derives from. Source claims cite the files read (`[code]`); design choices are marked `[inferred]`; items needing confirmation are marked `[open]`.

---

## 1. Context

**No KV reuse exists today.** Every request — single-session and continuous-batching alike — begins by discarding prior state (`engine.reset_state()` for single-session, `engine_.reset_slot(slot_id)` for batching) and re-prefills the entire prompt from position 0. `[code: main.cpp, qwen4_model.cpp:1290]`

**The API is stateless.** `GenerateRequest` carries prompt ids, sampling, and stop strings, but no session id, conversation handle, or cache handle. Multi-turn clients resend the whole conversation each turn, so the shared prefix (system prompt, tool definitions, history) is re-prefilled identically on every turn. `[code: http_server.hpp]`

**The target is the served model.** Qwen4-35B-A3B is a hybrid: Gated DeltaNet (GDN) linear-attention layers interleaved with Query-Aware Sparse Attention (QSA) layers, plus MoE, a PLE n-gram table, and MTP speculative decoding. Layer kind is read from `layer_types` (`linear_attention` ⇒ GDN). `[code: qwen4_model.hpp, qwen4_model.cpp:850-852]`

**This is already a planned direction.** The README Public Roadmap lists, under Serving & Memory, "dynamic prefix caching + live hybrid state snapshots" and a "shared paged KV pool (`--kv-pool-tokens`)". The roadmap's "live hybrid state snapshots" wording confirms the authors already treat the recurrent state as the hard part. `[code: README.md]`

**Why it matters.** Prefill cost grows with prompt length and dominates time-to-first-token on long prompts. A shared prefix is recomputed identically on every turn and every request that reuses it; caching it turns O(prompt) prefill into O(suffix). `[inferred]`

---

## 2. Decision

Adopt **server-side prefix caching** keyed on final prompt token ids:

1. On each request, compute the longest prefix of the request's token ids that is already cached.
2. Restore the **full engine state** at that prefix boundary (Section 3 — not just KV).
3. Prefill only the uncached suffix.
4. Store the result in a **bounded shared pool** with eviction.

No API change is required: caching is invisible to clients and keyed on token ids the server already computes. `[inferred]`

---

## 3. The hybrid-state problem — what a prefix snapshot must include

This is the crux of targeting Qwen4, and why the roadmap pairs "prefix caching" with "live hybrid
state snapshots." Qwen4's restorable state is **not** just a KV cache. At a prefix boundary the
engine holds:

| Component | State carried | Why it matters |
|---|---|---|
| GDN (linear-attention) layers | `S_state` (FP32 recurrent matrix), `conv_ring` | Cumulative function of the whole prefix. There is no per-token KV to reuse — the running state *is* the history. |
| QSA (attention) layers | `k_cache`, `v_cache`, `idx_raw_k_ring`, `idx_k_pool` | Position-indexed KV plus the sparse-indexer pool. |
| PLE | conv ring + committed `token_history` | The n-gram table reads committed token history. |
| MTP layer | its own `idx_raw_k_ring` | Cleared in `reset_state` when `has_mtp`. |
| Drafter (DFlash-2 / MTP) | context rings, `kv_i8` | Must stay consistent or speculative acceptance breaks. |

`[code: qwen4_model.cpp reset_state, qwen4_model.hpp layer struct]`

A cache hit that restores only part of this state produces generations that diverge from a full
recompute. The cached unit must therefore be the **complete engine state at the prefix boundary**,
restored atomically. `[inferred]`

Two properties make this tractable:

- **Determinism.** GDN `S_state`, QSA KV, and PLE state are deterministic functions of the token
  prefix (and the model), independent of sampling and of what follows. `[inferred — confirm against
  commit_gdn_state / the GDN kernels]`
- **Existing machinery.** `reset_state` already enumerates and zeroes every one of these components,
  and ADR-004 describes a `SequenceState` with GDN rollback. Snapshot/restore is the inverse of
  reset — it reuses the same component list rather than inventing a new one. `[inferred — ADR-004
  scope per docs/adr/README.md; implementation not yet read]`

---

## 4. Cache key, pool, and eviction

**Key.** `(model identity, token-id prefix)`, block-hashed. The prompt is split into fixed-size
blocks; each block is keyed by its token ids chained with the parent block's hash (the vLLM /
SGLang pattern), which yields longest-prefix matching. Keying is on **final token ids** after
chat-template and tool prefill — never raw text, because different inputs can template to the same
tokens and vice versa. `[inferred]`

**KV is sampling-independent**, so sampling parameters are not part of the key. `[inferred]`

**Pool.** A bounded shared pool sized in tokens (`--kv-pool-tokens`), not unbounded caching. This is
the capacity-vs-hit-rate tradeoff the roadmap item targets. `[inferred]`

**Eviction.** LRU (or similar) over cached blocks when the pool is full. Eviction must never remove
a block a running job is actively using; a pinned/in-use count guards this. `[inferred]`

---

## 5. Integration points

- `reset_state` / `reset_slot` → a restore-from-cache path that selects the cached prefix state
  instead of zeroing.
- The chunked `forward_batch` prefill loops → skip the cached prefix, prefill only the suffix.
- `Qwen4BatchScheduler` → the cache is shared across slots and must be slot-aware.
- Paged `hf_tq_*` kernels (`kernels/hf_int4_kernels.cl`) → wire them in only if the shared-pool
  design needs paged KV. They exist but are not referenced by any C++ engine today. `[code: grep]`

---

## 6. Correctness & parity gates

The project enforces strict bit-exactness (greedy `ndiff=0`, `KL=0`). Therefore:

- A cached-prefix generation MUST be bit-identical to a full recompute of the same prompt, under
  every sampling mode.
- Fail-closed: if a cache hit cannot be validated or restored, fall back to full prefill rather than
  risk divergence.
- The cache never changes outputs; it only changes how much prefill is recomputed.

---

## 7. Verification tests

- **Parity:** identical prompt with cache enabled vs. disabled → bit-identical tokens.
- **Prefix sharing:** two prompts sharing a prefix → the second reuses the cache and is
  bit-identical to full recompute.
- **Suffix divergence:** two prompts sharing a prefix but differing after it → each is bit-identical
  to its own full recompute.
- **Eviction:** force eviction, then re-request → still correct.
- **Concurrency:** multiple simultaneous jobs sharing a prefix.

---

## 8. Out of scope (this ADR)

- Session handles / multi-turn KV reuse as an API feature (Option B) — largely subsumed by prefix
  caching for a stateless API.
- Persistent KV to NVMe across restarts (Option C).
- Extending the cache to the other engines (dense `LlamaDenseEngine`, Gemma-4, Qwen3-hybrid). This
  design is Qwen4-specific; the keying and pool/eviction concepts may generalize later.
- Tensor parallelism (multi-rank). This effort targets single-card (TP=1) delivery and verification only.

---

**Next action:** owner review. If accepted, this becomes the design basis for implementation; a
follow-up ADR or implementation plan would detail the snapshot/restore encoding, pool sizing, and
eviction policy.