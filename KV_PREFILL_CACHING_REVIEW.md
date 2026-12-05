# KV Prefill Caching — Feasibility Review (xe-serve)

**Record status:** pending review — review findings complete, awaiting owner decisions on scope (Section 7)
**Responsible owner:** Harper Sanford
**Author:** X (assistant)
**Created:** 2026-12-04
**Last updated:** 2026-12-04
**Scope:** Whether and how KV prefill caching could be added to xe-serve (`v0.4.0`, commit `9e97dfe`).
**Source:** direct read of the cloned repo at `/home/harpsychord/xe-serve`. This document is a derived view of the repo source; it names the files it relies on and makes no claim about code it has not read.

> This is a review, not a settled decision. Findings are supported by the source files named in
> each section; effort sizings are labelled as inference. Nothing here is approved for
> implementation until the responsible owner reviews it and rules on the open questions in Section 7.

---

## 1. The question

Can xe-serve add **KV prefill caching** — reusing the key/value state produced by the prompt
(prefill) phase so that repeated prompts, or prompts that share a prefix, skip recomputing the
KV for the cached portion?

Three readings of the ask are possible. This review evaluates all three and flags which are
in scope.

- **(A) Prefix / prompt caching** — cache KV by prompt content so an identical or prefix-shared
  prompt reuses KV instead of re-prefilling. (vLLM "automatic prefix caching", SGLang "RadixAttention".)
- **(B) Session / multi-turn KV reuse** — keep the KV of a conversation alive across turns so each
  turn only prefills the new tokens.
- **(C) Persistent KV cache** — spill KV to disk/NVMe and reload across restarts.

**Working interpretation (low-risk assumption):** the user most likely means **(A)** and **(B)** —
the standard "don't recompute the KV for a prompt I've already seen" feature. (C) is noted but
treated as out of scope unless the owner says otherwise. *Correction welcome.*

---

## 2. Current architecture — what exists today

**Confirmed from source.** Files read: `http_server.hpp`, `llama_model.hpp`, `main.cpp`
(session runners + `Qwen4BatchScheduler`), `qwen4_model.cpp` (`reset_state`, `reset_slot`,
`alloc_scratch_and_kv`, slot input gathering). No file below is quoted that was not opened.

### 2.1 The HTTP layer is stateless per request

`GenerateRequest` (`http_server.hpp`) carries `prompt_ids`, `max_tokens`, `sampling`,
`stop_strings`, and an `abort_probe`. There is **no session id, no conversation handle, and no
KV handle**. The server calls a `GenerateFn(req, on_token)` supplied by `main.cpp` for the loaded
model. Every `/v1/chat/completions` call therefore arrives as a fresh prompt with no link to any
earlier request. Multi-turn clients resend the whole history each time.

### 2.2 KV is rebuilt from scratch on every request

Both execution paths begin by discarding prior state:

- Single-session path (`run_gemma4_session` and siblings in `main.cpp`): `engine.reset_state()`
  before the prefill loop.
- Continuous-batching path (`Qwen4BatchScheduler`): `engine_.reset_slot(job->slot_id)` when a job
  is granted a slot (`main.cpp` ~1649), which is `select_slot(slot_id)` + `reset_state()`.

`reset_state` (`qwen4_model.cpp:1290`) memsets the **recurrent** state — Gated DeltaNet `S_state`
and `conv_ring`, the PLE conv ring, and the attention `idx_raw_k_ring`. It does **not** clear the
`k_cache`/`v_cache` buffers; those are simply overwritten position-by-position as the new prompt is
prefilled, and attention is masked by position so stale KV past the current sequence is never read.

### 2.3 Prefill is chunked and position-indexed

Prefill runs in `--prefill-chunk` sized chunks (README examples use `2048`). Each chunk calls
`engine.forward_batch(tok_ids, positions, M, ...)` with `positions[i] = pos + i`, writing KV into
the per-layer device buffers at those positions. The KV layout is a flat device allocation sized to
`max_seq` (`alloc_scratch_and_kv`), e.g. Llama `k_cache/v_cache` as `[max_seq, Hkv, D]` BF16 per
layer, Qwen4 QSA layers as per-layer `k_cache`/`v_cache` device pointers.

### 2.4 No KV-reuse machinery exists

A targeted search for prefix matching, cache-hit logic, radix structures, or KV reuse found
**nothing**. The only `prefix`/`reuse` hits are weight-loading name prefixes, request-id generation,
stop-string handling, `SO_REUSEADDR`, and DFlash-2 *draft* prefixes (unrelated to KV caching). So
KV prefill caching would be a **new capability**, not an extension of an existing one.

### 2.5 Continuous batching already has per-slot state (Qwen4)

`Qwen4BatchScheduler` runs `max_slots_` slots (capped at 8), keeps per-slot `token_history`, and
switches between slots with `select_slot`/`reset_slot`. This is the existing multi-request state
mechanism a cache would have to coexist with.

---

## 3. Per-model KV surface

The model families split into four cacheability classes. This split is the most important finding
for scoping: effort is **not uniform**, and the right first increment depends on which engine is
the target.

| Engine | Models | KV / state structure | Prefix-cache difficulty |
|---|---|---|---|
| `LlamaDenseEngine` | Llama, Qwen2, Qwen3 (dense), Nanbeige, Mistral | Standard GQA causal attention. Per-layer `k_cache`/`v_cache` `[max_seq, Hkv, D]` BF16, position-indexed. KV at position *i* is a pure function of tokens `[0..i]`. | **Low** — the textbook vLLM/SGLang prefix-cache case. |
| `Gemma4Engine` | Gemma-4-26B-A4B | Mixed: 25 sliding-window layers (circular ring `[ring_cap, Hkv, 256]`, `W=1024`) + 5 full-attention layers (linear cache; ADR-003 adds shared-`u` / INT8 / `k8v4` compressed modes). | **Medium** — full layers cache cleanly; SWA layers only retain the last *W* tokens, so the cacheable unit is a window, not an arbitrary prefix. Compressed modes must be cached in stored form. |
| `Qwen3HybridEngine` | Qwen3-hybrid | GDN `linear_attention` layers (recurrent `S_state` FP32 `[Hv,128,128]` + `conv_ring`) interleaved with full-attention layers (`k_cache`/`v_cache` `[max_seq, Hkv, D]`). | **High** — attention layers cache cleanly, but each GDN `S_state` is a cumulative function of the whole prefix and must be snapshotted/restored alongside. This is the roadmap's "live hybrid state snapshots". |
| `Qwen4Engine` | Qwen4-35B-A3B | GDN recurrent layers (`S_state`, `conv_ring`) + QSA sparse-attention layers (`k_cache`/`v_cache` `[max_seq,2,256]` plus `idx_k_pool`, `idx_raw_k_ring`) + MoE + PLE n-gram table + MTP. | **Highest** — everything above, plus a sparse indexer whose selection is query-dependent, plus per-slot state already duplicated for batching. |
| `Inkling2Engine` | Inkling-2-Mini | Attention `k_cache`/`v_cache` plus short-convolution ("sconv") state. | Not fully assessed — has KV but also conv state. Treat as medium until read further. |

The controlling fact: **for a prefix cache to be correct, the cached state at a prefix must be a
pure function of that prefix** (and of the model), independent of what follows and of sampling.
Dense causal attention satisfies this cleanly. GDN layers satisfy it in principle — the recurrent
state is deterministic given the prefix — but require snapshot/restore of `S_state`, which is large
and must stay consistent across the interleaved layers. QSA adds query-dependent sparse selection
on top of ordinary KV.

Sources: `llama_model.hpp`, `gemma4_model.hpp/.cpp` (`is_sliding`, `ring_cap`, `sliding_window`),
`qwen3_hybrid_model.hpp` (`is_linear`, `S_state`, `commit_gdn_state`), `qwen4_model.hpp` (layer
struct, `Q4SlotState`), `qwen4_model.cpp:850-852` (`is_linear` from `layer_types`),
`inkling2_model.hpp`. ADR-003 for Gemma-4 SWA/compressed-KV context.

---

## 4. Integration points

Confirmed locations a cache would touch:

1. **Request admission** — `http_server.cpp` and the `GenerateFn` lambdas in `main.cpp`. Because
   `GenerateRequest` carries no session or cache handle, prefix caching can be done entirely
   server-side by hashing the prompt, with **no API change**. A session-based design (option B) would
   need a new field.
2. **State reset** — `reset_state()` / `reset_slot()` run at the start of every request. A cache
   must change this from "clear everything" to "restore the cached prefix state, then prefill only
   the suffix."
3. **Prefill loop** — the chunked `forward_batch` loops in `main.cpp` (one per model path) and the
   `Qwen4BatchScheduler` prefill step. A cache hit shortens or skips prefill for the cached prefix.
4. **KV buffers** — the per-layer device buffers (`k_cache`/`v_cache`, `S_state`, rings). The
   roadmap's "shared paged KV pool (`--kv-pool-tokens`)" is the intended home for a cache that must
   survive slot turnover.
5. **Existing paged kernels** — `kernels/hf_int4_kernels.cl` already defines paged/block-table
   attention (`hf_tq_decode_stage2`, `hf_tq_lse_merge_bf16`, `hf_tq_dequant_*`, with
   `Block_table`/`Seq_lens` arguments). **No C++ engine references them yet** (verified by grep), so
   they are groundwork, not wiring.

**Strategic context (README, Public Roadmap → "Serving & Memory").** The project already lists this
direction: *"Shared paged KV pool (`--kv-pool-tokens`) ... dynamic prefix caching + live hybrid
state snapshots, compressed `INT8` KV cache for `Qwen4-35B-A3B` ..."*. So KV prefill caching is a
recognized, planned capability, not a novel ask — and the roadmap phrase "live hybrid state
snapshots" confirms the authors already know the GDN recurrent state is the hard part.

---

## 5. Challenges and risks

- **Correctness / bit-exactness.** The project enforces strict parity gates (README: greedy
  `ndiff=0`, `KL=0`). A cache must not change outputs. The key must cover everything that affects
  KV — model identity and the final prompt token ids (after chat template / tool prefill). Any
  mismatch silently corrupts generations.
- **Recurrent hybrid state.** For GDN layers the snapshot is `S_state` (FP32, per layer) plus
  `conv_ring`. Restoring it must be bit-consistent with what a full prefill would have produced.
  This is the hardest correctness surface and why the roadmap pairs "prefix caching" with "live
  hybrid state snapshots."
- **Sliding-window layers.** SWA holds only the last *W* tokens in a ring. A prefix cache for SWA
  is really a window cache; joining a cached window to a new suffix must keep the ring and the
  full-attention layers consistent.
- **Memory budget.** KV is already a large share of VRAM (README VRAM tables grow with context;
  ADR-003 budgets GiB-scale KV at long context). Caching many prefixes multiplies this, so a
  bounded shared pool with eviction is required, not unbounded caching. This is the capacity-vs-hit-
  rate tradeoff the "shared paged KV pool" item targets.
- **Concurrency & TP.** Continuous batching splits state per slot (`Qwen4BatchScheduler`,
  `max_slots_` ≤ 8) and TP shards KV across ranks (`--tp 2`, per-rank `k_cache`/`v_cache`). A cache
  must be slot- and rank-aware.
- **Speculative decoding.** DFlash-2 / MTP keep their own context (`kv_i8`, context rings) and use
  `commit_gdn_state`. A prefix-cache restore must also leave drafter state consistent, or speculative
  acceptance breaks.
- **Cache keying.** KV is sampling-independent, so the key is (model, prompt prefix) — not the
  sampling params. But stop-strings, tool-call prefill, and chat-template differences can change the
  token sequence for the same user intent, so keying must be on final token ids, not raw text.

---

## 6. Effort and recommendation

Rough sizing (**inference, not a committed estimate** — actual effort depends on the parity gates
the project holds and on how much of the paged-kernel groundwork is reused):

- **Option A — prefix caching, dense-attention engines first** (`LlamaDenseEngine`): the
  well-understood pattern. Hash prompt → match the longest cached prefix → restore KV → prefill only
  the suffix. **Smallest, highest-confidence change.** Best first increment.
- **Option B — session / multi-turn KV reuse:** for a stateless API this is largely subsumed by
  Option A — the client resends history and the shared prefix cache-hits. A true session handle
  needs an API change and is not required to capture the benefit.
- **Option C — persistent KV to NVMe:** out of scope for a first increment; adds a storage tier and
  invalidation complexity. Not recommended now.
- **Hybrid GDN engines (Qwen4 / Qwen3-hybrid):** materially harder; requires the "live hybrid state
  snapshot" work. Should follow the dense-engine increment, not lead it.

**Recommendation.** Treat this as the roadmap item it already is. Build Option A for the
dense-attention engines first (lowest risk, clearest win, reuses the position-indexed KV that
already exists), then extend to the SWA/full mix (Gemma-4), then to hybrid GDN via state snapshots.
Wire in the existing paged `hf_tq_*` kernels only when the shared-pool design calls for them. The
owner should decide whether the target is the stateless-API prefix-cache win (recommended) or
something broader.

Sources: README Public Roadmap; `kernels/hf_int4_kernels.cl` (paged kernels); engine sources cited
in Sections 2–3.

---

## 7. Open questions for the owner

1. **Scope** — is the goal the stateless prefix-cache win (Option A), or also sessions (B) /
   persistence (C)?
2. **Target engine** — dense engines first, or is a specific hybrid (Qwen4) the priority?
3. **Memory policy** — is a bounded shared pool with eviction (the roadmap's `--kv-pool-tokens`)
   acceptable, or is unbounded caching wanted?
4. **Disposition** — should this review become an ADR / implementation plan, or stay exploratory?

---

## Change log

- **2026-12-04** — Created skeleton. Repo cloned at `v0.4.0` (`9e97dfe`). Structure surveyed
  (src, kernels, docs, tests).
- **2026-12-04** — Filled Section 2 (current architecture) from source: stateless HTTP layer,
  per-request `reset_state`/`reset_slot`, chunked position-indexed prefill, no existing KV-reuse
  machinery, Qwen4 per-slot batching.
- **2026-12-04** — Completed the review. Filled Sections 3–7: per-model cacheability classes,
  integration points, challenges, effort/recommendation, open questions. Key discoveries: the
  feature is already on the README Public Roadmap ("dynamic prefix caching + live hybrid state
  snapshots", "shared paged KV pool"); paged `hf_tq_*` attention kernels exist in
  `kernels/hf_int4_kernels.cl` but are not yet referenced by any C++ engine; KV-reuse is absent
  from every engine today.