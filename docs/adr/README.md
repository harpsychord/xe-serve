# xe-serve Architecture Decision Records (ADRs)

All major architectural choices in `xe-serve` are documented here with hardware roofline math (Intel Xe2 Battlemage `bmg_g21`/`bmg_g31`), quantization contracts (`XeBit4`, `XeBit3.6m`, `XeBit3`, native `NVFP4`/`MXFP8`), closed-arm guardrails (`DNR-001..DNR-053`), and explicit peer-review sign-off.

| ADR | Title | Status | Peer Review |
|---|---|---|---|
| [ADR-001](ADR-001-drafting-architecture.md) | Co-Designed Speculative Drafting (`Tier-0 Suffix + Measured Neural Peers + DFlash/DFlash2 + 7-Bucket CaDDTree + Target-Sample Matching`) | **Accepted** | **Signed off** |
| [ADR-002](ADR-002-prefill-m128-xmx.md) | High-Throughput `M=128` XMX Prefill (`W4A8` Dense + Bucketed `W4A16` Digit-DPAS MoE + DPAS Causal Attention) | **Accepted** | **Signed off** |
| [ADR-003](ADR-003-compressed-kv-k8v4-no-dnr051.md) | Topology-Matched KV Compression (`bf16-shared` 2x Lossless & `int8-shared` 3.97x for `k_eq_v`, `FP8-E4M3 K + 4-bit Rotated V` for GQA) | **Accepted** | **Signed off** |
| [ADR-004](ADR-004-engine-abstraction-multimodel-http-tp2.md) | Modular Multi-Model Engine (`LayerKind`, `SequenceState` w/ GDN Rollback, Sampler/HTTP/SSE) | **Accepted** | **Signed off** |
| [ADR-005](ADR-005-inkling2-mini-native-nvfp4-mxfp8-dspark.md) | Native `Inkling-2-Mini` Engine (`NVFP4`/`MXFP8` + Looped `AttnRes` + `Rel-Bias` + `DSpark`) | **Implemented (v0.1.0 / v0.2.0)** | **Signed off** |
| [ADR-006](ADR-006-qwen3-hybrid-gdn-dflash2.md) | Qwen3.5 / Qwen3.8 Hybrid GDN + Full-Attention Engine (`XeBit4`) | **Implemented (v0.1.0 / v0.2.0)** | **Signed off** |
| [ADR-007](ADR-007-all-models-ceiling-dflash2-xebit3.md) | All-Models Ceiling Push: Target XMX Verify, Native `DFlash-2`, Native `XeBit3`/`XeBit3.6m`, and Lossless Leviathan/Chen `DSpark` | **Implemented (v0.2.0)** | **Signed off** |
| [ADR-008](ADR-008-kv-prefix-caching-qwen4-hybrid.md) | KV Prefix Caching for the Qwen4-35B-A3B Hybrid Engine (`Full-State Snapshots + Shared Paged KV Pool + Eviction`) | **Accepted** | **Owner review (Harper Sanford)** |
