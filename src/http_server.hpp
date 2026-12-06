#pragma once
#include "sampler.hpp"
#include "structured_output.hpp"
#include "tokenizer.hpp"
#include "version.hpp"

#include <chrono>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

struct RequestImage {
    std::vector<uint8_t> bytes;
    int grid_h = 0;
    int grid_w = 0;
    int num_tokens = 0;
    uint64_t content_hash = 0;
};

struct GenerateRequest {
    std::vector<int32_t> prompt_ids;
    std::vector<RequestImage> images;
    int max_tokens = 512;
    xe2::SamplingParams sampling;
    std::shared_ptr<xe2::StructuredOutput> structured;
    std::vector<std::string> stop_strings;
    bool stop_on_eos = true;
    // Polled by backends on their owning thread between prefill chunks / queue waits: true means the
    // client is gone or the server is stopping, so the slot can be released before the first token.
    std::function<bool()> abort_probe;
    // Chat requests only: token length of the leading system / developer block (system prompt + tool
    // definitions). The engine ends a prefill chunk there so requests sharing the block restore the
    // Tier-2 prefix-cache state at that boundary; 0 = none (raw completions, CLI prompts).
    int system_prefix_tokens = 0;
    // Index of the first <|image_pad|> token in prompt_ids, or -1 when the request carries no image.
    // Tier-2 prefix caching may only restore or store state at a prefix that ends at or before this
    // index: everything up to it was computed without any vision embedding, so it is safe to reuse for
    // any image, while state at or after one carries that image's embeddings. 0 means the request
    // declared images but no placeholder could be resolved, which fails closed (no reusable prefix).
    // See tests/test_vision_prefix_cache.py gate V3.
    int first_image_pos = -1;
    std::function<void()> on_start;
};

enum class PrefixCacheResult { Disabled, Live, Snapshot, Miss };

struct GenerateStats {
    int prompt_tokens = 0;
    int cached_tokens = 0;
    int prefill_tokens = 0; // Newly computed tokens. May be partial when prefill is cancelled.
    int completion_tokens = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    std::string finish_reason = "stop"; // "stop" or "length"
    int spec_drafted = 0;
    int spec_accepted = 0;
    PrefixCacheResult prefix_result = PrefixCacheResult::Disabled;
};

// Callback invoked for each generated token id. Return false to abort early (e.g. client disconnect or stop string).
using TokenCallback = std::function<bool(int32_t token_id, const xe2::TokenLogprobInfo*)>;

// Backend inference callback provided by main.cpp for the loaded model
using GenerateFn = std::function<GenerateStats(const GenerateRequest& req, TokenCallback on_token)>;

struct HttpServerConfig {
    std::string host = "127.0.0.1";
    int port = 8000;
    std::string cors_origin; // Empty by default (no wildcard CORS on localhost); opt-in via --cors-origin
    std::string model_id;
    std::string model_family;
    std::string device_name;
    double vram_gib = 0.0;
    int max_seq = 4096;
    int max_concurrent = 1;
    size_t max_body_bytes = 64ULL * 1024ULL * 1024ULL; // --max-body-mb (default 64 MiB for Vision & 256K+ prompts)
    std::chrono::milliseconds sse_keep_alive_interval{std::chrono::seconds(30)};
    xe2::SamplingParams default_sampling;
    bool default_thinking = true;
    ThinkEffort default_reasoning_effort = ThinkEffort::High;
    // Empty = no authentication. Otherwise every route except GET /health, GET /v1/health and CORS
    // preflight requires "Authorization: Bearer <api_key>" or "x-api-key: <api_key>" (--api-key / XE_API_KEY / XE_SERVE_API_KEY).
    std::string api_key;
    // Exit the serve loop after this many seconds with no requests in flight (0 = never).
    double idle_exit_seconds = 0.0;
    // True when the backend restores prompt prefixes (reported via GenerateStats::cached_tokens).
    bool prefix_cache = false;
    std::function<uint64_t()> prefix_cache_bytes;
    bool vision = false;
    int vision_vram_mib = 0;
    int loop_depth = 1;
    std::string loop_sha256;
    bool loop_zero_gates = false;
    std::string drafter = "none";
    // CPU-only image header + smart_resize probe (validates image and computes exact merged token count
    // before touching the GPU, so /v1/messages/count_tokens and 400 validation need no GPU lock).
    using VisionProbeFn = std::function<bool(const uint8_t* bytes, size_t len,
                                             int& out_grid_h, int& out_grid_w, int& out_num_tokens,
                                             std::string& err)>;
    VisionProbeFn vision_probe;
    std::string version = XE_SERVE_VERSION;
};

int run_openai_http_server(
    const HttpServerConfig& cfg,
    const Tokenizer& tok,
    GenerateFn generate_fn);
