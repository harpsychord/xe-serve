#include "addons.hpp"
#include "agent_launcher.hpp"
#include "drafter.hpp"
#include "gemma4_model.hpp"
#include "http_server.hpp"
#include "proto_common.hpp"
#include "update_check.hpp"
#include "version.hpp"
#include "inkling2_dspark.hpp"
#include "inkling2_model.hpp"
#include "json_mini.hpp"
#include "llama_model.hpp"
#include "qwen3_hybrid_model.hpp"
#include "qwen3_dflash2.hpp"
#include "qwen4_model.hpp"
#include "qwen4_vision.hpp"
#include "qwen4_adaptive_k.hpp"
#include "qwen4_dflash2.hpp"
#include "sampler.hpp"
#include "checkpoint_inspect.hpp"
#include "cli_config.hpp"
#include "cli_repl.hpp"
#include "qwen4_prefill_checkpoint.hpp"
#include <optional>
#include "tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <condition_variable>
#include <deque>
#include <fstream>
#include <future>
#include <memory>
#include <mutex>
#include <thread>
#include <set>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;

static std::vector<int> parse_csv_ints(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) {
            size_t idx = 0;
            int v = std::stoi(item, &idx);
            if (idx != item.size()) throw std::runtime_error("Invalid token id in CSV: " + item);
            out.push_back(v);
        }
    }
    return out;
}

static std::string resolve_kernel_dir(const std::string& requested, bool explicit_flag) {
    if (explicit_flag) {
        if (!fs::is_directory(requested)) {
            throw std::runtime_error("Explicit --kernels directory does not exist: " + requested);
        }
        return requested;
    }
    if (fs::is_directory("kernels")) return "kernels";
    char exe_buf[4096];
    ssize_t len = ::readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1);
    if (len > 0) {
        exe_buf[len] = '\0';
        fs::path exe_dir = fs::path(exe_buf).parent_path();
        fs::path c1 = exe_dir / "kernels";
        if (fs::is_directory(c1)) return c1.string();
        fs::path c2 = exe_dir.parent_path() / "kernels";
        if (fs::is_directory(c2)) return c2.string();
    }
    throw std::runtime_error("Cannot find kernels/ directory (pass --kernels <dir>)");
}

static std::string default_model_name(const std::string& model_dir) {
    fs::path p(model_dir);
    std::string name = p.filename().string();
    if (name.empty()) name = p.parent_path().filename().string();
    return name.empty() ? "local-model" : name;
}

static std::string detect_model_type(const std::string& model_dir) {
    if (model_dir.size() >= 5) {
        std::string ext = model_dir.substr(model_dir.size() - 5);
        for (char& ch : ext) ch = (char)std::tolower((unsigned char)ch);
        if (ext == ".gguf") {
        throw std::runtime_error(
            "GGUF files are not supported by xe-serve (fail-closed DNR-014). "
            "xe-serve runs native XeBit (XeBit4 / XeBit3.6m / XeBit3) checkpoints for Qwen3.5/3.8, Gemma-4-26B-A4B, and Llama/Nanbeige, "
            "plus native NVFP4/MXFP8 Inkling-2-Mini. For GGUF models, use llama.cpp (SYCL/Vulkan).");
        }
    }
    if (!fs::is_directory(model_dir)) {
        throw std::runtime_error("Model path is not a directory: " + model_dir +
                                 " (pass a HuggingFace-style XeBit or Inkling-2 checkpoint directory containing config.json)");
    }
    std::string cfg_path = model_dir + "/config.json";
    std::ifstream ifs(cfg_path);
    if (!ifs) {
        throw std::runtime_error("Cannot open " + cfg_path +
                                 " (xe-serve expects a native XeBit or Inkling-2 checkpoint directory; GGUF/AWQ/EXL2/raw BF16 are not supported)");
    }
    std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    JsonVal j = JsonParser::parse(txt);
    if (!j.has("model_type") || j.at("model_type").type != JsonVal::String) {
        throw std::runtime_error("Missing string model_type in " + cfg_path);
    }
    return j.at("model_type").as_str();
}

static std::set<int> load_eos_ids(const std::string& model_dir, const std::string& model_type) {
    std::set<int> eos = (model_type == "inkling2_loop") ? std::set<int>{200006} : std::set<int>{1, 106, 50};
    auto try_file = [&](const std::string& path) -> bool {
        std::ifstream ifs(path);
        if (!ifs) return false;
        try {
            std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
            JsonVal j = JsonParser::parse(txt);
            if (j.has("eos_token_id")) {
                eos.clear();
                const auto& v = j.at("eos_token_id");
                if (v.type == JsonVal::Array) {
                    for (const auto& e : v.arr) eos.insert((int)e.as_int());
                } else if (v.type == JsonVal::Number) {
                    eos.insert((int)v.as_int());
                }
                return !eos.empty();
            }
        } catch (...) {}
        return false;
    };
    if (!try_file(model_dir + "/generation_config.json")) {
        try_file(model_dir + "/config.json");
    }
    return eos;
}

static xe2::SamplingParams load_model_card_sampling(const std::string& model_dir) {
    xe2::SamplingParams sp;
    std::string path = model_dir + "/generation_config.json";
    std::ifstream ifs(path);
    if (!ifs) { std::fprintf(stderr, "[sampling] Notice: no generation_config.json found; defaulting to greedy unless --temp is set.\n"); return sp; }
    std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    JsonVal j = JsonParser::parse(txt); // Fail-closed on malformed JSON
    bool do_sample = j.has("do_sample") ? j.at("do_sample").as_bool() : false; // HF default
    if (do_sample) {
        sp.temperature = j.has("temperature") ? (float)j.at("temperature").as_double() : 1.0f;
        sp.top_p = j.has("top_p") ? (float)j.at("top_p").as_double() : 1.0f;
        sp.top_k = j.has("top_k") ? (int)j.at("top_k").as_int() : 0;
    } else {
        sp.temperature = 0.0f;
    }
    return sp;
}

struct SessionIO {
    TokenCallback on_token = nullptr;
    GenerateStats* stats = nullptr;
    bool quiet = false;
    bool print_tokens = true;
    // Polled between prefill chunks: true = client gone / server stopping. Without it a dropped
    // client's whole prefill would still run before the first token callback could notice.
    std::function<bool()> abort_probe = nullptr;
    xe2::StructuredOutput* structured = nullptr;

    bool should_abort() const { return abort_probe && abort_probe(); }
};

static void emit_token_if_cb(const SessionIO& io, int tid, bool& hit_eos, bool is_eos_tok, bool stop_on_eos,
                            const xe2::TokenLogprobInfo* logprobs = nullptr) {
    if (stop_on_eos && is_eos_tok) {
        hit_eos = true;
        return;
    }
    if (io.on_token) {
        if (!io.on_token(tid, logprobs)) hit_eos = true;
    }
}

static void fill_stats(const SessionIO& io, int n_prompt, int n_gen,
                       double prefill_ms, double dec_ms, bool hit_eos,
                       int drafted, int accepted, int cached_tokens = 0) {
    if (!io.stats) return;
    io.stats->prompt_tokens = n_prompt;
    io.stats->cached_tokens = cached_tokens;
    io.stats->prefill_tokens = n_prompt - cached_tokens;
    io.stats->completion_tokens = n_gen;
    io.stats->prefill_ms = prefill_ms;
    io.stats->decode_ms = dec_ms;
    io.stats->finish_reason = hit_eos ? "stop" : "length";
    io.stats->spec_drafted = drafted;
    io.stats->spec_accepted = accepted;
}

// Top of every prefill loop: a client that left (or a server that is stopping) must not keep the
// engine for the rest of a dead prefill. Returns true when the session should end here.
static bool prefill_aborted(const SessionIO& io, int pos, int n_prompt,
                            std::chrono::steady_clock::time_point t_pre0, int cached_tokens = 0) {
    if (!io.should_abort()) return false;
    double prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pre0).count();
    fill_stats(io, n_prompt, 0, prefill_ms, 0.0, true, 0, 0, cached_tokens);
    if (io.stats) io.stats->prefill_tokens = pos - cached_tokens;
    if (!io.quiet) std::printf("[prefill] aborted after %d/%d tokens (client gone)\n", pos, n_prompt);
    return true;
}

static int run_gemma4_session(xe2::Gemma4Engine& engine,
                              const std::vector<int>& prompt,
                              int prefill_chunk,
                              int max_tokens,
                              int suffix_k,
                              bool stop_on_eos,
                              const std::set<int>& eos_ids,
                              const xe2::SamplingParams& sp,
                              const std::string& dump_logits_path,
                              const SessionIO& io = {}) {
    auto is_eos = [&](int tid) { return eos_ids.count(tid) > 0; };
    const int vocab_size = engine.cfg_.vocab_size;
    if (io.structured || sp.reports_logprobs()) suffix_k = 0;
    const bool do_sample = (sp.needs_cpu_selection() || io.structured != nullptr);
    xe2::Sampler sampler(sp, prompt);

    auto t_pre0 = std::chrono::steady_clock::now();
    std::vector<float> logits_host;
    if (do_sample || !dump_logits_path.empty()) {
        logits_host.resize((size_t)std::max(1, suffix_k + 1) * vocab_size);
    }

    int pos = 0;
    int first_tok = 0;
    int n_prompt = (int)prompt.size();
    std::vector<int> positions_buf(std::max(prefill_chunk, 16));
    std::vector<int> prefill_out_toks(std::max(prefill_chunk, 16));
    while (pos < n_prompt) {
        if (prefill_aborted(io, pos, n_prompt, t_pre0)) return 0;
        int chunk = std::min(prefill_chunk, n_prompt - pos);
        bool is_last = (pos + chunk == n_prompt);
        for (int i = 0; i < chunk; ++i) positions_buf[i] = pos + i;
        bool need_logits = is_last && (do_sample || !dump_logits_path.empty());
        engine.forward_batch(&prompt[pos], positions_buf.data(), chunk,
                             is_last ? prefill_out_toks.data() : nullptr,
                             is_last,
                             need_logits ? logits_host.data() : nullptr,
                             false);
        if (is_last) {
            first_tok = do_sample ? xe2::sample_structured_target(sampler, logits_host.data(), vocab_size, sp, io.structured, eos_ids)
                                  : prefill_out_toks[chunk - 1];
        }
        pos += chunk;
    }
    auto t_pre1 = std::chrono::steady_clock::now();
    double prefill_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();

    if (!dump_logits_path.empty()) {
        std::ofstream ofs(dump_logits_path, std::ios::binary);
        if (!ofs) throw std::runtime_error("Cannot open --dump-logits file: " + dump_logits_path);
        ofs.write(reinterpret_cast<const char*>(logits_host.data()), (size_t)vocab_size * sizeof(float));
        if (!io.quiet) std::printf("[dump] Wrote %d FP32 logits to %s\n", vocab_size, dump_logits_path.c_str());
    }

    std::vector<int> gen;
    gen.push_back(first_tok);
    xe2::SuffixDrafter drafter(2, 5);
    drafter.ingest(prompt.data(), prompt.size());
    drafter.ingest(&first_tok, 1);

    if (!io.quiet) {
        std::printf("[sampling] temp=%.2f top_p=%.2f top_k=%d seed=%llu (%s)\n",
                    sp.temperature, sp.top_p, sp.top_k, (unsigned long long)sp.seed,
                    sp.temperature > 0.0f ? "model-card/sampled" : "greedy/exactness-only");
        std::printf("[prefill] %d tokens in %.2f ms (%.1f tok/s), first_tok=%d\n",
                    n_prompt, prefill_ms, n_prompt * 1000.0 / prefill_ms, first_tok);
    }

    int cur_tok = first_tok;
    int decode_steps = 0;
    int total_drafted = 0;
    int total_accepted = 0;
    bool hit_eos = false;
    emit_token_if_cb(io, first_tok, hit_eos, is_eos(first_tok), stop_on_eos, sampler.logprobs(sp));

    auto t_dec0 = std::chrono::steady_clock::now();
    while (!hit_eos && (int)gen.size() < max_tokens && pos < engine.max_seq_) {
        int remaining = max_tokens - (int)gen.size();
        int k_limit = std::min(suffix_k, remaining - 1);
        k_limit = std::min(k_limit, std::max(0, engine.max_seq_ - pos - 2));
        xe2::DraftTree tree;
        if (k_limit > 0) tree = drafter.propose(k_limit);
        int k = tree.num_draft;
        if (k > 0) {
            std::vector<int> v_toks(1 + k), v_pos(1 + k), next_toks(1 + k);
            v_toks[0] = cur_tok;
            v_pos[0] = pos;
            for (int i = 0; i < k; ++i) {
                v_toks[1 + i] = tree.tokens[1 + i];
                v_pos[1 + i] = pos + 1 + i;
            }
            engine.forward_batch(v_toks.data(), v_pos.data(), 1 + k, next_toks.data(), true, nullptr, false);
            int n_acc = 0;
            int bonus = 0;
            if (!do_sample) {
                for (int i = 0; i < k; ++i) {
                    if (next_toks[i] == tree.tokens[1 + i]) ++n_acc;
                    else break;
                }
                bonus = next_toks[n_acc];
            } else if (sp.uses_gpu_topk()) {
                float tk_v[8 * 64];
                int   tk_i[8 * 64];
                engine.read_topk_logits(1 + k, sp.top_k, tk_v, tk_i);
                bool rejected = false;
                for (int i = 0; i < k; ++i) {
                    int repl = 0;
                    if (sampler.verify_draft_token_topk(tk_v + (size_t)i * sp.top_k, tk_i + (size_t)i * sp.top_k,
                                                        sp.top_k, tree.tokens[1 + i], sp, repl)) {
                        ++n_acc;
                    } else {
                        bonus = repl;
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    bonus = sampler.sample_from_topk(tk_v + (size_t)k * sp.top_k, tk_i + (size_t)k * sp.top_k, sp.top_k, sp);
                }
            } else {
                engine.read_all_logits(logits_host.data(), 1 + k);
                bool rejected = false;
                for (int i = 0; i < k; ++i) {
                    const float* row = logits_host.data() + (size_t)i * vocab_size;
                    int repl = 0;
                    if (sampler.verify_draft_token(row, vocab_size, tree.tokens[1 + i], sp, repl)) {
                        ++n_acc;
                    } else {
                        bonus = repl;
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    bonus = sampler.sample_one(logits_host.data() + (size_t)k * vocab_size, vocab_size, sp);
                }
            }
            decode_steps += 1;
            total_drafted += k;
            total_accepted += n_acc;
            for (int i = 0; i < n_acc && (int)gen.size() < max_tokens; ++i) {
                int t = tree.tokens[1 + i];
                gen.push_back(t);
                drafter.ingest(&t, 1);
                emit_token_if_cb(io, t, hit_eos, is_eos(t), stop_on_eos);
                if (hit_eos) break;
            }
            if (!hit_eos && (int)gen.size() < max_tokens) {
                gen.push_back(bonus);
                drafter.ingest(&bonus, 1);
                emit_token_if_cb(io, bonus, hit_eos, is_eos(bonus), stop_on_eos);
            }
            pos += 1 + n_acc;
            cur_tok = bonus;
        } else {
            int next_tok = 0;
            bool gpu_tk = sp.uses_gpu_topk() && !io.structured;
            engine.forward_batch(&cur_tok, &pos, 1, &next_tok, true,
                                 (do_sample && !gpu_tk) ? logits_host.data() : nullptr, false);
            if (gpu_tk) {
                float tk_v[64];
                int   tk_i[64];
                engine.read_topk_logits(1, sp.top_k, tk_v, tk_i);
                next_tok = sampler.sample_from_topk(tk_v, tk_i, sp.top_k, sp);
            } else if (do_sample) {
                next_tok = xe2::sample_structured_target(sampler, logits_host.data(), vocab_size, sp, io.structured, eos_ids);
            }
            decode_steps += 1;
            pos += 1;
            gen.push_back(next_tok);
            drafter.ingest(&next_tok, 1);
            cur_tok = next_tok;
            emit_token_if_cb(io, next_tok, hit_eos, is_eos(next_tok), stop_on_eos, sampler.logprobs(sp));
        }
    }
    auto t_dec1 = std::chrono::steady_clock::now();
    double dec_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    int gen_after_first = (int)gen.size() - 1;
    double tok_s = (gen_after_first > 0 && dec_ms > 0.0) ? (gen_after_first * 1000.0 / dec_ms) : 0.0;

    fill_stats(io, n_prompt, (int)gen.size(), prefill_ms, dec_ms, hit_eos, total_drafted, total_accepted);
    if (!io.quiet) {
        std::printf("\n[decode] %d tokens (%d steps) in %.2f ms -> %.2f tok/s",
                    gen_after_first, decode_steps, dec_ms, tok_s);
        if (total_drafted > 0) {
            std::printf(" [suffix-draft: drafted=%d accepted=%d accept_rate=%.1f%% avg_tok_per_step=%.2f]",
                        total_drafted, total_accepted,
                        100.0 * total_accepted / total_drafted,
                        (double)gen_after_first / std::max(1, decode_steps));
        }
        std::printf("\n");
        if (io.print_tokens) {
            std::printf("[tokens]");
            for (int t : gen) std::printf(" %d", t);
            std::printf("\n");
        }
    }
    return 0;
}

static int run_llama_session(xe2::LlamaDenseEngine& engine,
                             const std::vector<int>& prompt,
                             int prefill_chunk,
                             int max_tokens,
                             int suffix_k,
                             bool stop_on_eos,
                             const std::set<int>& eos_ids,
                             const xe2::SamplingParams& sp,
                             const std::string& dump_logits_path,
                             const SessionIO& io = {}) {
    auto is_eos = [&](int tid) { return eos_ids.count(tid) > 0; };
    const int vocab_size = engine.cfg_.vocab_size;
    if (io.structured || sp.reports_logprobs()) suffix_k = 0;
    const bool do_sample = (sp.needs_cpu_selection() || io.structured != nullptr);
    xe2::Sampler sampler(sp, prompt);

    auto t_pre0 = std::chrono::steady_clock::now();
    std::vector<float> logits_host;
    if (do_sample || !dump_logits_path.empty()) {
        logits_host.resize((size_t)std::max(1, suffix_k + 1) * vocab_size);
    }

    int pos = 0;
    int first_tok = 0;
    int n_prompt = (int)prompt.size();
    std::vector<int> positions_buf(std::max(prefill_chunk, 16));
    std::vector<int> prefill_out_toks(std::max(prefill_chunk, 16));
    while (pos < n_prompt) {
        if (prefill_aborted(io, pos, n_prompt, t_pre0)) return 0;
        int chunk = std::min(prefill_chunk, n_prompt - pos);
        bool is_last = (pos + chunk == n_prompt);
        for (int i = 0; i < chunk; ++i) positions_buf[i] = pos + i;
        bool need_logits = is_last && (do_sample || !dump_logits_path.empty());
        engine.forward_batch(&prompt[pos], positions_buf.data(), chunk,
                             is_last ? prefill_out_toks.data() : nullptr,
                             is_last,
                             need_logits ? logits_host.data() : nullptr);
        if (is_last) {
            first_tok = do_sample ? xe2::sample_structured_target(sampler, logits_host.data(), vocab_size, sp, io.structured, eos_ids)
                                  : prefill_out_toks[chunk - 1];
        }
        pos += chunk;
    }
    auto t_pre1 = std::chrono::steady_clock::now();
    double prefill_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();

    if (!dump_logits_path.empty()) {
        std::ofstream ofs(dump_logits_path, std::ios::binary);
        if (!ofs) throw std::runtime_error("Cannot open --dump-logits file: " + dump_logits_path);
        ofs.write(reinterpret_cast<const char*>(logits_host.data()), (size_t)vocab_size * sizeof(float));
        if (!io.quiet) std::printf("[dump] Wrote %d FP32 logits to %s\n", vocab_size, dump_logits_path.c_str());
    }

    std::vector<int> gen;
    gen.push_back(first_tok);
    xe2::SuffixDrafter drafter(2, 5);
    drafter.ingest(prompt.data(), prompt.size());
    drafter.ingest(&first_tok, 1);

    if (!io.quiet) {
        std::printf("[sampling] temp=%.2f top_p=%.2f top_k=%d seed=%llu (%s)\n",
                    sp.temperature, sp.top_p, sp.top_k, (unsigned long long)sp.seed,
                    sp.temperature > 0.0f ? "model-card/sampled" : "greedy/exactness-only");
        std::printf("[prefill] %d tokens in %.2f ms (%.1f tok/s), first_tok=%d\n",
                    n_prompt, prefill_ms, n_prompt * 1000.0 / prefill_ms, first_tok);
    }

    int cur_tok = first_tok;
    int decode_steps = 0;
    int total_drafted = 0;
    int total_accepted = 0;
    bool hit_eos = false;
    emit_token_if_cb(io, first_tok, hit_eos, is_eos(first_tok), stop_on_eos, sampler.logprobs(sp));

    auto t_dec0 = std::chrono::steady_clock::now();
    while (!hit_eos && (int)gen.size() < max_tokens && pos < engine.max_seq_) {
        int remaining = max_tokens - (int)gen.size();
        int k_limit = std::min(suffix_k, remaining - 1);
        k_limit = std::min(k_limit, std::max(0, engine.max_seq_ - pos - 2));
        xe2::DraftTree tree;
        if (k_limit > 0) tree = drafter.propose(k_limit);
        int k = tree.num_draft;
        if (k > 0) {
            std::vector<int> v_toks(1 + k), v_pos(1 + k), next_toks(1 + k);
            v_toks[0] = cur_tok;
            v_pos[0] = pos;
            for (int i = 0; i < k; ++i) {
                v_toks[1 + i] = tree.tokens[1 + i];
                v_pos[1 + i] = pos + 1 + i;
            }
            engine.forward_batch(v_toks.data(), v_pos.data(), 1 + k, next_toks.data(), true, nullptr);
            int n_acc = 0;
            int bonus = 0;
            if (!do_sample) {
                for (int i = 0; i < k; ++i) {
                    if (next_toks[i] == tree.tokens[1 + i]) ++n_acc;
                    else break;
                }
                bonus = next_toks[n_acc];
            } else if (sp.uses_gpu_topk()) {
                float tk_v[8 * 64];
                int   tk_i[8 * 64];
                engine.read_topk_logits(1 + k, sp.top_k, tk_v, tk_i);
                bool rejected = false;
                for (int i = 0; i < k; ++i) {
                    int repl = 0;
                    if (sampler.verify_draft_token_topk(tk_v + (size_t)i * sp.top_k, tk_i + (size_t)i * sp.top_k,
                                                        sp.top_k, tree.tokens[1 + i], sp, repl)) {
                        ++n_acc;
                    } else {
                        bonus = repl;
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    bonus = sampler.sample_from_topk(tk_v + (size_t)k * sp.top_k, tk_i + (size_t)k * sp.top_k, sp.top_k, sp);
                }
            } else {
                engine.read_all_logits(logits_host.data(), 1 + k);
                bool rejected = false;
                for (int i = 0; i < k; ++i) {
                    const float* row = logits_host.data() + (size_t)i * vocab_size;
                    int repl = 0;
                    if (sampler.verify_draft_token(row, vocab_size, tree.tokens[1 + i], sp, repl)) {
                        ++n_acc;
                    } else {
                        bonus = repl;
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    bonus = sampler.sample_one(logits_host.data() + (size_t)k * vocab_size, vocab_size, sp);
                }
            }
            decode_steps += 1;
            total_drafted += k;
            total_accepted += n_acc;
            for (int i = 0; i < n_acc && (int)gen.size() < max_tokens; ++i) {
                int t = tree.tokens[1 + i];
                gen.push_back(t);
                drafter.ingest(&t, 1);
                emit_token_if_cb(io, t, hit_eos, is_eos(t), stop_on_eos);
                if (hit_eos) break;
            }
            if (!hit_eos && (int)gen.size() < max_tokens) {
                gen.push_back(bonus);
                drafter.ingest(&bonus, 1);
                emit_token_if_cb(io, bonus, hit_eos, is_eos(bonus), stop_on_eos);
            }
            pos += 1 + n_acc;
            cur_tok = bonus;
        } else {
            int next_tok = 0;
            bool gpu_tk = sp.uses_gpu_topk() && !io.structured;
            engine.forward_batch(&cur_tok, &pos, 1, &next_tok, true,
                                 (do_sample && !gpu_tk) ? logits_host.data() : nullptr);
            if (gpu_tk) {
                float tk_v[64];
                int   tk_i[64];
                engine.read_topk_logits(1, sp.top_k, tk_v, tk_i);
                next_tok = sampler.sample_from_topk(tk_v, tk_i, sp.top_k, sp);
            } else if (do_sample) {
                next_tok = xe2::sample_structured_target(sampler, logits_host.data(), vocab_size, sp, io.structured, eos_ids);
            }
            decode_steps += 1;
            pos += 1;
            gen.push_back(next_tok);
            drafter.ingest(&next_tok, 1);
            cur_tok = next_tok;
            emit_token_if_cb(io, next_tok, hit_eos, is_eos(next_tok), stop_on_eos, sampler.logprobs(sp));
        }
    }
    auto t_dec1 = std::chrono::steady_clock::now();
    double dec_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    int gen_after_first = (int)gen.size() - 1;
    double tok_s = (gen_after_first > 0 && dec_ms > 0.0) ? (gen_after_first * 1000.0 / dec_ms) : 0.0;

    fill_stats(io, n_prompt, (int)gen.size(), prefill_ms, dec_ms, hit_eos, total_drafted, total_accepted);
    if (!io.quiet) {
        std::printf("\n[decode] %d tokens (%d steps) in %.2f ms -> %.2f tok/s",
                    gen_after_first, decode_steps, dec_ms, tok_s);
        if (total_drafted > 0) {
            std::printf(" [suffix-draft: drafted=%d accepted=%d accept_rate=%.1f%% avg_tok_per_step=%.2f]",
                        total_drafted, total_accepted,
                        100.0 * total_accepted / total_drafted,
                        (double)gen_after_first / std::max(1, decode_steps));
        }
        std::printf("\n");
        if (io.print_tokens) {
            std::printf("[tokens]");
            for (int t : gen) std::printf(" %d", t);
            std::printf("\n");
        }
    }
    return 0;
}

static int run_qwen3_hybrid_session(xe2::Qwen3HybridEngine& engine,
                                    const std::vector<int>& prompt,
                                    int prefill_chunk,
                                    int max_tokens,
                                    int suffix_k,
                                    bool stop_on_eos,
                                    const std::set<int>& eos_ids,
                                    const xe2::SamplingParams& sp,
                                    const std::string& dump_logits_path,
                                    const SessionIO& io = {}) {
    engine.reset_state();
    auto is_eos = [&](int tid) { return eos_ids.count(tid) > 0; };
    const int vocab_size = engine.cfg_.vocab_size;
    if (io.structured || sp.reports_logprobs()) suffix_k = 0;
    const bool do_sample = (sp.needs_cpu_selection() || io.structured != nullptr);
    xe2::Sampler sampler(sp, prompt);

    auto t_pre0 = std::chrono::steady_clock::now();
    std::vector<float> logits_host;
    if (do_sample || !dump_logits_path.empty()) {
        logits_host.resize((size_t)std::max(1, suffix_k + 1) * vocab_size);
    }

    int pos = 0;
    int first_tok = 0;
    int n_prompt = (int)prompt.size();
    std::vector<int> positions_buf(std::max(prefill_chunk, 16));
    std::vector<int> prefill_out_toks(std::max(prefill_chunk, 16));
    while (pos < n_prompt) {
        if (prefill_aborted(io, pos, n_prompt, t_pre0)) return 0;
        int chunk = std::min(prefill_chunk, n_prompt - pos);
        bool is_last = (pos + chunk == n_prompt);
        for (int i = 0; i < chunk; ++i) positions_buf[i] = pos + i;
        bool need_logits = is_last && (do_sample || !dump_logits_path.empty());
        engine.forward_batch(&prompt[pos], positions_buf.data(), chunk,
                             is_last ? prefill_out_toks.data() : nullptr,
                             is_last,
                             need_logits ? logits_host.data() : nullptr,
                             false);
        if (is_last) {
            first_tok = do_sample ? xe2::sample_structured_target(sampler, logits_host.data(), vocab_size, sp, io.structured, eos_ids)
                                  : prefill_out_toks[chunk - 1];
        }
        pos += chunk;
    }
    auto t_pre1 = std::chrono::steady_clock::now();
    double prefill_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();

    if (!dump_logits_path.empty()) {
        std::ofstream ofs(dump_logits_path, std::ios::binary);
        if (!ofs) throw std::runtime_error("Cannot open --dump-logits file: " + dump_logits_path);
        ofs.write(reinterpret_cast<const char*>(logits_host.data()), (size_t)vocab_size * sizeof(float));
        if (!io.quiet) std::printf("[dump] Wrote %d FP32 logits to %s\n", vocab_size, dump_logits_path.c_str());
    }

    std::vector<int> gen;
    gen.push_back(first_tok);
    xe2::SuffixDrafter drafter(2, 5);
    drafter.ingest(prompt.data(), prompt.size());
    drafter.ingest(&first_tok, 1);

    if (!io.quiet) {
        std::printf("[sampling] temp=%.2f top_p=%.2f top_k=%d seed=%llu (%s)\n",
                    sp.temperature, sp.top_p, sp.top_k, (unsigned long long)sp.seed,
                    sp.temperature > 0.0f ? "model-card/sampled" : "greedy/exactness-only");
        std::printf("[prefill] %d tokens in %.2f ms (%.1f tok/s), first_tok=%d\n",
                    n_prompt, prefill_ms, n_prompt * 1000.0 / prefill_ms, first_tok);
    }

    int cur_tok = first_tok;
    int decode_steps = 0;
    int total_drafted = 0;
    int total_accepted = 0;
    bool hit_eos = false;
    emit_token_if_cb(io, first_tok, hit_eos, is_eos(first_tok), stop_on_eos, sampler.logprobs(sp));

    auto t_dec0 = std::chrono::steady_clock::now();
    while (!hit_eos && (int)gen.size() < max_tokens && pos < engine.max_seq_) {
        int remaining = max_tokens - (int)gen.size();
        int k_limit = std::min(suffix_k, remaining - 1);
        k_limit = std::min(k_limit, std::max(0, engine.max_seq_ - pos - 2));
        xe2::DraftTree tree;
        if (k_limit > 0) tree = drafter.propose(k_limit);
        int k = tree.num_draft;
        if (k > 0) {
            std::vector<int> v_toks(1 + k), v_pos(1 + k), next_toks(1 + k);
            v_toks[0] = cur_tok;
            v_pos[0] = pos;
            for (int i = 0; i < k; ++i) {
                v_toks[1 + i] = tree.tokens[1 + i];
                v_pos[1 + i] = pos + 1 + i;
            }
            engine.forward_batch(v_toks.data(), v_pos.data(), 1 + k, next_toks.data(), true, nullptr, true);
            int n_acc = 0;
            int bonus = 0;
            if (!do_sample) {
                for (int i = 0; i < k; ++i) {
                    if (next_toks[i] == tree.tokens[1 + i]) ++n_acc;
                    else break;
                }
                bonus = next_toks[n_acc];
            } else if (sp.uses_gpu_topk()) {
                float tk_v[8 * 64];
                int   tk_i[8 * 64];
                engine.read_topk_logits(1 + k, sp.top_k, tk_v, tk_i);
                bool rejected = false;
                for (int i = 0; i < k; ++i) {
                    int repl = 0;
                    if (sampler.verify_draft_token_topk(tk_v + (size_t)i * sp.top_k, tk_i + (size_t)i * sp.top_k,
                                                        sp.top_k, tree.tokens[1 + i], sp, repl)) {
                        ++n_acc;
                    } else {
                        bonus = repl;
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    bonus = sampler.sample_from_topk(tk_v + (size_t)k * sp.top_k, tk_i + (size_t)k * sp.top_k, sp.top_k, sp);
                }
            } else {
                engine.read_all_logits(logits_host.data(), 1 + k);
                bool rejected = false;
                for (int i = 0; i < k; ++i) {
                    const float* row = logits_host.data() + (size_t)i * vocab_size;
                    int repl = 0;
                    if (sampler.verify_draft_token(row, vocab_size, tree.tokens[1 + i], sp, repl)) {
                        ++n_acc;
                    } else {
                        bonus = repl;
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    bonus = sampler.sample_one(logits_host.data() + (size_t)k * vocab_size, vocab_size, sp);
                }
            }
            engine.commit_gdn_state(pos, 1 + n_acc);

            decode_steps += 1;
            total_drafted += k;
            total_accepted += n_acc;
            for (int i = 0; i < n_acc && (int)gen.size() < max_tokens; ++i) {
                int t = tree.tokens[1 + i];
                gen.push_back(t);
                drafter.ingest(&t, 1);
                emit_token_if_cb(io, t, hit_eos, is_eos(t), stop_on_eos);
                if (hit_eos) break;
            }
            if (!hit_eos && (int)gen.size() < max_tokens) {
                gen.push_back(bonus);
                drafter.ingest(&bonus, 1);
                emit_token_if_cb(io, bonus, hit_eos, is_eos(bonus), stop_on_eos);
            }
            pos += 1 + n_acc;
            cur_tok = bonus;
        } else {
            int next_tok = 0;
            bool gpu_tk = sp.uses_gpu_topk() && !io.structured;
            engine.forward_batch(&cur_tok, &pos, 1, &next_tok, true,
                                 (do_sample && !gpu_tk) ? logits_host.data() : nullptr, false);
            if (gpu_tk) {
                float tk_v[64];
                int   tk_i[64];
                engine.read_topk_logits(1, sp.top_k, tk_v, tk_i);
                next_tok = sampler.sample_from_topk(tk_v, tk_i, sp.top_k, sp);
            } else if (do_sample) {
                next_tok = xe2::sample_structured_target(sampler, logits_host.data(), vocab_size, sp, io.structured, eos_ids);
            }
            decode_steps += 1;
            pos += 1;
            gen.push_back(next_tok);
            drafter.ingest(&next_tok, 1);
            cur_tok = next_tok;
            emit_token_if_cb(io, next_tok, hit_eos, is_eos(next_tok), stop_on_eos, sampler.logprobs(sp));
        }
    }
    auto t_dec1 = std::chrono::steady_clock::now();
    double dec_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    int gen_after_first = (int)gen.size() - 1;
    double tok_s = (gen_after_first > 0 && dec_ms > 0.0) ? (gen_after_first * 1000.0 / dec_ms) : 0.0;

    fill_stats(io, n_prompt, (int)gen.size(), prefill_ms, dec_ms, hit_eos, total_drafted, total_accepted);
    if (!io.quiet) {
        std::printf("\n[decode] %d tokens (%d steps) in %.2f ms -> %.2f tok/s",
                    gen_after_first, decode_steps, dec_ms, tok_s);
        if (total_drafted > 0) {
            std::printf(" [suffix-draft: drafted=%d accepted=%d accept_rate=%.1f%% avg_tok_per_step=%.2f]",
                        total_drafted, total_accepted,
                        100.0 * total_accepted / total_drafted,
                        (double)gen_after_first / std::max(1, decode_steps));
        }
        std::printf("\n");
        if (io.print_tokens) {
            std::printf("[tokens]");
            for (int t : gen) std::printf(" %d", t);
            std::printf("\n");
        }
    }
    return 0;
}


static int run_qwen3_dflash2_session(xe2::Qwen3HybridEngine& engine,
                                     xe2::Qwen3DFlash2Drafter& dflash2,
                                     const std::vector<int>& prompt,
                                     int prefill_chunk,
                                     int max_tokens,
                                     int draft_k,
                                     bool stop_on_eos,
                                     const std::set<int>& eos_ids,
                                     const xe2::SamplingParams& sp,
                                     const std::string& dump_logits_path,
                                     const SessionIO& io = {}) {
    engine.reset_state();
    dflash2.reset_state();
    auto is_eos = [&](int tid) { return eos_ids.count(tid) > 0; };
    const int vocab_size = engine.cfg_.vocab_size;
    const bool do_sample = sp.needs_cpu_selection();
    const bool use_gpu_topk = sp.uses_gpu_topk();
    const int top_k_df = dflash2.cfg_.selector_top_k;
    xe2::Sampler sampler(sp, prompt);

    auto t_pre0 = std::chrono::steady_clock::now();
    std::vector<float> logits_host;
    if ((do_sample && !use_gpu_topk) || !dump_logits_path.empty()) {
        logits_host.resize((size_t)(1 + draft_k) * vocab_size);
    }
    std::vector<float> tk_val(8ULL * 64);
    std::vector<int>   tk_idx(8ULL * 64);

    int pos = 0;
    int first_tok = 0;
    int n_prompt = (int)prompt.size();
    int ingest_start = std::max(0, n_prompt - dflash2.cfg_.sliding_window);
    std::vector<int> positions_buf(std::max(prefill_chunk, 16));

    while (pos < n_prompt) {
        if (prefill_aborted(io, pos, n_prompt, t_pre0)) return 0;
        int chunk = std::min(prefill_chunk, n_prompt - pos);
        bool is_last = (pos + chunk == n_prompt);
        for (int i = 0; i < chunk; ++i) positions_buf[i] = pos + i;
        std::vector<int> out_toks(chunk, 0);
        bool need_full_logits = is_last && ((do_sample && !use_gpu_topk) || !dump_logits_path.empty());
        engine.forward_batch(&prompt[pos], positions_buf.data(), chunk,
                             is_last ? out_toks.data() : nullptr, is_last,
                             need_full_logits ? logits_host.data() : nullptr,
                             false);
        if (pos + chunk > ingest_start) {
            dflash2.ingest_context(pos, chunk);
        }
        if (is_last) {
            if (!do_sample) {
                first_tok = out_toks[chunk - 1];
            } else if (use_gpu_topk) {
                engine.read_topk_logits(1, sp.top_k, tk_val.data(), tk_idx.data());
                first_tok = sampler.sample_from_topk(tk_val.data(), tk_idx.data(), sp.top_k, sp);
            } else {
                first_tok = sampler.sample_one(logits_host.data(), vocab_size, sp);
            }
        }
        pos += chunk;
    }
    auto t_pre1 = std::chrono::steady_clock::now();
    double prefill_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();

    if (!dump_logits_path.empty()) {
        std::ofstream ofs(dump_logits_path, std::ios::binary);
        if (!ofs) throw std::runtime_error("Cannot open --dump-logits file: " + dump_logits_path);
        ofs.write(reinterpret_cast<const char*>(logits_host.data()), (size_t)vocab_size * sizeof(float));
    }

    std::vector<int> gen;
    gen.push_back(first_tok);
    if (!io.quiet) {
        std::printf("[sampling] temp=%.2f top_p=%.2f top_k=%d seed=%llu (%s)\n",
                    sp.temperature, sp.top_p, sp.top_k, (unsigned long long)sp.seed,
                    sp.temperature > 0.0f ? "model-card/sampled" : "greedy/exactness-only");
        std::printf("[prefill] %d tokens in %.2f ms (%.1f tok/s), first_tok=%d\n",
                    n_prompt, prefill_ms, n_prompt * 1000.0 / prefill_ms, first_tok);
    }

    int cur_tok = first_tok;
    int decode_steps = 0;
    int total_drafted = 0;
    int total_accepted = 0;
    double draft_ms = 0.0, verify_ms = 0.0, sample_ms = 0.0, commit_ms = 0.0;
    bool hit_eos = false;
    emit_token_if_cb(io, first_tok, hit_eos, is_eos(first_tok), stop_on_eos);

    int draft_toks[8];
    int verify_toks[8];
    int verify_pos[8];
    int next_toks[8];
    std::vector<int>   q_ids(8ULL * top_k_df);
    std::vector<float> q_probs(8ULL * top_k_df);

    auto t_dec0 = std::chrono::steady_clock::now();
    while (!hit_eos && (int)gen.size() < max_tokens && pos < engine.max_seq_) {
        int remaining = max_tokens - (int)gen.size();
        int k = std::min(draft_k, std::min(dflash2.cfg_.block_size - 1, remaining - 1));
        if (pos + 1 + k >= engine.max_seq_) {
            k = std::max(0, engine.max_seq_ - pos - 2);
        }

        if (k <= 0) {
            auto tv0 = std::chrono::steady_clock::now();
            int next_tok = 0;
            engine.forward_batch(&cur_tok, &pos, 1, &next_tok, true,
                                 (do_sample && !use_gpu_topk) ? logits_host.data() : nullptr, false);
            auto tv1 = std::chrono::steady_clock::now();
            verify_ms += std::chrono::duration<double, std::milli>(tv1 - tv0).count();
            if (do_sample) {
                if (use_gpu_topk) {
                    engine.read_topk_logits(1, sp.top_k, tk_val.data(), tk_idx.data());
                    next_tok = sampler.sample_from_topk(tk_val.data(), tk_idx.data(), sp.top_k, sp);
                } else {
                    next_tok = sampler.sample_one(logits_host.data(), vocab_size, sp);
                }
            }
            decode_steps += 1;
            pos += 1;
            gen.push_back(next_tok);
            cur_tok = next_tok;
            emit_token_if_cb(io, next_tok, hit_eos, is_eos(next_tok), stop_on_eos);
            continue;
        }

        auto td0 = std::chrono::steady_clock::now();
        dflash2.propose(cur_tok, pos, k, sp, sampler, draft_toks,
                        do_sample ? q_ids.data() : nullptr,
                        do_sample ? q_probs.data() : nullptr);
        auto td1 = std::chrono::steady_clock::now();
        draft_ms += std::chrono::duration<double, std::milli>(td1 - td0).count();

        verify_toks[0] = cur_tok;
        verify_pos[0] = pos;
        for (int i = 0; i < k; ++i) {
            verify_toks[1 + i] = draft_toks[i];
            verify_pos[1 + i] = pos + 1 + i;
        }

        auto tv0 = std::chrono::steady_clock::now();
        engine.forward_batch(verify_toks, verify_pos, 1 + k, next_toks, true, nullptr, true);
        auto tv1 = std::chrono::steady_clock::now();
        verify_ms += std::chrono::duration<double, std::milli>(tv1 - tv0).count();

        int n_acc = 0;
        int bonus = 0;
        if (!do_sample) {
            for (int i = 0; i < k; ++i) {
                if (next_toks[i] == draft_toks[i]) ++n_acc;
                else break;
            }
            bonus = next_toks[n_acc];
        } else {
            auto ts0 = std::chrono::steady_clock::now();
            bool rejected = false;
            if (use_gpu_topk) {
                engine.read_topk_logits(1 + k, sp.top_k, tk_val.data(), tk_idx.data());
                for (int i = 0; i < k; ++i) {
                    int repl = 0;
                    if (sampler.verify_draft_token_dist_topk(
                            tk_val.data() + i * sp.top_k, tk_idx.data() + i * sp.top_k, sp.top_k,
                            draft_toks[i],
                            q_ids.data() + i * top_k_df, q_probs.data() + i * top_k_df, top_k_df,
                            sp, repl)) {
                        ++n_acc;
                    } else {
                        bonus = repl;
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    bonus = sampler.sample_from_topk(
                        tk_val.data() + k * sp.top_k, tk_idx.data() + k * sp.top_k, sp.top_k, sp);
                }
            } else {
                engine.read_all_logits(logits_host.data(), 1 + k);
                for (int i = 0; i < k; ++i) {
                    const float* row = logits_host.data() + (size_t)i * vocab_size;
                    int repl = 0;
                    if (sampler.verify_draft_token_dist(
                            row, vocab_size, draft_toks[i],
                            q_ids.data() + i * top_k_df, q_probs.data() + i * top_k_df, top_k_df,
                            sp, repl)) {
                        ++n_acc;
                    } else {
                        bonus = repl;
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    bonus = sampler.sample_one(logits_host.data() + (size_t)k * vocab_size, vocab_size, sp);
                }
            }
            auto ts1 = std::chrono::steady_clock::now();
            sample_ms += std::chrono::duration<double, std::milli>(ts1 - ts0).count();
        }

        decode_steps += 1;
        total_drafted += k;
        total_accepted += n_acc;

        int n_commit = n_acc + 1;
        auto tc0 = std::chrono::steady_clock::now();
        engine.commit_gdn_state(pos, n_commit);
        dflash2.ingest_context(pos, n_commit);
        auto tc1 = std::chrono::steady_clock::now();
        commit_ms += std::chrono::duration<double, std::milli>(tc1 - tc0).count();

        for (int i = 0; i < n_acc && (int)gen.size() < max_tokens; ++i) {
            gen.push_back(draft_toks[i]);
            emit_token_if_cb(io, draft_toks[i], hit_eos, is_eos(draft_toks[i]), stop_on_eos);
            if (hit_eos) break;
        }
        if (!hit_eos && (int)gen.size() < max_tokens) {
            gen.push_back(bonus);
            emit_token_if_cb(io, bonus, hit_eos, is_eos(bonus), stop_on_eos);
        }
        pos += n_commit;
        cur_tok = bonus;
    }

    auto t_dec1 = std::chrono::steady_clock::now();
    double dec_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    int gen_after_first = (int)gen.size() - 1;
    double tok_s = (gen_after_first > 0 && dec_ms > 0.0) ? (gen_after_first * 1000.0 / dec_ms) : 0.0;

    fill_stats(io, n_prompt, (int)gen.size(), prefill_ms, dec_ms, hit_eos, total_drafted, total_accepted);
    if (!io.quiet) {
        std::printf("\n[decode] %d tokens (%d steps) in %.2f ms -> %.2f tok/s",
                    gen_after_first, decode_steps, dec_ms, tok_s);
        if (total_drafted > 0) {
            std::printf(" [dflash2-K%d: drafted=%d accepted=%d accept_rate=%.1f%% avg_tok_per_step=%.2f | draft=%.2fms verify=%.2fms sample=%.2fms commit=%.2fms]",
                        draft_k, total_drafted, total_accepted,
                        100.0 * total_accepted / total_drafted,
                        (double)gen_after_first / std::max(1, decode_steps),
                        draft_ms / std::max(1, decode_steps),
                        verify_ms / std::max(1, decode_steps),
                        sample_ms / std::max(1, decode_steps),
                        commit_ms / std::max(1, decode_steps));
        }
        std::printf("\n");
        if (io.print_tokens) {
            std::printf("[tokens]");
            for (int t : gen) std::printf(" %d", t);
            std::printf("\n");
        }
    }
    return 0;
}

static int run_inkling2_session(xe2::Inkling2Engine& engine,
                                const std::vector<int>& prompt,
                                int prefill_chunk,
                                int max_tokens,
                                int suffix_k,
                                bool stop_on_eos,
                                const std::set<int>& eos_ids,
                                const xe2::SamplingParams& sp,
                                const std::string& dump_logits_path,
                                const SessionIO& io = {}) {
    engine.reset_state();
    auto is_eos = [&](int tid) { return eos_ids.count(tid) > 0; };
    const int vocab_size = engine.cfg_.unpadded_vocab_size;
    if (io.structured || sp.reports_logprobs()) suffix_k = 0;
    const bool do_sample = (sp.needs_cpu_selection() || io.structured != nullptr);
    xe2::Sampler sampler(sp, prompt);

    auto t_pre0 = std::chrono::steady_clock::now();
    std::vector<float> logits_host;
    if (do_sample || !dump_logits_path.empty()) {
        logits_host.resize((size_t)std::max(1, suffix_k + 1) * vocab_size);
    }

    int pos = 0;
    int first_tok = 0;
    int n_prompt = (int)prompt.size();
    std::vector<int> positions_buf(std::max(prefill_chunk, 16));
    while (pos < n_prompt) {
        if (prefill_aborted(io, pos, n_prompt, t_pre0)) return 0;
        int chunk = std::min(prefill_chunk, n_prompt - pos);
        bool is_last = (pos + chunk == n_prompt);
        for (int i = 0; i < chunk; ++i) positions_buf[i] = pos + i;
        int out_tok = 0;
        bool need_logits = is_last && (do_sample || !dump_logits_path.empty());
        engine.forward_batch(&prompt[pos], positions_buf.data(), chunk,
                             is_last ? &out_tok : nullptr, false,
                             need_logits ? logits_host.data() : nullptr,
                             false, false);
        if (is_last) {
            first_tok = do_sample ? xe2::sample_structured_target(sampler, logits_host.data(), vocab_size, sp, io.structured, eos_ids) : out_tok;
        }
        pos += chunk;
    }
    auto t_pre1 = std::chrono::steady_clock::now();
    double prefill_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();

    if (!dump_logits_path.empty()) {
        std::ofstream ofs(dump_logits_path, std::ios::binary);
        if (!ofs) throw std::runtime_error("Cannot open --dump-logits file: " + dump_logits_path);
        ofs.write(reinterpret_cast<const char*>(logits_host.data()), (size_t)vocab_size * sizeof(float));
        if (!io.quiet) std::printf("[dump] Wrote %d FP32 logits to %s\n", vocab_size, dump_logits_path.c_str());
    }

    std::vector<int> gen;
    gen.push_back(first_tok);
    xe2::SuffixDrafter drafter(2, 5);
    drafter.ingest(prompt.data(), prompt.size());
    drafter.ingest(&first_tok, 1);

    if (!io.quiet) {
        std::printf("[sampling] temp=%.2f top_p=%.2f top_k=%d seed=%llu (%s)\n",
                    sp.temperature, sp.top_p, sp.top_k, (unsigned long long)sp.seed,
                    sp.temperature > 0.0f ? "model-card/sampled" : "greedy/exactness-only");
        std::printf("[prefill] %d tokens in %.2f ms (%.1f tok/s), first_tok=%d\n",
                    n_prompt, prefill_ms, n_prompt * 1000.0 / prefill_ms, first_tok);
    }

    int cur_tok = first_tok;
    int decode_steps = 0;
    int total_drafted = 0;
    int total_accepted = 0;
    bool hit_eos = false;
    emit_token_if_cb(io, first_tok, hit_eos, is_eos(first_tok), stop_on_eos, sampler.logprobs(sp));

    auto t_dec0 = std::chrono::steady_clock::now();
    while (!hit_eos && (int)gen.size() < max_tokens && pos < engine.max_seq_) {
        int remaining = max_tokens - (int)gen.size();
        int k_limit = std::min(suffix_k, remaining - 1);
        k_limit = std::min(k_limit, std::max(0, engine.max_seq_ - pos - 2));
        xe2::DraftTree tree;
        if (k_limit > 0) tree = drafter.propose(k_limit);
        int k = tree.num_draft;
        if (k > 0) {
            std::vector<int> v_toks(1 + k), v_pos(1 + k), next_toks(1 + k);
            v_toks[0] = cur_tok;
            v_pos[0] = pos;
            for (int i = 0; i < k; ++i) {
                v_toks[1 + i] = tree.tokens[1 + i];
                v_pos[1 + i] = pos + 1 + i;
            }
            engine.forward_batch(v_toks.data(), v_pos.data(), 1 + k, next_toks.data(), true, nullptr, true, false);
            int n_acc = 0;
            int bonus = 0;
            if (!do_sample) {
                for (int i = 0; i < k; ++i) {
                    if (next_toks[i] == tree.tokens[1 + i]) ++n_acc;
                    else break;
                }
                bonus = next_toks[n_acc];
            } else {
                engine.read_all_logits(logits_host.data(), 1 + k);
                bool rejected = false;
                for (int i = 0; i < k; ++i) {
                    const float* row = logits_host.data() + (size_t)i * vocab_size;
                    int repl = 0;
                    if (sampler.verify_draft_token(row, vocab_size, tree.tokens[1 + i], sp, repl)) {
                        ++n_acc;
                    } else {
                        bonus = repl;
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    bonus = sampler.sample_one(logits_host.data() + (size_t)k * vocab_size, vocab_size, sp);
                }
            }
            decode_steps += 1;
            total_drafted += k;
            total_accepted += n_acc;
            for (int i = 0; i < n_acc && (int)gen.size() < max_tokens; ++i) {
                int t = tree.tokens[1 + i];
                gen.push_back(t);
                drafter.ingest(&t, 1);
                emit_token_if_cb(io, t, hit_eos, is_eos(t), stop_on_eos);
                if (hit_eos) break;
            }
            if (!hit_eos && (int)gen.size() < max_tokens) {
                gen.push_back(bonus);
                drafter.ingest(&bonus, 1);
                emit_token_if_cb(io, bonus, hit_eos, is_eos(bonus), stop_on_eos);
            }
            pos += 1 + n_acc;
            cur_tok = bonus;
        } else {
            int next_tok = 0;
            engine.forward_batch(&cur_tok, &pos, 1, &next_tok, false,
                                 do_sample ? logits_host.data() : nullptr, false, false);
            if (do_sample) next_tok = xe2::sample_structured_target(sampler, logits_host.data(), vocab_size, sp, io.structured, eos_ids);
            decode_steps += 1;
            pos += 1;
            gen.push_back(next_tok);
            drafter.ingest(&next_tok, 1);
            cur_tok = next_tok;
            emit_token_if_cb(io, next_tok, hit_eos, is_eos(next_tok), stop_on_eos, sampler.logprobs(sp));
        }
    }
    auto t_dec1 = std::chrono::steady_clock::now();
    double dec_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    int gen_after_first = (int)gen.size() - 1;
    double tok_s = (gen_after_first > 0 && dec_ms > 0.0) ? (gen_after_first * 1000.0 / dec_ms) : 0.0;

    fill_stats(io, n_prompt, (int)gen.size(), prefill_ms, dec_ms, hit_eos, total_drafted, total_accepted);
    if (!io.quiet) {
        std::printf("\n[decode] %d tokens (%d steps) in %.2f ms -> %.2f tok/s",
                    gen_after_first, decode_steps, dec_ms, tok_s);
        if (total_drafted > 0) {
            std::printf(" [suffix-draft: drafted=%d accepted=%d accept_rate=%.1f%% avg_tok_per_step=%.2f]",
                        total_drafted, total_accepted,
                        100.0 * total_accepted / total_drafted,
                        (double)gen_after_first / std::max(1, decode_steps));
        }
        std::printf("\n");
        if (io.print_tokens) {
            std::printf("[tokens]");
            for (int t : gen) std::printf(" %d", t);
            std::printf("\n");
        }
    }
    return 0;
}

static int run_inkling2_dspark_session(xe2::Inkling2Engine& engine,
                                       xe2::Inkling2DSparkDrafter& dspark,
                                       const std::vector<int>& prompt,
                                       int prefill_chunk,
                                       int max_tokens,
                                       int dspark_k,
                                       bool stop_on_eos,
                                       const std::set<int>& eos_ids,
                                       const xe2::SamplingParams& sp,
                                       const std::string& dump_logits_path,
                                       const SessionIO& io = {}) {
    engine.reset_state();
    auto is_eos = [&](int tid) { return eos_ids.count(tid) > 0; };
    const int vocab_size = engine.cfg_.unpadded_vocab_size;
    const bool do_sample = sp.needs_cpu_selection();
    xe2::Sampler sampler(sp, prompt);

    auto t_pre0 = std::chrono::steady_clock::now();
    std::vector<float> logits_host;
    if (do_sample || !dump_logits_path.empty()) {
        logits_host.resize((size_t)(1 + dspark_k) * vocab_size);
    }

    int pos = 0;
    int first_tok = 0;
    int n_prompt = (int)prompt.size();
    std::vector<int> positions_buf(std::max(prefill_chunk, 16));
    while (pos < n_prompt) {
        if (prefill_aborted(io, pos, n_prompt, t_pre0)) return 0;
        int chunk = std::min(prefill_chunk, n_prompt - pos);
        bool is_last = (pos + chunk == n_prompt);
        for (int i = 0; i < chunk; ++i) positions_buf[i] = pos + i;
        int out_tok = 0;
        bool need_logits = is_last && (do_sample || !dump_logits_path.empty());
        engine.forward_batch(&prompt[pos], positions_buf.data(), chunk,
                             is_last ? &out_tok : nullptr, false,
                             need_logits ? logits_host.data() : nullptr,
                             false, true);
        dspark.ingest_taps(chunk, pos);
        if (is_last) {
            first_tok = do_sample ? sampler.sample_one(logits_host.data(), vocab_size, sp) : out_tok;
        }
        pos += chunk;
    }
    auto t_pre1 = std::chrono::steady_clock::now();
    double prefill_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();

    if (!dump_logits_path.empty()) {
        std::ofstream ofs(dump_logits_path, std::ios::binary);
        if (!ofs) throw std::runtime_error("Cannot open --dump-logits file: " + dump_logits_path);
        ofs.write(reinterpret_cast<const char*>(logits_host.data()), (size_t)vocab_size * sizeof(float));
        if (!io.quiet) std::printf("[dump] Wrote %d FP32 logits to %s\n", vocab_size, dump_logits_path.c_str());
    }

    std::vector<int> gen;
    gen.push_back(first_tok);
    if (!io.quiet) {
        std::printf("[sampling] temp=%.2f top_p=%.2f top_k=%d seed=%llu (%s)\n",
                    sp.temperature, sp.top_p, sp.top_k, (unsigned long long)sp.seed,
                    sp.temperature > 0.0f ? "model-card/sampled" : "greedy/exactness-only");
        std::printf("[prefill] %d tokens in %.2f ms (%.1f tok/s), first_tok=%d\n",
                    n_prompt, prefill_ms, n_prompt * 1000.0 / prefill_ms, first_tok);
    }

    int cur_tok = first_tok;
    int decode_steps = 0;
    int total_drafted = 0;
    int total_accepted = 0;
    double draft_ms = 0.0, verify_ms = 0.0, sample_ms = 0.0, ingest_ms = 0.0;
    bool hit_eos = false;
    emit_token_if_cb(io, first_tok, hit_eos, is_eos(first_tok), stop_on_eos);

    int draft_toks[8];
    int verify_toks[8];
    int verify_pos[8];
    int next_toks[8];

    auto t_dec0 = std::chrono::steady_clock::now();
    while (!hit_eos && (int)gen.size() < max_tokens && pos < engine.max_seq_) {
        int remaining = max_tokens - (int)gen.size();
        int k = std::min(dspark_k, std::min(7, remaining - 1));
        if (pos + 1 + k >= engine.max_seq_) {
            k = std::max(0, engine.max_seq_ - pos - 2);
        }

        if (k <= 0) {
            auto tv0 = std::chrono::steady_clock::now();
            int next_tok = 0;
            engine.forward_batch(&cur_tok, &pos, 1, &next_tok, false,
                                 do_sample ? logits_host.data() : nullptr, false, false);
            auto tv1 = std::chrono::steady_clock::now();
            verify_ms += std::chrono::duration<double, std::milli>(tv1 - tv0).count();
            if (do_sample) next_tok = sampler.sample_one(logits_host.data(), vocab_size, sp);
            decode_steps += 1;
            pos += 1;
            gen.push_back(next_tok);
            cur_tok = next_tok;
            emit_token_if_cb(io, next_tok, hit_eos, is_eos(next_tok), stop_on_eos);
            continue;
        }

        std::vector<int>   q_ids[8];
        std::vector<float> q_probs[8];
        auto td0 = std::chrono::steady_clock::now();
        if (!do_sample) {
            dspark.propose(cur_tok, pos, k, draft_toks);
        } else {
            dspark.propose_sampled(cur_tok, pos, k, sp, sampler, draft_toks, q_ids, q_probs);
        }
        auto td1 = std::chrono::steady_clock::now();
        draft_ms += std::chrono::duration<double, std::milli>(td1 - td0).count();

        verify_toks[0] = cur_tok;
        verify_pos[0] = pos;
        for (int i = 0; i < k; ++i) {
            verify_toks[1 + i] = draft_toks[i];
            verify_pos[1 + i] = pos + 1 + i;
        }

        auto tv0 = std::chrono::steady_clock::now();
        engine.forward_batch(verify_toks, verify_pos, 1 + k, next_toks, true, nullptr, true, true);
        auto tv1 = std::chrono::steady_clock::now();
        verify_ms += std::chrono::duration<double, std::milli>(tv1 - tv0).count();

        int n_acc = 0;
        int bonus = 0;
        if (!do_sample) {
            for (int i = 0; i < k; ++i) {
                if (next_toks[i] == draft_toks[i]) ++n_acc;
                else break;
            }
            bonus = next_toks[n_acc];
        } else {
            auto ts0 = std::chrono::steady_clock::now();
            engine.read_all_logits(logits_host.data(), 1 + k);
            bool rejected = false;
            for (int i = 0; i < k; ++i) {
                const float* row = logits_host.data() + (size_t)i * vocab_size;
                int repl = 0;
                if (sampler.verify_draft_token_dist(row, vocab_size, draft_toks[i],
                                                    q_ids[i].data(), q_probs[i].data(), (int)q_ids[i].size(),
                                                    sp, repl)) {
                    ++n_acc;
                } else {
                    bonus = repl;
                    rejected = true;
                    break;
                }
            }
            if (!rejected) {
                bonus = sampler.sample_one(logits_host.data() + (size_t)k * vocab_size, vocab_size, sp);
            }
            auto ts1 = std::chrono::steady_clock::now();
            sample_ms += std::chrono::duration<double, std::milli>(ts1 - ts0).count();
        }
        decode_steps += 1;
        total_drafted += k;
        total_accepted += n_acc;

        for (int i = 0; i < n_acc && (int)gen.size() < max_tokens; ++i) {
            gen.push_back(draft_toks[i]);
            emit_token_if_cb(io, draft_toks[i], hit_eos, is_eos(draft_toks[i]), stop_on_eos);
            if (hit_eos) break;
        }
        if (!hit_eos && (int)gen.size() < max_tokens) {
            gen.push_back(bonus);
            emit_token_if_cb(io, bonus, hit_eos, is_eos(bonus), stop_on_eos);
        }

        if (!hit_eos && (int)gen.size() < max_tokens) {
            auto ti0 = std::chrono::steady_clock::now();
            dspark.ingest_taps(1 + n_acc, pos);
            auto ti1 = std::chrono::steady_clock::now();
            ingest_ms += std::chrono::duration<double, std::milli>(ti1 - ti0).count();
        }
        pos += 1 + n_acc;
        cur_tok = bonus;
    }
    auto t_dec1 = std::chrono::steady_clock::now();
    double dec_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    int gen_after_first = (int)gen.size() - 1;
    double tok_s = (gen_after_first > 0 && dec_ms > 0.0) ? (gen_after_first * 1000.0 / dec_ms) : 0.0;

    fill_stats(io, n_prompt, (int)gen.size(), prefill_ms, dec_ms, hit_eos, total_drafted, total_accepted);
    if (!io.quiet) {
        std::printf("\n[decode] %d tokens (%d steps) in %.2f ms -> %.2f tok/s",
                    gen_after_first, decode_steps, dec_ms, tok_s);
        if (total_drafted > 0) {
            std::printf(" [dspark-K%d: drafted=%d accepted=%d accept_rate=%.1f%% avg_tok_per_step=%.2f | draft=%.2fms verify=%.2fms sample=%.2fms ingest=%.2fms]",
                        dspark_k, total_drafted, total_accepted,
                        100.0 * total_accepted / total_drafted,
                        (double)gen_after_first / std::max(1, decode_steps),
                        draft_ms / std::max(1, decode_steps),
                        verify_ms / std::max(1, decode_steps),
                        sample_ms / std::max(1, decode_steps),
                        ingest_ms / std::max(1, decode_steps));
        }
        std::printf("\n");
        if (io.print_tokens) {
            std::printf("[tokens]");
            for (int t : gen) std::printf(" %d", t);
            std::printf("\n");
        }
    }
    return 0;
}



// How often a waiting HTTP thread re-checks whether its client is still there (see submit()).
static constexpr std::chrono::milliseconds kAbortProbeInterval{250};

// The system-boundary split a request's own prefill runs with (0: none), i.e. what the Tier-2 prefix
// cache's find_best must hold stored snapshots to for a bit-exact restore (qwen4_prefix_cache.hpp).
static int q4_request_split(const std::vector<int>& prompt, int system_prefix_tokens) {
    const int n_prompt = (int)prompt.size();
    return (system_prefix_tokens >= xe2::Tier2CheckpointPlan::kMinSystemPrefix && system_prefix_tokens < n_prompt)
               ? system_prefix_tokens
               : 0;
}

// =========================================================================

// Builds prompt-level Qwen4VisionContext on the GPU-owning thread for multimodal requests.
static void build_qwen4_vision_context(xe2::Qwen4VisionEncoder* vis,
                                       const std::vector<int32_t>& prompt,
                                       const std::vector<RequestImage>& images,
                                       std::vector<std::vector<uint16_t>>& out_embeds,
                                       xe2::Qwen4VisionContext& out_ctx) {
    out_embeds.clear();
    out_ctx = xe2::Qwen4VisionContext{};
    if (images.empty()) return;
    if (!vis) {
        throw std::runtime_error("Multimodal request received but Qwen4 vision encoder is not loaded");
    }
    const int32_t img_tok = vis->cfg_.image_token_id;
    std::vector<std::pair<int, int>> grids;
    grids.reserve(images.size());
    out_embeds.resize(images.size());
    for (size_t i = 0; i < images.size(); ++i) {
        int gh = 0, gw = 0;
        std::string verr;
        if (!vis->encode_image(images[i].bytes.data(), images[i].bytes.size(),
                               gh, gw, out_embeds[i], verr)) {
            throw std::runtime_error("Vision encode failed for image " + std::to_string(i) + ": " + verr);
        }
        grids.emplace_back(gh, gw);
    }
    xe2::Qwen4MRoPEPlan plan;
    std::string merr;
    if (!xe2::vision::compute_mrope_positions(prompt, grids, plan, merr,
                                             img_tok, vis->cfg_.spatial_merge_size)) {
        throw std::runtime_error("M-RoPE alignment failed: " + merr);
    }
    size_t img_i = 0;
    for (size_t pos = 0; pos < prompt.size(); ) {
        if (prompt[pos] != img_tok) { ++pos; continue; }
        size_t end = pos;
        while (end < prompt.size() && prompt[end] == img_tok) ++end;
        const int run_len = (int)(end - pos);
        if (img_i >= out_embeds.size() ||
            (int)(out_embeds[img_i].size() / (size_t)vis->cfg_.out_hidden_size) != run_len) {
            throw std::runtime_error("Image embedding token span mismatch");
        }
        out_ctx.spans.push_back({(int)pos, run_len, out_embeds[img_i].data()});
        ++img_i;
        pos = end;
    }
    out_ctx.pos_t = std::move(plan.pos_t);
    out_ctx.pos_h = std::move(plan.pos_h);
    out_ctx.pos_w = std::move(plan.pos_w);
    out_ctx.mrope_delta = plan.mrope_delta;
}

static int run_verify_vision_ref(int device_idx, bool force_spirv,
                                 const std::string& kernel_dir,
                                 const std::string& vision_path,
                                 const std::string& model_dir,
                                 const std::string& png_path,
                                 const std::string& ref_path) {
    xe2::L0Runtime l0(device_idx);
    l0.force_spirv_ = force_spirv;
    xe2::Qwen4VisionEncoder enc(l0, kernel_dir, vision_path, model_dir);

    std::ifstream ifs(png_path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open test image: " + png_path);
    std::vector<uint8_t> img_bytes((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());

    std::ifstream rfs(ref_path, std::ios::binary);
    if (!rfs) throw std::runtime_error("Cannot open reference fixture: " + ref_path);
    int32_t hdr[5] = {};
    rfs.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    int ref_gh = hdr[0], ref_gw = hdr[1], ref_np = hdr[2], ref_nm = hdr[3], ref_od = hdr[4];
    std::vector<float> ref_pv((size_t)ref_np * 1536u);
    std::vector<float> ref_pe((size_t)ref_np * 1152u);
    std::vector<float> ref_b0((size_t)ref_np * 1152u);
    std::vector<float> ref_mg((size_t)ref_nm * (size_t)ref_od);
    rfs.read(reinterpret_cast<char*>(ref_pv.data()), (std::streamsize)(ref_pv.size() * sizeof(float)));
    rfs.read(reinterpret_cast<char*>(ref_pe.data()), (std::streamsize)(ref_pe.size() * sizeof(float)));
    rfs.read(reinterpret_cast<char*>(ref_b0.data()), (std::streamsize)(ref_b0.size() * sizeof(float)));
    rfs.read(reinterpret_cast<char*>(ref_mg.data()), (std::streamsize)(ref_mg.size() * sizeof(float)));

    int src_w = 0, src_h = 0, dst_h = 0, dst_w = 0, gh = 0, gw = 0;
    std::vector<uint8_t> rgb, resized;
    std::string err;
    if (!xe2::vision::decode_image_rgb(img_bytes.data(), img_bytes.size(), src_w, src_h, rgb, err))
        throw std::runtime_error(err);
    if (!xe2::vision::smart_resize(src_h, src_w, enc.cfg_.patch_size * enc.cfg_.spatial_merge_size,
                                   enc.cfg_.min_pixels, enc.cfg_.max_pixels, dst_h, dst_w, err))
        throw std::runtime_error(err);
    xe2::vision::resize_rgb_bicubic(rgb.data(), src_w, src_h, dst_w, dst_h, resized);
    std::vector<uint16_t> patches_bf16;
    std::vector<float> patches_f32;
    xe2::vision::build_vision_patches_bf16(resized.data(), dst_h, dst_w, enc.cfg_, gh, gw, patches_bf16, &patches_f32);
    if (gh != ref_gh || gw != ref_gw) {
        throw std::runtime_error("Grid mismatch vs fixture");
    }

    auto calc_cos = [](const std::vector<float>& a, const std::vector<float>& b, double& max_abs) -> double {
        double dot = 0.0, na = 0.0, nb = 0.0;
        max_abs = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            double x = a[i], y = b[i];
            dot += x * y; na += x * x; nb += y * y;
            double d = std::fabs(x - y);
            if (d > max_abs) max_abs = d;
        }
        return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
    };

    double pv_max = 0.0;
    double pv_cos = calc_cos(patches_f32, ref_pv, pv_max);

    std::vector<uint16_t> out_bf16;
    std::vector<float> dbg_pe, dbg_b0;
    auto t0 = std::chrono::steady_clock::now();
    enc.encode_patches(patches_bf16.data(), gh, gw, out_bf16, &dbg_pe, &dbg_b0);
    auto t1 = std::chrono::steady_clock::now();
    auto t2 = std::chrono::steady_clock::now();
    enc.encode_patches(patches_bf16.data(), gh, gw, out_bf16);
    auto t3 = std::chrono::steady_clock::now();
    double warm_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    double first_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::vector<float> out_f32(out_bf16.size());
    for (size_t i = 0; i < out_bf16.size(); ++i) out_f32[i] = xe2::vision::bf16_to_f32_host(out_bf16[i]);

    double pe_max = 0.0, b0_max = 0.0, mg_max = 0.0;
    double pe_cos = calc_cos(dbg_pe, ref_pe, pe_max);
    double b0_cos = calc_cos(dbg_b0, ref_b0, b0_max);
    double mg_cos = calc_cos(out_f32, ref_mg, mg_max);

    std::printf("[V1 vision-verify] grid=%dx%d (%d patches -> %d tokens) first=%.2f ms warm=%.2f ms\n",
                gh, gw, ref_np, ref_nm, first_ms, warm_ms);
    std::printf("  patchify : cos=%.8f max_abs=%.6f\n", pv_cos, pv_max);
    std::printf("  pos_embed: cos=%.8f max_abs=%.6f\n", pe_cos, pe_max);
    std::printf("  block0   : cos=%.8f max_abs=%.6f\n", b0_cos, b0_max);
    std::printf("  merged   : cos=%.8f max_abs=%.6f (gate >= 0.9999)\n", mg_cos, mg_max);
    return (mg_cos >= 0.9999) ? 0 : 1;
}

// Continuous Batching Scheduler for Qwen4-35B-A3B (--max-concurrent C)
// Single GPU thread owns EngineT (Qwen4Engine or Qwen4TPGroup); HTTP threads
// enqueue requests and stream SSE tokens concurrently with zero cross-slot bleed!
// =========================================================================
template <typename EngineT>
class Qwen4BatchScheduler {
public:
    struct Job {
        GenerateRequest req;
        std::vector<std::vector<uint16_t>> vision_embeds;
        xe2::Qwen4VisionContext vision_ctx;
        TokenCallback on_token;
        std::promise<GenerateStats> done;
        int slot_id = -1;
        int prefill_pos = 0;
        int cached_tokens = 0;
        PrefixCacheResult prefix_result = PrefixCacheResult::Disabled;
        int cur_pos = 0;
        int cur_tok = 0;
        int completion_tokens = 0;
        int spec_drafted = 0;
        int spec_accepted = 0;
        bool prefilling = true;
        bool finished = false;
        bool mtp_ready = false;
        bool mtp_primed = false;
        std::vector<int> mtp_last_toks;
        std::vector<int> mtp_last_pos;
        std::string finish_reason = "stop";
        std::chrono::steady_clock::time_point t_start;
        std::chrono::steady_clock::time_point t_dec0;
        double prefill_ms = 0.0;
        xe2::Sampler sampler;
        // P1-9: Decoupled per-job token queue so slow HTTP SSE sockets NEVER block the GPU worker thread!
        std::mutex q_mu;
        std::condition_variable q_cv;
        struct ReportedToken {
            int id = -1;
            std::optional<xe2::TokenLogprobInfo> logprobs;
        };
        std::deque<ReportedToken> tok_queue;
        bool stream_closed = false;
        std::atomic<bool> cancelled{false};
        std::exception_ptr err;
        GenerateStats final_stats;
        bool has_stats = false;
        // Sampling needs the whole vocabulary: the GPU top-64 path is exact only for 0 < top_k <= 64.
        bool full_vocab = false;
        // Chunk split + mid-prompt checkpoints of this job's prefill (Tier-2 prefix cache).
        xe2::Tier2CheckpointPlan tier2;

        bool enqueue_token(int tid) {
            if (cancelled.load(std::memory_order_relaxed)) return false;
            std::lock_guard<std::mutex> lk(q_mu);
            if (cancelled.load(std::memory_order_relaxed)) return false;
            auto& item = tok_queue.emplace_back();
            item.id = tid;
            if (const auto* report = sampler.logprobs(req.sampling)) item.logprobs = *report;
            q_cv.notify_one();
            return true;
        }
        void finish_with_stats(const GenerateStats& st) {
            std::lock_guard<std::mutex> lk(q_mu);
            final_stats = st;
            has_stats = true;
            stream_closed = true;
            q_cv.notify_one();
        }
        void finish_with_error(std::exception_ptr ep) {
            std::lock_guard<std::mutex> lk(q_mu);
            err = ep;
            stream_closed = true;
            q_cv.notify_one();
        }

        Job(const GenerateRequest& r, TokenCallback cb)
            : req(r), on_token(std::move(cb)), sampler(r.sampling, r.prompt_ids) {
            // top_k 0 (disabled) or > 64 must not be silently truncated to the top 64 candidates.
            full_vocab = (r.structured != nullptr) || (r.sampling.needs_cpu_selection() && !r.sampling.uses_gpu_topk());
        }
    };

    EngineT& engine_;
    int max_slots_;
    int prefill_chunk_;
    int mtp_k_;
    std::set<int> eos_ids_;
    xe2::Q4PrefixCache* prefix_cache_ = nullptr;
    xe2::Qwen4VisionEncoder* vision_encoder_ = nullptr;
    std::vector<xe2::Q4LiveSlotState> slot_live_;
    uint64_t slot_tick_ = 0;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::shared_ptr<Job>> pending_;
    bool stop_ = false;
    std::thread worker_;

    Qwen4BatchScheduler(EngineT& engine, int max_slots, int prefill_chunk, int mtp_k,
                        const std::set<int>& eos_ids, xe2::Q4PrefixCache* prefix_cache = nullptr,
                        xe2::Qwen4VisionEncoder* vision_encoder = nullptr)
        : engine_(engine), max_slots_(std::min(max_slots, 8)),
          prefill_chunk_(prefill_chunk), mtp_k_(mtp_k), eos_ids_(eos_ids),
          prefix_cache_(prefix_cache), vision_encoder_(vision_encoder),
          slot_live_((size_t)std::min(max_slots, 8)) {
        engine_.init_slot_pool(max_slots_);
        worker_ = std::thread([this]() { run_loop(); });
    }

    ~Qwen4BatchScheduler() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        if (worker_.joinable()) worker_.join();
    }

    GenerateStats submit(const GenerateRequest& req, TokenCallback cb) {
        auto job = std::make_shared<Job>(req, std::move(cb));
        {
            std::lock_guard<std::mutex> lk(mu_);
            pending_.push_back(job);
        }
        cv_.notify_one();
        auto cancel_and_wait = [&]() -> GenerateStats {
            job->cancelled.store(true, std::memory_order_relaxed);
            // Wait for GPU thread to release slot cleanly before returning!
            std::unique_lock<std::mutex> lk(job->q_mu);
            job->q_cv.wait(lk, [&]() { return job->stream_closed; });
            if (job->err) std::rethrow_exception(job->err);
            return job->final_stats;
        };
        // Drain token queue on the HTTP thread so slow network writes never stall the GPU thread (P1-9)!
        while (true) {
            typename Job::ReportedToken token;
            bool got_tok = false;
            {
                std::unique_lock<std::mutex> lk(job->q_mu);
                // While the job is queued or prefilling no token ever arrives, so this periodic wake is
                // the only place a client that dropped before its first token can be noticed.
                bool ready = job->q_cv.wait_for(lk, kAbortProbeInterval,
                                                [&]() { return !job->tok_queue.empty() || job->stream_closed; });
                if (!ready && job->tok_queue.empty() && !job->stream_closed) {
                    std::function<bool()> probe = req.abort_probe;
                    lk.unlock();
                    bool gone = false;
                    try {
                        gone = probe && probe();
                    } catch (...) {
                        gone = true;
                    }
                    if (gone) return cancel_and_wait();
                    continue;
                }
                if (!job->tok_queue.empty()) {
                    token = std::move(job->tok_queue.front());
                    job->tok_queue.pop_front();
                    got_tok = true;
                } else if (job->stream_closed) {
                    if (job->err) std::rethrow_exception(job->err);
                    return job->final_stats;
                }
            }
            if (got_tok && job->on_token) {
                bool keep = false;
                try {
                    keep = job->on_token(token.id, token.logprobs ? &*token.logprobs : nullptr);
                } catch (...) {
                    job->cancelled.store(true, std::memory_order_relaxed);
                    throw;
                }
                if (!keep) return cancel_and_wait();
            }
        }
    }

private:
    void finish_job(std::shared_ptr<Job>& j, std::vector<int>& free_slots, std::exception_ptr error = {}) {
        if (error) {
            slot_live_[(size_t)j->slot_id].invalidate();
            free_slots.push_back(j->slot_id);
            j->finish_with_error(error);
            return;
        }
        auto now = std::chrono::steady_clock::now();
        if (j->slot_id >= 0 && j->slot_id < (int)slot_live_.size()) {
            slot_live_[(size_t)j->slot_id].last_used_tick = ++slot_tick_;
            if (j->prefilling) {
                slot_live_[(size_t)j->slot_id].invalidate();
            } else if (j->mtp_ready && !j->mtp_last_toks.empty() && slot_live_[(size_t)j->slot_id].valid) {
                try {
                    engine_.select_slot(j->slot_id);
                    engine_.mtp_forward(j->mtp_last_toks.data(), j->mtp_last_pos.data(),
                                        (int)j->mtp_last_toks.size(), true, nullptr, false, false);
                } catch (...) {
                    slot_live_[(size_t)j->slot_id].has_mtp = false;
                }
            }
        }
        GenerateStats st;
        st.prompt_tokens = (int)j->req.prompt_ids.size();
        st.cached_tokens = j->cached_tokens;
        st.prefill_tokens = j->prefill_pos - j->cached_tokens;
        st.prefix_result = j->prefix_result;
        st.completion_tokens = j->completion_tokens;
        st.prefill_ms = j->prefilling
                        ? std::chrono::duration<double, std::milli>(now - j->t_start).count()
                        : j->prefill_ms;
        st.decode_ms = (j->completion_tokens > 1)
                       ? std::chrono::duration<double, std::milli>(now - j->t_dec0).count()
                       : 0.0;
        st.spec_drafted = j->spec_drafted;
        st.spec_accepted = j->spec_accepted;
        st.finish_reason = j->finish_reason;
        free_slots.push_back(j->slot_id);
        j->finish_with_stats(st);
    }

    void run_loop() {
        std::vector<int> free_slots;
        for (int s = max_slots_ - 1; s >= 0; --s) free_slots.push_back(s);
        std::vector<std::shared_ptr<Job>> active;
        std::vector<float> topk_vals(64 * 8);
        std::vector<int>   topk_idxs(64 * 8);
        std::vector<int>   pos_buf(std::max(prefill_chunk_, 16));
        std::vector<int>   slot_ids, tok_ids, cur_positions, next_toks;
        // Requests sampled with top_k 0 (disabled) or > 64 read full-vocab logits instead: the GPU
        // top-64 path would silently truncate them to 64 candidates (the serial path already branches).
        const int vocab_size = engine_.cfg_.vocab_size;
        std::vector<float> full_logits;
        size_t prefill_cursor = 0; // round-robin start among the prefilling jobs
        auto ensure_full_rows = [&](int rows) {
            if ((int)(full_logits.size() / (size_t)vocab_size) < rows) full_logits.assign((size_t)rows * (size_t)vocab_size, 0.0f);
        };

        while (true) {
            {
                std::unique_lock<std::mutex> lk(mu_);
                if (active.empty()) {
                    cv_.wait(lk, [&]() { return stop_ || !pending_.empty(); });
                    if (stop_ && pending_.empty()) break;
                }
                // Queued jobs whose client left while waiting must not take a slot.
                for (auto it = pending_.begin(); it != pending_.end();) {
                    if ((*it)->cancelled.load(std::memory_order_relaxed)) {
                        (*it)->finish_reason = "stop";
                        (*it)->finish_with_stats(GenerateStats{});
                        it = pending_.erase(it);
                    } else {
                        ++it;
                    }
                }
                while (!pending_.empty() && !free_slots.empty()) {
                    auto job = pending_.front();
                    pending_.pop_front();
                    const bool want_mtp = (!job->req.structured && !job->req.sampling.reports_logprobs() && active.empty() && mtp_k_ > 0 && engine_.cfg_.has_mtp);
                    const bool has_vis = !job->req.images.empty();
                    // Tier-1 live-slot reuse stays closed to multimodal requests: a live slot's committed
                    // sequence includes the image run, two different images of one size render to the same
                    // token ids, and a slot cannot be rewound to before the image. Tier-2 is available to
                    // them, bounded by the first image token.
                    const bool cache_usable = (prefix_cache_ != nullptr && prefix_cache_->enabled());
                    const bool tier1_ok = (!has_vis && cache_usable);
                    const bool tier2_ok = cache_usable;
                    const int vis_limit = (job->req.first_image_pos < 0)
                                              ? std::numeric_limits<int>::max() : job->req.first_image_pos;

                    int best_live_idx = -1;
                    int best_live_len = 0;
                    if (tier1_ok) {
                        for (size_t fi = 0; fi < free_slots.size(); ++fi) {
                            int sid = free_slots[fi];
                            int mlen = slot_live_[(size_t)sid].match_strict_prefix(job->req.prompt_ids, want_mtp, false);
                            if (mlen > best_live_len) {
                                best_live_len = mlen;
                                best_live_idx = (int)fi;
                            }
                        }
                    }

                    std::shared_ptr<const xe2::Q4PrefixEntry> snap;
                    int snap_len = 0;
                    if (tier2_ok) {
                        snap = prefix_cache_->find_best(job->req.prompt_ids, want_mtp, false,
                                                        q4_request_split(job->req.prompt_ids, job->req.system_prefix_tokens),
                                                        vis_limit, has_vis);
                        if (snap) snap_len = (int)snap->tokens.size();
                    }

                    int chosen_fi = (int)free_slots.size() - 1;
                    bool use_live = (best_live_idx >= 0 && best_live_len >= snap_len && best_live_len > 0);
                    if (use_live) {
                        chosen_fi = best_live_idx;
                    } else if (active.empty() && !cache_usable) {
                        auto it0 = std::find(free_slots.begin(), free_slots.end(), 0);
                        if (it0 != free_slots.end()) chosen_fi = (int)(it0 - free_slots.begin());
                    } else if (cache_usable) {
                        uint64_t best_tick = UINT64_MAX;
                        for (size_t fi = 0; fi < free_slots.size(); ++fi) {
                            int sid = free_slots[fi];
                            uint64_t tk = slot_live_[(size_t)sid].valid ? slot_live_[(size_t)sid].last_used_tick : 0;
                            if (tk < best_tick) { best_tick = tk; chosen_fi = (int)fi; }
                        }
                    }
                    std::swap(free_slots[(size_t)chosen_fi], free_slots.back());
                    job->slot_id = free_slots.back();
                    free_slots.pop_back();
                    job->t_start = std::chrono::steady_clock::now();
                    try {
                        if (use_live) {
                            engine_.select_slot(job->slot_id);
                            job->prefill_pos = best_live_len;
                            job->cached_tokens = best_live_len;
                            job->prefix_result = PrefixCacheResult::Live;
                            prefix_cache_->hits_live += 1;
                            prefix_cache_->saved_tokens += (uint64_t)best_live_len;
                        } else if (snap && snap_len > 0) {
                            engine_.select_slot(job->slot_id);
                            engine_.restore_prefix_entry(*snap);
                            job->prefill_pos = snap_len;
                            job->cached_tokens = snap_len;
                            job->prefix_result = PrefixCacheResult::Snapshot;
                            prefix_cache_->hits_snap += 1;
                            prefix_cache_->saved_tokens += (uint64_t)snap_len;
                        } else {
                            engine_.reset_slot(job->slot_id);
                            job->prefill_pos = 0;
                            job->cached_tokens = 0;
                            if (cache_usable) {
                                job->prefix_result = PrefixCacheResult::Miss;
                                prefix_cache_->misses += 1;
                            }
                        }
                        slot_live_[(size_t)job->slot_id].invalidate();
                    } catch (...) {
                        slot_live_[(size_t)job->slot_id].invalidate();
                        free_slots.push_back(job->slot_id);
                        job->finish_with_error(std::current_exception());
                        continue;
                    }
                    if (has_vis) {
                        try {
                            build_qwen4_vision_context(vision_encoder_, job->req.prompt_ids, job->req.images,
                                                       job->vision_embeds, job->vision_ctx);
                            engine_.select_slot(job->slot_id);
                            engine_.set_vision_context(job->vision_ctx);
                        } catch (...) {
                            slot_live_[(size_t)job->slot_id].invalidate();
                            free_slots.push_back(job->slot_id);
                            job->finish_with_error(std::current_exception());
                            continue;
                        }
                    }
                    if (job->req.on_start) job->req.on_start();
                    job->mtp_ready = want_mtp;
                    job->tier2 = xe2::Tier2CheckpointPlan::make(
                        tier2_ok ? prefix_cache_ : nullptr, (int)job->req.prompt_ids.size(), job->cached_tokens,
                        job->req.system_prefix_tokens, job->req.first_image_pos);
                    active.push_back(job);
                    if (active.size() > 1) {
                        for (auto& a : active) a->mtp_ready = false;
                    }
                }
            }
            try {

            // 1. Progress ONE prefill chunk (cap to 512 while decoding slots exist!), taken in turn
            //    by the prefilling jobs. Advancing only the lowest-index one let a long prompt starve
            //    every later request's prefill until it had completely finished.
            bool has_decoding = false;
            for (auto& j : active) if (!j->prefilling) { has_decoding = true; break; }
            std::vector<int> mtp_tok_buf(std::max(prefill_chunk_, 16));

            // One pass from the cursor: the first prefilling job found takes this chunk.
            for (size_t scan = 0; scan < active.size(); ++scan) {
                size_t i = (prefill_cursor + scan) % active.size();
                auto& j = active[i];
                if (!j->prefilling) continue;
                prefill_cursor = (i + 1) % active.size();
                if (j->cancelled.load(std::memory_order_relaxed)) {
                    j->finish_reason = "stop";
                    finish_job(j, free_slots);
                    active.erase(active.begin() + i);
                    break;
                }
                engine_.select_slot(j->slot_id);
                if (j->vision_ctx.active()) engine_.set_vision_context(j->vision_ctx);
                int n_prompt = (int)j->req.prompt_ids.size();
                int eff_chunk = has_decoding ? std::min(prefill_chunk_, 512) : prefill_chunk_;
                const xe2::Q4PrefillCheckpoint checkpoint(
                    (j->tier2.system_len == 0) ? prefix_cache_ : nullptr,
                    j->req.prompt_ids, j->cached_tokens,
                    (j->req.first_image_pos < 0) ? std::numeric_limits<int>::max() : j->req.first_image_pos);
                int ch = (j->tier2.system_len > 0)
                    ? j->tier2.clamp_chunk_end(j->prefill_pos, std::min(eff_chunk, n_prompt - j->prefill_pos))
                    : checkpoint.chunk_size(j->prefill_pos, eff_chunk);
                bool is_last = (j->prefill_pos + ch == n_prompt);
                for (int k = 0; k < ch; ++k) pos_buf[k] = j->prefill_pos + k;
                int out_tok = 0;
                engine_.forward_batch(&j->req.prompt_ids[j->prefill_pos], pos_buf.data(), ch,
                                      is_last ? &out_tok : nullptr, is_last, nullptr, false);
                if (is_last) {
                    auto t1 = std::chrono::steady_clock::now();
                    j->prefill_ms = std::chrono::duration<double, std::milli>(t1 - j->t_start).count();
                    j->t_dec0 = t1;
                    int first_tok = out_tok;
                    if (j->req.sampling.needs_cpu_selection() || j->req.structured) {
                        if (j->full_vocab) {
                            ensure_full_rows(1);
                            engine_.read_all_logits(full_logits.data(), 1);
                            try {
                                first_tok = xe2::sample_structured_target(j->sampler, full_logits.data(), vocab_size,
                                                      j->req.sampling, j->req.structured.get(), eos_ids_);
                            } catch (...) {
                                finish_job(j, free_slots, std::current_exception());
                                active.erase(active.begin() + i);
                                break;
                            }
                        } else {
                            engine_.read_topk_logits(1, 64, topk_vals.data(), topk_idxs.data());
                            first_tok = j->sampler.sample_from_topk(topk_vals.data(), topk_idxs.data(), 64, j->req.sampling);
                        }
                    }
                    if (j->mtp_ready) {
                        for (int k = 0; k < ch - 1; ++k) mtp_tok_buf[k] = j->req.prompt_ids[j->prefill_pos + k + 1];
                        mtp_tok_buf[ch - 1] = first_tok;
                        engine_.mtp_forward(mtp_tok_buf.data(), pos_buf.data(), ch, true, nullptr, false, false);
                    }
                    j->prefill_pos += ch;
                    j->cur_tok = first_tok;
                    j->cur_pos = n_prompt;
                    j->prefilling = false;
                    j->completion_tokens = 1;
                    bool eos = (j->req.stop_on_eos && eos_ids_.count(first_tok) > 0);
                    bool keep = !eos && j->enqueue_token(first_tok);
                    const bool jvis = j->vision_ctx.active();
                    if (!jvis) {
                        auto& sl = slot_live_[(size_t)j->slot_id];
                        sl.tokens = j->req.prompt_ids;
                        sl.has_mtp = j->mtp_ready;
                        sl.has_dflash = false;
                        sl.valid = true;
                        sl.last_used_tick = ++slot_tick_;
                    }
                    // Tier-2 end-of-prompt snapshot: both modes, bounded by the first image token.
                    if (prefix_cache_ && prefix_cache_->enabled()) {
                        if (j->tier2.system_len > 0) {
                            if (prefix_cache_->should_save(n_prompt, j->cached_tokens) && j->tier2.keep_end_entry(n_prompt) &&
                                engine_.prefix_snapshot_bytes(n_prompt, j->mtp_ready) <= prefix_cache_->max_bytes()) {
                                try {
                                    auto entry = engine_.capture_prefix_entry(j->req.prompt_ids, j->mtp_ready);
                                    entry->split_len = j->tier2.split_len_for(n_prompt);
                                    prefix_cache_->put(std::move(entry));
                                } catch (...) {}
                            }
                        } else {
                            checkpoint.save(n_prompt, engine_, j->mtp_ready);
                        }
                    }
                    if (eos || !keep || j->completion_tokens >= j->req.max_tokens || j->cur_pos >= engine_.max_seq_) {
                        // Running out of context is a length finish, not a natural stop.
                        j->finish_reason = (j->completion_tokens >= j->req.max_tokens || j->cur_pos >= engine_.max_seq_) ? "length" : "stop";
                        finish_job(j, free_slots);
                        active.erase(active.begin() + i);
                        break;
                    }
                } else {
                    if (j->mtp_ready) {
                        for (int k = 0; k < ch; ++k) mtp_tok_buf[k] = j->req.prompt_ids[j->prefill_pos + k + 1];
                        engine_.mtp_forward(mtp_tok_buf.data(), pos_buf.data(), ch, true, nullptr, false, false);
                    }
                    // Mid-prompt checkpoint at the end of this non-last chunk (system boundary / rung / tail).
                    // Bounded by the first image token through Tier2CheckpointPlan::vision_limit, so a
                    // multimodal request can only ever store state computed before any vision embedding.
                    {
                        const int take = j->tier2.checkpoint_len(j->prefill_pos + ch, eff_chunk);
                        if (take > 0 && prefix_cache_ && prefix_cache_->len_possible(take, j->mtp_ready, false) &&
                            engine_.prefix_snapshot_bytes(take, j->mtp_ready) <= prefix_cache_->max_bytes()) {
                            try {
                                auto entry = engine_.capture_prefix_prefix(j->req.prompt_ids, take, j->mtp_ready);
                                entry->split_len = j->tier2.split_len_for(take);
                                prefix_cache_->put(std::move(entry));
                            } catch (...) {}
                        }
                    }
                    j->prefill_pos += ch;
                    checkpoint.save(j->prefill_pos, engine_, j->mtp_ready);
                }
                break; // Interleave 1 prefill chunk per decode step so active users get smooth SSE latency!
            }

            // 2. Collect all decoding slots and run ONE batched multi-slot decode step (or C=1 MTP!)
            slot_ids.clear(); tok_ids.clear(); cur_positions.clear();
            std::vector<size_t> dec_indices;
            for (size_t i = 0; i < active.size(); ++i) {
                if (!active[i]->prefilling) {
                    dec_indices.push_back(i);
                    slot_ids.push_back(active[i]->slot_id);
                    tok_ids.push_back(active[i]->cur_tok);
                    cur_positions.push_back(active[i]->cur_pos);
                }
            }
            if (dec_indices.empty()) continue;

            int M = (int)dec_indices.size();
            // Wave 3B: Single-user HTTP server gets FULL built-in MTP (--mtp-k) speed!
            if (M == 1 && active.size() == 1 && active[0]->mtp_ready && mtp_k_ > 0) {
                auto& j = active[0];
                engine_.select_slot(j->slot_id);
                const bool do_sample = j->req.sampling.needs_cpu_selection();
                int remaining = j->req.max_tokens - j->completion_tokens;
                int k_want = std::min(mtp_k_, std::min(remaining - 1, engine_.max_seq_ - j->cur_pos - 2));
                if (!j->mtp_primed || k_want <= 0) {
                    int next_tok = 0;
                    engine_.forward_batch(&j->cur_tok, &j->cur_pos, 1, &next_tok, true, nullptr, false);
                    if (do_sample) {
                        if (j->full_vocab) {
                            ensure_full_rows(1);
                            engine_.read_all_logits(full_logits.data(), 1);
                            next_tok = j->sampler.sample_one(full_logits.data(), vocab_size, j->req.sampling);
                        } else {
                            engine_.read_topk_logits(1, 64, topk_vals.data(), topk_idxs.data());
                            next_tok = j->sampler.sample_from_topk(topk_vals.data(), topk_idxs.data(), 64, j->req.sampling);
                        }
                    }
                    if (slot_live_[(size_t)j->slot_id].valid) slot_live_[(size_t)j->slot_id].tokens.push_back(j->cur_tok);
                    j->mtp_primed = true;
                    j->mtp_last_toks = {next_tok};
                    j->mtp_last_pos  = {j->cur_pos};
                    j->cur_tok = next_tok;
                    j->cur_pos += 1;
                    j->completion_tokens += 1;
                    bool eos = (j->req.stop_on_eos && eos_ids_.count(next_tok) > 0);
                    bool keep = !eos && j->enqueue_token(next_tok);
                    if (eos || !keep || j->completion_tokens >= j->req.max_tokens || j->cur_pos >= engine_.max_seq_) {
                        j->finish_reason = (j->completion_tokens >= j->req.max_tokens || j->cur_pos >= engine_.max_seq_) ? "length" : "stop";
                        finish_job(j, free_slots);
                        active.erase(active.begin());
                    }
                    continue;
                }
                // Full MTP draft + verify + commit step!
                std::vector<int> draft_toks(k_want);
                std::vector<std::vector<int>> q_ids(k_want);
                std::vector<std::vector<float>> q_probs(k_want);
                const bool sample_draft = do_sample && !j->req.sampling.has_penalties();
                int d0_g = 0;
                engine_.mtp_forward(j->mtp_last_toks.data(), j->mtp_last_pos.data(),
                                    (int)j->mtp_last_toks.size(), true, &d0_g, true, sample_draft);
                if (!sample_draft) {
                    draft_toks[0] = d0_g;
                } else if (j->full_vocab) {
                    // Draft from the shadow head's full logits; verification below is target-sample matching.
                    ensure_full_rows(1);
                    engine_.read_all_logits(full_logits.data(), 1);
                    draft_toks[0] = j->sampler.sample_one(full_logits.data(), vocab_size, j->req.sampling);
                } else {
                    engine_.read_topk_logits(1, 64, topk_vals.data(), topk_idxs.data());
                    draft_toks[0] = j->sampler.sample_topk_with_probs(topk_vals.data(), topk_idxs.data(), 64,
                                                                      j->req.sampling, q_ids[0], q_probs[0]);
                }
                for (int d = 1; d < k_want; ++d) {
                    int dp = j->cur_pos + d - 1, dt = draft_toks[d - 1], dg = 0;
                    engine_.mtp_forward(&dt, &dp, 1, false, &dg, true, sample_draft);
                    if (!sample_draft) {
                        draft_toks[d] = dg;
                    } else if (j->full_vocab) {
                        engine_.read_all_logits(full_logits.data(), 1);
                        draft_toks[d] = j->sampler.sample_one(full_logits.data(), vocab_size, j->req.sampling);
                    } else {
                        engine_.read_topk_logits(1, 64, topk_vals.data(), topk_idxs.data());
                        draft_toks[d] = j->sampler.sample_topk_with_probs(topk_vals.data(), topk_idxs.data(), 64,
                                                                          j->req.sampling, q_ids[d], q_probs[d]);
                    }
                }
                int M_ver = 1 + k_want;
                std::vector<int> v_toks(M_ver), v_pos(M_ver), v_next(M_ver);
                v_toks[0] = j->cur_tok; v_pos[0] = j->cur_pos;
                for (int d = 0; d < k_want; ++d) { v_toks[1 + d] = draft_toks[d]; v_pos[1 + d] = j->cur_pos + 1 + d; }
                engine_.forward_batch(v_toks.data(), v_pos.data(), M_ver, v_next.data(), true, nullptr, true);
                int n_acc = 0, bonus = 0;
                if (!do_sample) {
                    for (int d = 0; d < k_want; ++d) { if (v_next[d] == draft_toks[d]) ++n_acc; else break; }
                    bonus = v_next[n_acc];
                } else if (j->full_vocab) {
                    // Exact target-sample matching against full-vocab rows (drafts carry no q distribution here).
                    ensure_full_rows(M_ver);
                    engine_.read_all_logits(full_logits.data(), M_ver);
                    bool rejected = false;
                    for (int d = 0; d < k_want; ++d) {
                        int repl = 0;
                        if (j->sampler.verify_draft_token(full_logits.data() + (size_t)d * vocab_size, vocab_size, draft_toks[d],
                                                          j->req.sampling, repl)) {
                            ++n_acc;
                        } else {
                            bonus = repl; rejected = true; break;
                        }
                    }
                    if (!rejected) {
                        bonus = j->sampler.sample_one(full_logits.data() + (size_t)k_want * vocab_size, vocab_size, j->req.sampling);
                    }
                } else {
                    engine_.read_topk_logits(M_ver, 64, topk_vals.data(), topk_idxs.data());
                    bool rejected = false;
                    for (int d = 0; d < k_want; ++d) {
                        int repl = 0;
                        if (j->sampler.verify_draft_token_dist_topk(topk_vals.data() + (size_t)d * 64,
                                                                    topk_idxs.data() + (size_t)d * 64, 64,
                                                                    draft_toks[d], q_ids[d].data(), q_probs[d].data(),
                                                                    (int)q_ids[d].size(), j->req.sampling, repl)) {
                            ++n_acc;
                        } else {
                            bonus = repl; rejected = true; break;
                        }
                    }
                    if (!rejected) {
                        bonus = j->sampler.sample_from_topk(topk_vals.data() + (size_t)k_want * 64,
                                                            topk_idxs.data() + (size_t)k_want * 64, 64, j->req.sampling);
                    }
                }
                engine_.commit_verify(v_toks.data(), j->cur_pos, 1 + n_acc);
                j->spec_drafted += k_want;
                j->spec_accepted += n_acc;
                if (slot_live_[(size_t)j->slot_id].valid) {
                    auto& stoks = slot_live_[(size_t)j->slot_id].tokens;
                    for (int cc = 0; cc < 1 + n_acc; ++cc) stoks.push_back(v_toks[cc]);
                }
                j->mtp_last_toks.clear(); j->mtp_last_pos.clear();
                bool done_job = false;
                for (int d = 0; d < n_acc; ++d) {
                    int tk = draft_toks[d];
                    j->mtp_last_toks.push_back(tk); j->mtp_last_pos.push_back(j->cur_pos + d);
                    j->completion_tokens += 1;
                    bool eos = (j->req.stop_on_eos && eos_ids_.count(tk) > 0);
                    bool keep = !eos && j->enqueue_token(tk);
                    if (eos || !keep || j->completion_tokens >= j->req.max_tokens) {
                        j->finish_reason = (j->completion_tokens >= j->req.max_tokens) ? "length" : "stop";
                        done_job = true; break;
                    }
                }
                if (!done_job) {
                    j->mtp_last_toks.push_back(bonus); j->mtp_last_pos.push_back(j->cur_pos + n_acc);
                    j->completion_tokens += 1;
                    bool eos = (j->req.stop_on_eos && eos_ids_.count(bonus) > 0);
                    bool keep = !eos && j->enqueue_token(bonus);
                    if (eos || !keep || j->completion_tokens >= j->req.max_tokens || j->cur_pos + 1 + n_acc >= engine_.max_seq_) {
                        j->finish_reason = (j->completion_tokens >= j->req.max_tokens || j->cur_pos + 1 + n_acc >= engine_.max_seq_)
                                               ? "length" : "stop";
                        done_job = true;
                    }
                }
                j->cur_tok = bonus;
                j->cur_pos += 1 + n_acc;
                if (done_job) {
                    finish_job(j, free_slots);
                    active.erase(active.begin());
                }
                continue;
            }

            next_toks.assign(M, 0);
            if (M == 1) {
                // Single active user fallback (serial recorded-graph M=1 step)
                engine_.select_slot(slot_ids[0]);
                engine_.forward_batch(&tok_ids[0], &cur_positions[0], 1, &next_toks[0], true, nullptr, false);
            } else {
                // Multi-user continuous batching: ALL weights shared across M concurrent users!
                engine_.forward_slots_batch(slot_ids.data(), tok_ids.data(), cur_positions.data(), M, next_toks.data(), true);
            }
            engine_.read_topk_logits(M, 64, topk_vals.data(), topk_idxs.data());

            std::vector<std::pair<size_t, std::exception_ptr>> to_remove;
            for (int m = 0; m < M; ++m) {
                auto& j = active[dec_indices[m]];
                if (slot_live_[(size_t)j->slot_id].valid) slot_live_[(size_t)j->slot_id].tokens.push_back(tok_ids[m]);
                int tok = next_toks[m];
                if (j->req.sampling.needs_cpu_selection() || j->req.structured) {
                    if (j->full_vocab) {
                        ensure_full_rows(1);
                        engine_.read_logits_row(m, full_logits.data());
                        try {
                            tok = xe2::sample_structured_target(j->sampler, full_logits.data(), vocab_size,
                                                j->req.sampling, j->req.structured.get(), eos_ids_);
                        } catch (...) {
                            to_remove.emplace_back(dec_indices[m], std::current_exception());
                            continue;
                        }
                    } else {
                        tok = j->sampler.sample_from_topk(topk_vals.data() + (size_t)m * 64,
                                                          topk_idxs.data() + (size_t)m * 64, 64, j->req.sampling);
                    }
                }
                j->cur_tok = tok;
                j->cur_pos += 1;
                j->completion_tokens += 1;
                bool eos = (j->req.stop_on_eos && eos_ids_.count(tok) > 0);
                bool keep = !eos && j->enqueue_token(tok);
                if (eos || !keep || j->completion_tokens >= j->req.max_tokens || j->cur_pos >= engine_.max_seq_) {
                    j->finish_reason = (j->completion_tokens >= j->req.max_tokens || j->cur_pos >= engine_.max_seq_) ? "length" : "stop";
                    to_remove.emplace_back(dec_indices[m], std::exception_ptr{});
                }
            }
            for (int k = (int)to_remove.size() - 1; k >= 0; --k) {
                const auto& [idx, error] = to_remove[k];
                finish_job(active[idx], free_slots, error);
                active.erase(active.begin() + idx);
            }
            } catch (...) {
                // P0-3: Fail closed cleanly on all active jobs without crashing the server!
                std::exception_ptr ep = std::current_exception();
                for (auto& aj : active) {
                    free_slots.push_back(aj->slot_id);
                    aj->finish_with_error(ep);
                }
                active.clear();
                for (int s : free_slots) {
                    if (s >= 0 && s < (int)slot_live_.size()) slot_live_[(size_t)s].invalidate();
                    try { engine_.reset_slot(s); } catch (...) {}
                }
            }
        }
    }
};

// ---------------------------------------------------------------------------
// Tier-2 mid-prompt checkpoints (qwen4_prefix_cache.hpp). The plan fixes the one chunk split they
// depend on and names the non-last chunk ends worth a snapshot; a capture is skipped when the budget
// can never hold it. A failed capture never fails the request: the end-of-prompt snapshot still applies.
template <typename EngineT>
static void put_midprompt_snapshot(xe2::Q4PrefixCache& cache, EngineT& engine, xe2::Tier2CheckpointPlan& plan,
                                   const std::vector<int>& prompt, int len, int chunk_cap, bool with_mtp) {
    const int take = plan.checkpoint_len(len, chunk_cap);
    if (take <= 0 || !cache.len_possible(take, with_mtp, false) || engine.prefix_snapshot_bytes(take, with_mtp) > cache.max_bytes()) return;
    try {
        auto entry = engine.capture_prefix_prefix(prompt, take, with_mtp);
        entry->split_len = plan.split_len_for(take);
        cache.put(std::move(entry));
    } catch (...) {}
}

template <typename EngineT>
static int run_qwen4_session(EngineT& engine,
                             const std::vector<int>& prompt,
                             int prefill_chunk,
                             int max_tokens,
                             int mtp_k,
                             bool stop_on_eos,
                             const std::set<int>& eos_ids,
                             const xe2::SamplingParams& sp,
                             const std::string& dump_logits_path,
                             const SessionIO& io = {},
                             xe2::Q4PrefixCache* prefix_cache = nullptr,
                             xe2::Q4LiveSlotState* live_state = nullptr,
                             const xe2::Qwen4VisionContext* vision_ctx = nullptr,
                             int system_prefix_tokens = 0, int first_image_pos = -1) {
    if (io.structured || sp.reports_logprobs()) mtp_k = 0;
    const bool use_mtp_early = (mtp_k > 0 && engine.cfg_.has_mtp);
    const bool has_vision = (vision_ctx != nullptr && vision_ctx->active());
    const int n_prompt = (int)prompt.size();
    const int vis_limit = (first_image_pos < 0) ? std::numeric_limits<int>::max() : first_image_pos;
    int cached_tokens = 0;
    // Tier-1 live-slot reuse stays closed to multimodal requests: a live slot's committed sequence
    // includes the image run, two different images of one size render to identical token ids, and a
    // slot cannot be rewound to before the image. Tier-2 is available to them, bounded by the first
    // image token (find_best max_len and Tier2CheckpointPlan::vision_limit).
    const bool cache_usable = (prefix_cache != nullptr && prefix_cache->enabled() && dump_logits_path.empty());
    const bool tier1_ok = (!has_vision && cache_usable);
    const bool tier2_ok = cache_usable;
    if (tier2_ok) {
        const int live_len = (tier1_ok && live_state) ? live_state->match_strict_prefix(prompt, use_mtp_early, false) : 0;
        auto snap = prefix_cache->find_best(prompt, use_mtp_early, false,
                                            q4_request_split(prompt, system_prefix_tokens), vis_limit, has_vision);
        int snap_len = snap ? (int)snap->tokens.size() : 0;
        if (live_len >= snap_len && live_len > 0) {
            if (io.stats) io.stats->prefix_result = PrefixCacheResult::Live;
            cached_tokens = live_len;
            prefix_cache->hits_live += 1;
            prefix_cache->saved_tokens += (uint64_t)live_len;
        } else if (snap && snap_len > 0) {
            engine.restore_prefix_entry(*snap);
            if (io.stats) io.stats->prefix_result = PrefixCacheResult::Snapshot;
            cached_tokens = snap_len;
            prefix_cache->hits_snap += 1;
            prefix_cache->saved_tokens += (uint64_t)snap_len;
        } else {
            engine.reset_state();
            if (io.stats) io.stats->prefix_result = PrefixCacheResult::Miss;
            prefix_cache->misses += 1;
        }
    } else {
        engine.reset_state();
    }
    if (has_vision) engine.set_vision_context(*vision_ctx);
    // Chunk split + mid-prompt checkpoints of this prefill (bit-exact only on a chunk end: see the header).
    // A multimodal request participates, but nothing may be stored or restored past its first image token.
    xe2::Tier2CheckpointPlan plan = xe2::Tier2CheckpointPlan::make(
        tier2_ok ? prefix_cache : nullptr, n_prompt, cached_tokens, system_prefix_tokens, first_image_pos);
    if (live_state) live_state->invalidate();
    auto is_eos = [&](int tid) { return eos_ids.count(tid) > 0; };
    const int vocab_size = engine.cfg_.vocab_size;
    const bool do_sample = (sp.needs_cpu_selection() || io.structured != nullptr);
    const bool use_gpu_topk = sp.uses_gpu_topk() && !io.structured;
    const bool use_mtp = (mtp_k > 0 && engine.cfg_.has_mtp);
    xe2::Sampler sampler(sp, prompt);

    auto t_pre0 = std::chrono::steady_clock::now();
    std::vector<float> logits_host;
    if ((do_sample && !use_gpu_topk) || !dump_logits_path.empty()) {
        logits_host.resize((size_t)(1 + std::max(mtp_k, 1)) * vocab_size);
    }
    std::vector<float> topk_vals((size_t)(1 + std::max(mtp_k, 1)) * 64);
    std::vector<int>   topk_idxs((size_t)(1 + std::max(mtp_k, 1)) * 64);

    int pos = cached_tokens;
    int first_tok = 0;
    std::vector<int> positions_buf(std::max(prefill_chunk, 16));
    std::vector<int> mtp_tok_buf(std::max(prefill_chunk, 16));
    const xe2::Q4PrefillCheckpoint checkpoint((tier2_ok && plan.system_len == 0) ? prefix_cache : nullptr,
                                              prompt, cached_tokens, vis_limit);
    while (pos < n_prompt) {
        if (prefill_aborted(io, pos, n_prompt, t_pre0, cached_tokens)) return 0;
        const int chunk = (plan.system_len > 0)
            ? plan.clamp_chunk_end(pos, std::min(prefill_chunk, n_prompt - pos))
            : checkpoint.chunk_size(pos, prefill_chunk);
        bool is_last = (pos + chunk == n_prompt);
        for (int i = 0; i < chunk; ++i) positions_buf[i] = pos + i;
        int out_tok = 0;
        bool need_full_logits = is_last && (!dump_logits_path.empty() || (do_sample && !use_gpu_topk));
        engine.forward_batch(&prompt[pos], positions_buf.data(), chunk,
                             is_last ? &out_tok : nullptr,
                             /*compute_lm_head=*/is_last,
                             need_full_logits ? logits_host.data() : nullptr,
                             /*is_verify=*/false);
        if (is_last) {
            if (!dump_logits_path.empty()) {
                std::ofstream ofs(dump_logits_path, std::ios::binary);
                ofs.write(reinterpret_cast<const char*>(logits_host.data()), (size_t)vocab_size * sizeof(float));
            }
            if (!do_sample) {
                first_tok = out_tok;
            } else if (use_gpu_topk) {
                engine.read_topk_logits(1, 64, topk_vals.data(), topk_idxs.data());
                first_tok = sampler.sample_from_topk(topk_vals.data(), topk_idxs.data(), 64, sp);
            } else {
                first_tok = xe2::sample_structured_target(sampler, logits_host.data(), vocab_size, sp, io.structured, eos_ids);
            }
            if (use_mtp) {
                for (int i = 0; i < chunk - 1; ++i) mtp_tok_buf[i] = prompt[pos + i + 1];
                mtp_tok_buf[chunk - 1] = first_tok;
                engine.mtp_forward(mtp_tok_buf.data(), positions_buf.data(), chunk,
                                   /*from_target_h=*/true, nullptr,
                                   /*compute_lm_head=*/false, /*compute_topk=*/false);
            }
        } else if (use_mtp) {
            for (int i = 0; i < chunk; ++i) mtp_tok_buf[i] = prompt[pos + i + 1];
            engine.mtp_forward(mtp_tok_buf.data(), positions_buf.data(), chunk,
                               /*from_target_h=*/true, nullptr,
                               /*compute_lm_head=*/false, /*compute_topk=*/false);
        }
        if (!is_last && tier2_ok) {
            put_midprompt_snapshot(*prefix_cache, engine, plan, prompt, pos + chunk, prefill_chunk, use_mtp);
        }
        pos += chunk;
        checkpoint.save(pos, engine, use_mtp);
    }
    auto t_pre1 = std::chrono::steady_clock::now();
    double prefill_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();

    std::vector<int> gen;
    gen.reserve(max_tokens);
    gen.push_back(first_tok);

    if (!io.quiet) {
        std::printf("[sampling] temp=%.2f top_p=%.2f top_k=%d seed=%llu (%s)\n",
                    sp.temperature, sp.top_p, sp.top_k, (unsigned long long)sp.seed,
                    sp.temperature > 0.0f ? "model-card/sampled" : "greedy/exactness-only");
        std::printf("[prefill] %d tokens in %.2f ms (%.1f tok/s), first_tok=%d\n",
                    n_prompt, prefill_ms, n_prompt * 1000.0 / prefill_ms, first_tok);
    }

    int cur_tok = first_tok;
    int decode_steps = 0;
    int total_drafted = 0;
    int total_accepted = 0;
    int mtp_reached[8] = {0}, mtp_acc_d[8] = {0};
    double draft_ms = 0.0, verify_ms = 0.0, commit_ms = 0.0;
    bool hit_eos = false;
    emit_token_if_cb(io, first_tok, hit_eos, is_eos(first_tok), stop_on_eos, sampler.logprobs(sp));
    if (live_state && tier1_ok) {
        live_state->tokens = prompt;
        live_state->has_mtp = use_mtp;
        live_state->has_dflash = false;
        live_state->valid = true;
    }
    if (tier2_ok && plan.system_len > 0 && prefix_cache->should_save(n_prompt, cached_tokens) && plan.keep_end_entry(n_prompt) &&
        engine.prefix_snapshot_bytes(n_prompt, use_mtp) <= prefix_cache->max_bytes()) {
        try {
            auto entry = engine.capture_prefix_entry(prompt, use_mtp);
            entry->split_len = plan.split_len_for(n_prompt);
            prefix_cache->put(std::move(entry));
        } catch (...) {}
    }

    // For MTP step 0 right after prefill: we already fed prompt[n_prompt-1] + first_tok into MTP
    // above, and saved d_mtp_h_! Actually to predict draft[0] for pos=n_prompt from prefill's
    // target_h[n_prompt-1], we simply run lm_head or re-run 1-token MTP on the first decode step.
    // Simpler & exact: during decode loop, whenever we have accepted (1 + n_acc) tokens at
    // [prev_pos .. prev_pos + n_acc], we feed them to MTP on the next draft step.
    // Right after prefill, d_mtp_h_ holds the MTP post-layer hidden at (n_prompt - 1)!
    bool have_prefill_mtp_h = use_mtp;
    std::vector<int> last_accepted_toks;
    std::vector<int> last_accepted_pos;

    auto t_dec0 = std::chrono::steady_clock::now();
    while (!hit_eos && (int)gen.size() < max_tokens && pos < engine.max_seq_) {
        int remaining = max_tokens - (int)gen.size();
        int k_want = use_mtp ? std::min(mtp_k, std::min(remaining - 1, engine.max_seq_ - pos - 2)) : 0;
        if (k_want > 0) {
            auto td0 = std::chrono::steady_clock::now();
            std::vector<int> draft_toks(k_want);
            std::vector<std::vector<int>> q_ids(k_want);
            std::vector<std::vector<float>> q_probs(k_want);

            // Draft step 0: if coming straight from prefill, d_mtp_h_ was just updated at (n_prompt - 1)
            // -> run MTP final mixer on d_mtp_h_ via 1-token draft or feed last_accepted_toks!
            // Actually, feeding (last_accepted_toks, last_accepted_pos) with from_target_h=true
            // produces draft_toks[0] directly! Right after prefill, target_h at (n_prompt-1) is at
            // d_h_pre_mixer_[last_chunk - 1], so handle prefill cleanly by skipping MTP on step 0
            // (1 serial step) OR even cleaner: always feed the last prompt token + first_tok!
            if (have_prefill_mtp_h) {
                // Step 0 after prefill: d_mtp_h_ is already at (n_prompt-1) -> predict draft_toks[0]
                // by running a 1-step serial target first? Wait: even faster — just use 1 serial step
                // to prime d_h_pre_mixer_[0] (costs 1 step out of 128+ and keeps MTP 100% uniform!).
                have_prefill_mtp_h = false;
                int next_tok = 0;
                engine.forward_batch(&cur_tok, &pos, 1, &next_tok, true,
                                     (do_sample && !use_gpu_topk) ? logits_host.data() : nullptr,
                                     /*is_verify=*/false);
                if (do_sample) {
                    if (use_gpu_topk) {
                        engine.read_topk_logits(1, 64, topk_vals.data(), topk_idxs.data());
                        next_tok = sampler.sample_from_topk(topk_vals.data(), topk_idxs.data(), 64, sp);
                    } else {
                        next_tok = xe2::sample_structured_target(sampler, logits_host.data(), vocab_size, sp, io.structured, eos_ids);
                    }
                }
                if (live_state && live_state->valid) live_state->tokens.push_back(cur_tok);
                last_accepted_toks = {next_tok};
                last_accepted_pos  = {pos};
                decode_steps += 1;
                pos += 1;
                gen.push_back(next_tok);
                cur_tok = next_tok;
                emit_token_if_cb(io, next_tok, hit_eos, is_eos(next_tok), stop_on_eos, sampler.logprobs(sp));
                continue;
            }

            // Produce draft_toks[0] from target's d_h_pre_mixer_[0..n_feed-1] + last_accepted_toks
            const bool sample_draft = do_sample && !sp.has_penalties();
            int d0_greedy = 0;
            engine.mtp_forward(last_accepted_toks.data(), last_accepted_pos.data(),
                               (int)last_accepted_toks.size(), /*from_target_h=*/true,
                               &d0_greedy, /*compute_lm_head=*/true, /*compute_topk=*/use_gpu_topk);
            if (!sample_draft) {
                draft_toks[0] = d0_greedy;
            } else if (use_gpu_topk) {
                engine.read_topk_logits(1, 64, topk_vals.data(), topk_idxs.data());
                draft_toks[0] = sampler.sample_topk_with_probs(topk_vals.data(), topk_idxs.data(), 64, sp,
                                                               q_ids[0], q_probs[0]);
            } else {
                engine.read_all_logits(logits_host.data(), 1);
                draft_toks[0] = sampler.sample_one(logits_host.data(), vocab_size, sp);
            }

            // Chain draft_toks[1..k_want-1] using MTP's own d_mtp_h_
            for (int d = 1; d < k_want; ++d) {
                int dp = pos + d - 1;
                int dt = draft_toks[d - 1];
                int dg = 0;
                engine.mtp_forward(&dt, &dp, 1, /*from_target_h=*/false,
                                   &dg, /*compute_lm_head=*/true, /*compute_topk=*/use_gpu_topk);
                if (!sample_draft) {
                    draft_toks[d] = dg;
                } else if (use_gpu_topk) {
                    engine.read_topk_logits(1, 64, topk_vals.data(), topk_idxs.data());
                    draft_toks[d] = sampler.sample_topk_with_probs(topk_vals.data(), topk_idxs.data(), 64, sp,
                                                                   q_ids[d], q_probs[d]);
                } else {
                    engine.read_all_logits(logits_host.data(), 1);
                    draft_toks[d] = sampler.sample_one(logits_host.data(), vocab_size, sp);
                }
            }
            auto td1 = std::chrono::steady_clock::now();
            draft_ms += std::chrono::duration<double, std::milli>(td1 - td0).count();

            // Verify batch [cur_tok, draft_toks[0..k_want-1]] at [pos .. pos+k_want]
            auto tv0 = std::chrono::steady_clock::now();
            int M_ver = 1 + k_want;
            std::vector<int> v_toks(M_ver), v_pos(M_ver), next_toks(M_ver);
            v_toks[0] = cur_tok;
            v_pos[0] = pos;
            for (int d = 0; d < k_want; ++d) {
                v_toks[1 + d] = draft_toks[d];
                v_pos[1 + d] = pos + 1 + d;
            }
            engine.forward_batch(v_toks.data(), v_pos.data(), M_ver, next_toks.data(),
                                 /*compute_lm_head=*/true, nullptr, /*is_verify=*/true);

            int n_acc = 0;
            int bonus = 0;
            if (!do_sample) {
                for (int d = 0; d < k_want; ++d) {
                    if (next_toks[d] == draft_toks[d]) ++n_acc;
                    else break;
                }
                bonus = next_toks[n_acc];
            } else if (use_gpu_topk) {
                engine.read_topk_logits(M_ver, 64, topk_vals.data(), topk_idxs.data());
                bool rejected = false;
                for (int d = 0; d < k_want; ++d) {
                    const float* rv = topk_vals.data() + (size_t)d * 64;
                    const int*   ri = topk_idxs.data() + (size_t)d * 64;
                    int repl = 0;
                    if (sampler.verify_draft_token_dist_topk(rv, ri, 64, draft_toks[d],
                                                             q_ids[d].data(), q_probs[d].data(),
                                                             (int)q_ids[d].size(), sp, repl)) {
                        ++n_acc;
                    } else {
                        bonus = repl;
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    const float* rv = topk_vals.data() + (size_t)k_want * 64;
                    const int*   ri = topk_idxs.data() + (size_t)k_want * 64;
                    bonus = sampler.sample_from_topk(rv, ri, 64, sp);
                }
            } else {
                engine.read_all_logits(logits_host.data(), M_ver);
                bool rejected = false;
                for (int d = 0; d < k_want; ++d) {
                    const float* row = logits_host.data() + (size_t)d * vocab_size;
                    int repl = 0;
                    if (sampler.verify_draft_token(row, vocab_size, draft_toks[d], sp, repl)) {
                        ++n_acc;
                    } else {
                        bonus = repl;
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    bonus = sampler.sample_one(logits_host.data() + (size_t)k_want * vocab_size, vocab_size, sp);
                }
            }
            auto tv1 = std::chrono::steady_clock::now();
            verify_ms += std::chrono::duration<double, std::milli>(tv1 - tv0).count();

            // Commit the (1 + n_acc) accepted input tokens to PLE conv ring, GDN S_state & token_history_!
            auto tc0 = std::chrono::steady_clock::now();
            engine.commit_verify(v_toks.data(), pos, 1 + n_acc);
            if (live_state && live_state->valid) {
                for (int cc = 0; cc < 1 + n_acc; ++cc) live_state->tokens.push_back(v_toks[cc]);
            }
            auto tc1 = std::chrono::steady_clock::now();
            commit_ms += std::chrono::duration<double, std::milli>(tc1 - tc0).count();

            decode_steps += 1;
            total_drafted += k_want;
            total_accepted += n_acc;
            for (int d = 0; d < k_want && d < 8; ++d) {
                if (d <= n_acc) mtp_reached[d] += 1;
                if (d < n_acc)  mtp_acc_d[d] += 1;
            }

            last_accepted_toks.clear();
            last_accepted_pos.clear();
            for (int d = 0; d < n_acc; ++d) {
                last_accepted_toks.push_back(draft_toks[d]);
                last_accepted_pos.push_back(pos + d);
            }
            last_accepted_toks.push_back(bonus);
            last_accepted_pos.push_back(pos + n_acc);

            for (int d = 0; d < n_acc && (int)gen.size() < max_tokens; ++d) {
                gen.push_back(draft_toks[d]);
                emit_token_if_cb(io, draft_toks[d], hit_eos, is_eos(draft_toks[d]), stop_on_eos);
                if (hit_eos) break;
            }
            if (!hit_eos && (int)gen.size() < max_tokens) {
                gen.push_back(bonus);
                emit_token_if_cb(io, bonus, hit_eos, is_eos(bonus), stop_on_eos);
            }
            pos += 1 + n_acc;
            cur_tok = bonus;
        } else {
            int next_tok = 0;
            engine.forward_batch(&cur_tok, &pos, 1, &next_tok, true,
                                 (do_sample && !use_gpu_topk) ? logits_host.data() : nullptr,
                                 /*is_verify=*/false);
            if (do_sample) {
                if (use_gpu_topk) {
                    engine.read_topk_logits(1, 64, topk_vals.data(), topk_idxs.data());
                    next_tok = sampler.sample_from_topk(topk_vals.data(), topk_idxs.data(), 64, sp);
                } else {
                    next_tok = xe2::sample_structured_target(sampler, logits_host.data(), vocab_size, sp, io.structured, eos_ids);
                }
            }
            if (live_state && live_state->valid) live_state->tokens.push_back(cur_tok);
            decode_steps += 1;
            pos += 1;
            gen.push_back(next_tok);
            cur_tok = next_tok;
            emit_token_if_cb(io, next_tok, hit_eos, is_eos(next_tok), stop_on_eos, sampler.logprobs(sp));
        }
    }
    auto t_dec1 = std::chrono::steady_clock::now();
    double dec_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    int gen_after_first = (int)gen.size() - 1;
    double tok_s = (gen_after_first > 0 && dec_ms > 0.0) ? (gen_after_first * 1000.0 / dec_ms) : 0.0;

    if (use_mtp && live_state && live_state->valid && !last_accepted_toks.empty()) {
        try {
            engine.mtp_forward(last_accepted_toks.data(), last_accepted_pos.data(),
                               (int)last_accepted_toks.size(), /*from_target_h=*/true,
                               nullptr, /*compute_lm_head=*/false, /*compute_topk=*/false);
        } catch (...) {
            live_state->has_mtp = false;
        }
    }
    fill_stats(io, n_prompt, (int)gen.size(), prefill_ms, dec_ms, hit_eos, total_drafted, total_accepted, cached_tokens);
    if (!io.quiet) {
        std::printf("\n[decode] %d tokens (%d steps) in %.2f ms -> %.2f tok/s",
                    gen_after_first, decode_steps, dec_ms, tok_s);
        if (total_drafted > 0) {
            std::printf(" [mtp-K%d: drafted=%d accepted=%d accept_rate=%.1f%% avg_tok_per_step=%.2f | draft=%.2fms verify=%.2fms commit=%.2fms | by_d:",
                        mtp_k, total_drafted, total_accepted,
                        100.0 * total_accepted / total_drafted,
                        (double)gen_after_first / std::max(1, decode_steps),
                        draft_ms / std::max(1, decode_steps),
                        verify_ms / std::max(1, decode_steps),
                        commit_ms / std::max(1, decode_steps));
            for (int d = 0; d < mtp_k && d < 8; ++d) {
                std::printf(" d%d=%d/%d(%.0f%%)", d, mtp_acc_d[d], mtp_reached[d],
                            mtp_reached[d] > 0 ? 100.0 * mtp_acc_d[d] / mtp_reached[d] : 0.0);
            }
            std::printf("]");
        }
        std::printf("\n");
        if (io.print_tokens) {
            std::printf("[tokens]");
            for (int t : gen) std::printf(" %d", t);
            std::printf("\n");
        }
    }
    return 0;
}

// Command lists recorded so far on every device the engine drives (the drafter shares rank 0's runtime).
static uint64_t graph_records(const xe2::Qwen4Engine& e) { return e.l0_.records_; }
static uint64_t graph_records(const xe2::Qwen4TPGroup& g) {
    uint64_t n = 0;
    for (const auto& l : g.l0s_) n += l->records_;
    return n;
}

// DFlash-2 block drafting for Qwen4 (RadixArk/Qwen4-35B-A3B-Dflash2). Each step: the drafter proposes K tokens
// after cur_tok, one M=1+K target pass verifies them, commit_verify keeps the accepted prefix (GDN state, conv and
// PLE rings; nothing else may run the target between verify and commit), and the committed rows' target taps
// extend the drafter context. Greedy output equals serial greedy when verify rows are M-invariant (the
// wave-5 base routing for M<=8). Sampled decoding uses Leviathan/Chen acceptance against the selector's q.
// XE_DFLASH_ADAPTIVE_K=1: the target verifies only the first k <= K drafts (Qwen4AdaptiveK, an exact stopping rule).
// XE_ASYNC_COMMIT=1: commit_verify + ingest_context are submitted without a host wait; the next propose() syncs once.
template <typename EngineT>
static int run_qwen4_dflash2_session(EngineT& engine,
                                     xe2::Qwen4DFlash2Drafter& df,
                                     const std::vector<int>& prompt,
                                     int prefill_chunk,
                                     int max_tokens,
                                     int dflash_k,
                                     bool stop_on_eos,
                                     const std::set<int>& eos_ids,
                                     const xe2::SamplingParams& sp,
                                     const std::string& dump_logits_path,
                                     const SessionIO& io = {},
                                     xe2::Q4PrefixCache* prefix_cache = nullptr,
                                     xe2::Q4LiveSlotState* live_state = nullptr,
                                     const xe2::Qwen4VisionContext* vision_ctx = nullptr,
                                     int system_prefix_tokens = 0) {
    const bool has_vision = (vision_ctx != nullptr && vision_ctx->active());
    const bool do_sample = sp.needs_cpu_selection();
    const bool use_gpu_topk = sp.uses_gpu_topk();
    if (sp.temperature > 0.0f && !sp.has_penalties() && (sp.top_k < 1 || sp.top_k > 64)) {
        throw std::runtime_error("DFlash-2 sampled decoding needs top_k in 1..64 (got " + std::to_string(sp.top_k) +
                                 "): drafts are verified against the exact GPU top-64 list. Use greedy or set top_k");
    }
    const int n_prompt = (int)prompt.size();
    int cached_tokens = 0;
    const bool pc_on = (!has_vision && prefix_cache != nullptr && prefix_cache->enabled() && dump_logits_path.empty());
    if (pc_on) {
        int live_len = live_state ? live_state->match_strict_prefix(prompt, false, true) : 0;
        auto snap = prefix_cache->find_best(prompt, false, true, q4_request_split(prompt, system_prefix_tokens));
        int snap_len = snap ? (int)snap->tokens.size() : 0;
        if (live_len >= snap_len && live_len > 0) {
            if (io.stats) io.stats->prefix_result = PrefixCacheResult::Live;
            cached_tokens = live_len;
            prefix_cache->hits_live += 1;
            prefix_cache->saved_tokens += (uint64_t)live_len;
            df.observe_tokens(prompt.data() + live_len, (int)prompt.size() - live_len);
        } else if (snap && snap_len > 0) {
            engine.restore_prefix_entry(*snap);
            df.restore_kv_snapshot(snap->df_k_cache, snap->df_v_cache);
            df.observe_tokens(prompt.data(), (int)prompt.size());
            if (io.stats) io.stats->prefix_result = PrefixCacheResult::Snapshot;
            cached_tokens = snap_len;
            prefix_cache->hits_snap += 1;
            prefix_cache->saved_tokens += (uint64_t)snap_len;
        } else {
            engine.reset_state();
            df.reset_state();
            df.observe_tokens(prompt.data(), (int)prompt.size());
            if (io.stats) io.stats->prefix_result = PrefixCacheResult::Miss;
            prefix_cache->misses += 1;
        }
    } else {
        engine.reset_state();
        df.reset_state();
        df.observe_tokens(prompt.data(), (int)prompt.size()); // compact draft head: prompt ids join the ring
    }
    if (has_vision) engine.set_vision_context(*vision_ctx);
    if (live_state) live_state->invalidate();
    auto is_eos = [&](int tid) { return eos_ids.count(tid) > 0; };
    const int vocab_size = engine.cfg_.vocab_size;
    xe2::Sampler sampler(sp, prompt);
    const int sel_k = df.cfg().selector_top_k;
    const int k_max = std::min(dflash_k, df.max_draft());

    auto t_pre0 = std::chrono::steady_clock::now();
    std::vector<float> logits_host;
    if ((do_sample && !use_gpu_topk) || !dump_logits_path.empty()) {
        logits_host.resize((size_t)(1 + k_max) * vocab_size);
    }
    std::vector<float> topk_vals((size_t)(1 + k_max) * 64);
    std::vector<int>   topk_idxs((size_t)(1 + k_max) * 64);

    // Chunk split + mid-prompt checkpoints of this prefill (bit-exact only on a chunk end: see the header).
    xe2::Tier2CheckpointPlan plan = xe2::Tier2CheckpointPlan::make(
        pc_on ? prefix_cache : nullptr, n_prompt, cached_tokens, system_prefix_tokens);
    const int ingest_from = std::max(0, n_prompt - df.cfg().sliding_window); // drafter attends to the last window only
    int pos = cached_tokens;
    int first_tok = 0;
    std::vector<int> positions_buf(std::max(prefill_chunk, 16));
    const xe2::Q4PrefillCheckpoint checkpoint((pc_on && plan.system_len == 0) ? prefix_cache : nullptr, prompt, cached_tokens);
    while (pos < n_prompt) {
        if (prefill_aborted(io, pos, n_prompt, t_pre0, cached_tokens)) return 0;
        const int chunk = (plan.system_len > 0)
            ? plan.clamp_chunk_end(pos, std::min(prefill_chunk, n_prompt - pos))
            : checkpoint.chunk_size(pos, prefill_chunk);
        const bool is_last = (pos + chunk == n_prompt);
        for (int i = 0; i < chunk; ++i) positions_buf[i] = pos + i;
        int out_tok = 0;
        engine.forward_batch(&prompt[pos], positions_buf.data(), chunk,
                             is_last ? &out_tok : nullptr,
                             /*compute_lm_head=*/is_last,
                             (is_last && ((do_sample && !use_gpu_topk) || !dump_logits_path.empty()))
                                 ? logits_host.data() : nullptr,
                             /*is_verify=*/false, /*compute_topk=*/use_gpu_topk);
        if (pos + chunk > ingest_from) {
            const int r0 = std::max(0, ingest_from - pos);
            df.ingest_context(pos + r0, chunk - r0, r0);
        }
        if (is_last) {
            if (!dump_logits_path.empty()) {
                std::ofstream ofs(dump_logits_path, std::ios::binary);
                ofs.write(reinterpret_cast<const char*>(logits_host.data()), (size_t)vocab_size * sizeof(float));
            }
            if (!do_sample) {
                first_tok = out_tok;
            } else if (use_gpu_topk) {
                engine.read_topk_logits(1, 64, topk_vals.data(), topk_idxs.data());
                first_tok = sampler.sample_from_topk(topk_vals.data(), topk_idxs.data(), 64, sp);
            } else {
                first_tok = sampler.sample_one(logits_host.data(), vocab_size, sp);
            }
        } else if (pc_on) {
            // Mid-prompt checkpoint with the drafter's KV window (ingest_context above has run).
            const int take = plan.checkpoint_len(pos + chunk, prefill_chunk);
            if (take > 0 && prefix_cache->len_possible(take, false, true) &&
                engine.prefix_snapshot_bytes(take, false) + df.kv_snapshot_bytes(take) <= prefix_cache->max_bytes()) {
                try {
                    auto entry = engine.capture_prefix_prefix(prompt, take, false);
                    entry->has_dflash = true;
                    df.capture_kv_snapshot(entry->df_k_cache, entry->df_v_cache, (int)entry->tokens.size());
                    entry->split_len = plan.split_len_for(take);
                    prefix_cache->put(std::move(entry));
                } catch (...) {}
            }
        }
        pos += chunk;
        checkpoint.save_dflash(pos, engine, df);
    }
    auto t_pre1 = std::chrono::steady_clock::now();
    double prefill_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();

    std::vector<int> gen;
    gen.reserve(max_tokens);
    gen.push_back(first_tok);
    if (!io.quiet) {
        std::printf("[sampling] temp=%.2f top_p=%.2f top_k=%d seed=%llu (%s)\n",
                    sp.temperature, sp.top_p, sp.top_k, (unsigned long long)sp.seed,
                    do_sample ? "model-card/sampled" : "greedy/exactness-only");
        std::printf("[prefill] %d tokens in %.2f ms (%.1f tok/s), first_tok=%d\n",
                    n_prompt, prefill_ms, n_prompt * 1000.0 / prefill_ms, first_tok);
    }

    int cur_tok = first_tok;
    int decode_steps = 0;
    int total_drafted = 0;
    int total_accepted = 0;
    int reached[8] = {0}, acc_d[8] = {0};
    double draft_ms = 0.0, verify_ms = 0.0, commit_ms = 0.0;
    bool hit_eos = false;
    emit_token_if_cb(io, first_tok, hit_eos, is_eos(first_tok), stop_on_eos);
    if (live_state && pc_on) {
        live_state->tokens = prompt;
        live_state->has_mtp = false;
        live_state->has_dflash = true;
        live_state->valid = true;
    }
    if (pc_on && plan.system_len > 0 && prefix_cache->should_save(n_prompt, cached_tokens) && plan.keep_end_entry(n_prompt) &&
        engine.prefix_snapshot_bytes(n_prompt, false) + df.kv_snapshot_bytes(n_prompt) <= prefix_cache->max_bytes()) {
        try {
            auto entry = engine.capture_prefix_entry(prompt, false);
            entry->has_dflash = true;
            df.capture_kv_snapshot(entry->df_k_cache, entry->df_v_cache, (int)entry->tokens.size());
            entry->split_len = plan.split_len_for(n_prompt);
            prefix_cache->put(std::move(entry));
        } catch (...) {}
    }

    std::vector<int> draft_toks((size_t)k_max), q_ids((size_t)k_max * sel_k);
    std::vector<float> q_probs((size_t)k_max * sel_k), conf((size_t)k_max);
    std::vector<int> v_toks((size_t)k_max + 1), v_pos((size_t)k_max + 1), next_toks((size_t)k_max + 1);
    const bool adaptive = df.adaptive_k();
    const bool defer = df.async_commit();
    xe2::Qwen4AdaptiveK policy(engine.tp_size_ > 1);
    int k_hist[8] = {0};

    auto t_dec0 = std::chrono::steady_clock::now();
    while (!hit_eos && (int)gen.size() < max_tokens && pos < engine.max_seq_) {
        const int remaining = max_tokens - (int)gen.size();
        const int k_cap = std::min({k_max, remaining - 1, engine.max_seq_ - pos - 2});
        if (k_cap <= 0) {
            int next_tok = 0;
            engine.forward_batch(&cur_tok, &pos, 1, &next_tok, true, nullptr, /*is_verify=*/false,
                                 /*compute_topk=*/use_gpu_topk);
            if (use_gpu_topk) {
                engine.read_topk_logits(1, 64, topk_vals.data(), topk_idxs.data());
                next_tok = sampler.sample_from_topk(topk_vals.data(), topk_idxs.data(), 64, sp);
            } else if (do_sample) {
                engine.read_all_logits(logits_host.data(), 1);
                next_tok = sampler.sample_one(logits_host.data(), vocab_size, sp);
            }
            df.ingest_context(pos, 1, 0);
            if (live_state && live_state->valid) live_state->tokens.push_back(cur_tok);
            decode_steps += 1;
            pos += 1;
            gen.push_back(next_tok);
            cur_tok = next_tok;
            emit_token_if_cb(io, next_tok, hit_eos, is_eos(next_tok), stop_on_eos);
            continue;
        }

        const uint64_t rec0 = adaptive ? graph_records(engine) : 0;
        auto td0 = std::chrono::steady_clock::now();
        // Always the k_cap-draft graph; adaptive K then verifies a prefix of the drafts.
        df.propose(cur_tok, pos, k_cap, sp, sampler, draft_toks.data(), q_ids.data(), q_probs.data(),
                   adaptive ? conf.data() : nullptr);
        auto td1 = std::chrono::steady_clock::now();
        draft_ms += std::chrono::duration<double, std::milli>(td1 - td0).count();
        const int k = adaptive ? policy.choose(conf.data(), k_cap) : k_cap;

        const int m_ver = 1 + k;
        v_toks[0] = cur_tok;
        v_pos[0] = pos;
        for (int d = 0; d < k; ++d) {
            v_toks[1 + d] = draft_toks[d];
            v_pos[1 + d] = pos + 1 + d;
        }
        engine.forward_batch(v_toks.data(), v_pos.data(), m_ver, next_toks.data(),
                             /*compute_lm_head=*/true, nullptr, /*is_verify=*/true, /*compute_topk=*/use_gpu_topk);
        int n_acc = 0;
        int bonus = 0;
        if (!do_sample) {
            while (n_acc < k && next_toks[n_acc] == draft_toks[n_acc]) ++n_acc;
            bonus = next_toks[n_acc];
        } else {
            if (use_gpu_topk) engine.read_topk_logits(m_ver, 64, topk_vals.data(), topk_idxs.data());
            else engine.read_all_logits(logits_host.data(), m_ver);
            bool rejected = false;
            for (int d = 0; d < k; ++d) {
                int repl = 0;
                const auto* ids = q_ids.data() + (size_t)d * sel_k;
                const auto* probs = q_probs.data() + (size_t)d * sel_k;
                const bool accepted = use_gpu_topk
                    ? sampler.verify_draft_token_dist_topk(topk_vals.data() + (size_t)d * 64,
                          topk_idxs.data() + (size_t)d * 64, 64, draft_toks[d], ids, probs, sel_k, sp, repl)
                    : sampler.verify_draft_token_dist(logits_host.data() + (size_t)d * vocab_size,
                          vocab_size, draft_toks[d], ids, probs, sel_k, sp, repl);
                if (accepted) {
                    ++n_acc;
                } else {
                    bonus = repl;
                    rejected = true;
                    break;
                }
            }
            if (!rejected) {
                bonus = use_gpu_topk
                    ? sampler.sample_from_topk(topk_vals.data() + (size_t)k * 64, topk_idxs.data() + (size_t)k * 64, 64, sp)
                    : sampler.sample_one(logits_host.data() + (size_t)k * vocab_size, vocab_size, sp);
            }
        }
        auto tv1 = std::chrono::steady_clock::now();
        verify_ms += std::chrono::duration<double, std::milli>(tv1 - td1).count();

        engine.commit_verify(v_toks.data(), pos, 1 + n_acc, defer);
        df.ingest_context(pos, 1 + n_acc, 0, defer); // taps of the committed verify rows 0..n_acc
        if (live_state && live_state->valid) {
            for (int cc = 0; cc < 1 + n_acc; ++cc) live_state->tokens.push_back(v_toks[cc]);
        }
        auto tc1 = std::chrono::steady_clock::now();
        commit_ms += std::chrono::duration<double, std::milli>(tc1 - tv1).count();
        if (adaptive) {
            policy.observe(k, n_acc);
            const double ms_d = std::chrono::duration<double, std::milli>(td1 - td0).count();
            const double ms_v = std::chrono::duration<double, std::milli>(tv1 - td1).count();
            const double ms_c = std::chrono::duration<double, std::milli>(tc1 - tv1).count();
            policy.observe_time(m_ver, ms_v, ms_d + ms_c, graph_records(engine) == rec0);
        }
        k_hist[k] += 1;

        decode_steps += 1;
        total_drafted += k;
        total_accepted += n_acc;
        for (int d = 0; d < k && d < 8; ++d) {
            if (d <= n_acc) reached[d] += 1;
            if (d < n_acc)  acc_d[d] += 1;
        }
        for (int d = 0; d < n_acc && (int)gen.size() < max_tokens; ++d) {
            gen.push_back(draft_toks[d]);
            emit_token_if_cb(io, draft_toks[d], hit_eos, is_eos(draft_toks[d]), stop_on_eos);
            if (hit_eos) break;
        }
        if (!hit_eos && (int)gen.size() < max_tokens) {
            gen.push_back(bonus);
            emit_token_if_cb(io, bonus, hit_eos, is_eos(bonus), stop_on_eos);
        }
        pos += 1 + n_acc;
        cur_tok = bonus;
    }
    if (defer) engine.drain_deferred(); // the last step's commit / ingest
    auto t_dec1 = std::chrono::steady_clock::now();
    double dec_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    int gen_after_first = (int)gen.size() - 1;
    double tok_s = (gen_after_first > 0 && dec_ms > 0.0) ? (gen_after_first * 1000.0 / dec_ms) : 0.0;

    fill_stats(io, n_prompt, (int)gen.size(), prefill_ms, dec_ms, hit_eos, total_drafted, total_accepted, cached_tokens);
    if (!io.quiet) {
        std::printf("\n[decode] %d tokens (%d steps) in %.2f ms -> %.2f tok/s",
                    gen_after_first, decode_steps, dec_ms, tok_s);
        if (total_drafted > 0) {
            std::printf(" [dflash-K%d: drafted=%d accepted=%d accept_rate=%.1f%% avg_tok_per_step=%.2f | draft=%.2fms verify=%.2fms commit+ingest=%.2fms | by_d:",
                        k_max, total_drafted, total_accepted,
                        100.0 * total_accepted / total_drafted,
                        (double)gen_after_first / std::max(1, decode_steps),
                        draft_ms / std::max(1, decode_steps),
                        verify_ms / std::max(1, decode_steps),
                        commit_ms / std::max(1, decode_steps));
            for (int d = 0; d < k_max && d < 8; ++d) {
                std::printf(" d%d=%d/%d(%.0f%%)", d, acc_d[d], reached[d],
                            reached[d] > 0 ? 100.0 * acc_d[d] / reached[d] : 0.0);
            }
            std::printf("]");
        }
        std::printf("\n");
        if (adaptive && total_drafted > 0) {
            // drafted= above counts verified drafts; every step drafted k_cap.
            int k_steps = 0;
            for (int kk = 1; kk <= k_max; ++kk) k_steps += k_hist[kk];
            std::printf("[dflash-adaptive-k] avg_k=%.2f k_hist:", (double)total_drafted / std::max(1, k_steps));
            for (int kk = 1; kk <= k_max; ++kk) std::printf(" k%d=%d", kk, k_hist[kk]);
            std::printf(" | ema_acc:");
            for (int d = 0; d < k_max; ++d) std::printf(" d%d=%.2f", d, policy.ema_acc(d));
            std::printf(" | ver_ms:");
            for (int m = 2; m <= k_max + 1; ++m) std::printf(" m%d=%.2f", m, policy.ver_ms(m));
            std::printf(" fixed=%.2f\n", policy.fixed_ms());
        }
        if (io.print_tokens) {
            std::printf("[tokens]");
            for (int t : gen) std::printf(" %d", t);
            std::printf("\n");
        }
    }
    return 0;
}

template <typename EngineT>
static int run_qwen4_any(EngineT& engine, xe2::Qwen4DFlash2Drafter* dflash, int dflash_k,
                         const std::vector<int>& prompt, int prefill_chunk, int max_tokens, int mtp_k,
                         bool stop_on_eos, const std::set<int>& eos_ids, const xe2::SamplingParams& sp,
                         const std::string& dump_logits_path, const SessionIO& io = {},
                         xe2::Q4PrefixCache* prefix_cache = nullptr,
                         xe2::Q4LiveSlotState* live_state = nullptr,
                         const xe2::Qwen4VisionContext* vision_ctx = nullptr,
                         int system_prefix_tokens = 0, int first_image_pos = -1) {
    // CLI fails closed in run_main if --dflash has sampled top_k outside 1..64.
    // For HTTP requests (io.quiet) where OpenAI clients omit top_k (top_k == 0), fall back cleanly to non-spec decode.
    const bool http_unsupp_topk = io.quiet && sp.temperature > 0.0f && !sp.has_penalties() && (sp.top_k < 1 || sp.top_k > 64);
    if (dflash && http_unsupp_topk) {
        static std::atomic<bool> logged_topk_fb{false};
        if (!logged_topk_fb.exchange(true)) {
            std::fprintf(stderr, "[dflash] note: sampled HTTP request has top_k=%d (DFlash sampling supports 1..64); falling back to serial decode for this request\n", sp.top_k);
        }
    }
    if (dflash && !http_unsupp_topk && !io.structured && !sp.reports_logprobs()) {
        return run_qwen4_dflash2_session(engine, *dflash, prompt, prefill_chunk, max_tokens, dflash_k,
                                         stop_on_eos, eos_ids, sp, dump_logits_path, io, prefix_cache, live_state,
                                         vision_ctx, system_prefix_tokens);
    }
    return run_qwen4_session(engine, prompt, prefill_chunk, max_tokens, mtp_k, stop_on_eos, eos_ids, sp,
                             dump_logits_path, io, prefix_cache, live_state, vision_ctx, system_prefix_tokens,
                             first_image_pos);
}


template <typename EngineT>
static int run_qwen4_eval_seq_logits(EngineT& engine, const std::string& in_path, const std::string& out_path) {
    std::ifstream ifs(in_path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open --eval-seq-logits input: " + in_path);
    int32_t hdr[2] = {0, 0};
    ifs.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    int S = hdr[0], L = hdr[1];
    if (S <= 0 || L <= 0) throw std::runtime_error("--eval-seq-logits invalid shape");
    std::vector<int32_t> ids((size_t)S * L);
    ifs.read(reinterpret_cast<char*>(ids.data()), (std::streamsize)(ids.size() * sizeof(int32_t)));
    if (!ifs) throw std::runtime_error("--eval-seq-logits truncated input");
    const int V = engine.cfg_.vocab_size;
    std::ofstream ofs(out_path, std::ios::binary);
    if (!ofs) throw std::runtime_error("Cannot open --eval-seq-logits output: " + out_path);
    int32_t ohdr[3] = {S, L, V};
    ofs.write(reinterpret_cast<const char*>(ohdr), sizeof(ohdr));

    auto f32_to_f16 = [](float x) -> uint16_t {
        uint32_t u;
        std::memcpy(&u, &x, 4);
        uint32_t sign = (u >> 16) & 0x8000u;
        int exp = (int)((u >> 23) & 0xFFu) - 127 + 15;
        uint32_t mant = u & 0x7FFFFFu;
        if (exp <= 0) return (uint16_t)sign;
        if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
        return (uint16_t)(sign | (((uint32_t)exp << 10) + ((mant + 0x1000u) >> 13)));
    };

    std::vector<int> pos_buf(8), out_tok(8);
    std::vector<float> lg_f32((size_t)8 * V);
    std::vector<uint16_t> lg_f16((size_t)8 * V);
    auto t0 = std::chrono::steady_clock::now();
    for (int s = 0; s < S; ++s) {
        engine.reset_state();
        const int* seq = ids.data() + (size_t)s * L;
        for (int p0 = 0; p0 < L; p0 += 8) {
            int ch = std::min(8, L - p0);
            for (int i = 0; i < ch; ++i) pos_buf[i] = p0 + i;
            engine.forward_batch(seq + p0, pos_buf.data(), ch, out_tok.data(),
                                 /*compute_lm_head=*/true, nullptr, /*is_verify=*/true, /*compute_topk=*/false);
            engine.read_all_logits(lg_f32.data(), ch);
            engine.commit_verify(seq + p0, p0, ch);
            const size_t n = (size_t)ch * V;
            for (size_t i = 0; i < n; ++i) lg_f16[i] = f32_to_f16(lg_f32[i]);
            ofs.write(reinterpret_cast<const char*>(lg_f16.data()), (std::streamsize)(n * sizeof(uint16_t)));
        }
    }
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[eval-seq-logits] S=%d L=%d V=%d -> %s in %.2fs\n", S, L, V, out_path.c_str(), dt);
    return 0;
}

static void print_usage() {
    std::fprintf(stderr,
        "xe-serve 0.5.0 — Native Intel Xe2 Level-Zero Inference Engine\n\n"
        "Usage:\n"
        "  xe-serve --list-devices\n"
        "  xe-serve inspect <model_dir> [--verify-sha256] [--json]\n"
        "  xe-serve repl --model <dir> [--system <text>] [--no-think] [--config <file.json>]\n"
        "  xe-serve agent|launch <harness> [--model <dir>] [--port 8000] [--max-seq N] [--idle-exit 15m | --keep] [--sync] [-- <args...>]\n"
        "  xe-serve env <harness|openai> [--port 8000] [--api-key <key>]\n"
        "  xe-serve stop [--port 8000] [--all]\n"
        "  xe-serve addon list | path|install|remove <loop|dflash> [--model <dir>] [--depth 2|3]\n"
        "  xe-serve [serve] --model <dir> [--serve] [--host 127.0.0.1] [--port 8000] [--served-model-name <id>]\n"
        "           [--api-key <key>] (or XE_API_KEY / XE_SERVE_API_KEY) [--idle-exit <duration>] [--cors-origin <origin>]\n"
        "           [--loop [DIR] [--loop-depth 2|3]] (experimental third-party Looped-Qwen4 add-on: layers 12-27 run 2-3x/tok;\n"
        "                                             T=3 ~half tok/s & +16.5 KiB VRAM/tok; install: xe-serve addon install loop)\n"
        "           [--vision <file_or_dir> | --no-vision] [--image <path>] (Native Qwen4 Vision)\n"
        "           [--kernels <dir>] [--device 0] [--max-seq 32768] [--kv-dtype bf16|bf16-shared|int8-shared]\n"
        "           [--dflash2 <drafter_dir> [--dflash2-lmhead <c_int4.safetensors>] [--draft-k 1..7]]\n"
        "           [--dflash [qwen4_drafter_dir] [--dflash-k 1..7] [--dflash-vocab-map <ids.i32>]] (alias --dflash-model; Qwen4 MoE only)\n"
        "           [--dspark 1..7] [--suffix-draft 1..7] [--prefill-chunk 64|128] [--bf16-hc] [--bf16-head] [--no-mtp] [--vram-cap <GiB>] [--prefix-cache-mb N] [--no-prefix-cache] [--no-update-check]\n           [--reasoning-effort off|low|high|xhigh] [--no-think]\n"
        "           [--chat <text> [--system <text>] | --prompt <text> | --prompt-ids <csv> | --prompt-file <path>]\n"
        "           [--max-tokens 128] [--greedy | --temp T --top-p P --top-k K --seed S]\n"
        "           [--min-p P] [--presence-penalty P] [--frequency-penalty P] [--repetition-penalty P]\n"
        "           [--cors-origin <origin>] [--force-spirv] [--stop-on-eos] [--version]\n\n"
        "  --sse-keep-alive-interval N   Idle streaming heartbeat in seconds (default: 30, 0 disables)\n\n"
        "Supported models (fail-closed DNR-014):\n"
        "  - Qwen3.5 / Qwen3.8 Hybrid (XeBit4, XeBit3.6m, XeBit3) + optional --dflash2\n"
        "  - Inkling-2-Mini (native NVFP4 / MXFP8) + built-in --dspark 1..7\n"
        "  - Gemma-4-26B-A4B (XeBit4) + optional --suffix-draft 1..7\n"
        "  - Qwen4-35B-A3B MoE (XeBit4, XeBit3.6m, XeBit3) + host N-gram (--ngram-table) + built-in --mtp-k 0..7\n"
        "    or DFlash-2 block drafting --dflash <RadixArk/Qwen4-35B-A3B-Dflash2 dir> --dflash-k 1..7 (TP=1 and TP=2)\n"
        "  - Nanbeige4.3-33B / Llama dense (XeBit4) + optional --suffix-draft 1..7\n");
}

static int run_main(int argc, char** original_argv) {
    if (argc >= 2) {
        const std::string cmd = original_argv[1];
        if (cmd == "inspect") return xe2::run_checkpoint_inspect(argc, original_argv);
        auto probe_gpus = []() -> std::vector<xe2::agent::GpuInfo> {
            std::vector<xe2::agent::GpuInfo> out;
            for (const auto& d : xe2::L0Runtime::probe_devices()) {
                out.push_back(xe2::agent::GpuInfo{d.name, d.vram_bytes});
            }
            return out;
        };
        if (cmd == "agent" || cmd == "launch") return xe2::agent::run_agent_subcommand(argc, original_argv, probe_gpus);
        if (cmd == "env") return xe2::agent::run_env_subcommand(argc, original_argv, probe_gpus);
        if (cmd == "stop") return xe2::agent::run_stop_subcommand(argc, original_argv);
        if (cmd == "addon" || cmd == "addons") return xe2::addons::run_addon_subcommand(argc, original_argv);
    }
    const auto argv = xe2::merge_cli_config(argc, original_argv);
    argc = (int)argv.size();
    std::string model_dir;
    std::string kernel_dir;
    std::string kv_dtype_str = "bf16";
    std::string prompt_csv;
    std::string prompt_file;
    std::string prompt_text;
    std::string chat_text;
    std::string system_text;
    std::string dump_logits_path;
    std::string eval_seq_in;
    std::string eval_seq_out;
    std::string dflash2_dir;
    std::string dflash2_lmhead_path;
    bool want_dflash = false;
    std::string dflash_dir; // Qwen4 DFlash-2 drafter (--dflash [DIR] / --dflash-model)
    bool want_loop = false;
    std::string loop_dir;   // Looped-Qwen4-35B-A3B adapter dir (--loop [DIR])
    int loop_depth = 0;     // --loop-depth {1,2,3} (defaults to bundle num_passes or 3 when --loop is set)
    std::string vision_path; // --vision [<file_or_dir>] (Qwen4 Vision ViT weights)
    bool want_vision = false;
    bool no_vision = false;  // --no-vision (explicitly disable vision to save ~1.0 GiB VRAM)
    std::vector<std::string> cli_image_paths; // --image <path> for CLI multimodal chat
    std::string verify_vision_png;
    std::string verify_vision_ref;
    std::string dflash_vocab_map; // Qwen4 DFlash-2 compact draft head ids (--dflash-vocab-map, raw int32)
    int dflash_k = 7;
    bool set_dflash_k = false;
    std::string ngram_table_path;
    int mtp_k = 0;
    std::string served_model_name;
    std::string host = "127.0.0.1";
    std::string cors_origin;
    std::string api_key;
    bool api_key_flag = false;
    double idle_exit_seconds = 0.0;
    bool explicit_kernels = false;
    int port = 8000;
    int device_idx = 0;
    int tp_size = 1;
    int max_concurrent = 1;
    int max_body_mb = 64;
    auto sse_keep_alive_interval = HttpServerConfig{}.sse_keep_alive_interval;
    std::string devices_csv;
    int max_seq = 32768;
    int max_tokens = 128;
    int suffix_k = 0;
    int dspark_k = 0;
    int draft_k = 7;
    bool set_draft_k = false;
    int bench_depth = 0;
    int prefill_chunk = 0;
    bool serve_mode = false;
    bool repl_mode = false;
    bool no_graph = false;
    bool verify_w4a8 = false;
    bool dpas_m1 = false;
    bool force_spirv = false;
    bool stop_on_eos = false;
    bool force_greedy = false;
    bool enable_thinking = true;
    ThinkEffort default_reasoning_effort = ThinkEffort::High;
    bool prefix_cache_enabled = true;
    bool check_updates = true;
    int64_t prefix_cache_mb = -1; // -1 => auto (min(4096 MiB, 25% MemAvailable) when >= 8 GiB free, else 0)
    bool set_temp = false, set_top_p = false, set_top_k = false;
    float cli_temp = 0.0f, cli_top_p = 1.0f;
    int cli_top_k = 0;
    uint64_t seed = 42;
    xe2::SamplingParams cli_sampling;

    auto parse_int = [](const std::string& flag, const std::string& s) -> int {
        size_t idx = 0;
        int v = std::stoi(s, &idx);
        if (idx != s.size()) throw std::runtime_error("Invalid integer for " + flag + ": " + s);
        return v;
    };
    auto parse_u64 = [](const std::string& flag, const std::string& s) -> uint64_t {
        size_t idx = 0;
        uint64_t v = std::stoull(s, &idx);
        if (idx != s.size()) throw std::runtime_error("Invalid unsigned integer for " + flag + ": " + s);
        return v;
    };
    auto parse_f32 = [](const std::string& flag, const std::string& s) -> float {
        size_t idx = 0;
        float v = std::stof(s, &idx);
        if (idx != s.size()) throw std::runtime_error("Invalid float for " + flag + ": " + s);
        return v;
    };
    auto next_val = [&](const std::string& flag, int& i) -> std::string {
        if (i + 1 >= argc) throw std::runtime_error("Missing value for " + flag);
        return argv[++i];
    };

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--help" || a == "-h") { print_usage(); return 0; }
        else if (a == "--version" || a == "-V") { std::printf("xe-serve %s\n", XE_SERVE_VERSION); return 0; }
        else if (a == "--list-devices") { xe2::L0Runtime::list_devices(); return 0; }
        else if (a == "--cors-origin") cors_origin = next_val(a, i);
        else if (a == "--api-key") { api_key = next_val(a, i); api_key_flag = true; }
        else if (a == "--idle-exit") {
            std::string derr;
            if (!xe2::proto::parse_duration_seconds(next_val(a, i), idle_exit_seconds, derr)) {
                throw std::runtime_error("--idle-exit: " + derr);
            }
        }
        else if (a == "serve" && i == 1) serve_mode = true;
        else if ((a == "repl" && i == 1) || a == "--repl") repl_mode = true;
        else if (a == "--serve") serve_mode = true;
        else if (a == "--host") host = next_val(a, i);
        else if (a == "--port") port = parse_int(a, next_val(a, i));
        else if (a == "--served-model-name") served_model_name = next_val(a, i);
        else if (a == "--model") model_dir = next_val(a, i);
        else if (a == "--kernels") { kernel_dir = next_val(a, i); explicit_kernels = true; }
        else if (a == "--device") device_idx = parse_int(a, next_val(a, i));
        else if (a == "--tp") tp_size = parse_int(a, next_val(a, i));
        else if (a == "--devices") devices_csv = next_val(a, i);
        else if (a == "--max-concurrent") max_concurrent = parse_int(a, next_val(a, i));
        else if (a == "--max-body-mb") max_body_mb = std::max(1, parse_int(a, next_val(a, i)));
        else if (a == "--sse-keep-alive-interval") {
            const int seconds = parse_int(a, next_val(a, i));
            if (seconds < 0) throw std::runtime_error("--sse-keep-alive-interval must be non-negative");
            sse_keep_alive_interval = std::chrono::seconds(seconds);
        }
        else if (a == "--max-seq") max_seq = parse_int(a, next_val(a, i));
        else if (a == "--max-tokens") max_tokens = parse_int(a, next_val(a, i));
        else if (a == "--suffix-draft") suffix_k = parse_int(a, next_val(a, i));
        else if (a == "--dspark") dspark_k = parse_int(a, next_val(a, i));
        else if (a == "--dflash2") dflash2_dir = next_val(a, i);
        else if (a == "--dflash2-lmhead") dflash2_lmhead_path = next_val(a, i);
        else if (a == "--dflash" || a == "--dflash-model") {
            want_dflash = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') dflash_dir = argv[++i];
        }
        else if (a == "--loop" || a == "--loop-adapter") {
            want_loop = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') loop_dir = argv[++i];
        }
        else if (a == "--loop-depth") loop_depth = parse_int(a, next_val(a, i));
        else if (a == "--vision") {
            want_vision = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') vision_path = argv[++i];
        }
        else if (a == "--no-vision") no_vision = true;
        else if (a == "--image") cli_image_paths.push_back(next_val(a, i));
        else if (a == "--verify-vision") {
            verify_vision_png = next_val(a, i);
            verify_vision_ref = next_val(a, i);
        }
        else if (a == "--dflash-k") { dflash_k = parse_int(a, next_val(a, i)); set_dflash_k = true; }
        else if (a == "--dflash-vocab-map") dflash_vocab_map = next_val(a, i);
        else if (a == "--draft-k") { draft_k = parse_int(a, next_val(a, i)); set_draft_k = true; }
        else if (a == "--ngram-table") ngram_table_path = next_val(a, i);
        else if (a == "--ngram-residency") setenv("XE_NGRAM_RESIDENCY", next_val(a, i).c_str(), 1);
        else if (a == "--ngram-cache-mb") setenv("XE_NGRAM_CACHE_MB", next_val(a, i).c_str(), 1);
        else if (a == "--mtp-k") mtp_k = parse_int(a, next_val(a, i));
        else if (a == "--verify-w4a8") verify_w4a8 = true;
        else if (a == "--dpas-m1") dpas_m1 = true;
        else if (a == "--bench-depth") bench_depth = parse_int(a, next_val(a, i));
        else if (a == "--prefill-chunk") prefill_chunk = parse_int(a, next_val(a, i));
        else if (a == "--kv-dtype") kv_dtype_str = next_val(a, i);
        else if (a == "--prompt-ids") prompt_csv = next_val(a, i);
        else if (a == "--prompt-file") prompt_file = next_val(a, i);
        else if (a == "--prompt") prompt_text = next_val(a, i);
        else if (a == "--chat") {
            if (i + 1 < argc && xe2::cli_chat_has_text(argv[i + 1])) chat_text = next_val(a, i);
            else repl_mode = true;
        }
        else if (a == "--system") system_text = next_val(a, i);
        else if (a == "--bf16-hc") setenv("XE_BF16_HC", "1", 1);
        else if (a == "--bf16-head") { setenv("XE_BF16_LMH", "1", 1); setenv("XE_BF16_HC", "1", 1); }
        else if (a == "--no-bf16-hc") unsetenv("XE_BF16_HC");
        else if (a == "--bf16-lmh") setenv("XE_BF16_LMH", "1", 1);
        else if (a == "--no-bf16-lmh") unsetenv("XE_BF16_LMH");
        else if (a == "--no-mtp") setenv("XE_NO_MTP", "1", 1);
        else if (a == "--vram-cap") {
            std::string cv = next_val(a, i);
            if (std::stod(cv) <= 0.0) throw std::runtime_error("--vram-cap must be > 0 GiB");
            setenv("XE_VRAM_CAP_GIB", cv.c_str(), 1);
        }
        else if (a == "--prefix-cache") { prefix_cache_enabled = true; if (prefix_cache_mb == 0) prefix_cache_mb = -1; }
        else if (a == "--update-check") check_updates = true;
        else if (a == "--think") enable_thinking = true;
        else if (a == "--no-greedy") force_greedy = false;
        else if (a == "--no-prefix-cache") { prefix_cache_enabled = false; prefix_cache_mb = 0; }
        else if (a == "--no-update-check") { check_updates = false; }
        else if (a == "--prefix-cache-mb") {
            long long mb = std::stoll(next_val(a, i));
            if (mb < 0 || mb > 262144) throw std::runtime_error("--prefix-cache-mb must be 0..262144");
            prefix_cache_mb = (int64_t)mb;
        }
        else if (a == "--no-think") { enable_thinking = false; default_reasoning_effort = ThinkEffort::Off; }
        else if (a == "--reasoning-effort" || a == "--thinking") {
            std::string val = next_val(a, i);
            if (!parse_think_effort_str(val, default_reasoning_effort)) {
                throw std::runtime_error("Invalid " + a + " '" + val + "' (expected off, low, medium, high, or xhigh)");
            }
            enable_thinking = (default_reasoning_effort != ThinkEffort::Off);
        }
        else if (a == "--dump-logits") dump_logits_path = next_val(a, i);
        else if (a == "--eval-seq-logits") {
            eval_seq_in = next_val(a, i);
            eval_seq_out = next_val(a, i);
        }
        else if (a == "--temp") { cli_temp = parse_f32(a, next_val(a, i)); set_temp = true; }
        else if (a == "--top-p") { cli_top_p = parse_f32(a, next_val(a, i)); set_top_p = true; }
        else if (a == "--top-k") { cli_top_k = parse_int(a, next_val(a, i)); set_top_k = true; }
        else if (a == "--seed") seed = parse_u64(a, next_val(a, i));
        else if (a == "--greedy") force_greedy = true;
        else if (a == "--no-graph") no_graph = true;
        else if (a == "--force-spirv") force_spirv = true;
        else if (a == "--stop-on-eos") stop_on_eos = true;
        else if (const auto* option = xe2::sampling_filter_for_flag(a)) {
            const float value = parse_f32(a, next_val(a, i));
            if (!option->accepts(value)) throw std::runtime_error(a + " must be in " + option->interval);
            cli_sampling.*option->field = value;
        }
        else throw std::runtime_error("Unknown CLI flag: " + a);
    }

    if (repl_mode && serve_mode) throw std::invalid_argument("Cannot combine repl with serve");
    if (repl_mode) serve_mode = true;

    if (device_idx < 0) throw std::runtime_error("--device must be >= 0");
    // API key (--api-key wins over XE_API_KEY). Fail closed: a key that is set but empty or malformed
    // must never start an unauthenticated server (e.g. XE_API_KEY=${UNSET_VAR} in a compose file).
    if (api_key_flag && !serve_mode) {
        std::fprintf(stderr, "Error: --api-key requires --serve / serve\n");
        return 1;
    }
    if (serve_mode) {
        const char* api_key_env = std::getenv("XE_API_KEY");
        const char* legacy_env = std::getenv("XE_SERVE_API_KEY");
        const char* env_src = nullptr;
        const char* env_val = nullptr;
        if (api_key_env != nullptr) { env_src = "XE_API_KEY"; env_val = api_key_env; }
        else if (legacy_env != nullptr) { env_src = "XE_SERVE_API_KEY"; env_val = legacy_env; }
        const bool api_key_set = api_key_flag || env_val != nullptr;
        if (!api_key_flag && env_val != nullptr) api_key = env_val;
        if (api_key_set) {
            const char* src = api_key_flag ? "--api-key" : env_src;
            if (api_key.empty()) {
                std::fprintf(stderr, "Error: %s is set but empty (refusing to serve without authentication; unset it to disable)\n", src);
                return 1;
            }
            for (unsigned char c : api_key) {
                if (c <= 0x20 || c == 0x7f) {
                    std::fprintf(stderr, "Error: %s must not contain whitespace or control characters\n", src);
                    return 1;
                }
            }
        }
    }
    if (max_seq <= 0) throw std::runtime_error("--max-seq must be > 0");
    if (max_tokens <= 0) throw std::runtime_error("--max-tokens must be > 0");
    if (port <= 0 || port > 65535) throw std::runtime_error("--port must be in 1..65535");
    if (suffix_k < 0) throw std::runtime_error("--suffix-draft must be >= 0");
    if (dspark_k < 0) throw std::runtime_error("--dspark must be >= 0");
    if (bench_depth < 0) throw std::runtime_error("--bench-depth must be >= 0");
    if (prefill_chunk < 0 || prefill_chunk > 2048) throw std::runtime_error("--prefill-chunk must be in 0..2048 (0 = auto)");
    if (mtp_k < 0 || mtp_k > 7) throw std::runtime_error("--mtp-k must be in 0..7");
    if (dflash_k < 1 || dflash_k > 7) throw std::runtime_error("--dflash-k must be in 1..7");
    if (set_dflash_k && !want_dflash) throw std::runtime_error("--dflash-k needs --dflash [drafter_dir]");
    if (loop_depth != 0 && (loop_depth < 1 || loop_depth > 3)) throw std::runtime_error("--loop-depth must be 1, 2, or 3");
    if (loop_depth > 1 && !want_loop) throw std::runtime_error("--loop-depth > 1 requires --loop [adapter_dir]");
    if (want_loop && (loop_depth == 0 || loop_depth > 1) && max_concurrent > 1) throw std::runtime_error("--loop currently requires --max-concurrent 1");
    if ((want_vision || !vision_path.empty()) && no_vision) throw std::runtime_error("--vision and --no-vision cannot both be specified");
    if (!verify_vision_png.empty()) {
        kernel_dir = resolve_kernel_dir(kernel_dir, explicit_kernels);
        std::string vpath = xe2::vision::discover_vision_weights_path(model_dir, vision_path);
        if (vpath.empty()) throw std::runtime_error("--verify-vision requires --vision <path> or vision weights inside --model");
        return run_verify_vision_ref(device_idx, force_spirv, kernel_dir, vpath, model_dir,
                                     verify_vision_png, verify_vision_ref);
    }
    if (!dflash_vocab_map.empty() && !want_dflash) throw std::runtime_error("--dflash-vocab-map needs --dflash [drafter_dir]");
    if (max_concurrent < 1 || max_concurrent > 8)
        throw std::runtime_error("--max-concurrent must be in 1..8 (the Qwen4 slot pool holds at most 8 concurrent slots)");
    if (serve_mode) xe2::check_for_updates_async(XE_SERVE_VERSION, check_updates);
    if (model_dir.empty()) { print_usage(); return 1; }

    kernel_dir = resolve_kernel_dir(kernel_dir, explicit_kernels);
    std::string model_type = detect_model_type(model_dir);
    if (max_concurrent > 1 && model_type != "qwen4_moe") {
        throw std::runtime_error("--max-concurrent > 1 is currently supported on qwen4_moe only (got model_type=" +
                                 model_type + "); it would be silently ignored");
    }
    if (model_type != "qwen4_moe" && prefill_chunk > 128) {
        throw std::runtime_error("--prefill-chunk > 128 is only supported on qwen4_moe");
    }

    if (model_type == "inkling2_loop" && suffix_k > 13) {
        std::fprintf(stderr, "Inkling-2-Mini supports --suffix-draft <= 13 (got %d)\n", suffix_k);
        return 1;
    }
    if (model_type == "inkling2_loop" && dspark_k > 7) {
        std::fprintf(stderr, "Inkling-2-Mini DSpark supports --dspark 1..7 (got %d)\n", dspark_k);
        return 1;
    }
    if (model_type != "qwen3_5" && model_type != "qwen3_5_text" && !dflash2_dir.empty()) {
        std::fprintf(stderr, "Error: --dflash2 is currently supported on Qwen3.5/Qwen3.8 hybrid models (got model_type=%s)\n", model_type.c_str());
        return 1;
    }
    if (want_loop) {
        if (model_type != "qwen4_moe") {
            std::fprintf(stderr, "Error: --loop is supported on Qwen4 MoE only (got model_type=%s)\n", model_type.c_str());
            return 1;
        }
        if (loop_depth == 1) {
            std::printf("[loop] disabled (--loop-depth 1 control arm; base model only, no adapter loaded)\n");
            loop_dir.clear();
        } else {
            xe2::addons::LoopChoice lc = xe2::addons::resolve_loop(loop_dir, loop_depth, model_dir);
            loop_dir = lc.dir;
            loop_depth = lc.depth;
        }
    }
    if (want_dflash) {
        if (model_type != "qwen4_moe") {
            std::fprintf(stderr, "Error: --dflash is for Qwen4 MoE (got model_type=%s); Qwen3.5/3.8 use --dflash2\n", model_type.c_str());
            return 1;
        }
        if (dflash_dir.empty()) dflash_dir = xe2::addons::resolve_dir("dflash", model_dir);
        if (mtp_k > 0) {
            std::fprintf(stderr, "Error: --dflash and --mtp-k are mutually exclusive\n");
            return 1;
        }
        if (serve_mode && max_concurrent > 1) {
            std::fprintf(stderr, "Error: --dflash serves one stream at a time (use --max-concurrent 1)\n");
            return 1;
        }
    }
    if (model_type != "inkling2_loop" && dspark_k > 0) {
        std::fprintf(stderr, "Error: --dspark is only supported on Inkling-2-Mini (got model_type=%s)\n", model_type.c_str());
        return 1;
    }
    if (model_type != "inkling2_loop" && suffix_k > 7) {
        std::fprintf(stderr, "Model supports --suffix-draft <= 7 (got %d)\n", suffix_k);
        return 1;
    }
    if (!dflash2_lmhead_path.empty() && dflash2_dir.empty()) {
        std::fprintf(stderr, "Error: --dflash2-lmhead requires --dflash2 <drafter_dir>\n");
        return 1;
    }
    if (set_draft_k && dflash2_dir.empty()) {
        std::fprintf(stderr, "Error: --draft-k requires --dflash2 <drafter_dir>\n");
        return 1;
    }
    if (!dflash2_dir.empty() && suffix_k > 0) {
        std::fprintf(stderr, "Error: --dflash2 and --suffix-draft cannot be combined\n");
        return 1;
    }
    if (dspark_k > 0 && suffix_k > 0) {
        std::fprintf(stderr, "Error: --dspark and --suffix-draft cannot be combined\n");
        return 1;
    }
    if (draft_k < 1 || draft_k > 7) {
        std::fprintf(stderr, "Error: --draft-k must be in 1..7 (got %d)\n", draft_k);
        return 1;
    }
    if (!dflash2_dir.empty()) {
        if (!fs::is_directory(dflash2_dir) || !fs::is_regular_file(fs::path(dflash2_dir) / "config.json")) {
            std::fprintf(stderr, "Error: --dflash2 directory does not exist or is missing config.json: %s\n", dflash2_dir.c_str());
            return 1;
        }
    }
    if (!dflash2_lmhead_path.empty() && !fs::is_regular_file(dflash2_lmhead_path)) {
        std::fprintf(stderr, "Error: --dflash2-lmhead file does not exist: %s\n", dflash2_lmhead_path.c_str());
        return 1;
    }
    if (serve_mode && (!chat_text.empty() || !prompt_text.empty() || !prompt_csv.empty() || !prompt_file.empty())) {
        std::fprintf(stderr, "Error: --serve / serve cannot be combined with CLI prompt flags (--chat, --prompt, --prompt-ids, --prompt-file)\n");
        return 1;
    }

    // Load native C++ tokenizer when needed (--serve, --chat, or --prompt)
    Tokenizer tok;
    const bool text_mode = !chat_text.empty() || !prompt_text.empty();
    if (serve_mode || text_mode) {
        auto tt0 = std::chrono::steady_clock::now();
        if (!tok.load(model_dir)) {
            std::fprintf(stderr, "Error: failed to load %s/tokenizer.json\n", model_dir.c_str());
            return 1;
        }
        auto tt1 = std::chrono::steady_clock::now();
        double tms = std::chrono::duration<double, std::milli>(tt1 - tt0).count();
        std::printf("[tokenizer] Loaded %zu tokens in %.1f ms\n", tok.vocab_size(), tms);
    }

    std::vector<int> prompt;
    std::vector<RequestImage> cli_images;
    if (!serve_mode) {
        if (!chat_text.empty()) {
            std::vector<ChatMessage> msgs;
            if (!system_text.empty()) msgs.push_back({"system", system_text, ""});
            ChatMessage umsg;
            umsg.role = "user";
            umsg.content = chat_text;
            if (!cli_image_paths.empty()) {
                xe2::Qwen4VisionConfig vcfg;
                xe2::vision::load_vision_config_from_dir(model_dir, vcfg);
                for (const auto& ipath : cli_image_paths) {
                    std::ifstream ifs(ipath, std::ios::binary);
                    if (!ifs) throw std::runtime_error("Cannot open --image file: " + ipath);
                    RequestImage rimg;
                    rimg.bytes.assign((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
                    int src_w = 0, src_h = 0, dst_h = 0, dst_w = 0;
                    std::vector<uint8_t> rgb_tmp;
                    std::string ierr;
                    if (!xe2::vision::decode_image_rgb(rimg.bytes.data(), rimg.bytes.size(), src_w, src_h, rgb_tmp, ierr) ||
                        !xe2::vision::smart_resize(src_h, src_w, vcfg.patch_size * vcfg.spatial_merge_size,
                                                   vcfg.min_pixels, vcfg.max_pixels, dst_h, dst_w, ierr)) {
                        throw std::runtime_error("Invalid --image " + ipath + ": " + ierr);
                    }
                    rimg.grid_h = dst_h / vcfg.patch_size;
                    rimg.grid_w = dst_w / vcfg.patch_size;
                    rimg.num_tokens = (rimg.grid_h / vcfg.spatial_merge_size) * (rimg.grid_w / vcfg.spatial_merge_size);
                    rimg.content_hash = xe2::vision::hash_bytes_fnv1a64(rimg.bytes.data(), rimg.bytes.size());
                    umsg.parts.push_back({ChatContentPart::Kind::Image, "", rimg.num_tokens});
                    cli_images.push_back(std::move(rimg));
                }
                umsg.parts.push_back({ChatContentPart::Kind::Text, chat_text, 0});
            }
            msgs.push_back(std::move(umsg));
            ChatTemplateOptions copt;
            copt.add_generation_prompt = true;
            copt.enable_thinking = (model_type != "gemma4") ? enable_thinking : false;
            copt.effort = copt.enable_thinking ? default_reasoning_effort : ThinkEffort::Off;
            prompt = tok.encode_chat(model_type, msgs, copt);
            stop_on_eos = true;
        } else if (!prompt_text.empty()) {
            prompt = tok.encode(prompt_text, false);
        } else {
            if (!prompt_file.empty()) {
                std::ifstream pfs(prompt_file);
                if (!pfs) { std::fprintf(stderr, "Error: cannot open --prompt-file %s\n", prompt_file.c_str()); return 1; }
                prompt_csv.assign((std::istreambuf_iterator<char>(pfs)), std::istreambuf_iterator<char>());
            }
            prompt = prompt_csv.empty() ? std::vector<int>{2, 105, 2364, 107} : parse_csv_ints(prompt_csv);
        }
        if (prompt.empty()) { std::fprintf(stderr, "Error: prompt cannot be empty\n"); return 1; }
        if (bench_depth > 0) {
            std::vector<int> rep;
            rep.reserve(bench_depth);
            for (int i = 0; i < bench_depth; ++i) rep.push_back(prompt[i % prompt.size()]);
            prompt = std::move(rep);
        }
        if ((int)prompt.size() >= max_seq) {
            std::fprintf(stderr, "Error: prompt length %zu >= max_seq %d\n", prompt.size(), max_seq);
            return 1;
        }
    }

    xe2::SamplingParams sp = load_model_card_sampling(model_dir);
    sp.seed = seed;
    xe2::copy_sampling_filters(cli_sampling, sp);
    if (force_greedy) { sp.temperature = 0.0f; sp.top_p = 1.0f; sp.top_k = 0; }
    else {
        if (set_temp) sp.temperature = cli_temp;
        if (set_top_p) sp.top_p = cli_top_p;
        if (set_top_k) sp.top_k = cli_top_k;
    }
    if (sp.temperature < 0.0f) throw std::runtime_error("--temp must be >= 0");
    if (sp.top_p <= 0.0f || sp.top_p > 1.0f) throw std::runtime_error("--top-p must be in (0, 1]");
    if (sp.top_k < 0) throw std::runtime_error("--top-k must be >= 0");
    if (!dflash_dir.empty() && sp.temperature > 0.0f && !sp.has_penalties() && (sp.top_k < 1 || sp.top_k > 64)) {
        throw std::runtime_error("--dflash with sampled decoding (temperature " + std::to_string(sp.temperature) +
                                 ") needs --top-k 1..64 (got " + std::to_string(sp.top_k) +
                                 "): drafts are verified against the exact GPU top-64 list. Use --greedy or set --top-k");
    }

    auto eos_ids = load_eos_ids(model_dir, model_type);

    const auto serve_or_repl = [&](const HttpServerConfig& cfg, const Tokenizer& tokenizer, GenerateFn generate) {
        if (repl_mode)
            return xe2::run_cli_repl(cfg, tokenizer, generate, system_text, max_tokens, std::cin, std::cout);
        return run_openai_http_server(cfg, tokenizer, std::move(generate));
    };

    // Helper for streaming text CLI output (--chat / --prompt)
    auto make_cli_io = [&](Tokenizer::StreamDecoder*& out_dec) -> SessionIO {
        SessionIO io;
        if (text_mode) {
            io.print_tokens = false;
            out_dec = new Tokenizer::StreamDecoder(tok, /*skip_special=*/true);
            io.on_token = [out_dec](int32_t tid, const xe2::TokenLogprobInfo*) -> bool {
                std::string s = out_dec->push(tid);
                if (!s.empty()) {
                    std::fwrite(s.data(), 1, s.size(), stdout);
                    std::fflush(stdout);
                }
                return true;
            };
        }
        return io;
    };
    auto finish_cli_io = [&](Tokenizer::StreamDecoder* dec) {
        if (dec) {
            std::string tail = dec->finish();
            if (!tail.empty()) std::fwrite(tail.data(), 1, tail.size(), stdout);
            std::printf("\n");
            std::fflush(stdout);
            delete dec;
        }
    };

    if (tp_size > 1) {
        if (model_type != "qwen4_moe") {
            std::fprintf(stderr, "Error: --tp > 1 is currently supported on qwen4_moe (got %s)\n", model_type.c_str());
            return 1;
        }
        if (kv_dtype_str != "bf16") {
            std::fprintf(stderr, "Qwen4 MoE engine supports --kv-dtype bf16 only\n");
            return 1;
        }
        std::vector<int> dev_list;
        if (!devices_csv.empty()) {
            size_t p = 0;
            while (p < devices_csv.size()) {
                size_t c = devices_csv.find(',', p);
                std::string tok_s = (c == std::string::npos) ? devices_csv.substr(p) : devices_csv.substr(p, c - p);
                dev_list.push_back(std::stoi(tok_s));
                if (c == std::string::npos) break;
                p = c + 1;
            }
        } else {
            for (int r = 0; r < tp_size; ++r) dev_list.push_back(r);
        }
        if ((int)dev_list.size() != tp_size) {
            throw std::runtime_error("--devices count must match --tp " + std::to_string(tp_size));
        }
        int chunk = (prefill_chunk > 0) ? prefill_chunk : ((max_seq >= 2048) ? 2048 : 1024);
        xe2::Qwen4TPGroup tp_engine(dev_list, force_spirv, kernel_dir, model_dir, ngram_table_path, max_seq, std::max(chunk, 1024));
        if (no_graph) tp_engine.set_use_graph_replay(false);
        if (!loop_dir.empty() && loop_depth > 1) tp_engine.attach_loop_adapter(kernel_dir, loop_dir, loop_depth);
        std::unique_ptr<xe2::Qwen4DFlash2Drafter> dflash;
        if (!dflash_dir.empty()) {
            dflash = std::make_unique<xe2::Qwen4DFlash2Drafter>(*tp_engine.ranks_[0], kernel_dir, dflash_dir, model_dir,
                                                                dflash_vocab_map);
        }
        std::unique_ptr<xe2::Qwen4VisionEncoder> vision_enc;
        int vision_vram_mib = 0;
        if (no_vision) {
            std::printf("[vision] disabled (--no-vision; saves ~1.0 GiB VRAM for KV cache)\n");
        } else {
            std::string resolved_vis = xe2::vision::discover_vision_weights_path(model_dir, vision_path);
            if (want_vision && resolved_vis.empty()) {
                throw std::runtime_error("--vision requested but no qwen4_vision.safetensors found in --model or given path");
            }
            if (!resolved_vis.empty()) {
                uint64_t vram_before = tp_engine.l0s_[0]->alloc_device_bytes_;
                vision_enc = std::make_unique<xe2::Qwen4VisionEncoder>(*tp_engine.l0s_[0], kernel_dir, resolved_vis, model_dir);
                double wt_mib = (double)(tp_engine.l0s_[0]->alloc_device_bytes_ - vram_before) / (1024.0 * 1024.0);
                vision_vram_mib = (int)std::lround(wt_mib);
                std::printf("[vision] enabled (%.1f MiB weights + ~0.15 GiB scratch = ~1.0 GiB VRAM)\n", wt_mib);
            }
        }
        if (eval_seq_in.empty()) {
            const int wm = dflash ? (dflash_k + 1) : (mtp_k > 0 ? (mtp_k + 1) : 1);
            tp_engine.warmup_graphs(wm, /*include_topk=*/true);
        }
        if (!eval_seq_in.empty()) return run_qwen4_eval_seq_logits(tp_engine, eval_seq_in, eval_seq_out);
        if (serve_mode) {
            HttpServerConfig hcfg;
            hcfg.host = host; hcfg.port = port; hcfg.cors_origin = cors_origin;
            hcfg.model_id = served_model_name.empty() ? default_model_name(model_dir) : served_model_name;
            hcfg.model_family = model_type;
            hcfg.device_name = tp_engine.l0s_[0]->device_name_ + " x" + std::to_string(tp_size) + " (TP=" + std::to_string(tp_size) + ")";
            double vram_tot = 0.0;
            for (const auto& l : tp_engine.l0s_) vram_tot += (double)l->alloc_device_bytes_ / 1073741824.0;
            hcfg.vram_gib = vram_tot;
            hcfg.max_seq = max_seq;
            hcfg.max_concurrent = max_concurrent;
            hcfg.max_body_bytes = (size_t)max_body_mb * 1024ULL * 1024ULL;
            hcfg.sse_keep_alive_interval = sse_keep_alive_interval;
            hcfg.default_sampling = sp;
            hcfg.default_thinking = enable_thinking;
            hcfg.default_reasoning_effort = default_reasoning_effort;
            hcfg.api_key = api_key;
            hcfg.idle_exit_seconds = idle_exit_seconds;
            hcfg.version = XE_SERVE_VERSION;
            xe2::Q4PrefixCache prefix_cache(prefix_cache_enabled, prefix_cache_mb);
            hcfg.prefix_cache = prefix_cache.enabled();
            hcfg.prefix_cache_bytes = [&prefix_cache] { return prefix_cache.cur_bytes(); };
            hcfg.vision = (vision_enc != nullptr);
            hcfg.vision_vram_mib = vision_vram_mib;
            hcfg.loop_depth = tp_engine.ranks_[0]->has_loop_adapter() ? tp_engine.ranks_[0]->loop_depth() : 1;
            if (tp_engine.ranks_[0]->has_loop_adapter()) {
                hcfg.loop_sha256 = tp_engine.ranks_[0]->loop_sha256();
                hcfg.loop_zero_gates = tp_engine.ranks_[0]->loop_zero_gates();
            }
            hcfg.drafter = dflash ? "dflash" : (mtp_k > 0 ? "mtp" : "none");
            if (vision_enc) {
                xe2::Qwen4VisionEncoder* vp = vision_enc.get();
                hcfg.vision_probe = [vp](const uint8_t* b, size_t n, int& gh, int& gw, int& nt, std::string& e) {
                    return vp->probe_image_tokens(b, n, gh, gw, nt, e);
                };
            }
            std::printf("[prefix-cache] %s (live-slot reuse%s)\n",
                        prefix_cache.enabled() ? "enabled" : "disabled",
                        (prefix_cache.enabled() && prefix_cache.max_bytes() > 0)
                            ? (" + host LRU budget=" + std::to_string(prefix_cache.max_bytes() >> 20) + " MiB").c_str()
                            : (prefix_cache.enabled() ? " only, host LRU=0 MiB" : ""));
            if (max_concurrent > 1) {
                Qwen4BatchScheduler<xe2::Qwen4TPGroup> sched(tp_engine, max_concurrent, chunk, mtp_k, eos_ids,
                                                             &prefix_cache, vision_enc.get());
                return serve_or_repl(hcfg, tok, [&](const GenerateRequest& req, TokenCallback cb) {
                    return sched.submit(req, std::move(cb));
                });
            }
            xe2::Q4LiveSlotState live_state;
            return serve_or_repl(hcfg, tok, [&](const GenerateRequest& req, TokenCallback cb) {
                GenerateStats st;
                SessionIO io{cb, &st, true, false};
                io.abort_probe = req.abort_probe;
                io.structured = req.structured.get();
                std::vector<std::vector<uint16_t>> vis_embeds;
                xe2::Qwen4VisionContext vis_ctx;
                if (!req.images.empty()) {
                    build_qwen4_vision_context(vision_enc.get(), req.prompt_ids, req.images, vis_embeds, vis_ctx);
                }
                run_qwen4_any(tp_engine, dflash.get(), dflash_k, req.prompt_ids, chunk, req.max_tokens,
                              mtp_k, req.stop_on_eos, eos_ids, req.sampling, "", io, &prefix_cache, &live_state,
                              vis_ctx.active() ? &vis_ctx : nullptr, req.system_prefix_tokens, req.first_image_pos);
                return st;
            });
        }
        Tokenizer::StreamDecoder* dec = nullptr;
        SessionIO io = make_cli_io(dec);
        std::vector<std::vector<uint16_t>> cli_vis_embeds;
        xe2::Qwen4VisionContext cli_vis_ctx;
        if (!cli_images.empty()) {
            build_qwen4_vision_context(vision_enc.get(), prompt, cli_images, cli_vis_embeds, cli_vis_ctx);
        }
        int rc = run_qwen4_any(tp_engine, dflash.get(), dflash_k, prompt, chunk, max_tokens,
                               mtp_k, stop_on_eos, eos_ids, sp, dump_logits_path, io,
                               nullptr, nullptr, cli_vis_ctx.active() ? &cli_vis_ctx : nullptr);
        finish_cli_io(dec);
        return rc;
    }

    xe2::L0Runtime l0(device_idx);
    l0.force_spirv_ = force_spirv;

    auto make_http_cfg = [&]() -> HttpServerConfig {
        HttpServerConfig hc;
        hc.host = host;
        hc.port = port;
        hc.cors_origin = cors_origin;
        hc.model_id = served_model_name.empty() ? default_model_name(model_dir) : served_model_name;
        hc.model_family = model_type;
        hc.device_name = l0.device_name_;
        hc.vram_gib = (double)l0.alloc_device_bytes_ / (1024.0 * 1024.0 * 1024.0);
        hc.max_seq = max_seq;
        hc.sse_keep_alive_interval = sse_keep_alive_interval;
        hc.default_sampling = sp;
        hc.default_thinking = (model_type != "gemma4") ? enable_thinking : false;
        hc.default_reasoning_effort = hc.default_thinking ? default_reasoning_effort : ThinkEffort::Off;
        hc.api_key = api_key;
        hc.idle_exit_seconds = idle_exit_seconds;
        hc.version = XE_SERVE_VERSION;
        return hc;
    };

    if (model_type == "inkling2_loop") {
        if (kv_dtype_str != "bf16") {
            std::fprintf(stderr, "Inkling-2-Mini supports --kv-dtype bf16 only (got %s)\n", kv_dtype_str.c_str());
            return 1;
        }
        int chunk = (prefill_chunk > 0) ? prefill_chunk : 64;
        xe2::Inkling2Engine engine(l0, kernel_dir, model_dir, max_seq);
        if (no_graph) engine.use_graph_replay_ = false;

        if (dspark_k > 0) {
            xe2::Inkling2DSparkDrafter dspark(engine, kernel_dir, model_dir);
            if (serve_mode) {
                return serve_or_repl(make_http_cfg(), tok, [&](const GenerateRequest& req, TokenCallback cb) {
                    GenerateStats st;
                    SessionIO io{cb, &st, true, false};
                    io.abort_probe = req.abort_probe;
                    io.structured = req.structured.get();
                    if (io.structured || req.sampling.reports_logprobs())
                        run_inkling2_session(engine, req.prompt_ids, chunk, req.max_tokens,
                            0, req.stop_on_eos, eos_ids, req.sampling, "", io);
                    else
                        run_inkling2_dspark_session(engine, dspark, req.prompt_ids, chunk, req.max_tokens,
                                                dspark_k, req.stop_on_eos, eos_ids, req.sampling, "", io);
                    return st;
                });
            }
            Tokenizer::StreamDecoder* dec = nullptr;
            SessionIO io = make_cli_io(dec);
            int rc = run_inkling2_dspark_session(engine, dspark, prompt, chunk, max_tokens,
                                                 dspark_k, stop_on_eos, eos_ids, sp, dump_logits_path, io);
            finish_cli_io(dec);
            return rc;
        }
        if (serve_mode) {
            return serve_or_repl(make_http_cfg(), tok, [&](const GenerateRequest& req, TokenCallback cb) {
                GenerateStats st;
                SessionIO io{cb, &st, true, false};
                io.abort_probe = req.abort_probe;
                io.structured = req.structured.get();
                run_inkling2_session(engine, req.prompt_ids, chunk, req.max_tokens,
                                     suffix_k, req.stop_on_eos, eos_ids, req.sampling, "", io);
                return st;
            });
        }
        Tokenizer::StreamDecoder* dec = nullptr;
        SessionIO io = make_cli_io(dec);
        int rc = run_inkling2_session(engine, prompt, chunk, max_tokens,
                                      suffix_k, stop_on_eos, eos_ids, sp, dump_logits_path, io);
        finish_cli_io(dec);
        return rc;
    }

    if (model_type == "qwen4_moe") {
        if (kv_dtype_str != "bf16") {
            std::fprintf(stderr, "Qwen4 MoE engine currently supports --kv-dtype bf16 only (got %s)\n", kv_dtype_str.c_str());
            return 1;
        }
        int chunk = (prefill_chunk > 0) ? prefill_chunk : ((max_seq >= 2048) ? 2048 : 1024);
        xe2::Qwen4Engine engine(l0, kernel_dir, model_dir, ngram_table_path, max_seq, std::max(chunk, 1024));
        if (no_graph) engine.use_graph_replay_ = false;
        if (!loop_dir.empty() && loop_depth > 1) engine.attach_loop_adapter(kernel_dir, loop_dir, loop_depth);
        std::unique_ptr<xe2::Qwen4DFlash2Drafter> dflash;
        if (!dflash_dir.empty()) {
            dflash = std::make_unique<xe2::Qwen4DFlash2Drafter>(engine, kernel_dir, dflash_dir, model_dir, dflash_vocab_map);
        }
        std::unique_ptr<xe2::Qwen4VisionEncoder> vision_enc;
        int vision_vram_mib = 0;
        if (no_vision) {
            std::printf("[vision] disabled (--no-vision; saves ~1.0 GiB VRAM for KV cache)\n");
        } else {
            std::string resolved_vis = xe2::vision::discover_vision_weights_path(model_dir, vision_path);
            if (!resolved_vis.empty()) {
                uint64_t vram_before = l0.alloc_device_bytes_;
                vision_enc = std::make_unique<xe2::Qwen4VisionEncoder>(l0, kernel_dir, resolved_vis, model_dir);
                double wt_mib = (double)(l0.alloc_device_bytes_ - vram_before) / (1024.0 * 1024.0);
                vision_vram_mib = (int)std::lround(wt_mib);
                std::printf("[vision] enabled (%.1f MiB weights + ~0.15 GiB scratch = ~1.0 GiB VRAM)\n", wt_mib);
            }
        }
        if (eval_seq_in.empty()) {
            const int wm = dflash ? (dflash_k + 1) : (mtp_k > 0 ? (mtp_k + 1) : 1);
            engine.warmup_graphs(wm, /*include_topk=*/serve_mode || (sp.temperature > 0.0f));
        }
        if (!eval_seq_in.empty()) return run_qwen4_eval_seq_logits(engine, eval_seq_in, eval_seq_out);
        if (serve_mode) {
            auto hcfg = make_http_cfg();
            hcfg.max_concurrent = max_concurrent;
        hcfg.max_body_bytes = (size_t)max_body_mb * 1024ULL * 1024ULL;
            xe2::Q4PrefixCache prefix_cache(prefix_cache_enabled, prefix_cache_mb);
            hcfg.prefix_cache = prefix_cache.enabled();
            hcfg.prefix_cache_bytes = [&prefix_cache] { return prefix_cache.cur_bytes(); };
            hcfg.vision = (vision_enc != nullptr);
            hcfg.vision_vram_mib = vision_vram_mib;
            hcfg.loop_depth = engine.has_loop_adapter() ? engine.loop_depth() : 1;
            if (engine.has_loop_adapter()) {
                hcfg.loop_sha256 = engine.loop_sha256();
                hcfg.loop_zero_gates = engine.loop_zero_gates();
            }
            hcfg.drafter = dflash ? "dflash" : (mtp_k > 0 ? "mtp" : "none");
            if (vision_enc) {
                xe2::Qwen4VisionEncoder* vp = vision_enc.get();
                hcfg.vision_probe = [vp](const uint8_t* b, size_t n, int& gh, int& gw, int& nt, std::string& e) {
                    return vp->probe_image_tokens(b, n, gh, gw, nt, e);
                };
            }
            std::printf("[prefix-cache] %s (live-slot reuse%s)\n",
                        prefix_cache.enabled() ? "enabled" : "disabled",
                        (prefix_cache.enabled() && prefix_cache.max_bytes() > 0)
                            ? (" + host LRU budget=" + std::to_string(prefix_cache.max_bytes() >> 20) + " MiB").c_str()
                            : (prefix_cache.enabled() ? " only, host LRU=0 MiB" : ""));
            if (max_concurrent > 1) {
                Qwen4BatchScheduler<xe2::Qwen4Engine> sched(engine, max_concurrent, chunk, mtp_k, eos_ids,
                                                          &prefix_cache, vision_enc.get());
                return serve_or_repl(hcfg, tok, [&](const GenerateRequest& req, TokenCallback cb) {
                    return sched.submit(req, std::move(cb));
                });
            }
            xe2::Q4LiveSlotState live_state;
            return serve_or_repl(hcfg, tok, [&](const GenerateRequest& req, TokenCallback cb) {
                GenerateStats st;
                SessionIO io{cb, &st, true, false};
                io.abort_probe = req.abort_probe;
                io.structured = req.structured.get();
                std::vector<std::vector<uint16_t>> vis_embeds;
                xe2::Qwen4VisionContext vis_ctx;
                if (!req.images.empty()) {
                    build_qwen4_vision_context(vision_enc.get(), req.prompt_ids, req.images, vis_embeds, vis_ctx);
                }
                run_qwen4_any(engine, dflash.get(), dflash_k, req.prompt_ids, chunk, req.max_tokens,
                              mtp_k, req.stop_on_eos, eos_ids, req.sampling, "", io, &prefix_cache, &live_state,
                              vis_ctx.active() ? &vis_ctx : nullptr, req.system_prefix_tokens, req.first_image_pos);
                return st;
            });
        }
        Tokenizer::StreamDecoder* dec = nullptr;
        SessionIO io = make_cli_io(dec);
        std::vector<std::vector<uint16_t>> cli_vis_embeds;
        xe2::Qwen4VisionContext cli_vis_ctx;
        if (!cli_images.empty()) {
            build_qwen4_vision_context(vision_enc.get(), prompt, cli_images, cli_vis_embeds, cli_vis_ctx);
        }
        int rc = run_qwen4_any(engine, dflash.get(), dflash_k, prompt, chunk, max_tokens,
                               mtp_k, stop_on_eos, eos_ids, sp, dump_logits_path, io,
                               nullptr, nullptr, cli_vis_ctx.active() ? &cli_vis_ctx : nullptr);
        finish_cli_io(dec);
        return rc;
    }

    if (model_type == "qwen3_5" || model_type == "qwen3_5_text") {
        if (kv_dtype_str != "bf16") {
            std::fprintf(stderr, "Qwen3Hybrid engine currently supports --kv-dtype bf16 only (got %s)\n", kv_dtype_str.c_str());
            return 1;
        }
        int chunk = (prefill_chunk > 0) ? prefill_chunk : 128;
        xe2::Qwen3HybridEngine engine(l0, kernel_dir, model_dir, max_seq);
        if (no_graph) engine.use_graph_replay_ = false;
        if (verify_w4a8) engine.verify_w4a8_ = true;
        if (dpas_m1) engine.use_dpas_m1_ = true;
        if (!dflash2_dir.empty()) {
            if (draft_k < 1 || draft_k > 7) throw std::runtime_error("--draft-k must be in 1..7");
            xe2::Qwen3DFlash2Drafter dflash2(engine, kernel_dir, dflash2_dir, dflash2_lmhead_path);
            if (serve_mode) {
                return serve_or_repl(make_http_cfg(), tok, [&](const GenerateRequest& req, TokenCallback cb) {
                    GenerateStats st;
                    SessionIO io{cb, &st, true, false};
                    io.abort_probe = req.abort_probe;
                    io.structured = req.structured.get();
                    if (io.structured || req.sampling.reports_logprobs())
                        run_qwen3_hybrid_session(engine, req.prompt_ids, chunk, req.max_tokens,
                            0, req.stop_on_eos, eos_ids, req.sampling, "", io);
                    else
                        run_qwen3_dflash2_session(engine, dflash2, req.prompt_ids, chunk, req.max_tokens,
                                              draft_k, req.stop_on_eos, eos_ids, req.sampling, "", io);
                    return st;
                });
            }
            Tokenizer::StreamDecoder* dec = nullptr;
            SessionIO io = make_cli_io(dec);
            int rc = run_qwen3_dflash2_session(engine, dflash2, prompt, chunk, max_tokens,
                                               draft_k, stop_on_eos, eos_ids, sp, dump_logits_path, io);
            finish_cli_io(dec);
            return rc;
        }
        if (serve_mode) {
            return serve_or_repl(make_http_cfg(), tok, [&](const GenerateRequest& req, TokenCallback cb) {
                GenerateStats st;
                SessionIO io{cb, &st, true, false};
                io.abort_probe = req.abort_probe;
                io.structured = req.structured.get();
                run_qwen3_hybrid_session(engine, req.prompt_ids, chunk, req.max_tokens,
                                         suffix_k, req.stop_on_eos, eos_ids, req.sampling, "", io);
                return st;
            });
        }
        Tokenizer::StreamDecoder* dec = nullptr;
        SessionIO io = make_cli_io(dec);
        int rc = run_qwen3_hybrid_session(engine, prompt, chunk, max_tokens,
                                          suffix_k, stop_on_eos, eos_ids, sp, dump_logits_path, io);
        finish_cli_io(dec);
        return rc;
    }

    if (model_type == "llama" || model_type == "qwen3") {
        if (kv_dtype_str != "bf16") {
            std::fprintf(stderr, "Llama/Qwen dense engine currently supports --kv-dtype bf16 only (got %s)\n", kv_dtype_str.c_str());
            return 1;
        }
        int chunk = (prefill_chunk > 0) ? prefill_chunk : 128;
        xe2::LlamaDenseEngine engine(l0, kernel_dir, model_dir, max_seq);
        if (no_graph) engine.use_graph_replay_ = false;
        if (serve_mode) {
            return serve_or_repl(make_http_cfg(), tok, [&](const GenerateRequest& req, TokenCallback cb) {
                GenerateStats st;
                SessionIO io{cb, &st, true, false};
                io.abort_probe = req.abort_probe;
                io.structured = req.structured.get();
                run_llama_session(engine, req.prompt_ids, chunk, req.max_tokens,
                                  suffix_k, req.stop_on_eos, eos_ids, req.sampling, "", io);
                return st;
            });
        }
        Tokenizer::StreamDecoder* dec = nullptr;
        SessionIO io = make_cli_io(dec);
        int rc = run_llama_session(engine, prompt, chunk, max_tokens,
                                   suffix_k, stop_on_eos, eos_ids, sp, dump_logits_path, io);
        finish_cli_io(dec);
        return rc;
    }

    if (model_type != "gemma4" && model_type != "gemma4_text") {
        throw std::runtime_error(
            "Unsupported model_type '" + model_type + "' (fail-closed DNR-014). "
            "Supported families: qwen3_5 / qwen3_5_text (XeBit4/3.6m/3), inkling2_loop (NVFP4/MXFP8), gemma4 (XeBit4), llama (XeBit4). "
            "For arbitrary BF16/FP8/AWQ/GGUF models, use vLLM XPU or llama.cpp.");
    }
    xe2::KvDtype kv_dtype = xe2::KvDtype::BF16;
    if (kv_dtype_str == "bf16") kv_dtype = xe2::KvDtype::BF16;
    else if (kv_dtype_str == "bf16-shared") kv_dtype = xe2::KvDtype::BF16_SHARED;
    else if (kv_dtype_str == "int8-shared") kv_dtype = xe2::KvDtype::INT8_SHARED;
    else { std::fprintf(stderr, "Unsupported --kv-dtype: %s\n", kv_dtype_str.c_str()); return 1; }
    int chunk = (prefill_chunk > 0) ? prefill_chunk : 128;
    xe2::Gemma4Engine engine(l0, kernel_dir, model_dir, max_seq, kv_dtype);
    if (no_graph) engine.use_graph_replay_ = false;
    if (serve_mode) {
        return serve_or_repl(make_http_cfg(), tok, [&](const GenerateRequest& req, TokenCallback cb) {
            GenerateStats st;
            SessionIO io{cb, &st, true, false};
            io.abort_probe = req.abort_probe;
            io.structured = req.structured.get();
            run_gemma4_session(engine, req.prompt_ids, chunk, req.max_tokens,
                               suffix_k, req.stop_on_eos, eos_ids, req.sampling, "", io);
            return st;
        });
    }
    Tokenizer::StreamDecoder* dec = nullptr;
    SessionIO io = make_cli_io(dec);
    int rc = run_gemma4_session(engine, prompt, chunk, max_tokens,
                                suffix_k, stop_on_eos, eos_ids, sp, dump_logits_path, io);
    finish_cli_io(dec);
    return rc;
}

int main(int argc, char** argv) {
    try {
        return run_main(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }
}
