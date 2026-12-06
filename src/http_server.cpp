#include "http_server.hpp"
#include "qwen4_vision.hpp"
#include "anthropic_api.hpp"
#include "gemma_tool_format.hpp"
#include "http_connection.hpp"
#include "http_metrics.hpp"
#include "http_observability.hpp"
#include "http_sse.hpp"
#include "http_worker_pool.hpp"
#include "sampling_filter_json.hpp"
#include "json_mini.hpp"
#include "responses_api.hpp"

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <sstream>
#include <thread>
#include <unordered_map>

namespace {

// Shutdown flag written from a signal handler and read from every connection thread. It must be a
// lock-free atomic: that is the only object the C++ standard lets a handler and other threads share
// without a data race, and a plain volatile integer gives no such guarantee.
std::atomic<int> g_stop_server{0};
static_assert(std::atomic<int>::is_always_lock_free, "stop flag must be lock-free to be signal-safe");

void handle_signal(int) {
    g_stop_server.store(1, std::memory_order_relaxed);
}

bool stop_requested() {
    return g_stop_server.load(std::memory_order_relaxed) != 0;
}

using xe2::to_lower_ascii;

bool send_all(int fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) return false;
        sent += (size_t)n;
    }
    return true;
}

bool send_str(int fd, const std::string& s) {
    return send_all(fd, s.data(), s.size());
}

std::string build_cors_headers(const std::string& cors_origin) {
    if (cors_origin.empty()) return "";
    return "Access-Control-Allow-Origin: " + cors_origin + "\r\n"
           "Access-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version, anthropic-beta\r\n"
           "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n";
}

bool send_http_body(int fd, int status, const char* status_text, const std::string& body,
                    const std::string& cors_origin, const char* content_type, bool keep_alive = false) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status << " " << status_text << "\r\n"
        << "Content-Type: " << content_type << "\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << build_cors_headers(cors_origin)
        << (keep_alive ? "Connection: keep-alive\r\nKeep-Alive: timeout=15, max=100\r\n" : "Connection: close\r\n")
        << "\r\n" << body;
    return send_str(fd, oss.str());
}

bool send_http_json(int fd, int status, const char* status_text, const std::string& body,
                    const std::string& cors_origin, bool keep_alive = false) {
    return send_http_body(fd, status, status_text, body, cors_origin, "application/json; charset=utf-8", keep_alive);
}

void send_http_error(int fd, int status, const char* status_text, const std::string& message,
                     const std::string& cors_origin, const char* type = "invalid_request_error") {
    std::string body = "{\"error\":{\"message\":" + json_escape(message) +
                       ",\"type\":" + json_escape(type) + "}}";
    send_http_json(fd, status, status_text, body, cors_origin);
}

// 401 for a missing or wrong API key. One message for both cases: the response must not tell a
// caller whether a key was close.
void send_http_unauthorized(int fd, const std::string& cors_origin) {
    const std::string body =
        "{\"error\":{\"message\":\"Missing or invalid API key (expected 'Authorization: Bearer <key>')\","
        "\"type\":\"authentication_error\",\"code\":\"invalid_api_key\"}}";
    std::ostringstream oss;
    oss << "HTTP/1.1 401 Unauthorized\r\n"
        << "Content-Type: application/json; charset=utf-8\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "WWW-Authenticate: Bearer\r\n"
        << build_cors_headers(cors_origin)
        << "Connection: close\r\n\r\n"
        << body;
    send_str(fd, oss.str());
}

bool send_sse_headers(int fd, const std::string& cors_origin) {
    std::string hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "Connection: close\r\n"
        "X-Accel-Buffering: no\r\n" +
        build_cors_headers(cors_origin) +
        "\r\n";
    return send_str(fd, hdr);
}

using xe2::HttpRequest;

constexpr size_t kMaxHeaderBytes = 64 * 1024;
constexpr size_t kMaxBodyBytes = 16 * 1024 * 1024;
// Total budget for reading one request (headers + body). The per-recv socket timeout alone lets a
// trickle feed hold a worker thread for as long as it likes; this bounds it.
constexpr double kMaxRequestReadSeconds = 300.0;

// Returns 0 on success, or HTTP status code (400/408/413, 503 while the server is stopping) on error.
int read_http_request(int fd, HttpRequest& req, std::string& read_ahead, size_t max_body_bytes = kMaxBodyBytes) {
    std::string raw;
    raw.swap(read_ahead);
    raw.reserve(4096);
    char buf[4096];
    size_t hdr_end = raw.find("\r\n\r\n");
    const auto t_start = std::chrono::steady_clock::now();
    auto read_expired = [&]() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count() > kMaxRequestReadSeconds;
    };
    // Waits for the next bytes in short slices so a shutdown is noticed even when the peer never
    // sends anything (a blocking recv would hold its thread, and the drain, for the socket timeout).
    // Returns 0 with n > 0 on data, otherwise the HTTP status to reply with.
    auto recv_step = [&](ssize_t& n) -> int {
        while (true) {
            if (stop_requested()) return 503;
            if (read_expired()) return 408;
            pollfd pfd{fd, POLLIN, 0};
            int pr = ::poll(&pfd, 1, 200);
            if (pr < 0) {
                if (errno == EINTR) continue;
                return 400;
            }
            if (pr == 0) continue;
            n = ::recv(fd, buf, sizeof(buf), 0);
            return n > 0 ? 0 : 400;
        }
    };

    while (hdr_end == std::string::npos) {
        ssize_t n = 0;
        int st = recv_step(n);
        if (st != 0) return st;
        raw.append(buf, (size_t)n);
        hdr_end = raw.find("\r\n\r\n");
        if (hdr_end == std::string::npos && raw.size() > kMaxHeaderBytes) return 413;
    }
    if (hdr_end > kMaxHeaderBytes) return 413;

    std::string hdr_block = raw.substr(0, hdr_end);
    std::string rest = raw.substr(hdr_end + 4);

    size_t line_end = hdr_block.find("\r\n");
    std::string req_line = (line_end == std::string::npos) ? hdr_block : hdr_block.substr(0, line_end);
    {
        std::istringstream iss(req_line);
        std::string version, extra;
        if (!(iss >> req.method >> req.path >> version) || iss >> extra) return 400;
        if (version != "HTTP/1.1" && version != "HTTP/1.0") return 400;
        req.keep_alive = version == "HTTP/1.1";
        size_t qpos = req.path.find('?');
        if (qpos != std::string::npos) req.path = req.path.substr(0, qpos);
    }

    size_t pos = (line_end == std::string::npos) ? hdr_block.size() : line_end + 2;
    while (pos < hdr_block.size()) {
        size_t next = hdr_block.find("\r\n", pos);
        std::string line = (next == std::string::npos) ? hdr_block.substr(pos) : hdr_block.substr(pos, next - pos);
        pos = (next == std::string::npos) ? hdr_block.size() : next + 2;
        if (!xe2::add_request_header(req.headers, line)) return 400;
    }
    if (auto it = req.headers.find("connection"); it != req.headers.end())
        req.keep_alive = req.keep_alive && !xe2::connection_closes(it->second);

    auto te_it = req.headers.find("transfer-encoding");
    bool is_chunked = te_it != req.headers.end();
    if (is_chunked && (to_lower_ascii(te_it->second) != "chunked" || req.headers.contains("content-length")))
        return 400;
    auto ex_it = req.headers.find("expect");
    const bool wants_continue = (ex_it != req.headers.end() &&
                                 to_lower_ascii(ex_it->second).find("100-continue") != std::string::npos);
    // A client that sent Expect: 100-continue waits for this before uploading its body.
    auto send_continue = [&]() -> bool {
        return !wants_continue || send_str(fd, "HTTP/1.1 100 Continue\r\n\r\n");
    };

    if (is_chunked) {
        if (!send_continue()) return 400;
        std::string decoded;
        std::string stream = std::move(rest);
        auto ensure_bytes = [&](size_t need) -> int {
            if (need > max_body_bytes + 2) return 413;
            while (stream.size() < need) {
                ssize_t n = 0;
                int st = recv_step(n);
                if (st != 0) return st;
                stream.append(buf, (size_t)n);
            }
            return 0;
        };
        while (true) {
            size_t crlf = stream.find("\r\n");
            while (crlf == std::string::npos) {
                if (stream.size() > 64) return 400; // chunk-size line too long
                ssize_t n = 0;
                int st = recv_step(n);
                if (st != 0) return st;

                stream.append(buf, (size_t)n);
                crlf = stream.find("\r\n");
            }
            if (crlf > 64) return 400;
            std::string hex = stream.substr(0, crlf);
            size_t semi = hex.find(';');
            if (semi != std::string::npos) hex = hex.substr(0, semi);
            // Trim whitespace around chunk size hex
            size_t hs = 0, he = hex.size();
            while (hs < he && (hex[hs] == ' ' || hex[hs] == '\t')) ++hs;
            while (he > hs && (hex[he - 1] == ' ' || hex[he - 1] == '\t')) --he;
            hex = hex.substr(hs, he - hs);
            if (hex.empty() || hex.size() > 16) return 400;
            for (char ch : hex) {
                if (!std::isxdigit((unsigned char)ch)) return 400;
            }
            size_t chunk_len = 0;
            try {
                size_t idx = 0;
                chunk_len = std::stoull(hex, &idx, 16);
                if (idx != hex.size()) return 400;
            } catch (...) {
                return 400;
            }
            stream.erase(0, crlf + 2);
            if (chunk_len == 0) break;
            // Overflow-safe body limit check
            if (chunk_len > max_body_bytes || decoded.size() > max_body_bytes - chunk_len) return 413;

            int erc = ensure_bytes(chunk_len + 2);
            if (erc != 0) return erc;
            if (stream[chunk_len] != '\r' || stream[chunk_len + 1] != '\n') return 400;
            decoded.append(stream.data(), chunk_len);
            stream.erase(0, chunk_len + 2);
        }
        if (const int st = xe2::read_chunk_trailers(stream, read_ahead, kMaxHeaderBytes, ensure_bytes)) return st;
        req.body = std::move(decoded);
        return 0;
    }

    auto cl_it = req.headers.find("content-length");
    if (cl_it != req.headers.end()) {
        std::string cls = cl_it->second;
        while (!cls.empty() && (cls.back() == ' ' || cls.back() == '\t')) cls.pop_back();
        if (cls.empty()) return 400;
        for (char ch : cls) if (!std::isdigit((unsigned char)ch)) return 400;
        size_t content_len = 0;
        try {
            size_t idx = 0;
            content_len = std::stoull(cls, &idx, 10);
            if (idx != cls.size()) return 400;
        } catch (...) {
            return 400;
        }
        if (content_len > max_body_bytes) return 413;
        if (content_len > rest.size() && !send_continue()) return 400;
        while (rest.size() < content_len) {
            ssize_t n = 0;
            int st = recv_step(n);
            if (st != 0) return st;

            rest.append(buf, (size_t)n);
        }
        req.body.assign(rest, 0, content_len);
        read_ahead = rest.substr(content_len);
    } else {
        read_ahead = std::move(rest);
    }
    return 0;
}

std::string make_request_id(const char* prefix) {
    static std::atomic<uint64_t> counter{1};
    uint64_t n = counter.fetch_add(1);
    uint64_t ts = (uint64_t)std::time(nullptr);
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%s-%llx-%llx", prefix, (unsigned long long)ts, (unsigned long long)n);
    return std::string(buf);
}

bool is_reasoning_tag_token(const std::string& raw) {
    return raw == "<think>" || raw == "</think>"
        || raw == "<|channel>" || raw == "<channel|>"
        || raw == "<|content_thinking|>" || raw == "<|content_text|>";
}

bool is_tool_tag_token(const std::string& raw, bool gemma) {
    if (!gemma) return raw == "<tool_call>" || raw == "</tool_call>";
    return raw == "<|tool_call>" || raw == "<tool_call|>" || raw == "<|call>" ||
           raw == "<call|>" || raw == xe2::gemma_quote;
}

std::string make_tool_call_id() {
    static std::atomic<uint64_t> counter{1};
    uint64_t n = counter.fetch_add(1);
    uint64_t ts = (uint64_t)std::time(nullptr);
    char buf[64];
    std::snprintf(buf, sizeof(buf), "call_%llx%04llx", (unsigned long long)(ts & 0xFFFFFFFFULL), (unsigned long long)(n & 0xFFFFULL));
    return std::string(buf);
}

struct ToolParamSchema {
    std::unordered_map<std::string, std::string> param_types;
};

struct ParsedToolCall {
    int index = 0;
    std::string id;
    std::string name;
    std::string arguments_json;
};

struct ToolParseOut {
    std::string content;
    std::vector<ParsedToolCall> calls;
};

std::string ascii_trim(const std::string& in) {
    size_t a = 0, b = in.size();
    while (a < b && (in[a] == ' ' || in[a] == '\t' || in[a] == '\r' || in[a] == '\n')) ++a;
    while (b > a && (in[b - 1] == ' ' || in[b - 1] == '\t' || in[b - 1] == '\r' || in[b - 1] == '\n')) --b;
    return in.substr(a, b - a);
}

bool is_all_ascii_ws(const std::string& in) {
    for (char c : in) {
        if (c != ' ' && c != '\t' && c != '\r' && c != '\n') return false;
    }
    return true;
}

std::string strip_one_outer_newline(const std::string& in) {
    size_t a = 0, b = in.size();
    if (a < b && in[a] == '\r') ++a;
    if (a < b && in[a] == '\n') ++a;
    if (b > a && in[b - 1] == '\n') --b;
    if (b > a && in[b - 1] == '\r') --b;
    return in.substr(a, b - a);
}

std::string schema_type_of_prop(const JsonVal& prop) {
    if (prop.type != JsonVal::Object || !prop.has("type")) return "";
    const auto& tv = prop.at("type");
    if (tv.type == JsonVal::String) return tv.str;
    if (tv.type == JsonVal::Array) {
        for (const auto& item : tv.arr) {
            if (item.type == JsonVal::String && item.str != "null") return item.str;
        }
    }
    return "";
}

JsonVal coerce_tool_param_value(const std::string& raw, const std::string& declared_type) {
    JsonVal str_val;
    str_val.type = JsonVal::String;
    str_val.str = raw;

    if (declared_type == "string") return str_val;

    std::string trimmed = ascii_trim(raw);
    if (trimmed.empty()) return str_val;

    auto try_bool = [&](const std::string& t, JsonVal& out_b) -> bool {
        if (t == "true" || t == "True" || t == "TRUE") {
            out_b = JsonVal{}; out_b.type = JsonVal::Bool; out_b.b = true; return true;
        }
        if (t == "false" || t == "False" || t == "FALSE") {
            out_b = JsonVal{}; out_b.type = JsonVal::Bool; out_b.b = false; return true;
        }
        return false;
    };

    if (!declared_type.empty()) {
        JsonVal parsed;
        if (declared_type == "boolean" && try_bool(trimmed, parsed)) return parsed;
        if (declared_type == "null" && (trimmed == "null" || trimmed == "None")) {
            return JsonVal{};
        }
        if (JsonParser::try_parse_strict(trimmed, parsed)) {
            if ((declared_type == "integer" || declared_type == "number") && parsed.type == JsonVal::Number) return parsed;
            if (declared_type == "boolean" && parsed.type == JsonVal::Bool) return parsed;
            if (declared_type == "array" && parsed.type == JsonVal::Array) return parsed;
            if (declared_type == "object" && parsed.type == JsonVal::Object) return parsed;
            if (declared_type == "null" && parsed.type == JsonVal::Null) return parsed;
        }
        return str_val;
    }

    // Untyped parameter: parse clean JSON / Python booleans, null, objects, arrays, and numbers
    JsonVal bval;
    if (try_bool(trimmed, bval)) return bval;
    if (trimmed == "null" || trimmed == "None") return JsonVal{};
    char c0 = trimmed[0];
    if (c0 == '{' || c0 == '[' || c0 == '-' || (c0 >= '0' && c0 <= '9')) {
        JsonVal parsed;
        if (JsonParser::try_parse_strict(trimmed, parsed) && parsed.type != JsonVal::String) {
            return parsed;
        }
    }
    return str_val;
}

bool parse_tool_call_body(const std::string& body,
                          const std::unordered_map<std::string, ToolParamSchema>& schemas,
                          ParsedToolCall& out) {
    // Format 1: Qwen4 XML (<function=name><parameter=k>v</parameter></function>)
    size_t fn_pos = body.find("<function=");
    if (fn_pos != std::string::npos) {
        size_t fn_gt = body.find('>', fn_pos + 10);
        if (fn_gt == std::string::npos) return false;
        std::string fn_name = ascii_trim(body.substr(fn_pos + 10, fn_gt - (fn_pos + 10)));
        if (fn_name.empty()) return false;

        size_t fn_end = body.find("</function>", fn_gt + 1);
        std::string inner = (fn_end == std::string::npos)
                                ? body.substr(fn_gt + 1)
                                : body.substr(fn_gt + 1, fn_end - (fn_gt + 1));

        const ToolParamSchema* schema = nullptr;
        auto sit = schemas.find(fn_name);
        if (sit != schemas.end()) schema = &sit->second;

        JsonVal args_obj;
        args_obj.type = JsonVal::Object;
        size_t cur = 0;
        while (true) {
            size_t p_pos = inner.find("<parameter=", cur);
            if (p_pos == std::string::npos) break;
            size_t p_gt = inner.find('>', p_pos + 11);
            if (p_gt == std::string::npos) break;
            std::string pname = ascii_trim(inner.substr(p_pos + 11, p_gt - (p_pos + 11)));
            size_t p_end = inner.find("</parameter>", p_gt + 1);
            if (p_end == std::string::npos) break;
            std::string raw_val = strip_one_outer_newline(inner.substr(p_gt + 1, p_end - (p_gt + 1)));
            std::string declared;
            if (schema) {
                auto pit = schema->param_types.find(pname);
                if (pit != schema->param_types.end()) declared = pit->second;
            }
            if (!pname.empty()) {
                args_obj.obj[pname] = coerce_tool_param_value(raw_val, declared);
            }
            cur = p_end + 12;
        }
        out.name = std::move(fn_name);
        out.arguments_json = json_stringify(args_obj);
        return true;
    }

    // Format 2: Qwen3 / Hermes JSON ({"name": "...", "arguments": {...}})
    std::string trimmed = ascii_trim(body);
    if (!trimmed.empty() && trimmed[0] == '{') {
        JsonVal jv;
        if (!JsonParser::try_parse_strict(trimmed, jv) || jv.type != JsonVal::Object) return false;
        if (!jv.has("name") || jv.at("name").type != JsonVal::String || jv.at("name").str.empty()) return false;
        out.name = jv.at("name").str;
        if (!jv.has("arguments") || jv.at("arguments").type == JsonVal::Null) {
            out.arguments_json = "{}";
        } else if (jv.at("arguments").type == JsonVal::Object) {
            out.arguments_json = json_stringify(jv.at("arguments"));
        } else if (jv.at("arguments").type == JsonVal::String) {
            std::string astr = ascii_trim(jv.at("arguments").str);
            JsonVal parsed_args;
            if (astr.empty()) {
                out.arguments_json = "{}";
            } else if (JsonParser::try_parse_strict(astr, parsed_args) && parsed_args.type == JsonVal::Object) {
                out.arguments_json = json_stringify(parsed_args);
            } else {
                out.arguments_json = jv.at("arguments").str;
            }
        } else {
            out.arguments_json = json_stringify(jv.at("arguments"));
        }
        return true;
    }
    return false;
}

class ToolCallStreamParser {
public:
    explicit ToolCallStreamParser(const std::unordered_map<std::string, ToolParamSchema>& schemas,
                                  bool gemma = false, bool legacy_gemma = false)
        : schemas_(schemas), gemma_(gemma),
          open_(gemma ? (legacy_gemma ? "<|call>" : "<|tool_call>") : "<tool_call>"),
          close_(gemma ? (legacy_gemma ? "<call|>" : "<tool_call|>") : "</tool_call>") {}

    ToolParseOut push(const std::string& text) {
        ToolParseOut out;
        if (text.empty()) return out;
        hold_ += text;

        while (true) {
            if (!in_call_) {
                size_t pos = hold_.find(open_);
                if (pos != std::string::npos) {
                    std::string pre = hold_.substr(0, pos);
                    if (!pre.empty() && !(next_index_ > 0 && is_all_ascii_ws(pre))) {
                        out.content += pre;
                    }
                    hold_.erase(0, pos + open_.size());
                    in_call_ = true;
                    continue;
                }
                // If we already emitted a tool call and only whitespace has arrived since,
                // buffer it briefly so `</tool_call>\n<tool_call>` does not leak "\n" into content.
                if (next_index_ > 0 && is_all_ascii_ws(hold_)) {
                    break;
                }
                size_t keep = 0;
                for (size_t k = std::min(hold_.size(), open_.size() - 1); k > 0; --k) {
                    if (hold_.compare(hold_.size() - k, k, open_, 0, k) == 0) { keep = k; break; }
                }
                if (hold_.size() > keep) {
                    out.content += hold_.substr(0, hold_.size() - keep);
                    hold_.erase(0, hold_.size() - keep);
                }
                break;
            } else {
                size_t pos = gemma_ ? xe2::find_gemma_call_end(hold_, close_) : hold_.find(close_);
                if (pos != std::string::npos) {
                    std::string body = hold_.substr(0, pos);
                    hold_.erase(0, pos + close_.size());
                    in_call_ = false;
                    ParsedToolCall tc;
                    const bool valid = gemma_
                        ? xe2::parse_gemma_tool_call(body, tc.name, tc.arguments_json) && schemas_.contains(tc.name)
                        : parse_tool_call_body(body, schemas_, tc);
                    if (valid) {
                        tc.index = next_index_++;
                        tc.id = make_tool_call_id();
                        out.calls.push_back(std::move(tc));
                    } else {
                        out.content += open_ + body + close_;
                    }
                    continue;
                }
                break;
            }
        }
        return out;
    }

    ToolParseOut finish() {
        ToolParseOut out;
        if (in_call_) {
            ParsedToolCall tc;
            if (!gemma_ && hold_.find("</function>") != std::string::npos && parse_tool_call_body(hold_, schemas_, tc)) {
                tc.index = next_index_++;
                tc.id = make_tool_call_id();
                out.calls.push_back(std::move(tc));
            } else {
                out.content += open_ + hold_;
            }
            hold_.clear();
            in_call_ = false;
        } else if (!hold_.empty()) {
            if (!(next_index_ > 0 && is_all_ascii_ws(hold_))) {
                out.content += hold_;
            }
            hold_.clear();
        }
        return out;
    }

private:
    const std::unordered_map<std::string, ToolParamSchema>& schemas_;
    bool gemma_;
    std::string open_, close_;
    bool in_call_ = false;
    std::string hold_;
    int next_index_ = 0;
};

// Families whose chat template renders OpenAI tools and whose output the tool-call parser understands.
bool family_supports_tools(const std::string& model_family, const Tokenizer& tok) {
    return tok.supports_tool_calling(model_family);
}

bool parse_tools_and_choice(const JsonVal& jbody,
                            bool is_chat,
                            const std::string& model_family,
                            const Tokenizer& tok,
                            ChatTemplateOptions& chat_opt,
                            std::unordered_map<std::string, ToolParamSchema>& tool_schemas,
                            std::string& err) {
    if (!is_chat) return true;
    tool_schemas.clear();
    chat_opt.tools_json.clear();
    chat_opt.tool_choice_mode.clear();
    chat_opt.tool_choice_name.clear();

    if (jbody.has("tools") && jbody.at("tools").type != JsonVal::Null) {
        const auto& jtools = jbody.at("tools");
        if (jtools.type != JsonVal::Array) {
            err = "'tools' must be an array";
            return false;
        }
        for (size_t i = 0; i < jtools.arr.size(); ++i) {
            const auto& t = jtools.arr[i];
            if (t.type != JsonVal::Object) {
                err = "tools[" + std::to_string(i) + "] must be an object";
                return false;
            }
            if (!t.has("type") || t.at("type").type != JsonVal::String || t.at("type").str != "function") {
                err = "tools[" + std::to_string(i) + "].type must be \"function\"";
                return false;
            }
            if (!t.has("function") || t.at("function").type != JsonVal::Object) {
                err = "tools[" + std::to_string(i) + "].function must be an object";
                return false;
            }
            const auto& fn = t.at("function");
            if (!fn.has("name") || fn.at("name").type != JsonVal::String || fn.at("name").str.empty()) {
                err = "tools[" + std::to_string(i) + "].function.name must be a non-empty string";
                return false;
            }
            if (fn.has("description") && fn.at("description").type != JsonVal::Null && fn.at("description").type != JsonVal::String) {
                err = "tools[" + std::to_string(i) + "].function.description must be a string";
                return false;
            }
            ToolParamSchema schema;
            if (fn.has("parameters") && fn.at("parameters").type != JsonVal::Null) {
                if (fn.at("parameters").type != JsonVal::Object) {
                    err = "tools[" + std::to_string(i) + "].function.parameters must be a JSON Schema object";
                    return false;
                }
                const auto& params = fn.at("parameters");
                if (params.has("properties") && params.at("properties").type == JsonVal::Object) {
                    for (const auto& kv : params.at("properties").obj) {
                        std::string ty = schema_type_of_prop(kv.second);
                        if (!ty.empty()) schema.param_types[kv.first] = std::move(ty);
                    }
                }
            }
            tool_schemas[fn.at("name").str] = std::move(schema);
            chat_opt.tools_json.push_back(json_stringify_py(t));
        }
    }

    if (jbody.has("tool_choice") && jbody.at("tool_choice").type != JsonVal::Null) {
        const auto& tc = jbody.at("tool_choice");
        if (tc.type == JsonVal::String) {
            if (tc.str != "auto" && tc.str != "none" && tc.str != "required") {
                err = "Invalid 'tool_choice': expected \"auto\", \"none\", \"required\", or a function object";
                return false;
            }
            chat_opt.tool_choice_mode = tc.str;
        } else if (tc.type == JsonVal::Object) {
            if (!tc.has("type") || tc.at("type").type != JsonVal::String || tc.at("type").str != "function" ||
                !tc.has("function") || tc.at("function").type != JsonVal::Object ||
                !tc.at("function").has("name") || tc.at("function").at("name").type != JsonVal::String ||
                tc.at("function").at("name").str.empty()) {
                err = "Invalid 'tool_choice' object: expected {\"type\":\"function\",\"function\":{\"name\":\"...\"}}";
                return false;
            }
            chat_opt.tool_choice_mode = "function";
            chat_opt.tool_choice_name = tc.at("function").at("name").str;
        } else {
            err = "Invalid 'tool_choice': expected string or object";
            return false;
        }
    }

    if (!chat_opt.tools_json.empty() && !tok.supports_tool_calling(model_family)) {
        err = "Tool calling is unavailable for model family '" + model_family + "'";
        return false;
    }
    if (chat_opt.tool_choice_mode == "none") {
        chat_opt.tools_json.clear();
        tool_schemas.clear();
        return true;
    }

    if ((chat_opt.tool_choice_mode == "required" || chat_opt.tool_choice_mode == "function") &&
        chat_opt.tools_json.empty()) {
        err = "'tool_choice' requires a non-empty 'tools' array";
        return false;
    }

    if (chat_opt.tool_choice_mode == "function" &&
        tool_schemas.find(chat_opt.tool_choice_name) == tool_schemas.end()) {
        err = "'tool_choice' references unknown function '" + chat_opt.tool_choice_name + "'";
        return false;
    }


    return true;
}

bool parse_message_tool_calls(const JsonVal& jtc_arr, std::vector<ChatToolCall>& out, std::string& err) {
    if (jtc_arr.type != JsonVal::Array) {
        err = "tool_calls must be an array";
        return false;
    }
    for (size_t i = 0; i < jtc_arr.arr.size(); ++i) {
        const auto& item = jtc_arr.arr[i];
        if (item.type != JsonVal::Object) {
            err = "tool_calls[" + std::to_string(i) + "] must be an object";
            return false;
        }
        ChatToolCall tc;
        if (item.has("id") && item.at("id").type == JsonVal::String) {
            tc.id = item.at("id").str;
        }
        const JsonVal* fn = &item;
        if (item.has("function") && item.at("function").type == JsonVal::Object) {
            fn = &item.at("function");
        }
        if (!fn->has("name") || fn->at("name").type != JsonVal::String || fn->at("name").str.empty()) {
            err = "tool_calls[" + std::to_string(i) + "].function.name must be a non-empty string";
            return false;
        }
        tc.name = fn->at("name").str;
        if (!fn->has("arguments") || fn->at("arguments").type == JsonVal::Null) {
            tc.arguments_json = "{}";
        } else if (fn->at("arguments").type == JsonVal::Object) {
            tc.arguments_json = json_stringify(fn->at("arguments"));
        } else if (fn->at("arguments").type == JsonVal::String) {
            std::string astr = ascii_trim(fn->at("arguments").str);
            if (astr.empty()) {
                tc.arguments_json = "{}";
            } else {
                JsonVal parsed;
                if (!JsonParser::try_parse_strict(astr, parsed) || parsed.type != JsonVal::Object) {
                    err = "tool_calls[" + std::to_string(i) + "].function.arguments must be a valid JSON object string";
                    return false;
                }
                tc.arguments_json = json_stringify(parsed);
            }
        } else {
            err = "tool_calls[" + std::to_string(i) + "].function.arguments must be a JSON string or object";
            return false;
        }
        out.push_back(std::move(tc));
    }
    return true;
}

std::string format_tool_call_json(const ParsedToolCall& tc, bool include_index) {
    std::string out = "{";
    if (include_index) out += "\"index\":" + std::to_string(tc.index) + ",";
    out += "\"id\":" + json_escape(tc.id) +
           ",\"type\":\"function\",\"function\":{\"name\":" + json_escape(tc.name) +
           ",\"arguments\":" + json_escape(tc.arguments_json) + "}}";
    return out;
}

// Message content -> text or multimodal parts. On failure returns false with a client-facing reason.
bool extract_message_content(const JsonVal& content_val, bool vision_enabled,
                             const HttpServerConfig::VisionProbeFn& vision_probe,
                             ChatMessage& msg, std::vector<RequestImage>& images, std::string& err) {
    if (content_val.type == JsonVal::String) {
        msg.content = content_val.str;
        return true;
    }
    if (content_val.type == JsonVal::Array) {
        bool has_image = false;
        std::vector<ChatContentPart> parts;
        auto push_text = [&](const std::string& t) {
            msg.content += t;
            if (!t.empty()) {
                if (!parts.empty() && parts.back().kind == ChatContentPart::Kind::Text) {
                    parts.back().text += t;
                } else {
                    parts.push_back(ChatContentPart{ChatContentPart::Kind::Text, t, 0});
                }
            }
        };
        for (const auto& part : content_val.arr) {
            if (part.type == JsonVal::String) {
                push_text(part.str);
                continue;
            }
            if (part.type == JsonVal::Object) {
                if (part.has("type") && part.at("type").type == JsonVal::String) {
                    const std::string& ty = part.at("type").str;
                    if (ty == "image_url") {
                        if (!vision_enabled || !vision_probe) {
                            err = "Chat content part type 'image_url' is not supported (this server is text only)";
                            return false;
                        }
                        std::string url;
                        if (part.has("image_url")) {
                            const auto& iu = part.at("image_url");
                            if (iu.type == JsonVal::String) url = iu.str;
                            else if (iu.type == JsonVal::Object && iu.has("url") && iu.at("url").type == JsonVal::String) {
                                url = iu.at("url").str;
                            }
                        }
                        if (url.empty()) {
                            err = "image_url content part requires a non-empty 'image_url.url' string";
                            return false;
                        }
                        RequestImage img;
                        if (!xe2::vision::parse_image_data_uri(url, img.bytes, err)) return false;
                        if (!vision_probe(img.bytes.data(), img.bytes.size(),
                                          img.grid_h, img.grid_w, img.num_tokens, err)) {
                            return false;
                        }
                        img.content_hash = xe2::vision::hash_bytes_fnv1a64(img.bytes.data(), img.bytes.size());
                        images.push_back(std::move(img));
                        parts.push_back(ChatContentPart{ChatContentPart::Kind::Image, "", images.back().num_tokens});
                        has_image = true;
                        continue;
                    }
                    if (ty != "text" && ty != "refusal") {
                        err = "Chat content part type '" + ty.substr(0, 32) + "' is not supported (this server is text only)";
                        return false;
                    }
                    if (ty == "refusal" && part.has("refusal") && part.at("refusal").type == JsonVal::String) {
                        push_text(part.at("refusal").str);
                        continue;
                    }
                }
                if (part.has("text") && part.at("text").type == JsonVal::String) push_text(part.at("text").str);
            }
        }
        if (has_image) msg.parts = std::move(parts);
        return true;
    }
    return true;
}

// Resolves a request's thinking controls into chat-template options. Any explicit "off" wins over any
// "on": a client that disables thinking never pays for it because of an effort word, and an effort of
// off/none/false/0 wins over enable_thinking=true.
//   effort source : reasoning_effort > reasoning.effort (OpenRouter style) > chat_template_kwargs.reasoning_effort
//   switch source : enable_thinking > chat_template_kwargs.enable_thinking (JSON booleans only)
void parse_thinking_options(const JsonVal& body, bool default_thinking, ThinkEffort default_effort, ChatTemplateOptions& opt) {
    const JsonVal* ctk = (body.has("chat_template_kwargs") && body.at("chat_template_kwargs").type == JsonVal::Object)
                             ? &body.at("chat_template_kwargs") : nullptr;
    const JsonVal* eff = nullptr;
    if (body.has("reasoning_effort") && body.at("reasoning_effort").type != JsonVal::Null) {
        eff = &body.at("reasoning_effort");
    } else if (body.has("reasoning") && body.at("reasoning").type == JsonVal::Object &&
               body.at("reasoning").has("effort") && body.at("reasoning").at("effort").type != JsonVal::Null) {
        eff = &body.at("reasoning").at("effort");
    } else if (ctk && ctk->has("reasoning_effort") && ctk->at("reasoning_effort").type != JsonVal::Null) {
        eff = &ctk->at("reasoning_effort");
    }

    bool eff_off = false;
    bool eff_on = false;
    ThinkEffort level = (default_effort == ThinkEffort::Off) ? ThinkEffort::High : default_effort;
    if (eff) {
        if (eff->type == JsonVal::Bool) {
            if (eff->b) eff_on = true; else eff_off = true;
        } else if (eff->type == JsonVal::Number) {
            if (eff->num == 0.0) eff_off = true; else eff_on = true;
        } else if (eff->type == JsonVal::String) {
            std::string k = to_lower_ascii(eff->str);
            size_t a = k.find_first_not_of(" \t\r\n"), b = k.find_last_not_of(" \t\r\n");
            k = (a == std::string::npos) ? "" : k.substr(a, b - a + 1);
            if (k == "off" || k == "none" || k == "false" || k == "0" || k == "disabled") eff_off = true;
            else if (k == "minimal" || k == "low") { eff_on = true; level = ThinkEffort::Low; }
            else if (k == "medium" || k == "high") { eff_on = true; level = ThinkEffort::High; }
            else if (k == "xhigh" || k == "max" || k == "ultra") { eff_on = true; level = ThinkEffort::XHigh; }
            // anything else ("auto", "default", unknown) carries no signal: the switch decides
        }
    }

    bool have_et = false;
    bool et = false;
    if (body.has("enable_thinking") && body.at("enable_thinking").type == JsonVal::Bool) {
        et = body.at("enable_thinking").b;
        have_et = true;
    } else if (ctk && ctk->has("enable_thinking") && ctk->at("enable_thinking").type == JsonVal::Bool) {
        et = ctk->at("enable_thinking").b;
        have_et = true;
    }

    bool thinking;
    if (eff_off) thinking = false;
    else if (have_et) thinking = et;
    else if (eff_on) thinking = true;
    else thinking = default_thinking && (default_effort != ThinkEffort::Off);

    opt.enable_thinking = thinking;
    opt.effort = thinking ? level : ThinkEffort::Off;
    if (ctk && ctk->has("preserve_thinking") && ctk->at("preserve_thinking").type == JsonVal::Bool) {
        opt.preserve_thinking = ctk->at("preserve_thinking").b;
    }
}

// Applies per-request sampling overrides. Returns false (with a client-facing reason) on values the
// sampler could not honour, instead of silently substituting a different distribution.
bool parse_sampling_overrides(const JsonVal& body, const xe2::SamplingParams& defaults, xe2::SamplingParams& s,
                              std::string& err) {
    s = defaults;
    if (body.has("temperature") && body.at("temperature").type == JsonVal::Number) {
        double t = body.at("temperature").as_double(defaults.temperature);
        if (!std::isfinite(t)) { err = "temperature must be a finite number"; return false; }
        s.temperature = (float)t;
        if (s.temperature < 0.0f) s.temperature = 0.0f;
        if (s.temperature == 0.0f) {
            s.top_k = 0;
            s.top_p = 1.0f;
        }
    }
    if (body.has("top_p") && body.at("top_p").type == JsonVal::Number) {
        double p = body.at("top_p").as_double(defaults.top_p);
        if (!std::isfinite(p)) { err = "top_p must be a finite number"; return false; }
        s.top_p = (float)p;
        if (s.top_p <= 0.0f) s.top_p = 0.01f;
        if (s.top_p > 1.0f) s.top_p = 1.0f;
    }
    if (body.has("top_k") && body.at("top_k").type == JsonVal::Number) {
        int64_t k = body.at("top_k").as_int(defaults.top_k);
        // Out-of-int values used to wrap through the (int) cast (2^32 became 0 = "disabled").
        if (k < 0) k = 0;
        if (k > 2147483647LL) k = 2147483647LL;
        s.top_k = (int)k;
    }
    if (!xe2::parse_sampling_filters(body, s, err)) return false;
    if (body.has("typical_p") && body.at("typical_p").type != JsonVal::Null) {
        if (body.at("typical_p").type != JsonVal::Number || !std::isfinite(body.at("typical_p").as_double(1.0))) {
            err = "typical_p must be a finite number";
            return false;
        }
        if (std::fabs(body.at("typical_p").as_double(1.0) - 1.0) > 1e-6) {
            err = "typical_p is not supported by xe-serve (omit or pass 1.0)";
            return false;
        }
    }
    if (body.has("seed") && body.at("seed").type == JsonVal::Number) {
        s.seed = (uint64_t)body.at("seed").as_int((int64_t)defaults.seed);
    } else {
        auto now = std::chrono::high_resolution_clock::now().time_since_epoch().count();
        s.seed = (uint64_t)now ^ 0x9E3779B97F4A7C15ULL;
    }
    return true;
}

std::vector<std::string> parse_stop_strings(const JsonVal& body) {
    std::vector<std::string> stops;
    if (!body.has("stop")) return stops;
    const auto& sv = body.at("stop");
    if (sv.type == JsonVal::String && !sv.str.empty()) {
        stops.push_back(sv.str);
    } else if (sv.type == JsonVal::Array) {
        for (const auto& item : sv.arr) {
            if (item.type == JsonVal::String && !item.str.empty()) stops.push_back(item.str);
        }
    }
    return stops;
}

std::string build_timings_json(const GenerateStats& st) {
    int new_prompt_toks = std::max(0, st.prompt_tokens - st.cached_tokens);
    double pre_tps = (st.prefill_ms > 0.0) ? (1000.0 * (new_prompt_toks > 0 ? new_prompt_toks : st.prompt_tokens) / st.prefill_ms) : 0.0;
    double dec_tps = (st.decode_ms > 0.0) ? (1000.0 * st.completion_tokens / st.decode_ms) : 0.0;
    char buf[512];
    if (st.spec_drafted > 0) {
        double acc = 100.0 * (double)st.spec_accepted / (double)st.spec_drafted;
        std::snprintf(buf, sizeof(buf),
            "{\"prompt_n\":%d,\"prompt_ms\":%.2f,\"prompt_per_second\":%.2f,"
            "\"predicted_n\":%d,\"predicted_ms\":%.2f,\"predicted_per_second\":%.2f,"
            "\"spec_drafted\":%d,\"spec_accepted\":%d,\"spec_accept_rate\":%.2f}",
            st.prompt_tokens, st.prefill_ms, pre_tps,
            st.completion_tokens, st.decode_ms, dec_tps,
            st.spec_drafted, st.spec_accepted, acc);
    } else {
        std::snprintf(buf, sizeof(buf),
            "{\"prompt_n\":%d,\"prompt_ms\":%.2f,\"prompt_per_second\":%.2f,"
            "\"predicted_n\":%d,\"predicted_ms\":%.2f,\"predicted_per_second\":%.2f}",
            st.prompt_tokens, st.prefill_ms, pre_tps,
            st.completion_tokens, st.decode_ms, dec_tps);
    }
    return std::string(buf);
}

// Holdback filter ensuring stop strings spanning multiple tokens NEVER leak their prefix.
class StopStringFilter {
public:
    explicit StopStringFilter(const std::vector<std::string>& stops) : stops_(stops) {
        for (const auto& s : stops_) max_len_ = std::max(max_len_, s.size());
    }
    bool active() const { return max_len_ > 0; }
    bool stopped() const { return stopped_; }
    const std::string& matched() const { return matched_; } // the stop string that ended generation

    // Feeds a piece, returns safe-to-emit prefix (guaranteed not to contain or begin a matched stop string).
    std::string push(const std::string& piece) {
        if (!active() || piece.empty()) return piece;
        buf_ += piece;
        size_t earliest = std::string::npos;
        const std::string* hit = nullptr;
        for (const auto& st : stops_) {
            size_t pos = buf_.find(st);
            if (pos != std::string::npos && pos < earliest) { earliest = pos; hit = &st; }
        }
        if (earliest != std::string::npos) {
            stopped_ = true;
            if (hit) matched_ = *hit;
            std::string safe = buf_.substr(0, earliest);
            buf_.clear();
            return safe;
        }
        size_t hold = max_len_ - 1;
        if (buf_.size() <= hold) return "";
        size_t emit_len = buf_.size() - hold;
        // Back up to a UTF-8 character boundary so multi-byte glyphs are never split across SSE chunks
        while (emit_len > 0 && ((unsigned char)buf_[emit_len] & 0xC0) == 0x80) --emit_len;
        if (emit_len == 0) return "";
        std::string safe = buf_.substr(0, emit_len);
        buf_.erase(0, emit_len);
        return safe;
    }

    std::string finish() {
        std::string rem = std::move(buf_);
        buf_.clear();
        return rem;
    }

private:
    std::vector<std::string> stops_;
    size_t max_len_ = 0;
    bool stopped_ = false;
    std::string matched_;
    std::string buf_;
};


// ---- shared request pipeline -----------------------------------------------------------------
// Every protocol (chat/completions, Messages, Responses) is validated and rendered through one
// OpenAI-shaped body, and generated through one loop; protocols differ only in how they encode
// the resulting events.

const char* http_status_text(int status) {
    switch (status) {
        case 200: return "OK";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 404: return "Not Found";
        case 413: return "Payload Too Large";
        case 429: return "Too Many Requests";
        case 503: return "Service Unavailable";
        default: return "Internal Server Error";
    }
}

void send_anthropic_error(int fd, int status, const std::string& message, const std::string& cors_origin) {
    send_http_json(fd, status, http_status_text(status),
                   xe2::anthropic::error_body(xe2::anthropic::error_type_for_status(status), message), cors_origin);
}

void send_openai_error(int fd, int status, const std::string& message, const std::string& type,
                       const std::string& code, const std::string& cors_origin) {
    send_http_json(fd, status, http_status_text(status), xe2::responses::error_body(message, type, code), cors_origin);
}

struct PreparedChat {
    bool is_chat = true;
    bool stream = false;
    bool include_usage = false;
    ChatTemplateOptions chat_opt;
    std::unordered_map<std::string, ToolParamSchema> tool_schemas;
    bool tools_enabled = false;
    GenerateRequest greq;
};

struct PrepError {
    std::string message;
    bool context_overflow = false; // prompt does not leave room for one generated token
    int prompt_tokens = 0;
};

// Token length of a chat prompt's leading system / developer block (system prompt + tool definitions).
// The chat templates encode span by span, so encoding that block alone reproduces an exact token prefix
// of the full prompt; when it does not (other templates), there is no boundary to hand out and this
// returns 0. The engine splits every prefill of the prompt there (qwen4_prefix_cache.hpp), so requests
// that share the block but differ in the user turn restore the Tier-2 prefix-cache state at the split.
// Index of the first <|image_pad|> token in a rendered prompt, or -1 when the request carries no
// image. A multimodal request may only reuse or store prefix-cache state at a prefix ending at or
// before this index: everything up to it was computed without any vision embedding. Returns 0 when
// the request declares images but no placeholder can be resolved, which fails closed.
static int first_image_token_pos(const Tokenizer& tok, const std::vector<RequestImage>& images,
                                 const std::vector<int32_t>& ids) {
    if (images.empty()) return -1;
    const int32_t pad = tok.token_to_id("<|image_pad|>");
    if (pad < 0) return 0;
    for (size_t i = 0; i < ids.size(); ++i) {
        if (ids[i] == pad) return (int)i;
    }
    return 0;
}

static int chat_system_prefix_tokens(const Tokenizer& tok, const std::string& model_family,
                                     const std::vector<ChatMessage>& msgs, const ChatTemplateOptions& opt,
                                     const std::vector<int32_t>& full_ids) {
    size_t n_sys = 0;
    while (n_sys < msgs.size() && (msgs[n_sys].role == "system" || msgs[n_sys].role == "developer")) ++n_sys;
    if (n_sys == 0 || n_sys >= msgs.size()) return 0;
    ChatTemplateOptions head_opt = opt;
    head_opt.add_generation_prompt = false;
    const std::vector<int32_t> head = tok.encode_chat(
        model_family, std::vector<ChatMessage>(msgs.begin(), msgs.begin() + (ptrdiff_t)n_sys), head_opt);
    if (head.empty() || head.size() >= full_ids.size()) return 0;
    if (std::memcmp(head.data(), full_ids.data(), head.size() * sizeof(int32_t)) != 0) return 0;
    return (int)head.size();
}

// Validates an OpenAI-shaped body and renders its prompt. All failures are client errors (HTTP 400).
// `count_only` stops once the prompt is rendered (token counting needs no generation limits).
struct StructuredVocabCache {
    std::once_flag once;
    std::shared_ptr<const xe2::StructuredVocabulary> vocab;
};

bool prepare_openai_request(const HttpServerConfig& cfg, const Tokenizer& tok, const JsonVal& jbody, bool is_chat,
                            bool count_only, PreparedChat& p, PrepError& e,
                            StructuredVocabCache* vocab_cache = nullptr,
                            bool allow_prompt_ids = true, bool allow_empty_prompt = false) {
    p.is_chat = is_chat;
    p.stream = jbody.has("stream") && jbody.at("stream").as_bool(false);
    if (jbody.has("stream_options") && jbody.at("stream_options").type == JsonVal::Object) {
        const auto& so = jbody.at("stream_options");
        if (so.has("include_usage")) p.include_usage = so.at("include_usage").as_bool(false);
    }

    p.chat_opt.add_generation_prompt = true;
    parse_thinking_options(jbody, cfg.default_thinking, cfg.default_reasoning_effort, p.chat_opt);
    if (is_chat && jbody.has("functions") && jbody.at("functions").type == JsonVal::Array && !jbody.at("functions").arr.empty()) {
        e.message = "Legacy 'functions' / 'function_call' are not supported by xe-serve; use OpenAI 'tools' / 'tool_choice' instead.";
        return false;
    }
    if (!parse_tools_and_choice(jbody, is_chat, cfg.model_family, tok, p.chat_opt, p.tool_schemas, e.message)) return false;
    p.tools_enabled = is_chat && !p.chat_opt.tools_json.empty();

    GenerateRequest& greq = p.greq;
    if (is_chat) {
        if (!jbody.has("messages") || jbody.at("messages").type != JsonVal::Array || jbody.at("messages").arr.empty()) {
            e.message = "Missing non-empty 'messages' array";
            return false;
        }
        std::vector<ChatMessage> msgs;
        const auto& jmsgs = jbody.at("messages");
        for (size_t mi = 0; mi < jmsgs.arr.size(); ++mi) {
            const auto& jm = jmsgs.arr[mi];
            if (jm.type != JsonVal::Object || !jm.has("role") || jm.at("role").type != JsonVal::String) {
                e.message = "messages[" + std::to_string(mi) + "] must be an object with a string 'role'";
                return false;
            }
            ChatMessage m;
            m.role = jm.at("role").str;
            // The role name is spliced into control-token scaffolding, so only known roles
            // may pass: anything else could open or close turns of its own.
            if (!Tokenizer::is_supported_role(m.role)) {
                e.message = "Unsupported message role at messages[" + std::to_string(mi) +
                            "]: expected system, user, assistant, tool or developer";
                return false;
            }
            if (jm.has("content")) {
                std::string cerr;
                if (!extract_message_content(jm.at("content"), cfg.vision, cfg.vision_probe, m, greq.images, cerr)) {
                    e.message = "messages[" + std::to_string(mi) + "]." + cerr;
                    return false;
                }
            }
            if (m.role == "assistant") {
                // Prior-turn reasoning is rendered back into the template; `reasoning` wins
                // over the deprecated `reasoning_content` spelling.
                if (jm.has("reasoning") && jm.at("reasoning").type == JsonVal::String) {
                    m.reasoning = jm.at("reasoning").str;
                } else if (jm.has("reasoning_content") && jm.at("reasoning_content").type == JsonVal::String) {
                    m.reasoning = jm.at("reasoning_content").str;
                }
                if (jm.has("tool_calls") && jm.at("tool_calls").type != JsonVal::Null) {
                    std::string tc_err;
                    if (!parse_message_tool_calls(jm.at("tool_calls"), m.tool_calls, tc_err)) {
                        e.message = "messages[" + std::to_string(mi) + "]." + tc_err;
                        return false;
                    }
                }
            } else if (m.role == "tool") {
                if (jm.has("tool_call_id") && jm.at("tool_call_id").type == JsonVal::String) {
                    m.tool_call_id = jm.at("tool_call_id").str;
                }
            }
            msgs.push_back(std::move(m));
        }
        try {
            greq.prompt_ids = tok.encode_chat(cfg.model_family, msgs, p.chat_opt);
        } catch (const std::invalid_argument& ex) {
            e.message = ex.what();
            return false;
        }
        greq.system_prefix_tokens = chat_system_prefix_tokens(tok, cfg.model_family, msgs, p.chat_opt, greq.prompt_ids);
    } else {
        if (!xe2::parse_completion_prompt(tok, jbody, allow_prompt_ids, greq.prompt_ids, e.message)) {
            return false;
        }
    }
    greq.first_image_pos = first_image_token_pos(tok, greq.images, greq.prompt_ids);
    if (greq.prompt_ids.empty() && !allow_empty_prompt) {
        e.message = "Prompt encoded to 0 tokens";
        return false;
    }
    if (count_only) return true;
    if ((int)greq.prompt_ids.size() >= cfg.max_seq) {
        e.context_overflow = true;
        e.prompt_tokens = (int)greq.prompt_ids.size();
        e.message = "Prompt length (" + std::to_string(greq.prompt_ids.size()) +
                    ") exceeds server max_seq (" + std::to_string(cfg.max_seq) + ")";
        return false;
    }

    int avail = cfg.max_seq - (int)greq.prompt_ids.size();
    int64_t max_tok64 = avail;
    if (jbody.has("max_completion_tokens") && jbody.at("max_completion_tokens").type == JsonVal::Number) {
        max_tok64 = jbody.at("max_completion_tokens").as_int(avail);
    } else if (jbody.has("max_tokens") && jbody.at("max_tokens").type == JsonVal::Number) {
        max_tok64 = jbody.at("max_tokens").as_int(avail);
    }
    if (max_tok64 < 1) {
        e.message = "max_tokens must be >= 1";
        return false;
    }
    greq.max_tokens = (max_tok64 > (int64_t)avail) ? avail : (int)max_tok64;
    if (!parse_sampling_overrides(jbody, cfg.default_sampling, greq.sampling, e.message) ||
        !xe2::parse_logprobs(jbody, is_chat, greq.sampling, e.message)) return false;
    greq.stop_strings = parse_stop_strings(jbody);
    greq.stop_on_eos = true;
    if (vocab_cache) {
        const bool starts_in_thinking = is_chat && tok.chat_prompt_opens_thinking(cfg.model_family, p.chat_opt);
        Tokenizer::ReasoningSplitter rsplit(cfg.model_family, starts_in_thinking);
        try {
            const auto format = xe2::parse_response_format(jbody);
            if (format.grammar) {
                if (p.tools_enabled || !greq.stop_strings.empty())
                    throw std::invalid_argument("structured response_format cannot be combined with tools or stop strings");
                std::call_once(vocab_cache->once, [&] {
                    vocab_cache->vocab = xe2::build_structured_vocabulary(tok);
                });
                const bool inkling = cfg.model_family == "inkling2" || cfg.model_family == "inkling2_loop";
                const int thinking_start = is_chat && inkling && p.chat_opt.enable_thinking &&
                    p.chat_opt.effort != ThinkEffort::Off ? tok.token_to_id(rsplit.start_tag()) : -1;
                greq.structured = std::make_shared<xe2::StructuredOutput>(format, tok,
                    vocab_cache->vocab, starts_in_thinking, rsplit.end_tag(), thinking_start);
            }
        } catch (const std::invalid_argument& ex) {
            e.message = ex.what();
            return false;
        }
    }
    return true;
}

// Event callbacks for one generation. A callback returning false means the client is gone.
struct GenSink {
    std::function<bool(const std::string&)> on_reasoning;
    std::function<bool(const std::string&)> on_content;
    std::function<bool(const ParsedToolCall&)> on_tool_call;
    std::function<bool()> on_wait; // polled while the request is queued or prefilling (keep-alives)
    std::function<void(const xe2::TokenLogprobInfo*, const std::string&)> on_token_logprob;
};

struct GenResult {
    GenerateStats stats;
    bool client_disconnected = false;
    bool failed = false;
    std::string error;
    std::string matched_stop; // stop string that ended generation, if any
    std::string full_reasoning;
    std::string full_content;
    std::vector<ParsedToolCall> tool_calls;
};

// Runs generation for a prepared request: token stream -> UTF-8 decode -> reasoning split ->
// stop strings (visible text only) -> tool-call parsing -> sink events.
GenResult run_generation(const HttpServerConfig& cfg, const Tokenizer& tok, const GenerateFn& generate_fn,
                         PreparedChat& p, int cfd, const GenSink& sink) {
    GenResult r;
    const bool is_chat = p.is_chat;
    const bool tools_enabled = p.tools_enabled;
    // Derived from the code that actually builds the prompt (not a hardcoded family list):
    // true only when the generation prompt leaves an open reasoning block.
    const bool starts_in_thinking = is_chat && tok.chat_prompt_opens_thinking(cfg.model_family, p.chat_opt);

    Tokenizer::StreamDecoder sdec(tok, /*skip_special=*/false);
    Tokenizer::ReasoningSplitter rsplit(cfg.model_family, starts_in_thinking);
    StopStringFilter stop_filter(p.greq.stop_strings);
    const bool gemma = (cfg.model_family == "gemma4");
    ToolCallStreamParser tool_parser(p.tool_schemas, gemma,
        gemma && tok.token_to_id("<|tool_call>") < 0 && tok.token_to_id("<|call>") >= 0);
    if (tools_enabled) {
        const std::string tc_prefill = tok.chat_tool_choice_prefill(cfg.model_family, p.chat_opt);
        if (!tc_prefill.empty()) tool_parser.push(tc_prefill);
    }

    auto emit_delta = [&](const ReasoningDelta& d) -> bool {
        if (d.reasoning.empty() && d.content.empty()) return true;
        r.full_reasoning += d.reasoning;
        r.full_content += d.content;
        if (!d.reasoning.empty() && sink.on_reasoning && !sink.on_reasoning(d.reasoning)) {
            r.client_disconnected = true;
            return false;
        }
        if (!d.content.empty() && sink.on_content && !sink.on_content(d.content)) {
            r.client_disconnected = true;
            return false;
        }
        return true;
    };

    auto emit_tool_calls = [&](const std::vector<ParsedToolCall>& calls) -> bool {
        for (const auto& tc : calls) {
            r.tool_calls.push_back(tc);
            if (sink.on_tool_call && !sink.on_tool_call(tc)) {
                r.client_disconnected = true;
                return false;
            }
        }
        return true;
    };

    auto emit_safe_content = [&](const std::string& safe) -> bool {
        if (safe.empty()) return true;
        if (!tools_enabled) {
            return emit_delta(ReasoningDelta{"", safe});
        }
        ToolParseOut out = tool_parser.push(safe);
        if (!out.content.empty() && !emit_delta(ReasoningDelta{"", out.content})) return false;
        if (!out.calls.empty() && !emit_tool_calls(out.calls)) return false;
        return true;
    };

    // P1-7: Split reasoning BEFORE stop-string filtering so stop strings only match visible content!
    auto feed_visible = [&](int32_t tid, const std::string& text) -> bool {
        if (text.empty()) return true;
        ReasoningDelta d = is_chat ? rsplit.push(tid, text) : ReasoningDelta{"", text};
        if (!d.reasoning.empty()) {
            if (!emit_delta(ReasoningDelta{d.reasoning, ""})) return false;
        }
        if (!d.content.empty()) {
            std::string safe = stop_filter.push(d.content);
            if (!safe.empty()) {
                if (!emit_safe_content(safe)) return false;
            }
        }
        return !stop_filter.stopped();
    };

    int cb_tok_count = 0;
    auto peer_disconnected = [&]() -> bool {
        struct pollfd pfd{};
        pfd.fd = cfd;
        pfd.events = POLLRDHUP | POLLHUP | POLLERR;
        if (::poll(&pfd, 1, 0) > 0 && (pfd.revents & (POLLRDHUP | POLLHUP | POLLERR))) {
            r.client_disconnected = true;
            return true;
        }
        return false;
    };
    // Backends poll this while a slot is queued or prefilling (before any token exists).
    p.greq.abort_probe = [&]() {
        if (sink.on_wait && !sink.on_wait()) {
            r.client_disconnected = true;
            return true;
        }
        return stop_requested() || peer_disconnected();
    };

    try {
        r.stats = generate_fn(p.greq, [&](int32_t tid, const xe2::TokenLogprobInfo* info) -> bool {
            if (stop_requested()) return false;
            if ((++cb_tok_count & 3) == 0) {
                if (peer_disconnected()) return false;
                if (sink.on_wait && !sink.on_wait()) { r.client_disconnected = true; return false; }
            }
            std::string raw_tok = tok.decode_token_raw(tid, /*skip_special=*/false);
            const bool keep_reason = is_reasoning_tag_token(raw_tok);
            const bool keep_tool = tools_enabled && is_tool_tag_token(raw_tok, gemma);
            if (tok.is_special_token(tid) && !keep_reason && !keep_tool) {
                return true;
            }
            if (keep_reason || keep_tool) {
                // P2-9: Flush pending UTF-8 bytes from StreamDecoder BEFORE the control tag!
                if (is_chat) {
                    std::string pre = sdec.finish();
                    if (!pre.empty() && !feed_visible(-1, pre)) return false;
                    if (!feed_visible(tid, raw_tok)) return false;
                }
                return true;
            }
            std::string piece = sdec.push(tid);
            if (sink.on_token_logprob) sink.on_token_logprob(info, raw_tok);
            return feed_visible(tid, piece);
        });
    } catch (const std::exception& ex) {
        p.greq.abort_probe = nullptr;
        r.failed = true;
        r.error = ex.what();
        return r;
    }
    p.greq.abort_probe = nullptr;

    if (stop_filter.stopped()) r.stats.finish_reason = "stop";

    if (!r.client_disconnected) {
        std::string tail = sdec.finish();
        if (!tail.empty() && !stop_filter.stopped()) {
            feed_visible(-1, tail);
        }
        if (is_chat && !stop_filter.stopped()) {
            ReasoningDelta rd = rsplit.finish();
            if (!rd.reasoning.empty()) emit_delta(ReasoningDelta{rd.reasoning, ""});
            if (!rd.content.empty()) {
                std::string safe = stop_filter.push(rd.content);
                if (!safe.empty()) emit_safe_content(safe);
            }
        }
        if (stop_filter.stopped()) r.stats.finish_reason = "stop";
        if (!stop_filter.stopped()) {
            std::string rem = stop_filter.finish();
            if (!rem.empty()) emit_safe_content(rem);
        }
        if (tools_enabled && !r.client_disconnected) {
            ToolParseOut fin = tool_parser.finish();
            if (!fin.content.empty()) emit_delta(ReasoningDelta{"", fin.content});
            if (!fin.calls.empty()) emit_tool_calls(fin.calls);
        }
    }
    if (stop_filter.stopped()) r.matched_stop = stop_filter.matched();
    if (r.stats.prompt_tokens <= 0) r.stats.prompt_tokens = (int)p.greq.prompt_ids.size();
    return r;
}

xe2::proto::UsageCounts usage_from(const GenerateStats& st) {
    xe2::proto::UsageCounts u;
    u.prompt_tokens = st.prompt_tokens;
    u.cached_tokens = std::max(0, std::min(st.cached_tokens, st.prompt_tokens));
    u.completion_tokens = st.completion_tokens;
    return u;
}

void log_warnings(const char* tag, const std::vector<std::string>& warnings) {
    std::set<std::string> seen;
    for (const auto& w : warnings) {
        if (seen.insert(w).second) std::fprintf(stderr, "[%s] warning: %s\n", tag, w.c_str());
    }
}

// ---- auth ------------------------------------------------------------------------------------

// Accepts `Authorization: Bearer <key>` or `x-api-key: <key>`.
bool request_authorized(const HttpRequest& req, const std::string& api_key) {
    return xe2::proto::is_authorized_headers(req.headers, api_key);
}

bool is_loopback_host(const std::string& host) {
    return host == "127.0.0.1" || host == "localhost" || host.rfind("127.", 0) == 0;
}

std::string build_capabilities_json(const HttpServerConfig& cfg, const Tokenizer& tok) {
    ChatTemplateOptions think_opt;
    think_opt.enable_thinking = true;
    think_opt.effort = ThinkEffort::High;
    const bool reasoning = tok.chat_prompt_opens_thinking(cfg.model_family, think_opt);
    const bool tools = family_supports_tools(cfg.model_family, tok);
    char idle[32];
    std::snprintf(idle, sizeof(idle), "%.0f", cfg.idle_exit_seconds > 0 ? cfg.idle_exit_seconds : 0.0);
    const bool is_qwen4 = (cfg.model_family == "qwen4_moe" || cfg.model_family == "qwen4_moe_text" || cfg.model_family == "qwen4");
    const std::string efforts_json = !reasoning ? "[]"
        : (is_qwen4 ? "[\"off\",\"low\",\"high\",\"xhigh\"]" : "[\"off\",\"high\"]");
    const ThinkEffort eff_def = (!reasoning || !cfg.default_thinking) ? ThinkEffort::Off : cfg.default_reasoning_effort;
    return std::string("{\"object\":\"capabilities\"") +
           ",\"protocols\":[\"chat\",\"completions\",\"messages\",\"responses\"]" +
           ",\"endpoints\":[\"/v1/chat/completions\",\"/v1/completions\",\"/v1/messages\",\"/v1/messages/count_tokens\",\"/v1/responses\",\"/v1/models\",\"/v1/capabilities\",\"/health\"]" +
           ",\"model\":" + json_escape(cfg.model_id) +
           ",\"family\":" + json_escape(cfg.model_family) +
           ",\"max_seq\":" + std::to_string(cfg.max_seq) +
           ",\"max_concurrent\":" + std::to_string(cfg.max_concurrent) +
           ",\"tools\":" + (tools ? "true" : "false") +
           ",\"reasoning\":" + (reasoning ? "true" : "false") +
           ",\"reasoning_efforts\":" + efforts_json +
           ",\"default_reasoning_effort\":" + json_escape(think_effort_name(eff_def)) +
           ",\"prefix_cache\":" + (cfg.prefix_cache ? "true" : "false") +
           ",\"vision\":" + (cfg.vision ? "true" : "false") +
           ",\"vision_vram_mib\":" + std::to_string(cfg.vision ? cfg.vision_vram_mib : 0) +
           ",\"loop_depth\":" + std::to_string(cfg.loop_depth > 1 ? cfg.loop_depth : 1) +
           ",\"loop\":" + (cfg.loop_depth > 1
               ? (std::string("{\"sha256\":") + json_escape(cfg.loop_sha256) +
                  ",\"zero_gates\":" + (cfg.loop_zero_gates ? "true" : "false") + "}")
               : std::string("null")) +
           ",\"drafter\":" + json_escape(cfg.drafter.empty() ? "none" : cfg.drafter) +
           ",\"auth\":" + (cfg.api_key.empty() ? "false" : "true") +
           ",\"idle_exit_seconds\":" + idle +
           ",\"version\":" + json_escape(cfg.version) + "}";
}

} // namespace

int run_openai_http_server(
    const HttpServerConfig& cfg,
    const Tokenizer& tok,
    GenerateFn generate_fn) {
    g_stop_server.store(0, std::memory_order_relaxed);
    ::signal(SIGPIPE, SIG_IGN);
    ::signal(SIGINT, handle_signal);
    ::signal(SIGTERM, handle_signal);

    int srv_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv_fd < 0) {
        std::cerr << "[http] socket() failed\n";
        return 1;
    }
    int opt = 1;
    ::setsockopt(srv_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)cfg.port);
    std::string bind_host = (cfg.host == "localhost") ? "127.0.0.1" : cfg.host;
    if (::inet_pton(AF_INET, bind_host.c_str(), &addr.sin_addr) != 1) {
        addrinfo hints{}, *res = nullptr;
        hints.ai_family = AF_INET;
        hints.ai_socktype = SOCK_STREAM;
        if (::getaddrinfo(bind_host.c_str(), nullptr, &hints, &res) == 0 && res) {
            addr.sin_addr = reinterpret_cast<sockaddr_in*>(res->ai_addr)->sin_addr;
            ::freeaddrinfo(res);
        } else {
            if (res) ::freeaddrinfo(res);
            std::cerr << "[http] Invalid bind host IPv4 address: " << cfg.host << "\n";
            ::close(srv_fd);
            return 1;
        }
    }
    if (::bind(srv_fd, (sockaddr*)&addr, sizeof(addr)) < 0) {
        std::cerr << "[http] bind(" << cfg.host << ":" << cfg.port << ") failed: " << std::strerror(errno) << "\n";
        ::close(srv_fd);
        return 1;
    }
    if (::listen(srv_fd, 64) < 0) {
        std::cerr << "[http] listen() failed\n";
        ::close(srv_fd);
        return 1;
    }

    std::cout << "[http] Listening on http://" << cfg.host << ":" << cfg.port
              << " | model=" << cfg.model_id
              << " | family=" << cfg.model_family
              << " | max_seq=" << cfg.max_seq
              << " | max_concurrent=" << cfg.max_concurrent
              << " | auth=" << (cfg.api_key.empty() ? "none" : "api-key") << "\n"
              << "[http] Endpoints: GET /health, GET /metrics, GET /v1/models, GET /v1/capabilities, "
                 "POST /tokenize, POST /detokenize, POST /v1/chat/completions, POST /v1/completions, "
                 "POST /v1/messages, POST /v1/messages/count_tokens, POST /v1/responses\n"
              << std::flush;
    if (!cfg.api_key.empty()) {
        std::cout << "[http] API key required on all routes except /health (Authorization: Bearer <key> or x-api-key)\n" << std::flush;
    } else if (!is_loopback_host(cfg.host)) {
        std::cerr << "[WARNING] --host " << cfg.host << " without --api-key: anyone who can reach port "
                  << cfg.port << " can use this server. Set --api-key <key>, XE_API_KEY, or XE_SERVE_API_KEY.\n";
    }
    if (cfg.idle_exit_seconds > 0) {
        std::cout << "[http] Idle exit after " << (long long)cfg.idle_exit_seconds << " s without requests\n" << std::flush;
    }

    StructuredVocabCache structured_vocab_cache;
    auto metrics = std::make_shared<xe2::HttpMetricsRegistry>(cfg.prefix_cache_bytes);
    xe2::GpuRequestGate gpu_gate;
    std::mutex conn_mu;
    int active_conns = 0;
    // Last time a non-health request finished (guarded by conn_mu); drives --idle-exit.
    auto last_activity = std::chrono::steady_clock::now();

    auto handle_request = [&](int cfd, const HttpRequest& req, bool keep_alive, bool& reused) {
        struct ActivityGuard {
            std::mutex& mu;
            int& count;
            std::chrono::steady_clock::time_point& last_activity;
            bool touch = true; // false for health probes: they must not keep an idle server alive
            ActivityGuard(std::mutex& m, int& c, std::chrono::steady_clock::time_point& t)
                : mu(m), count(c), last_activity(t) {
                std::lock_guard<std::mutex> lk(mu);
                ++count;
            }
            ~ActivityGuard() {
                std::lock_guard<std::mutex> lk(mu);
                if (touch) last_activity = std::chrono::steady_clock::now();
                --count;
            }
        } guard{conn_mu, active_conns, last_activity};

        bool sse_started = false;
        const auto send_server_error = [&](const std::string& message) {
            if (sse_started) {
                send_str(cfd, "data: {\"error\":{\"message\":" + json_escape(message) +
                              ",\"type\":\"server_error\"}}\n\ndata: [DONE]\n\n");
            } else {
                send_http_error(cfd, 500, "Internal Server Error", message, cfg.cors_origin, "server_error");
            }
        };
        try {
            if (req.method == "OPTIONS") {
                std::string resp =
                    "HTTP/1.1 204 No Content\r\n" +
                    build_cors_headers(cfg.cors_origin) +
                    "Connection: close\r\n\r\n";
                send_str(cfd, resp);
                return;
            }

            const bool is_health = (req.path == "/health" || req.path == "/v1/health");
            if (is_health) guard.touch = false;
            if (req.method == "GET" && is_health) {
                char vbuf[32];
                std::snprintf(vbuf, sizeof(vbuf), "%.2f", cfg.vram_gib);
                std::string body = "{\"status\":\"ok\",\"model\":" + json_escape(cfg.model_id) +
                                   ",\"architecture\":" + json_escape(cfg.model_family) +
                                   ",\"device\":" + json_escape(cfg.device_name) +
                                   ",\"vram_gib\":" + std::string(vbuf) +
                                   ",\"max_seq\":" + std::to_string(cfg.max_seq) +
                                   ",\"loop_depth\":" + std::to_string(cfg.loop_depth > 1 ? cfg.loop_depth : 1) +
                                   ",\"version\":" + json_escape(cfg.version) + "}";
                reused = send_http_json(cfd, 200, "OK", body, cfg.cors_origin, keep_alive) && keep_alive;
                return;
            }

            // Everything below is gated by --api-key when one is set: the health probe above stays
            // open for container healthchecks, CORS preflight never carries credentials. Unknown
            // paths are refused here too, so an unauthenticated caller cannot enumerate routes.
            if (!cfg.api_key.empty() && !request_authorized(req, cfg.api_key)) {
                if (req.path.rfind("/v1/messages", 0) == 0) {
                    send_anthropic_error(cfd, 401, "invalid x-api-key", cfg.cors_origin);
                } else {
                    send_http_unauthorized(cfd, cfg.cors_origin);
                }
                return;
            }

            if (req.method == "GET" && (req.path == "/v1/models" || req.path == "/v1/models/" + cfg.model_id)) {
                long long created = (long long)std::time(nullptr);
                std::string item = "{\"id\":" + json_escape(cfg.model_id) +
                                   ",\"object\":\"model\",\"created\":" + std::to_string(created) +
                                   ",\"owned_by\":\"xe-serve\",\"type\":\"model\",\"display_name\":" + json_escape(cfg.model_id) +
                                   ",\"max_model_len\":" + std::to_string(cfg.max_seq) + "}";
                std::string body = (req.path == "/v1/models")
                    ? ("{\"object\":\"list\",\"data\":[" + item + "],\"has_more\":false}")
                    : item;
                reused = send_http_json(cfd, 200, "OK", body, cfg.cors_origin, keep_alive) && keep_alive;
                return;
            }

            if (req.method == "GET" && req.path == "/v1/capabilities") {
                reused = send_http_json(cfd, 200, "OK", build_capabilities_json(cfg, tok), cfg.cors_origin, keep_alive) && keep_alive;
                return;
            }

            if (req.method == "GET" && req.path == "/metrics") {
                reused = send_http_body(cfd, 200, "OK", metrics->prometheus(), cfg.cors_origin,
                                        "text/plain; version=0.0.4; charset=utf-8", keep_alive) && keep_alive;
                return;
            }

            const bool tokenize = req.path == "/tokenize" || req.path == "/v1/tokenize";
            const bool detokenize = req.path == "/detokenize" || req.path == "/v1/detokenize";
            if (req.method == "POST" && (tokenize || detokenize || req.path == "/v1/chat/completions" ||
                                         req.path == "/v1/completions")) {
                JsonVal jbody;
                try {
                    if (!JsonParser::try_parse_strict(req.body, jbody) || jbody.type != JsonVal::Object)
                        throw std::runtime_error("Body must be a JSON object");
                } catch (const std::exception& e) {
                    send_http_error(cfd, 400, "Bad Request", std::string("Invalid JSON: ") + e.what(), cfg.cors_origin);
                    return;
                }

                if (detokenize) {
                    std::string response, error;
                    if (xe2::make_detokenize_response(tok, jbody, response, error))
                        reused = send_http_json(cfd, 200, "OK", response, cfg.cors_origin, keep_alive) && keep_alive;
                    else send_http_error(cfd, 400, "Bad Request", error, cfg.cors_origin);
                    return;
                }
                const bool is_chat = (req.path == "/v1/chat/completions") || (tokenize && jbody.has("messages"));

                PreparedChat prep;
                PrepError perr;
                if (!prepare_openai_request(cfg, tok, jbody, is_chat, /*count_only=*/tokenize, prep, perr,
                                            tokenize ? nullptr : &structured_vocab_cache,
                                            /*allow_prompt_ids=*/!tokenize, /*allow_empty_prompt=*/tokenize)) {
                    send_http_error(cfd, 400, "Bad Request", perr.message, cfg.cors_origin);
                    return;
                }
                if (tokenize) {
                    reused = send_http_json(cfd, 200, "OK", xe2::tokenize_result(prep.greq.prompt_ids, cfg.max_seq), cfg.cors_origin, keep_alive) && keep_alive;
                    return;
                }
                const bool stream = prep.stream;

                std::string req_id = make_request_id(is_chat ? "chatcmpl" : "cmpl");
                long long created = (long long)std::time(nullptr);

                auto metric_request = std::make_shared<xe2::HttpMetricsRegistry::Request>(metrics);
                prep.greq.on_start = [metric_request] { metric_request->start(); };
                const auto heartbeat_interval = stream ? cfg.sse_keep_alive_interval : std::chrono::milliseconds(0);
                std::optional<xe2::GpuRequestGate::Lease> lease;
                if (heartbeat_interval.count() == 0) {
                    lease.emplace(gpu_gate, cfg.max_concurrent <= 1, cfd, stop_requested);
                    if (!lease->allowed) return;
                    if (cfg.max_concurrent <= 1) prep.greq.on_start();
                }

                if (stream) {
                    if (!send_sse_headers(cfd, cfg.cors_origin)) return;
                    sse_started = true;
                }

                if (stream && is_chat) {
                    std::string init_chunk =
                        "data: {\"id\":" + json_escape(req_id) +
                        ",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created) +
                        ",\"model\":" + json_escape(cfg.model_id) +
                        ",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}\n\n";
                    if (!send_str(cfd, init_chunk)) return;
                }

                xe2::HttpSseHeartbeat heartbeat(cfd, heartbeat_interval);
                if (!lease) {
                    // Send the streaming headers before waiting for a model slot so
                    // the idle timer can cover both that wait and model prefill.
                    lease.emplace(gpu_gate, cfg.max_concurrent <= 1, cfd, stop_requested);
                    if (!lease->allowed) return;
                    if (cfg.max_concurrent <= 1) prep.greq.on_start();
                }
                const auto send_sse_frame = [&](const std::string& frame) {
                    return heartbeat.write([&] { return send_str(cfd, frame); });
                };

                xe2::HttpLogprobReports token_reports;
                auto chat_chunk = [&](const std::string& delta_obj) -> bool {
                    const auto logprobs_field = token_reports.deliver(tok, true, true);
                    return send_sse_frame("data: {\"id\":" + json_escape(req_id) +
                                          ",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created) +
                                          ",\"model\":" + json_escape(cfg.model_id) +
                                          ",\"choices\":[{\"index\":0,\"delta\":" + delta_obj + ",\"finish_reason\":null" + logprobs_field + "}]}\n\n");
                };
                auto text_chunk = [&](const std::string& txt) -> bool {
                    const auto logprobs_field = token_reports.deliver(tok, false, true);
                    return send_sse_frame("data: {\"id\":" + json_escape(req_id) +
                                          ",\"object\":\"text_completion\",\"created\":" + std::to_string(created) +
                                          ",\"model\":" + json_escape(cfg.model_id) +
                                          ",\"choices\":[{\"index\":0,\"text\":" + json_escape(txt) + ",\"finish_reason\":null" + logprobs_field + "}]}\n\n");
                };
                GenSink sink;
                sink.on_token_logprob = [&](const xe2::TokenLogprobInfo* info, const std::string& raw_tok) {
                    token_reports.record(info, raw_tok);
                };
                if (stream) {
                    sink.on_reasoning = [&](const std::string& st) -> bool {
                        return is_chat ? chat_chunk("{\"reasoning_content\":" + json_escape(st) + "}") : text_chunk(st);
                    };
                    sink.on_content = [&](const std::string& st) -> bool {
                        return is_chat ? chat_chunk("{\"content\":" + json_escape(st) + "}") : text_chunk(st);
                    };
                    sink.on_tool_call = [&](const ParsedToolCall& tc) -> bool {
                        return chat_chunk("{\"tool_calls\":[" + format_tool_call_json(tc, /*include_index=*/true) + "]}");
                    };
                } else {
                    sink.on_reasoning = [&](const std::string&) -> bool {
                        token_reports.deliver(tok, is_chat, false);
                        return true;
                    };
                    sink.on_content = [&](const std::string&) -> bool {
                        token_reports.deliver(tok, is_chat, false);
                        return true;
                    };
                    sink.on_tool_call = [&](const ParsedToolCall&) -> bool {
                        token_reports.deliver(tok, is_chat, false);
                        return true;
                    };
                }

                GenResult gen = run_generation(cfg, tok, generate_fn, prep, cfd, sink);
                heartbeat.stop();
                if (gen.failed) {
                    send_server_error(gen.error);
                    return;
                }
                metrics->record(gen.stats);
                prep.greq.on_start = {};
                metric_request.reset();
                GenerateStats& stats = gen.stats;
                const bool client_disconnected = gen.client_disconnected;
                const std::string& full_reasoning = gen.full_reasoning;
                const std::string& full_content = gen.full_content;
                const std::vector<ParsedToolCall>& all_tool_calls = gen.tool_calls;

                if (is_chat && !all_tool_calls.empty() && stats.finish_reason == "stop") {
                    stats.finish_reason = "tool_calls";
                }

                if (stream) {
                    if (!client_disconnected && !xe2::peer_disconnected(cfd)) {
                        std::string fin_chunk;
                        if (is_chat) {
                            fin_chunk = "data: {\"id\":" + json_escape(req_id) +
                                        ",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created) +
                                        ",\"model\":" + json_escape(cfg.model_id) +
                                        ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":" + json_escape(stats.finish_reason) + "}]}\n\n";
                        } else {
                            fin_chunk = "data: {\"id\":" + json_escape(req_id) +
                                        ",\"object\":\"text_completion\",\"created\":" + std::to_string(created) +
                                        ",\"model\":" + json_escape(cfg.model_id) +
                                        ",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":" + json_escape(stats.finish_reason) + "}]}\n\n";
                        }
                        send_str(cfd, fin_chunk);
                        if (prep.include_usage) {
                            std::string uch =
                                "data: {\"id\":" + json_escape(req_id) +
                                ",\"object\":" + json_escape(is_chat ? "chat.completion.chunk" : "text_completion") +
                                ",\"created\":" + std::to_string(created) +
                                ",\"model\":" + json_escape(cfg.model_id) +
                                ",\"choices\":[],\"usage\":{\"prompt_tokens\":" + std::to_string(stats.prompt_tokens) +
                                ",\"completion_tokens\":" + std::to_string(stats.completion_tokens) +
                                ",\"total_tokens\":" + std::to_string(stats.prompt_tokens + stats.completion_tokens) +
                                ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(stats.cached_tokens) +
                                "}},\"timings\":" + build_timings_json(stats) + "}\n\n";
                            send_str(cfd, uch);
                        }
                        send_str(cfd, "data: [DONE]\n\n");
                    }
                } else {
                    const std::string logprobs_field = prep.greq.sampling.reports_logprobs()
                        ? token_reports.response_field(tok, is_chat) : "";
                    std::string body;
                    if (is_chat) {
                        std::string content_json = (!all_tool_calls.empty() && full_content.empty())
                                                       ? "null"
                                                       : json_escape(full_content);
                        std::string msg = "{\"role\":\"assistant\",\"content\":" + content_json;
                        if (!all_tool_calls.empty()) {
                            msg += ",\"tool_calls\":[";
                            for (size_t i = 0; i < all_tool_calls.size(); ++i) {
                                if (i) msg += ",";
                                msg += format_tool_call_json(all_tool_calls[i], /*include_index=*/false);
                            }
                            msg += "]";
                        }
                        if (!full_reasoning.empty()) {
                            msg += ",\"reasoning_content\":" + json_escape(full_reasoning);
                        }
                        msg += "}";
                        body = "{\"id\":" + json_escape(req_id) +
                               ",\"object\":\"chat.completion\",\"created\":" + std::to_string(created) +
                               ",\"model\":" + json_escape(cfg.model_id) +
                               ",\"choices\":[{\"index\":0,\"message\":" + msg +
                               ",\"finish_reason\":" + json_escape(stats.finish_reason) + logprobs_field + "}]," +
                               "\"usage\":{\"prompt_tokens\":" + std::to_string(stats.prompt_tokens) +
                               ",\"completion_tokens\":" + std::to_string(stats.completion_tokens) +
                               ",\"total_tokens\":" + std::to_string(stats.prompt_tokens + stats.completion_tokens) +
                               ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(stats.cached_tokens) + "}}," +
                               "\"timings\":" + build_timings_json(stats) + "}";
                    } else {
                        body = "{\"id\":" + json_escape(req_id) +
                               ",\"object\":\"text_completion\",\"created\":" + std::to_string(created) +
                               ",\"model\":" + json_escape(cfg.model_id) +
                               ",\"choices\":[{\"index\":0,\"text\":" + json_escape(full_content) +
                               ",\"finish_reason\":" + json_escape(stats.finish_reason) + logprobs_field + "}]," +
                               "\"usage\":{\"prompt_tokens\":" + std::to_string(stats.prompt_tokens) +
                               ",\"completion_tokens\":" + std::to_string(stats.completion_tokens) +
                               ",\"total_tokens\":" + std::to_string(stats.prompt_tokens + stats.completion_tokens) +
                               ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(stats.cached_tokens) + "}}," +
                               "\"timings\":" + build_timings_json(stats) + "}";
                    }
                    reused = send_http_json(cfd, 200, "OK", body, cfg.cors_origin, keep_alive) && keep_alive;
                }
                return;
            }

            if (req.method == "POST" && (req.path == "/v1/messages" || req.path == "/v1/messages/count_tokens")) {
                const bool count_only = (req.path == "/v1/messages/count_tokens");
                JsonVal jbody;
                try {
                    jbody = JsonParser::parse(req.body);
                    if (jbody.type != JsonVal::Object) throw std::runtime_error("Body must be a JSON object");
                } catch (const std::exception& e) {
                    send_anthropic_error(cfd, 400, std::string("Invalid JSON: ") + e.what(), cfg.cors_origin);
                    return;
                }
                JsonVal chat_body;
                std::string terr;
                std::vector<std::string> warnings;
                if (!xe2::anthropic::translate_request(jbody, chat_body, terr, warnings, /*require_max_tokens=*/!count_only, cfg.vision)) {
                    send_anthropic_error(cfd, 400, terr, cfg.cors_origin);
                    return;
                }
                if (!count_only) log_warnings("messages", warnings);
                PreparedChat prep;
                PrepError perr;
                if (!prepare_openai_request(cfg, tok, chat_body, /*is_chat=*/true, count_only, prep, perr)) {
                    send_anthropic_error(cfd, 400,
                        perr.context_overflow ? xe2::anthropic::prompt_too_long_message(perr.prompt_tokens, cfg.max_seq - 1)
                                              : perr.message,
                        cfg.cors_origin);
                    return;
                }
                if (count_only) {
                    reused = send_http_json(cfd, 200, "OK", "{\"input_tokens\":" + std::to_string(prep.greq.prompt_ids.size()) + "}",
                                            cfg.cors_origin, keep_alive) && keep_alive;
                    return;
                }
                const bool stream = prep.stream;
                xe2::anthropic::MessageAssembler asm_msg(xe2::proto::make_id("msg_"), cfg.model_id);

                auto metric_request = std::make_shared<xe2::HttpMetricsRegistry::Request>(metrics);
                prep.greq.on_start = [metric_request] { metric_request->start(); };
                const auto heartbeat_interval = stream ? cfg.sse_keep_alive_interval : std::chrono::milliseconds(0);
                std::optional<xe2::GpuRequestGate::Lease> lease;
                if (heartbeat_interval.count() == 0) {
                    lease.emplace(gpu_gate, cfg.max_concurrent <= 1, cfd, stop_requested);
                    if (!lease->allowed) return;
                    if (cfg.max_concurrent <= 1) prep.greq.on_start();
                }

                if (stream) {
                    if (!send_sse_headers(cfd, cfg.cors_origin)) return;
                    sse_started = true;
                    if (!send_str(cfd, asm_msg.start((int)prep.greq.prompt_ids.size()))) return;
                }
                xe2::HttpSseHeartbeat heartbeat(cfd, heartbeat_interval,
                                                xe2::anthropic::MessageAssembler::ping_event());
                if (!lease) {
                    lease.emplace(gpu_gate, cfg.max_concurrent <= 1, cfd, stop_requested);
                    if (!lease->allowed) return;
                    if (cfg.max_concurrent <= 1) prep.greq.on_start();
                }
                auto send_ev = [&](const std::string& ev) -> bool {
                    if (!stream || ev.empty()) return true;
                    return heartbeat.write([&] { return send_str(cfd, ev); });
                };
                GenSink sink;
                sink.on_reasoning = [&](const std::string& st) { return send_ev(asm_msg.thinking(st)); };
                sink.on_content = [&](const std::string& st) { return send_ev(asm_msg.text(st)); };
                sink.on_tool_call = [&](const ParsedToolCall& tc) {
                    return send_ev(asm_msg.tool_use(xe2::proto::ToolCallOut{tc.id, tc.name, tc.arguments_json}));
                };

                GenResult gen = run_generation(cfg, tok, generate_fn, prep, cfd, sink);
                heartbeat.stop();
                if (gen.failed) {
                    if (stream) send_str(cfd, xe2::anthropic::MessageAssembler::error_event("api_error", gen.error));
                    else send_anthropic_error(cfd, 500, gen.error, cfg.cors_origin);
                    return;
                }
                metrics->record(gen.stats);
                prep.greq.on_start = {};
                metric_request.reset();
                if (gen.client_disconnected) return;
                const xe2::proto::UsageCounts usage = usage_from(gen.stats);
                const std::string stop_reason = xe2::anthropic::stop_reason_for(
                    gen.stats.finish_reason, asm_msg.tool_call_count() > 0, !gen.matched_stop.empty());
                const std::string stop_seq = (stop_reason == "stop_sequence") ? gen.matched_stop : std::string();
                if (stream) {
                    send_str(cfd, asm_msg.finish(stop_reason, stop_seq, usage));
                } else {
                    reused = send_http_json(cfd, 200, "OK", asm_msg.message_json(stop_reason, stop_seq, usage),
                                            cfg.cors_origin, keep_alive) && keep_alive;
                }
                return;
            }

            if (req.method == "POST" && req.path == "/v1/responses") {
                JsonVal jbody;
                try {
                    jbody = JsonParser::parse(req.body);
                    if (jbody.type != JsonVal::Object) throw std::runtime_error("Body must be a JSON object");
                } catch (const std::exception& e) {
                    send_openai_error(cfd, 400, std::string("Invalid JSON: ") + e.what(), "invalid_request_error", "", cfg.cors_origin);
                    return;
                }
                JsonVal chat_body;
                std::string terr;
                std::vector<std::string> warnings;
                std::set<std::string> custom_tools;
                if (!xe2::responses::translate_request(jbody, chat_body, terr, warnings, custom_tools, cfg.vision)) {
                    send_openai_error(cfd, 400, terr, "invalid_request_error", "", cfg.cors_origin);
                    return;
                }
                log_warnings("responses", warnings);
                PreparedChat prep;
                PrepError perr;
                if (!prepare_openai_request(cfg, tok, chat_body, /*is_chat=*/true, /*count_only=*/false, prep, perr, &structured_vocab_cache)) {
                    if (perr.context_overflow) {
                        send_openai_error(cfd, 400, xe2::responses::context_exceeded_message(perr.prompt_tokens, cfg.max_seq - 1),
                                          "invalid_request_error", "context_length_exceeded", cfg.cors_origin);
                    } else {
                        send_openai_error(cfd, 400, perr.message, "invalid_request_error", "", cfg.cors_origin);
                    }
                    return;
                }
                const bool stream = prep.stream;
                xe2::responses::ResponseAssembler asm_resp(xe2::proto::make_id("resp_"), cfg.model_id,
                                                           (long long)std::time(nullptr), custom_tools);

                auto metric_request = std::make_shared<xe2::HttpMetricsRegistry::Request>(metrics);
                prep.greq.on_start = [metric_request] { metric_request->start(); };
                const auto heartbeat_interval = stream ? cfg.sse_keep_alive_interval : std::chrono::milliseconds(0);
                std::optional<xe2::GpuRequestGate::Lease> lease;
                if (heartbeat_interval.count() == 0) {
                    lease.emplace(gpu_gate, cfg.max_concurrent <= 1, cfd, stop_requested);
                    if (!lease->allowed) return;
                    if (cfg.max_concurrent <= 1) prep.greq.on_start();
                }

                if (stream) {
                    if (!send_sse_headers(cfd, cfg.cors_origin)) return;
                    sse_started = true;
                    if (!send_str(cfd, asm_resp.begin())) return;
                }
                xe2::HttpSseHeartbeat heartbeat(cfd, heartbeat_interval);
                if (!lease) {
                    lease.emplace(gpu_gate, cfg.max_concurrent <= 1, cfd, stop_requested);
                    if (!lease->allowed) return;
                    if (cfg.max_concurrent <= 1) prep.greq.on_start();
                }
                auto send_ev = [&](const std::string& ev) -> bool {
                    if (!stream || ev.empty()) return true;
                    return heartbeat.write([&] { return send_str(cfd, ev); });
                };
                GenSink sink;
                sink.on_reasoning = [&](const std::string& st) { return send_ev(asm_resp.reasoning(st)); };
                sink.on_content = [&](const std::string& st) { return send_ev(asm_resp.text(st)); };
                sink.on_tool_call = [&](const ParsedToolCall& tc) {
                    return send_ev(asm_resp.tool_call(xe2::proto::ToolCallOut{tc.id, tc.name, tc.arguments_json}));
                };

                GenResult gen = run_generation(cfg, tok, generate_fn, prep, cfd, sink);
                heartbeat.stop();
                if (gen.failed) {
                    if (stream) send_str(cfd, asm_resp.failed(gen.error));
                    else send_openai_error(cfd, 500, gen.error, "server_error", "", cfg.cors_origin);
                    return;
                }
                metrics->record(gen.stats);
                prep.greq.on_start = {};
                metric_request.reset();
                if (gen.client_disconnected) return;
                xe2::proto::UsageCounts usage = usage_from(gen.stats);
                if (!gen.full_reasoning.empty()) {
                    usage.reasoning_tokens = std::min(usage.completion_tokens,
                        (int)tok.encode(gen.full_reasoning, /*add_bos=*/false, /*allow_special=*/false).size());
                }
                const bool truncated = (gen.stats.finish_reason == "length");
                if (stream) {
                    send_str(cfd, asm_resp.finish(usage, truncated));
                } else {
                    reused = send_http_json(cfd, 200, "OK",
                                            asm_resp.response_json(truncated ? "incomplete" : "completed", &usage, truncated),
                                            cfg.cors_origin, keep_alive) && keep_alive;
                }
                return;
            }

            send_http_error(cfd, 404, "Not Found", "Unknown endpoint: " + req.method + " " + req.path, cfg.cors_origin);
        } catch (const std::exception& e) {
            try { send_server_error(e.what()); } catch (...) {}
        } catch (...) {
            try { send_server_error("Unhandled internal error"); } catch (...) {}
        }
    };

    auto handle_client = [&](int cfd) {
        xe2::run_http_connection(cfd, stop_requested,
            [&](int fd, HttpRequest& req, std::string& ra) { return read_http_request(fd, req, ra, cfg.max_body_bytes); },
            handle_request, [&](int rc) {
            if (rc == 413) send_http_error(cfd, 413, "Payload Too Large", "Request exceeds size limit", cfg.cors_origin);
            else if (rc == 408) send_http_error(cfd, 408, "Request Timeout", "Timed out while reading the request", cfg.cors_origin);
            else send_http_error(cfd, 400, "Bad Request", "Malformed HTTP request", cfg.cors_origin);
        });
    };

    const size_t workers = (size_t)std::max(8, cfg.max_concurrent * 4);
    std::unique_ptr<xe2::HttpWorkerPool> pool;
    try {
        pool = std::make_unique<xe2::HttpWorkerPool>(workers, workers, handle_client);
    } catch (const std::exception& e) {
        ::close(srv_fd);
        std::cerr << "[http] Cannot start worker pool: " << e.what() << '\n';
        return 1;
    }

    while (!stop_requested()) {
        if (cfg.idle_exit_seconds > 0) {
            std::lock_guard<std::mutex> lk(conn_mu);
            const double idle_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - last_activity).count();
            if (active_conns == 0 && idle_s >= cfg.idle_exit_seconds) {
                std::cout << "[http] No requests for " << (long long)idle_s << " s: exiting (--idle-exit)\n" << std::flush;
                break;
            }
        }
        pollfd pfd{srv_fd, POLLIN, 0};
        int pr = ::poll(&pfd, 1, 200);
        if (pr <= 0) continue;
        sockaddr_in caddr{};
        socklen_t clen = sizeof(caddr);
        int cfd = ::accept(srv_fd, (sockaddr*)&caddr, &clen);
        if (cfd < 0) continue;
        if (stop_requested()) {
            ::close(cfd);
            continue;
        }

        if (!pool->enqueue(cfd)) {
            timeval write_timeout{0, 200000};
            ::setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &write_timeout, sizeof(write_timeout));
            send_http_error(cfd, 429, "Too Many Requests", "Server concurrency limit reached",
                            cfg.cors_origin, "rate_limit_error");
            ::close(cfd);
        }
    }

    ::close(srv_fd);
    pool->stop();
    std::cout << "\n[http] Shutdown complete.\n" << std::flush;
    return 0;
}
