#pragma once
#include <level_zero/ze_api.h>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace xe2 {

inline void ze_check(ze_result_t r, const char* what) {
    if (r != ZE_RESULT_SUCCESS) {
        char buf[256];
        std::snprintf(buf, sizeof(buf), "Level Zero error 0x%x in %s", (unsigned)r, what);
        throw std::runtime_error(buf);
    }
}

class L0Runtime {
public:
    ze_driver_handle_t driver_ = nullptr;
    ze_device_handle_t device_ = nullptr;
    ze_context_handle_t context_ = nullptr;
    bool owns_context_ = true;
    uint32_t compute_ord_ = 0;
    ze_command_queue_handle_t queue_ = nullptr;
    ze_command_list_handle_t cmdlist_ = nullptr;
    ze_command_list_handle_t active_cl_ = nullptr;
    std::vector<ze_command_list_handle_t> recorded_cls_;
    std::string device_name_;
    uint32_t device_id_ = 0;
    uint32_t ip_version_ = 0;
    std::string arch_tag_; // "bmg_g21" (B50/B60/B580), "bmg_g31" (B65/B70), or "" (SPIR-V JIT)
    bool force_spirv_ = false;
    mutable bool spirv_notified_ = false;
    uint64_t total_vram_bytes_ = 0;
    uint64_t max_alloc_bytes_ = 0;
    uint64_t alloc_device_bytes_ = 0;

    // Compression policy for device buffers that a peer GPU writes (TP all-reduce / all-gather targets).
    // Compute-runtime 26.35+ on kernel 7.2.7+ may compress Xe2 device memory; residency made with
    // zeContextMakeMemoryResident never decompresses, so peer stores can read back wrong.
    // XE_UNCOMPRESSED=peer (default) hints UNCOMPRESSED on peer-written buffers, all = every device
    // buffer, none = driver default.
    enum class UncompressedPolicy { Peer, All, None };
    UncompressedPolicy uncompressed_policy_ = UncompressedPolicy::Peer;
    bool has_compression_hints_ext_ = false;

    std::vector<ze_module_handle_t> modules_;
    std::unordered_map<std::string, ze_kernel_handle_t> kernels_;
    std::unordered_map<ze_kernel_handle_t, std::string> kernel_names_;
    std::vector<void*> device_allocs_;
    std::vector<void*> host_allocs_;
    std::unordered_map<void*, size_t> device_alloc_sizes_; // base ptr -> requested bytes (for free_device accounting)

    // Zero-skew GPU kernel timestamp profiler (enabled via XE_SERVE_TS_PROFILE=1)
    bool ts_enabled_ = false;
    bool ts_recording_ = false;
    double ts_ns_per_tick_ = 0.0;
    uint64_t ts_mask_ = UINT64_MAX;
    ze_event_pool_handle_t ts_pool_ = nullptr;
    std::vector<ze_event_handle_t> ts_events_;
    std::vector<std::string> ts_launch_names_;
    size_t ts_cursor_ = 0;

    void ts_init(size_t max_events = 4096);
    void ts_begin();
    void ts_dump(const char* tag, double wall_ms);

    static void list_devices();
    static int device_count();
    static bool can_access_peer(const L0Runtime& a, const L0Runtime& b);
    explicit L0Runtime(int device_idx = 0, ze_context_handle_t shared_ctx = nullptr);
    ~L0Runtime();

    L0Runtime(const L0Runtime&) = delete;
    L0Runtime& operator=(const L0Runtime&) = delete;

    ze_module_handle_t load_zebin(const std::string& path);
    ze_module_handle_t load_spirv(const std::string& path, const std::string& build_flags);
    ze_module_handle_t load_module(const std::string& kernel_dir, const std::string& stem,
                                   const std::string& jit_build_flags = "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
    void check_vram_budget(size_t extra_bytes, const char* what) const;
    ze_kernel_handle_t get_kernel(ze_module_handle_t mod, const std::string& name);

    void* alloc_device(size_t bytes, size_t align = 64);
    void* alloc_device_peer(size_t bytes, size_t align = 64); // peer-written: UNCOMPRESSED unless XE_UNCOMPRESSED=none
    void* alloc_host(size_t bytes, size_t align = 64);
    // Frees a pointer returned by alloc_device/alloc_host (ADR-008: prefix-cache eviction
    // returns snapshot blocks to the driver). Bookkeeping counters are updated.
    void free_device(void* ptr);
    void free_host(void* ptr);

    void h2d(void* dst_dev, const void* src_host, size_t bytes);
    void d2h(void* dst_host, const void* src_dev, size_t bytes);
    void d2d(void* dst_dev, const void* src_dev, size_t bytes);
    void memset_zero(void* dst_dev, size_t bytes);
    void barrier();
    void sync();
    ze_command_list_handle_t begin_record();
    ze_command_list_handle_t begin_record_ooo();
    void end_record(ze_command_list_handle_t cl);
    void execute_recorded(ze_command_list_handle_t cl);
    void submit_recorded(ze_command_list_handle_t cl);
    void sync_queue();
    void destroy_recorded(ze_command_list_handle_t cl);

    // Replay-queue bookkeeping. submit_seq_ counts submit_recorded() calls and synced_seq_ is the count the
    // last sync_queue() covered. A caller that leaves its last submission in flight on purpose (XE_ASYNC_COMMIT)
    // marks it deferred and keeps the returned number; before it rewrites a pinned host buffer that submission
    // reads, it calls wait_submission() with that number. While deferred work is pending, every append to the
    // immediate list first drains the replay queue: the two queues are not ordered against each other.
    uint64_t submit_seq_ = 0;
    uint64_t synced_seq_ = 0;
    uint64_t deferred_seq_ = 0;
    uint64_t records_ = 0; // begin_record*() calls: a step that recorded a graph is not a clean timing sample
    uint64_t defer_last_submission() { deferred_seq_ = submit_seq_; return submit_seq_; }
    void wait_submission(uint64_t seq) { if (seq > synced_seq_) sync_queue(); }
    void drain_deferred() { wait_submission(deferred_seq_); }

    template <typename T>
    static void set_one_arg(ze_kernel_handle_t k, uint32_t idx, const T& v) {
        if constexpr (std::is_pointer_v<T>) {
            const void* p = static_cast<const void*>(v);
            ze_check(zeKernelSetArgumentValue(k, idx, sizeof(void*), &p), "zeKernelSetArgumentValue(ptr)");
        } else {
            ze_check(zeKernelSetArgumentValue(k, idx, sizeof(T), &v), "zeKernelSetArgumentValue(scalar)");
        }
    }

    template <typename... Args>
    void launch(ze_kernel_handle_t k,
                uint32_t gx, uint32_t gy, uint32_t gz,
                uint32_t lx, uint32_t ly, uint32_t lz,
                const Args&... args) {
        drain_before_imm_append();
        ze_check(zeKernelSetGroupSize(k, lx, ly, lz), "zeKernelSetGroupSize");
        uint32_t idx = 0;
        (set_one_arg(k, idx++, args), ...);
        ze_group_count_t gc{gx, gy, gz};
        ze_event_handle_t sig_ev = nullptr;
        if (ts_recording_ && ts_cursor_ < ts_events_.size()) {
            sig_ev = ts_events_[ts_cursor_++];
            auto it = kernel_names_.find(k);
            ts_launch_names_.push_back(it != kernel_names_.end() ? it->second : "unknown");
        }
        ze_check(zeCommandListAppendLaunchKernel(active_cl_, k, &gc, sig_ev, 0, nullptr),
                 "zeCommandListAppendLaunchKernel");
    }

private:
    void* alloc_device_impl(size_t bytes, size_t align, bool uncompressed);
    void drain_before_imm_append() {
        if (deferred_seq_ > synced_seq_ && active_cl_ == cmdlist_) sync_queue();
    }
};

} // namespace xe2
