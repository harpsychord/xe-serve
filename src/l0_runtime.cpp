#include <algorithm>
#include "l0_runtime.hpp"
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>

namespace xe2 {

void L0Runtime::list_devices() {
    ze_result_t zr = zeInit(ZE_INIT_FLAG_GPU_ONLY);
    if (zr != ZE_RESULT_SUCCESS) {
        throw std::runtime_error(
            "Level Zero zeInit failed (code " + std::to_string((int)zr) + "). "
            "Check that Intel compute runtime (intel-level-zero-gpu) is installed and your user can access /dev/dri/renderD* "
            "(try: sudo usermod -aG render,video $USER && newgrp render).");
    }
    uint32_t drv_count = 0;
    ze_check(zeDriverGet(&drv_count, nullptr), "zeDriverGet(count)");
    if (drv_count == 0) {
        std::printf("No Level Zero GPU drivers found.\n");
        return;
    }
    std::vector<ze_driver_handle_t> drivers(drv_count);
    ze_check(zeDriverGet(&drv_count, drivers.data()), "zeDriverGet");
    int idx = 0;
    for (auto drv : drivers) {
        uint32_t dc = 0;
        if (zeDeviceGet(drv, &dc, nullptr) != ZE_RESULT_SUCCESS || dc == 0) continue;
        std::vector<ze_device_handle_t> devs(dc);
        ze_check(zeDeviceGet(drv, &dc, devs.data()), "zeDeviceGet");
        for (auto dev : devs) {
            ze_device_ip_version_ext_t ip_ext{}; ip_ext.stype = ZE_STRUCTURE_TYPE_DEVICE_IP_VERSION_EXT;
            ze_device_properties_t props{}; props.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
            props.pNext = &ip_ext;
            ze_check(zeDeviceGetProperties(dev, &props), "zeDeviceGetProperties");
            if (props.type != ZE_DEVICE_TYPE_GPU) continue;
            uint32_t ip_major = (ip_ext.ipVersion >> 22) & 0x3FFu;
            uint32_t ip_minor = (ip_ext.ipVersion >> 14) & 0xFFu;
            const char* arch = "spirv-jit";
            if ((ip_major == 20 && ip_minor == 1) || (props.deviceId & 0xFFF0u) == 0xE200u || (props.deviceId & 0xFFF0u) == 0xE210u) arch = "bmg_g21";
            else if ((ip_major == 20 && ip_minor == 2) || (props.deviceId & 0xFFF0u) == 0xE220u) arch = "bmg_g31";
            uint64_t vram = 0;
            uint32_t mc = 0;
            zeDeviceGetMemoryProperties(dev, &mc, nullptr);
            if (mc > 0) {
                std::vector<ze_device_memory_properties_t> mp(mc);
                for (auto& m : mp) m.stype = ZE_STRUCTURE_TYPE_DEVICE_MEMORY_PROPERTIES;
                zeDeviceGetMemoryProperties(dev, &mc, mp.data());
                vram = mp[0].totalSize;
            }
            std::printf("  [%d] %s | pci=0x%04x | ip=%u.%u.%u | arch=%s | VRAM=%.2f GiB\n",
                        idx++, props.name, props.deviceId,
                        ip_major, ip_minor, ip_ext.ipVersion & 0x3FFFu,
                        arch, vram / 1073741824.0);
        }
    }
    if (idx == 0) {
        std::printf("No Intel GPU devices found. Check /dev/dri/renderD* permissions (sudo usermod -aG render,video $USER).\n");
    }
}

int L0Runtime::device_count() {
    ze_result_t zr = zeInit(ZE_INIT_FLAG_GPU_ONLY);
    if (zr != ZE_RESULT_SUCCESS) return 0;
    uint32_t drv_count = 0;
    if (zeDriverGet(&drv_count, nullptr) != ZE_RESULT_SUCCESS || drv_count == 0) return 0;
    std::vector<ze_driver_handle_t> drivers(drv_count);
    ze_check(zeDriverGet(&drv_count, drivers.data()), "zeDriverGet");
    int count = 0;
    for (auto drv : drivers) {
        uint32_t dc = 0;
        if (zeDeviceGet(drv, &dc, nullptr) != ZE_RESULT_SUCCESS || dc == 0) continue;
        std::vector<ze_device_handle_t> devs(dc);
        ze_check(zeDeviceGet(drv, &dc, devs.data()), "zeDeviceGet");
        for (auto dev : devs) {
            ze_device_properties_t props{}; props.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
            if (zeDeviceGetProperties(dev, &props) == ZE_RESULT_SUCCESS && props.type == ZE_DEVICE_TYPE_GPU) {
                ++count;
            }
        }
    }
    return count;
}

bool L0Runtime::can_access_peer(const L0Runtime& a, const L0Runtime& b) {
    if (a.device_ == b.device_) return true;
    ze_bool_t can = 0;
    ze_result_t r = zeDeviceCanAccessPeer(a.device_, b.device_, &can);
    return (r == ZE_RESULT_SUCCESS && can != 0);
}

L0Runtime::L0Runtime(int device_idx, ze_context_handle_t shared_ctx) {
    ze_result_t zr = zeInit(ZE_INIT_FLAG_GPU_ONLY);
    if (zr != ZE_RESULT_SUCCESS) {
        throw std::runtime_error(
            "Level Zero zeInit failed (code " + std::to_string((int)zr) + "). "
            "Ensure Intel compute runtime (intel-level-zero-gpu) is installed and /dev/dri/renderD* is accessible "
            "(try: sudo usermod -aG render,video $USER && newgrp render).");
    }
    uint32_t drv_count = 0;
    ze_check(zeDriverGet(&drv_count, nullptr), "zeDriverGet(count)");
    if (drv_count == 0) {
        throw std::runtime_error(
            "No Level Zero GPU drivers found. Install Intel compute runtime (intel-level-zero-gpu) "
            "and ensure your user is in the render/video groups.");
    }
    std::vector<ze_driver_handle_t> drivers(drv_count);
    ze_check(zeDriverGet(&drv_count, drivers.data()), "zeDriverGet");

    std::vector<std::pair<ze_driver_handle_t, ze_device_handle_t>> all_gpus;
    for (auto drv : drivers) {
        uint32_t dc = 0;
        if (zeDeviceGet(drv, &dc, nullptr) != ZE_RESULT_SUCCESS || dc == 0) continue;
        std::vector<ze_device_handle_t> devs(dc);
        ze_check(zeDeviceGet(drv, &dc, devs.data()), "zeDeviceGet");
        for (auto dev : devs) {
            ze_device_properties_t props{}; props.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
            ze_check(zeDeviceGetProperties(dev, &props), "zeDeviceGetProperties");
            if (props.type == ZE_DEVICE_TYPE_GPU) {
                all_gpus.emplace_back(drv, dev);
            }
        }
    }
    if (all_gpus.empty()) throw std::runtime_error("No Level Zero GPU devices found");
    if (device_idx < 0 || device_idx >= (int)all_gpus.size()) {
        throw std::runtime_error("Invalid device_idx " + std::to_string(device_idx) +
                                 " (found " + std::to_string(all_gpus.size()) + " GPUs)");
    }
    driver_ = all_gpus[device_idx].first;
    device_ = all_gpus[device_idx].second;

    if (const char* up = std::getenv("XE_UNCOMPRESSED")) {
        const std::string v(up);
        if (v == "peer")      uncompressed_policy_ = UncompressedPolicy::Peer;
        else if (v == "all")  uncompressed_policy_ = UncompressedPolicy::All;
        else if (v == "none") uncompressed_policy_ = UncompressedPolicy::None;
        else throw std::runtime_error("XE_UNCOMPRESSED must be peer, all or none (got '" + v + "')");
    }
    {
        uint32_t ext_cnt = 0;
        if (zeDriverGetExtensionProperties(driver_, &ext_cnt, nullptr) == ZE_RESULT_SUCCESS && ext_cnt > 0) {
            std::vector<ze_driver_extension_properties_t> exts(ext_cnt);
            if (zeDriverGetExtensionProperties(driver_, &ext_cnt, exts.data()) == ZE_RESULT_SUCCESS) {
                for (uint32_t i = 0; i < ext_cnt; ++i) {
                    if (std::strcmp(exts[i].name, ZE_MEMORY_COMPRESSION_HINTS_EXT_NAME) == 0) {
                        has_compression_hints_ext_ = true;
                    }
                }
            }
        }
    }

    ze_device_ip_version_ext_t ip_ext{};
    ip_ext.stype = ZE_STRUCTURE_TYPE_DEVICE_IP_VERSION_EXT;
    ze_device_properties_t props{};
    props.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
    props.pNext = &ip_ext;
    ze_check(zeDeviceGetProperties(device_, &props), "zeDeviceGetProperties");
    device_name_ = props.name;
    device_id_ = props.deviceId;
    max_alloc_bytes_ = props.maxMemAllocSize;
    // Level Zero 1.2+: timerResolution is clock frequency in Hz when >= 1e5, else ns/tick
    if (props.timerResolution >= 100000ULL) {
        ts_ns_per_tick_ = 1e9 / static_cast<double>(props.timerResolution);
    } else if (props.timerResolution > 0) {
        ts_ns_per_tick_ = static_cast<double>(props.timerResolution);
    } else {
        ts_ns_per_tick_ = 1.0;
    }
    ts_mask_ = (props.kernelTimestampValidBits >= 64) ? UINT64_MAX : ((1ULL << props.kernelTimestampValidBits) - 1ULL);

    ip_version_ = ip_ext.ipVersion;
    uint32_t ip_major = (ip_version_ >> 22) & 0x3FFu;
    uint32_t ip_minor = (ip_version_ >> 14) & 0xFFu;
    if (ip_major == 20 && ip_minor == 1) {
        arch_tag_ = "bmg_g21"; // Intel Arc Pro B50 / B60 / Arc B580 / B570
    } else if (ip_major == 20 && ip_minor == 2) {
        arch_tag_ = "bmg_g31"; // Intel Arc Pro B65 / B70
    } else if ((device_id_ & 0xFFF0u) == 0xE200u || (device_id_ & 0xFFF0u) == 0xE210u) {
        arch_tag_ = "bmg_g21";
    } else if ((device_id_ & 0xFFF0u) == 0xE220u) {
        arch_tag_ = "bmg_g31";
    } else {
        arch_tag_.clear(); // Unknown Intel Xe stepping -> portable SPIR-V JIT fallback
    }

    uint32_t mem_cnt = 0;
    zeDeviceGetMemoryProperties(device_, &mem_cnt, nullptr);
    if (mem_cnt > 0) {
        std::vector<ze_device_memory_properties_t> mp(mem_cnt);
        for (auto& m : mp) m.stype = ZE_STRUCTURE_TYPE_DEVICE_MEMORY_PROPERTIES;
        zeDeviceGetMemoryProperties(device_, &mem_cnt, mp.data());
        total_vram_bytes_ = mp[0].totalSize;
    }
    std::printf("[L0] Device %d: %s (pci=0x%04x, ip=%u.%u.%u, arch=%s, VRAM=%.2f GiB)\n",
                device_idx, device_name_.c_str(), device_id_,
                (ip_version_ >> 22) & 0x3FFu, (ip_version_ >> 14) & 0xFFu, ip_version_ & 0x3FFFu,
                arch_tag_.empty() ? "spirv-jit" : arch_tag_.c_str(),
                total_vram_bytes_ / 1073741824.0);
    std::printf("[L0] Device %d: uncompressed policy=%s, compression-hints extension=%s\n", device_idx,
                uncompressed_policy_ == UncompressedPolicy::Peer ? "peer" :
                (uncompressed_policy_ == UncompressedPolicy::All ? "all" : "none"),
                has_compression_hints_ext_ ? "yes" : "NO (hint not applied)");

    if (shared_ctx != nullptr) {
        context_ = shared_ctx;
        owns_context_ = false;
    } else {
        ze_context_desc_t cdesc{}; cdesc.stype = ZE_STRUCTURE_TYPE_CONTEXT_DESC;
        ze_check(zeContextCreate(driver_, &cdesc, &context_), "zeContextCreate");
        owns_context_ = true;
    }

    // Pick compute queue group
    uint32_t qg_cnt = 0;
    ze_check(zeDeviceGetCommandQueueGroupProperties(device_, &qg_cnt, nullptr), "zeDeviceGetCommandQueueGroupProperties");
    std::vector<ze_command_queue_group_properties_t> qgp(qg_cnt);
    for (auto& p : qgp) p.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES;
    ze_check(zeDeviceGetCommandQueueGroupProperties(device_, &qg_cnt, qgp.data()), "zeDeviceGetCommandQueueGroupProperties");
    uint32_t compute_ord = 0;
    for (uint32_t i = 0; i < qg_cnt; ++i) {
        if (qgp[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE) {
            compute_ord = i;
            break;
        }
    }

    ze_command_queue_desc_t qdesc{}; qdesc.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
    compute_ord_ = compute_ord;
    qdesc.ordinal = compute_ord;
    qdesc.index = 0;
    qdesc.flags = 0;
    qdesc.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
    qdesc.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;

    // Fail-closed: every kernel dependency relies on IN_ORDER execution without explicit barriers!
    qdesc.flags = ZE_COMMAND_QUEUE_FLAG_IN_ORDER;
    ze_check(zeCommandListCreateImmediate(context_, device_, &qdesc, &cmdlist_),
             "zeCommandListCreateImmediate(IN_ORDER required)");
    active_cl_ = cmdlist_;
    // Also create a regular command queue for recorded graph replay!
    ze_command_queue_desc_t rq{}; rq.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
    rq.ordinal = compute_ord_;
    rq.index = 0;
    rq.flags = 0;
    rq.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
    rq.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
    ze_check(zeCommandQueueCreate(context_, device_, &rq, &queue_), "zeCommandQueueCreate");
    if (const char* e = std::getenv("XE_SERVE_TS_PROFILE")) {
        if (e[0] == '1') ts_init(4096);
    }
}

L0Runtime::~L0Runtime() {
    if (cmdlist_) zeCommandListHostSynchronize(cmdlist_, UINT64_MAX);
    if (queue_) zeCommandQueueSynchronize(queue_, UINT64_MAX);
    // Destroy command lists & queues BEFORE kernels, modules, and device memory!
    for (auto ev : ts_events_) zeEventDestroy(ev);
    if (ts_pool_) zeEventPoolDestroy(ts_pool_);
    for (auto rc : recorded_cls_) zeCommandListDestroy(rc);
    if (queue_) zeCommandQueueDestroy(queue_);
    if (cmdlist_) zeCommandListDestroy(cmdlist_);
    for (auto& kv : kernels_) zeKernelDestroy(kv.second);
    for (auto m : modules_) zeModuleDestroy(m);
    for (auto p : device_allocs_) zeMemFree(context_, p);
    for (auto p : host_allocs_) zeMemFree(context_, p);
    if (owns_context_ && context_) zeContextDestroy(context_);
}

ze_module_handle_t L0Runtime::load_zebin(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) throw std::runtime_error("Cannot open zebin: " + path);
    size_t sz = (size_t)ifs.tellg();
    ifs.seekg(0);
    std::vector<uint8_t> bin(sz);
    ifs.read(reinterpret_cast<char*>(bin.data()), (std::streamsize)sz);

    ze_module_desc_t mdesc{}; mdesc.stype = ZE_STRUCTURE_TYPE_MODULE_DESC;
    mdesc.format = ZE_MODULE_FORMAT_NATIVE;
    mdesc.inputSize = bin.size();
    mdesc.pInputModule = bin.data();
    ze_module_handle_t mod = nullptr;
    ze_module_build_log_handle_t log = nullptr;
    ze_result_t r = zeModuleCreate(context_, device_, &mdesc, &mod, &log);
    if (r != ZE_RESULT_SUCCESS) {
        std::string msg = "zeModuleCreate failed for " + path;
        if (log) {
            size_t lsz = 0;
            zeModuleBuildLogGetString(log, &lsz, nullptr);
            if (lsz > 0) {
                std::string s(lsz, '\0');
                zeModuleBuildLogGetString(log, &lsz, s.data());
                msg += ": " + s;
            }
            zeModuleBuildLogDestroy(log);
        }
        throw std::runtime_error(msg);
    }
    if (log) zeModuleBuildLogDestroy(log);
    modules_.push_back(mod);
    return mod;
}


ze_module_handle_t L0Runtime::load_spirv(const std::string& path, const std::string& build_flags) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) throw std::runtime_error("Cannot open SPIR-V module: " + path);
    size_t sz = (size_t)ifs.tellg();
    ifs.seekg(0);
    std::vector<uint8_t> spv(sz);
    ifs.read(reinterpret_cast<char*>(spv.data()), (std::streamsize)sz);

    ze_module_desc_t mdesc{};
    mdesc.stype = ZE_STRUCTURE_TYPE_MODULE_DESC;
    mdesc.format = ZE_MODULE_FORMAT_IL_SPIRV;
    mdesc.inputSize = spv.size();
    mdesc.pInputModule = spv.data();
    mdesc.pBuildFlags = build_flags.empty() ? nullptr : build_flags.c_str();
    ze_module_handle_t mod = nullptr;
    ze_module_build_log_handle_t log = nullptr;
    ze_result_t r = zeModuleCreate(context_, device_, &mdesc, &mod, &log);
    if (r != ZE_RESULT_SUCCESS) {
        std::string msg = "zeModuleCreate(SPIR-V) failed for " + path;
        if (log) {
            size_t lsz = 0;
            zeModuleBuildLogGetString(log, &lsz, nullptr);
            if (lsz > 0) {
                std::string ls(lsz, '\0');
                zeModuleBuildLogGetString(log, &lsz, ls.data());
                msg += ": " + ls;
            }
            zeModuleBuildLogDestroy(log);
        }
        throw std::runtime_error(msg);
    }
    if (log) zeModuleBuildLogDestroy(log);
    modules_.push_back(mod);
    return mod;
}

ze_module_handle_t L0Runtime::load_module(const std::string& kernel_dir, const std::string& stem,
                                          const std::string& jit_build_flags) {
    if (!force_spirv_ && !arch_tag_.empty()) {
        std::string aot = kernel_dir + "/" + stem + "_" + arch_tag_ + ".bin";
        std::ifstream test(aot, std::ios::binary);
        if (test.good()) {
            try {
                return load_zebin(aot);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[L0] AOT load failed for %s (%s); falling back to SPIR-V JIT\n",
                             aot.c_str(), e.what());
            }
        }
    }
    std::string spv = kernel_dir + "/" + stem + ".spv";
    {
        std::ifstream test(spv, std::ios::binary);
        if (test.good()) {
            if (!spirv_notified_) {
                std::printf("[L0] Notice: using portable SPIR-V JIT (%s); first compile takes a few seconds.\n",
                            force_spirv_ ? "--force-spirv requested" : "no prebuilt AOT for this GPU arch");
                spirv_notified_ = true;
            }
            return load_spirv(spv, jit_build_flags);
        }
    }
    throw std::runtime_error("No compatible AOT (.bin) or SPIR-V (.spv) kernel module found for " + stem + " in " + kernel_dir);
}

void L0Runtime::check_vram_budget(size_t extra_bytes, const char* what) const {
    if (total_vram_bytes_ == 0) return;
    constexpr uint64_t kMargin = 1024ULL * 1024ULL * 1024ULL; // 1.00 GiB driver residency reserve
    uint64_t projected = alloc_device_bytes_ + extra_bytes;
    if (projected + kMargin > total_vram_bytes_) {
        char buf[640];
        std::snprintf(buf, sizeof(buf),
                      "VRAM budget exceeded for %s: need %.2f GiB (+1.00 GiB reserve) > %.2f GiB available on %s. "
                      "Tips: reduce --max-seq (e.g. --max-seq 4096), use --kv-dtype int8-shared (Gemma-4), "
                      "or use a smaller XeBit tier (e.g. Qwen3.8-27B XeBit3 ~14.45 GiB @ 4K or Gemma-4-26B int8-shared ~13.91 GiB @ 8K).",
                      what, projected / 1073741824.0, total_vram_bytes_ / 1073741824.0, device_name_.c_str());
        throw std::runtime_error(buf);
    }
}

ze_kernel_handle_t L0Runtime::get_kernel(ze_module_handle_t mod, const std::string& name) {
    std::string key = std::to_string(reinterpret_cast<uintptr_t>(mod)) + ":" + name;
    auto it = kernels_.find(key);
    if (it != kernels_.end()) return it->second;
    ze_kernel_desc_t kdesc{}; kdesc.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC;
    kdesc.pKernelName = name.c_str();
    ze_kernel_handle_t k = nullptr;
    ze_result_t r = zeKernelCreate(mod, &kdesc, &k);
    if (r != ZE_RESULT_SUCCESS) {
        throw std::runtime_error("zeKernelCreate failed for " + name);
    }
    kernels_[key] = k;
    kernel_names_[k] = name;
    return k;
}

void* L0Runtime::alloc_device(size_t bytes, size_t align) {
    return alloc_device_impl(bytes, align, uncompressed_policy_ == UncompressedPolicy::All);
}

void* L0Runtime::alloc_device_peer(size_t bytes, size_t align) {
    return alloc_device_impl(bytes, align, uncompressed_policy_ != UncompressedPolicy::None);
}

void* L0Runtime::alloc_device_impl(size_t bytes, size_t align, bool uncompressed) {
    if (bytes == 0) bytes = 64;
    if (max_alloc_bytes_ > 0 && bytes > max_alloc_bytes_) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "Single GPU allocation %.2f GiB exceeds device maxMemAllocSize (%.2f GiB) on %s. Reduce --max-seq.",
                      bytes / 1073741824.0, max_alloc_bytes_ / 1073741824.0, device_name_.c_str());
        throw std::runtime_error(buf);
    }
    ze_memory_compression_hints_ext_desc_t hint{};
    hint.stype = ZE_STRUCTURE_TYPE_MEMORY_COMPRESSION_HINTS_EXT_DESC;
    hint.flags = ZE_MEMORY_COMPRESSION_HINTS_EXT_FLAG_UNCOMPRESSED;
    ze_device_mem_alloc_desc_t ddesc{}; ddesc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
    ddesc.pNext = (uncompressed && has_compression_hints_ext_) ? &hint : nullptr;
    ddesc.flags = 0;
    ddesc.ordinal = 0;
    void* ptr = nullptr;
    ze_check(zeMemAllocDevice(context_, &ddesc, bytes, align, device_, &ptr), "zeMemAllocDevice");
    device_allocs_.push_back(ptr);
    device_alloc_sizes_[ptr] = bytes;
    alloc_device_bytes_ += bytes;
    return ptr;
}

void* L0Runtime::alloc_host(size_t bytes, size_t align) {
    if (bytes == 0) bytes = 64;
    ze_host_mem_alloc_desc_t hdesc{}; hdesc.stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC;
    void* ptr = nullptr;
    ze_check(zeMemAllocHost(context_, &hdesc, bytes, align, &ptr), "zeMemAllocHost");
    host_allocs_.push_back(ptr);
    return ptr;
}

void L0Runtime::free_device(void* ptr) {
    if (!ptr) return;
    auto it = device_alloc_sizes_.find(ptr);
    size_t bytes = (it != device_alloc_sizes_.end()) ? it->second : 0;
    ze_check(zeMemFree(context_, ptr), "zeMemFree");
    device_allocs_.erase(std::remove(device_allocs_.begin(), device_allocs_.end(), ptr), device_allocs_.end());
    device_alloc_sizes_.erase(it);
    if (bytes && alloc_device_bytes_ >= bytes) alloc_device_bytes_ -= bytes;
}

void L0Runtime::free_host(void* ptr) {
    if (!ptr) return;
    ze_check(zeMemFree(context_, ptr), "zeMemFree");
    host_allocs_.erase(std::remove(host_allocs_.begin(), host_allocs_.end(), ptr), host_allocs_.end());
}

void L0Runtime::h2d(void* dst_dev, const void* src_host, size_t bytes) {
    if (bytes == 0) return;
    drain_before_imm_append();
    ze_check(zeCommandListAppendMemoryCopy(active_cl_, dst_dev, src_host, bytes, nullptr, 0, nullptr), "h2d");
}

void L0Runtime::d2h(void* dst_host, const void* src_dev, size_t bytes) {
    if (bytes == 0) return;
    drain_before_imm_append();
    ze_check(zeCommandListAppendMemoryCopy(active_cl_, dst_host, src_dev, bytes, nullptr, 0, nullptr), "d2h");
}

void L0Runtime::d2d(void* dst_dev, const void* src_dev, size_t bytes) {
    if (bytes == 0) return;
    drain_before_imm_append();
    ze_check(zeCommandListAppendMemoryCopy(active_cl_, dst_dev, src_dev, bytes, nullptr, 0, nullptr), "d2d");
}

void L0Runtime::memset_zero(void* dst_dev, size_t bytes) {
    if (bytes == 0) return;
    drain_before_imm_append();
    uint8_t zero = 0;
    ze_check(zeCommandListAppendMemoryFill(active_cl_, dst_dev, &zero, 1, bytes, nullptr, 0, nullptr), "memset_zero");
}

void L0Runtime::barrier() {
    drain_before_imm_append();
    ze_check(zeCommandListAppendBarrier(active_cl_, nullptr, 0, nullptr), "barrier");
}

void L0Runtime::sync() {
    ze_check(zeCommandListHostSynchronize(cmdlist_, UINT64_MAX), "sync");
}

ze_command_list_handle_t L0Runtime::begin_record() {
    ze_command_list_desc_t desc{}; desc.stype = ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC;
    desc.commandQueueGroupOrdinal = compute_ord_;
    desc.flags = ZE_COMMAND_LIST_FLAG_IN_ORDER;
    ze_command_list_handle_t cl = nullptr;
    ze_check(zeCommandListCreate(context_, device_, &desc, &cl), "zeCommandListCreate(record)");
    ++records_;
    recorded_cls_.push_back(cl);
    active_cl_ = cl;
    return cl;
}


ze_command_list_handle_t L0Runtime::begin_record_ooo() {
    ze_command_list_desc_t desc{}; desc.stype = ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC;
    desc.commandQueueGroupOrdinal = compute_ord_;
    desc.flags = 0; // Out-of-order: caller places explicit barriers only at true dependencies!
    ze_command_list_handle_t cl = nullptr;
    ze_check(zeCommandListCreate(context_, device_, &desc, &cl), "zeCommandListCreate(record_ooo)");
    ++records_;
    recorded_cls_.push_back(cl);
    active_cl_ = cl;
    return cl;
}

void L0Runtime::end_record(ze_command_list_handle_t cl) {
    ze_check(zeCommandListClose(cl), "zeCommandListClose");
    active_cl_ = cmdlist_;
}

void L0Runtime::submit_recorded(ze_command_list_handle_t cl) {
    ze_check(zeCommandQueueExecuteCommandLists(queue_, 1, &cl, nullptr), "zeCommandQueueExecuteCommandLists");
    ++submit_seq_;
}

void L0Runtime::sync_queue() {
    const uint64_t seq = submit_seq_;
    ze_check(zeCommandQueueSynchronize(queue_, UINT64_MAX), "zeCommandQueueSynchronize");
    synced_seq_ = seq;
}

void L0Runtime::destroy_recorded(ze_command_list_handle_t cl) {
    if (!cl) return;
    for (auto it = recorded_cls_.begin(); it != recorded_cls_.end(); ++it) {
        if (*it == cl) { recorded_cls_.erase(it); break; }
    }
    zeCommandListDestroy(cl);
}

void L0Runtime::execute_recorded(ze_command_list_handle_t cl) {
    submit_recorded(cl);
    sync_queue();
}


void L0Runtime::ts_init(size_t max_events) {
    if (ts_pool_) return;
    ze_event_pool_desc_t pdesc{};
    pdesc.stype = ZE_STRUCTURE_TYPE_EVENT_POOL_DESC;
    pdesc.flags = ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP | ZE_EVENT_POOL_FLAG_HOST_VISIBLE;
    pdesc.count = (uint32_t)max_events;
    ze_check(zeEventPoolCreate(context_, &pdesc, 1, &device_, &ts_pool_), "zeEventPoolCreate(ts)");
    ts_events_.resize(max_events, nullptr);
    for (size_t i = 0; i < max_events; ++i) {
        ze_event_desc_t edesc{};
        edesc.stype = ZE_STRUCTURE_TYPE_EVENT_DESC;
        edesc.index = (uint32_t)i;
        edesc.signal = ZE_EVENT_SCOPE_FLAG_HOST;
        edesc.wait = 0;
        ze_check(zeEventCreate(ts_pool_, &edesc, &ts_events_[i]), "zeEventCreate(ts)");
    }
    ts_enabled_ = true;
}

void L0Runtime::ts_begin() {
    if (!ts_enabled_) return;
    for (size_t i = 0; i < ts_cursor_; ++i) {
        zeEventHostReset(ts_events_[i]);
    }
    ts_cursor_ = 0;
    ts_launch_names_.clear();
    ts_recording_ = true;
}

void L0Runtime::ts_dump(const char* tag, double wall_ms) {
    if (!ts_enabled_ || !ts_recording_) return;
    ts_recording_ = false;
    struct Stat { int count = 0; double ms = 0.0; };
    std::unordered_map<std::string, Stat> agg;
    double total_gpu_ms = 0.0;
    uint64_t min_start = UINT64_MAX, max_end = 0;
    for (size_t i = 0; i < ts_cursor_; ++i) {
        ze_kernel_timestamp_result_t tr{};
        if (zeEventQueryKernelTimestamp(ts_events_[i], &tr) == ZE_RESULT_SUCCESS) {
            uint64_t dt = (tr.global.kernelEnd - tr.global.kernelStart) & ts_mask_;
            double ms = static_cast<double>(dt) * ts_ns_per_tick_ * 1e-6;
            auto& st = agg[ts_launch_names_[i]];
            st.count += 1;
            st.ms += ms;
            total_gpu_ms += ms;
            if (tr.global.kernelStart < min_start) min_start = tr.global.kernelStart;
            if (tr.global.kernelEnd > max_end) max_end = tr.global.kernelEnd;
        }
    }
    double span_ms = (max_end > min_start) ? static_cast<double>((max_end - min_start) & ts_mask_) * ts_ns_per_tick_ * 1e-6 : 0.0;
    std::vector<std::pair<std::string, Stat>> rows(agg.begin(), agg.end());
    std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.second.ms > b.second.ms; });
    std::fprintf(stderr, "\n[TS-PROFILE %s] launches=%zu | gpu_active=%.3fms | gpu_span=%.3fms | gaps=%.3fms | host_wall=%.3fms\n",
                 tag, ts_cursor_, total_gpu_ms, span_ms, span_ms - total_gpu_ms, wall_ms);
    for (const auto& kv : rows) {
        std::fprintf(stderr, "  %-42s x%4d  %8.3f ms  (%5.1f%%)  avg=%6.1f us\n",
                     kv.first.c_str(), kv.second.count, kv.second.ms,
                     total_gpu_ms > 0 ? 100.0 * kv.second.ms / total_gpu_ms : 0.0,
                     kv.second.count > 0 ? kv.second.ms * 1000.0 / kv.second.count : 0.0);
    }
}

} // namespace xe2
