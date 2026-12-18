#include "backend.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

#include "cpu-quota.h"
#include "error.h"
#include "log.h"

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#else
#include <fstream>
#include <sstream>
#endif
#if defined(GGML_BACKEND_DL) && !defined(_WIN32) && !defined(__EMSCRIPTEN__)
#include <dlfcn.h>
#endif
#ifdef __linux__
#include <sched.h>
#endif
#ifdef __EMSCRIPTEN_PTHREADS__
#include <emscripten/threading.h>
#endif

namespace {

std::string lower(std::string s) {
    for (char & c : s) c = (char) std::tolower((unsigned char) c);
    return s;
}

bool is_gpu(ggml_backend_dev_t dev) {
    const enum ggml_backend_dev_type type = ggml_backend_dev_type(dev);
    return type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU;
}

std::string device_names() {
    std::string out;
    for (ggml_backend_dev_t dev : devices()) out += (out.empty() ? "" : ", ") + std::string(ggml_backend_dev_name(dev));
    return out;
}

#if !defined(_WIN32) && !defined(__APPLE__)
/** The numbers of a Linux CPU list such as "0-3,8-11". */
std::vector<int> cpu_list(const std::string & text) {
    std::vector<int> out;
    std::stringstream ranges(text);
    std::string range;
    while (std::getline(ranges, range, ',')) {
        const size_t dash = range.find('-');
        const int first = std::atoi(range.c_str()), last = dash == std::string::npos ? first : std::atoi(range.c_str() + dash + 1);
        for (int c = first; c <= last; c++) out.push_back(c);
    }
    return out;
}

std::optional<std::string> read_line(const std::string & path) {
    std::ifstream f(path);
    std::string line;
    if (!f || !std::getline(f, line)) return std::nullopt;
    return line;
}
#endif

#if defined(__linux__)
/** The CPUs the process may run on, as taskset or a container's cpuset restricts it, or none where it cannot tell. */
std::set<int> allowed_cpus() {
    std::set<int> out;
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof set, &set) != 0) return out;
    for (int c = 0; c < CPU_SETSIZE; c++) {
        if (CPU_ISSET(c, &set)) out.insert(c);
    }
    return out;
}
#endif

#ifdef GGML_BACKEND_DL
/**
 * The folder that holds this binary, `speech` or `libspeech`, as UTF-8, so that dynamically loaded ggml backends are
 * found beside the library even when another program loads it from a different folder.
 */
std::string module_directory() {
#if defined(_WIN32)
    HMODULE module = nullptr;
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            reinterpret_cast<LPCWSTR>(&start_ggml), &module)) {
        return {};
    }
    std::wstring path(MAX_PATH, L'\0');
    for (;;) {
        const DWORD len = GetModuleFileNameW(module, path.data(), (DWORD) path.size());
        if (len == 0) return {};
        if (len < path.size()) {
            path.resize(len);
            break;
        }
        path.resize(path.size() * 2);
    }
    const std::filesystem::path dir = std::filesystem::path(path).parent_path();
    return dir.empty() ? std::string() : dir.u8string();
#elif !defined(__EMSCRIPTEN__)
    Dl_info info{};
    if (!dladdr(reinterpret_cast<const void *>(&start_ggml), &info) || !info.dli_fname) return {};
    const std::filesystem::path dir = std::filesystem::path(info.dli_fname).parent_path();
    return dir.empty() ? std::string() : dir.u8string();
#else
    return {};
#endif
}
#endif

}  // namespace

void start_ggml() {
    route_ggml_log();
    static std::once_flag once;
    std::call_once(once, [] {
#ifdef GGML_BACKEND_DL
        const std::string dir = module_directory();
        ggml_backend_load_all_from_path(dir.empty() ? nullptr : dir.c_str());
#endif
        ggml_backend_dev_count();
    });
}

const std::vector<ggml_backend_dev_t> & devices() {
    start_ggml();
    static const std::vector<ggml_backend_dev_t> list = [] {
        std::vector<ggml_backend_dev_t> out;
        for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            // An accelerator such as BLAS runs beside the CPU and cannot run a graph alone.
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU || is_gpu(dev)) out.push_back(dev);
        }
        return out;
    }();
    return list;
}

ggml_backend_dev_t find_device(const std::string & name) {
    const std::string wanted = lower(name);
    ggml_backend_dev_t cpu = nullptr, gpu = nullptr;
    for (ggml_backend_dev_t dev : devices()) {
        if (!cpu && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) cpu = dev;
        if (!gpu && is_gpu(dev)) gpu = dev;
    }
    if (wanted == "auto") {
        if (gpu) return gpu;
        if (cpu) return cpu;
        throw Error(Fault::Device, "ggml lists no device to run on", "device");
    }
    if (wanted == "gpu") {
        if (gpu) return gpu;
        throw Error(Fault::Device, "no GPU was found; the devices are " + device_names() + ". Give \"cpu\" or \"auto\" to run on the CPU",
                    "device");
    }
    if (wanted == "cpu" && cpu) return cpu;
    for (ggml_backend_dev_t dev : devices()) {
        if (lower(ggml_backend_dev_name(dev)) == wanted) return dev;
    }
    throw Error(Fault::Device, "no device is named \"" + name + "\"; the devices are " + device_names() + ", and \"auto\", \"gpu\" and \"cpu\" choose one",
                "device");
}

ggml_backend_t start_device(ggml_backend_dev_t device, int threads) {
    ggml_backend_t backend = ggml_backend_dev_init(device, nullptr);
    if (!backend) throw Error(Fault::Device, std::string("cannot start the device ") + ggml_backend_dev_name(device), "device");
    if (is_cpu_backend(backend)) {
        auto set_n_threads = reinterpret_cast<ggml_backend_set_n_threads_t>(
            ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(device), "ggml_backend_set_n_threads"));
        if (!set_n_threads) {
            ggml_backend_free(backend);
            throw Error(Fault::Device, "the CPU backend offers no thread count setting", "device");
        }
        set_n_threads(backend, threads);
    }
    return backend;
}

int default_threads() {
    static const int threads = std::min(max_threads(), [] {
#if defined(__EMSCRIPTEN_PTHREADS__)
        // A browser tells no performance cores from the others, and ggml starts its threads for each graph. Silero VAD
        // F32 on a minute of audio, on an Apple M5 of 10 logical processors in Chrome 158 (2026-11-21): RTFx 520 on the
        // first request and 1100 to 1500 on the fifth with 4 threads, and 100 and 700 to 1000 with 10.
        return std::min(4, emscripten_num_logical_cores());
#elif defined(__APPLE__)
        for (const char * key : {"hw.perflevel0.physicalcpu", "hw.physicalcpu"}) {
            int n = 0;
            size_t size = sizeof n;
            if (sysctlbyname(key, &n, &size, nullptr, 0) == 0 && n > 0) return n;
        }
#elif defined(_WIN32)
        DWORD length = 0;
        GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &length);
        std::vector<char> buffer(length);
        auto * first = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *>(buffer.data());
        if (length > 0 && GetLogicalProcessorInformationEx(RelationProcessorCore, first, &length)) {
            // A core of a higher efficiency class is a faster one; on a CPU of one kind every core has class 0.
            int fastest = -1, cores = 0;
            for (DWORD at = 0; at < length;) {
                const auto * info = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *>(buffer.data() + at);
                const int efficiency = info->Processor.EfficiencyClass;
                if (efficiency > fastest) {
                    fastest = efficiency;
                    cores = 0;
                }
                if (efficiency == fastest) cores++;
                at += info->Size;
            }
            if (cores > 0) return cores;
        }
#else
#if defined(__linux__)
        const std::set<int> allowed = allowed_cpus();
        // A container's CPU limit is a quota, which neither the CPUs online nor the affinity show: on a RunPod pod
        // given 13.6 CPUs of a host of 64 cores (2026-12-02), five recognition workers sharing it, most of them of 64
        // threads, took 0.2 to 0.9 s an utterance, and five of 2 threads 0.03 to 0.08 s.
        const int quota = cpu_quota().value_or(std::numeric_limits<int>::max());
#else
        const std::set<int> allowed;
        const int quota = std::numeric_limits<int>::max();
#endif
        // An Intel CPU with performance and efficiency cores lists its performance cores' logical processors here.
        const std::optional<std::string> listed = read_line("/sys/devices/cpu_core/cpus");
        const std::optional<std::string> online = listed ? listed : read_line("/sys/devices/system/cpu/online");
        std::set<std::pair<std::string, std::string>> cores;
        if (online) {
            for (int c : cpu_list(*online)) {
                if (!allowed.empty() && allowed.count(c) == 0) continue;
                const std::string topology = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/";
                const auto package = read_line(topology + "physical_package_id"), core = read_line(topology + "core_id");
                if (package && core) cores.insert({*package, *core});
            }
        }
        if (!cores.empty()) return std::min(quota, (int) cores.size());
        if (!allowed.empty()) return std::min(quota, (int) allowed.size());
        return std::min(quota, (int) std::max(1u, std::thread::hardware_concurrency()));
#endif
        return (int) std::max(1u, std::thread::hardware_concurrency());
    }());
    return threads;
}

int max_threads() {
#if defined(__EMSCRIPTEN_PTHREADS__)
    // The build with threads starts a Worker for each of the browser's logical processors before it runs, and a thread
    // past them would wait for a Worker that cannot start while the module computes.
    return std::max(1, emscripten_num_logical_cores());
#elif defined(__EMSCRIPTEN__)
    return 1;
#else
    return std::numeric_limits<int>::max();
#endif
}

ggml_backend_t init_backend(const std::string & name) {
    return start_device(find_device(name.empty() ? "auto" : name), default_threads());
}

std::string device_kind(ggml_backend_t backend) {
    switch (ggml_backend_dev_type(ggml_backend_get_device(backend))) {
        case GGML_BACKEND_DEVICE_TYPE_CPU: return "cpu";
        case GGML_BACKEND_DEVICE_TYPE_GPU: return "gpu";
        case GGML_BACKEND_DEVICE_TYPE_IGPU: return "igpu";
        default: throw std::logic_error(std::string("the device ") + ggml_backend_name(backend) + " is of a kind a voice file cannot name");
    }
}

bool is_cpu_backend(ggml_backend_t backend) {
    return ggml_backend_dev_type(ggml_backend_get_device(backend)) == GGML_BACKEND_DEVICE_TYPE_CPU;
}

CpuThreadpool::CpuThreadpool(ggml_backend_t backend, int threads, const std::string & purpose) {
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    using NewFn = ggml_threadpool_t (*)(struct ggml_threadpool_params *);
    using FreeFn = void (*)(ggml_threadpool_t);
    using SetFn = void (*)(ggml_backend_t, ggml_threadpool_t);
    auto create = reinterpret_cast<NewFn>(ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_new"));
    auto destroy = reinterpret_cast<FreeFn>(ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_free"));
    auto attach = reinterpret_cast<SetFn>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_threadpool"));
    if (!create || !destroy || !attach) {
        throw Error(Fault::Device, "the CPU backend offers no thread pool for " + purpose, "device");
    }
    ggml_threadpool_params params = ggml_threadpool_params_default(threads);
    pool_ = create(&params);
    if (!pool_) throw Error(Fault::OutOfMemory, "cannot start the CPU's threads for " + purpose);
    free_ = destroy;
    attach(backend, pool_);
}

CpuThreadpool::~CpuThreadpool() {
    if (pool_ && free_) free_(pool_);
}

CpuThreadpool::CpuThreadpool(CpuThreadpool && other) noexcept
    : pool_(std::exchange(other.pool_, nullptr)), free_(std::exchange(other.free_, nullptr)) {}

CpuThreadpool & CpuThreadpool::operator=(CpuThreadpool && other) noexcept {
    if (this != &other) {
        if (pool_ && free_) free_(pool_);
        pool_ = std::exchange(other.pool_, nullptr);
        free_ = std::exchange(other.free_, nullptr);
    }
    return *this;
}
