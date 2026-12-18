#include "expert-placement.h"

#include <cstdlib>
#include <set>

#include "backend.h"
#include "error.h"
#include "log.h"
#include "storage.h"

namespace {

uint64_t gib_tenths(uint64_t bytes) {
    return (bytes * 10 + (1u << 29)) >> 30;
}

std::string gigabytes(uint64_t bytes) {
    const uint64_t tenths = gib_tenths(bytes);
    return std::to_string(tenths / 10) + "." + std::to_string(tenths % 10) + " GiB";
}

}  // namespace

bool is_routed_experts(const std::string & name) {
    const std::string suffix = ".weight";
    const bool weight = name.size() > suffix.size() && name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0;
    const size_t end = weight ? name.size() - suffix.size() : name.size();
    return name.rfind("blk.", 0) == 0 && end >= 5 && name.compare(end - 5, 5, "_exps") == 0;
}

int layer_of(const std::string & name) {
    if (name.rfind("blk.", 0) != 0) return -1;
    char * end = nullptr;
    const long layer = std::strtol(name.c_str() + 4, &end, 10);
    return end && *end == '.' ? (int) layer : -1;
}

int expert_layers_on_device(const ModelFile & m, int layers, uint64_t working, uint64_t free, const std::string & device, const std::string & model,
                            const std::function<bool(const std::string & name)> & loads) {
    const uint64_t rest = m.weight_bytes([&](const std::string & name) { return loads(name) && !is_routed_experts(name); }) + working;
    if (rest > free) {
        throw Error(Fault::OutOfMemory, device + " has " + gigabytes(free) + " free, and " + model + " needs " + gigabytes(rest) +
                                            " there beside its experts; load it on the CPU or on a GPU with more memory free");
    }
    uint64_t left = free - rest;
    for (int l = 0; l < layers; l++) {
        const uint64_t experts = m.weight_bytes([&](const std::string & name) { return loads(name) && is_routed_experts(name) && layer_of(name) == l; });
        if (experts > left) return l;
        left -= experts;
    }
    return layers;
}

void refuse_experts_device_cannot_compute(const ModelFile & m, ggml_backend_t backend, const std::function<bool(const std::string & name)> & held) {
    std::set<ggml_type> computed;
    for (int64_t i = 0; i < m.tensor_count(); i++) {
        const std::string name = m.tensor_name(i);
        if (!is_routed_experts(name) || !held(name) || computed.count(m.stored_type(name))) continue;
        // The experts, the selected ones, the input and the product of one probe.
        ggml_init_params params = {ggml_tensor_overhead() * 4, nullptr, true};
        const std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init(params), ggml_free);
        if (!ctx) throw Error(Fault::OutOfMemory, "cannot create a ggml context");
        ggml_tensor * w = ggml_new_tensor_3d(ctx.get(), m.stored_type(name), m.width(name, 0), m.width(name, 1), m.width(name, 2));
        ggml_tensor * in = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, w->ne[0], 1, 1);
        ggml_tensor * ids = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 1, 1);
        if (!ggml_backend_supports_op(backend, ggml_mul_mat_id(ctx.get(), w, in, ids))) {
            throw Error(Fault::Device, std::string(ggml_backend_name(backend)) + " does not compute experts of " + tensor_type_text(w->type) +
                                           ", which the model holds; load it on another device, such as the CPU");
        }
        computed.insert(w->type);
    }
}

ExpertPlacement::ExpertPlacement(const ModelFile & m, int layers, uint64_t working, ggml_backend_t backend, int threads, const std::string & model,
                                 const std::function<bool(const std::string & name)> & loads)
    : layers_(layers), held_(layers), cpu_(nullptr, ggml_backend_free) {
    ggml_backend_dev_t device = ggml_backend_get_device(backend);
    if (ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_CPU) return;
    size_t free = 0, total = 0;
    ggml_backend_dev_memory(device, &free, &total);
    held_ = expert_layers_on_device(m, layers, working, free, ggml_backend_name(backend), model, loads);
    refuse_experts_device_cannot_compute(m, backend, [&](const std::string & name) { return loads(name) && layer_of(name) < held_; });
    if (held_ == layers) return;
    // The layers that have experts, of which the GPU holds those before held_; a model's other layers have none.
    for (int l = 0; l < layers; l++) {
        if (m.weight_bytes([&](const std::string & name) { return loads(name) && is_routed_experts(name) && layer_of(name) == l; }) == 0) continue;
        expert_layers_++;
        if (l < held_) held_expert_layers_++;
    }
    log_message(LogLevel::Warn, model + " computes the experts of " + std::to_string(expert_layers_ - held_expert_layers_) + " of its " +
                                    std::to_string(expert_layers_) + " layers of experts on the CPU, since " + ggml_backend_name(backend) + " holds those of " +
                                    std::to_string(held_expert_layers_) + " beside the rest of the model; a GPU with more memory free runs it faster\n");
    cpu_.reset(start_device(find_device("cpu"), threads));
    // A pool that waits between graphs, since the CPU computes a graph of each layer for every row: ggml's threads
    // started for each graph made a row of Drama 3 take 95 ms where the pool takes 58, on an RTX 2080 with an i9-9900K
    // and 8 threads (2026-10-15).
    pool_ = CpuThreadpool(cpu_.get(), threads, "the experts");
}

ggml_backend_t ExpertPlacement::place(const std::string & name, ggml_backend_t backend) const {
    return cpu_ && is_routed_experts(name) && layer_of(name) >= held_ ? cpu_.get() : backend;
}

void ExpertPlacement::allow(bool on_cpu) const {
    if (!cpu_ || on_cpu) return;
    throw Error(Fault::OutOfRange,
                "the GPU holds the experts of " + std::to_string(held_expert_layers_) + " of the model's " + std::to_string(expert_layers_) +
                    " layers of experts and the CPU computes the rest, which experts_on_cpu false refuses; free the GPU's memory or load the model on a GPU with more",
                "experts_on_cpu");
}
