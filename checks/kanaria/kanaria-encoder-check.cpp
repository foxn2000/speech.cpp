// Checks Kanaria's encoder against ONNX Runtime on each dump of reference/kanaria/dump.py, from the dump's features,
// stage by stage in the order data flows: the frontend, each stack's layers, output and the stream it leaves, the
// downsampled output of the stacks, the ModernBERT branch's input, layers and output, and the encoder's output. The
// stacks attend as the device chooses; a last argument forces their attention, so that both are checked on a GPU. The
// dumps are those of the model, in <reference out dir>/<its general.name>/.
//
// usage: kanaria-encoder-check <model.gguf> <reference out dir> [gpu|cpu|device name] [flash|products]

#include <chrono>
#include <cstdio>
#include <optional>
#include <stdexcept>
#include <string>

#include "args.h"
#include "backend.h"
#include "compare.h"
#include "kanaria/encoder.h"
#include "kanaria/layout.h"
#include "npy.h"
#include "reference-dumps.h"
#include "weight-types.h"

using namespace kanaria;

namespace {

/** The attention the check's fifth argument forces, or none. */
std::optional<Attention> forced_attention(const std::vector<std::string> & args) {
    if (args.size() <= 4) return std::nullopt;
    if (args[4] == "flash") return Attention::Flash;
    if (args[4] == "products") return Attention::Products;
    throw std::runtime_error("the attention is flash or products, not " + args[4]);
}

/** The rows of a [n, ...] array of the dump from row `first`, `count` of them. */
std::vector<float> rows(const Npy & a, size_t first, size_t count) {
    const size_t width = a.f32.size() / (size_t) a.shape[0];
    return std::vector<float>(a.f32.begin() + (ptrdiff_t) (first * width), a.f32.begin() + (ptrdiff_t) ((first + count) * width));
}

}  // namespace

int main(int argc, char ** argv) {
    const std::vector<std::string> args = utf8_args(argc, argv);
    if (args.size() < 3) {
        std::fprintf(stderr, "usage: %s <model.gguf> <reference out dir> [gpu|cpu|device name] [flash|products]\n", args[0].c_str());
        return 2;
    }
    try {
        if (!takes_weights(args[1], layout, {"F32", "F16"}, "its bounds are those of float32 and half precision")) return 2;
        ggml_backend_t backend = init_backend(args.size() > 3 ? args[3] : "");
        std::printf("backend: %s\n", ggml_backend_name(backend));
        bool ok = true;
        {
            const ModelFile model(args[1], backend, layout);
            const Encoder encoder(model, backend, forced_attention(args));
            std::printf("encoder: %s\n", attention_name(encoder.attention()));
            ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
            for (const auto & d : reference_dumps(args[2], model)) {
                const Npy features = read_npy((d / "features.npy").u8string());
                Graph g;
                EncoderStages stages;
                ggml_tensor * out = encoder.build(g, features.f32, features.shape[0], &stages);
                std::vector<std::pair<std::string, ggml_tensor *>> named = {
                    {"frontend convolutions", stages.convs}, {"frontend ConvNeXt", stages.convnext}, {"frontend", stages.frontend}};
                std::vector<std::pair<std::string, std::vector<float>>> wanted = {{"frontend convolutions", read_npy((d / "convs.npy").u8string()).f32},
                                                                                  {"frontend ConvNeXt", read_npy((d / "convnext.npy").u8string()).f32},
                                                                                  {"frontend", read_npy((d / "frontend.npy").u8string()).f32}};
                for (size_t s = 0; s < stages.stacks.size(); s++) {
                    const Npy layers = read_npy((d / ("layers" + std::to_string(s) + ".npy")).u8string());
                    for (size_t l = 0; l < stages.layers[s].size(); l++) {
                        named.push_back({"stack " + std::to_string(s) + " layer " + std::to_string(l), stages.layers[s][l]});
                        wanted.push_back({named.back().first, rows(layers, l, 1)});
                    }
                    named.push_back({"stack " + std::to_string(s) + " output", stages.stacks[s]});
                    wanted.push_back({named.back().first, read_npy((d / ("stack" + std::to_string(s) + ".npy")).u8string()).f32});
                    if (s > 0) {
                        named.push_back({"stream after stack " + std::to_string(s), stages.streams[s - 1]});
                        wanted.push_back({named.back().first, read_npy((d / ("stream" + std::to_string(s) + ".npy")).u8string()).f32});
                    }
                }
                named.push_back({"downsampled", stages.downsampled});
                wanted.push_back({"downsampled", read_npy((d / "downsampled.npy").u8string()).f32});
                named.push_back({"branch input", stages.lm_input});
                wanted.push_back({"branch input", read_npy((d / "lm_input.npy").u8string()).f32});
                const Npy lm_layers = read_npy((d / "lm_layers.npy").u8string());
                for (size_t l = 0; l < stages.lm_layers.size(); l++) {
                    named.push_back({l == 0 ? std::string("branch embedding norm") : "branch layer " + std::to_string(l - 1), stages.lm_layers[l]});
                    wanted.push_back({named.back().first, rows(lm_layers, l, 1)});
                }
                named.push_back({"branch output", stages.lm_output});
                wanted.push_back({"branch output", read_npy((d / "lm_output.npy").u8string()).f32});
                named.push_back({"encoder output", out});
                wanted.push_back({"encoder output", read_npy((d / "encoded.npy").u8string()).f32});
                for (auto & n : named) g.output(n.second);
                const auto t0 = std::chrono::steady_clock::now();
                g.compute(backend, allocr);
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                std::printf("%s (%lld feature frames, %lld output frames, %.1f ms)\n", d.filename().u8string().c_str(), (long long) features.shape[0],
                            (long long) out->ne[1], ms);
                for (size_t i = 0; i < named.size(); i++) {
                    const std::vector<float> got = Graph::read(named[i].second);
                    if (got.size() != wanted[i].second.size()) {
                        std::printf("  %s: %zu values, the dump's %zu\n", named[i].first.c_str(), got.size(), wanted[i].second.size());
                        ok = false;
                        continue;
                    }
                    const Diff diff = compare(got, wanted[i].second);
                    print_diff("  " + named[i].first, diff);
                    // Measured on an Apple M5 on 2026-12-11, the least of every stage of 4 dumps: 105.8 dB on the CPU with
                    // F32 weights, 51.1 dB with F16, and 46 to 47 dB on Metal with either attention, whose matrix kernel
                    // rounds its inputs to half precision. A wrong layer falls far below.
                    ok = ok && diff.snr_db > 40;
                }
            }
            ggml_gallocr_free(allocr);
        }
        ggml_backend_free(backend);
        return ok ? 0 : 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
