// Times Kanaria's frontend, encoder and decoding on reference audio. One untimed recognition of each input warms the
// device. Each JSON line is one measured run; core_total_ms excludes input loading and model loading.
//
// The decoding computes on the CPU's copy of its tensors (cpu) or on the model's device (device).
//
// usage: kanaria-timing <model.gguf> <gpu|cpu|device name> <greedy|beam> <cpu|device> <runs> <dump dir>...

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <stdexcept>

#include "args.h"
#include "backend.h"
#include "json.h"
#include "kanaria/recognizer.h"
#include "npy.h"

using namespace kanaria;

namespace {

using Clock = std::chrono::steady_clock;

double ms(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

}  // namespace

int main(int argc, char ** argv) {
    const auto args = utf8_args(argc, argv);
    if (args.size() < 7 || (args[3] != "greedy" && args[3] != "beam") || (args[4] != "cpu" && args[4] != "device")) {
        std::fprintf(stderr, "usage: %s <model.gguf> <gpu|cpu|device name> <greedy|beam> <cpu|device> <runs> <dump dir>...\n", args[0].c_str());
        return 2;
    }
    try {
        const DecodingKind kind = args[3] == "beam" ? DecodingKind::Beam : DecodingKind::Greedy;
        const DecodeOn on = args[4] == "cpu" ? DecodeOn::Cpu : DecodeOn::Device;
        const int runs = std::stoi(args[5]);
        if (runs < 1) throw std::runtime_error("runs must be positive");
        std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend(init_backend(args[2]), ggml_backend_free);
        Recognizer recognizer(args[1], backend.get(), default_threads());
        std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> allocator(
            ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend.get())), ggml_gallocr_free);
        for (size_t a = 6; a < args.size(); a++) {
            const auto dir = std::filesystem::u8path(args[a]);
            const auto audio = read_npy((dir / "audio.npy").u8string()).f32;
            for (int run = -1; run < runs; run++) {
                const auto start = Clock::now();
                const auto heard = recognizer.frontend().with_edges(audio);
                const auto features = recognizer.frontend().features(heard);
                const auto frontend_end = Clock::now();
                Graph graph;
                auto * encoded = recognizer.encoder().build(graph, features, recognizer.frontend().frames(heard.size()));
                graph.output(encoded);
                const auto build_end = Clock::now();
                graph.compute(backend.get(), allocator.get());
                const auto compute_end = Clock::now();
                const auto output = Graph::read(encoded);
                const auto read_end = Clock::now();
                const auto decoding = recognizer.decode(output, kind, on);
                const auto decode_end = Clock::now();
                const auto text = recognizer.text(decoding.ids);
                const auto end = Clock::now();
                if (run < 0) continue;
                std::printf("{\"input\":%s,\"device\":%s,\"decoding\":%s,\"decode_on\":%s,\"run\":%d,\"audio_seconds\":%.4f,\"core_total_ms\":%.4f,"
                            "\"frontend_ms\":%.4f,\"encoder_build_ms\":%.4f,\"encoder_compute_ms\":%.4f,\"encoder_read_ms\":%.4f,"
                            "\"decoder_ms\":%.4f,\"graphs\":%zu,\"tokens\":%zu,\"text\":%s}\n",
                            json_string(dir.filename().u8string()).c_str(), json_string(ggml_backend_name(backend.get())).c_str(),
                            json_string(args[3]).c_str(), json_string(args[4]).c_str(), run, (double) audio.size() / recognizer.sample_rate(), ms(start, end),
                            ms(start, frontend_end), ms(frontend_end, build_end), ms(build_end, compute_end), ms(compute_end, read_end),
                            ms(read_end, decode_end), decoding.graphs, decoding.ids.size(), json_string(text).c_str());
                std::fflush(stdout);
            }
        }
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
