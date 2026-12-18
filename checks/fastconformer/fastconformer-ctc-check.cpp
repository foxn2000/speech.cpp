// Checks FastConformer's CTC head and its greedy decoding against NeMo on each dump of reference/fastconformer/dump.py,
// in the order data flows: the head on the dump's encoder output against NeMo's log-probabilities and frame labels,
// the decoding and the detokenization of the head's output, then the whole path from the dump's audio to the text,
// which it also times. The dumps are those of the model, in <reference out dir>/<its general.name>/.
//
// usage: fastconformer-ctc-check <model.gguf> <reference out dir> [gpu|cpu|device name]

#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>

#include "args.h"
#include "backend.h"
#include "compare.h"
#include "reference-dumps.h"
#include "fastconformer/layout.h"
#include "fastconformer/recognizer.h"
#include "npy.h"
#include "weight-types.h"

using namespace fastconformer;

namespace {

using Clock = std::chrono::steady_clock;

double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

/** The log-softmax of each row of `logits` ([rows, classes] row-major), in double precision. */
std::vector<float> log_softmax(const std::vector<float> & logits, int classes) {
    std::vector<float> out(logits.size());
    for (size_t r = 0; r < logits.size() / (size_t) classes; r++) {
        const float * row = &logits[r * classes];
        double top = row[0];
        for (int c = 1; c < classes; c++) top = std::max(top, (double) row[c]);
        double sum = 0;
        for (int c = 0; c < classes; c++) sum += std::exp((double) row[c] - top);
        const double log_sum = top + std::log(sum);
        for (int c = 0; c < classes; c++) out[r * classes + c] = (float) ((double) row[c] - log_sum);
    }
    return out;
}

/** The frames of `logits` ([frames, classes] row-major) whose argmax is not `labels`' label of the frame. */
size_t labels_differ(const std::vector<float> & logits, const std::vector<int32_t> & labels, int classes) {
    size_t differ = 0;
    for (size_t t = 0; t < labels.size(); t++) differ += first_argmax(&logits[t * (size_t) classes], classes) != labels[t];
    return differ;
}

std::string ids_text(const std::vector<int32_t> & ids) {
    std::string s;
    for (int32_t id : ids) s += " " + std::to_string(id);
    return s;
}

}  // namespace

int main(int argc, char ** argv) {
    const std::vector<std::string> args = utf8_args(argc, argv);
    if (args.size() < 3) {
        std::fprintf(stderr, "usage: %s <model.gguf> <reference out dir> [gpu|cpu|device name]\n", args[0].c_str());
        return 2;
    }
    try {
        if (!takes_weights(args[1], layout, {"F32", "F16"},
                           "its bounds are those of float32 and half precision, and it wants NeMo's tokens")) {
            return 2;
        }
        ggml_backend_t backend = init_backend(args.size() > 3 ? args[3] : "");
        std::printf("backend: %s\n", ggml_backend_name(backend));
        bool ok = true;
        {
            Recognizer recognizer(args[1], backend, default_threads());
            if (recognizer.transducer()) throw std::runtime_error(args[1] + " decodes with a transducer, which fastconformer-transducer-check checks");
            const CtcHead & head = recognizer.ctc();
            const int outputs = head.outputs();
            const std::string name = recognizer.decodings().front();
            ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
            for (const auto & d : reference_dumps(args[2], recognizer.model())) {
                const Npy encoded = read_npy((d / "encoded.npy").u8string());
                const Npy log_probs = read_npy((d / "log_probs.npy").u8string());
                const Npy frame_labels = read_npy((d / "frame_labels.npy").u8string());
                const Npy audio = read_npy((d / "audio.npy").u8string());
                const std::vector<int32_t> want_ids = read_npy((d / "ids.npy").u8string()).i32;
                const std::string want_text = dump_text(d / "text.txt");
                std::printf("%s (%.2f s, %zu frames, %zu tokens)\n", d.filename().u8string().c_str(),
                            (double) audio.f32.size() / recognizer.sample_rate(), frame_labels.i32.size(), want_ids.size());

                // The head on the dump's encoder output.
                Graph g;
                ggml_tensor * logits = head.build(g.ctx(), g.input(encoded.f32, encoded.shape[1], encoded.shape[0]));
                g.output(logits);
                g.compute(backend, allocr);
                const std::vector<float> got = Graph::read(logits);
                const Diff dh = compare(log_softmax(got, outputs), log_probs.f32);
                print_diff("  head log-probabilities", dh);
                const size_t differ = labels_differ(got, frame_labels.i32, outputs);
                std::printf("  frame labels: %zu of %zu differ from NeMo's\n", differ, frame_labels.i32.size());
                // Measured on an Apple M5 on 2026-12-11 with KLab-ASR-v1.0: 129 to 130 dB on the CPU with F32 weights,
                // 75 dB with F16, and 87 dB on Metal with either. A wrong matrix or bias falls far below.
                ok = ok && dh.snr_db > 40;

                // The decoding and its text from the head's output on the dump's encoder output.
                const Decoding decoding = recognizer.decoding(got, name);
                const std::string text = recognizer.detokenizer().text(decoding.ids);
                std::printf("  %s decoding: ids %s, text %s\n", name.c_str(), decoding.ids == want_ids ? "equal" : "DIFFER",
                            text == want_text ? "equal" : "DIFFERS");
                if (decoding.ids != want_ids) std::printf("    got%s\n    want%s\n", ids_text(decoding.ids).c_str(), ids_text(want_ids).c_str());
                if (text != want_text) std::printf("    got  %s\n    want %s\n", text.c_str(), want_text.c_str());
                ok = ok && decoding.ids == want_ids && text == want_text;

                // The whole path, timed after a first run that builds Metal's pipelines.
                recognizer.recognize(audio.f32, name);
                const auto t0 = Clock::now();
                int64_t frames = 0;
                const std::vector<float> features = recognizer.features(audio.f32, frames);
                const auto t1 = Clock::now();
                const std::vector<float> path_logits = recognizer.encode(features, frames);
                const auto t2 = Clock::now();
                const Decoding path = recognizer.decoding(path_logits, name);
                const auto t3 = Clock::now();
                const std::string path_text = recognizer.detokenizer().text(path.ids);
                std::printf("  audio to text: frontend %.1f ms, encoder %.1f ms, decoding %.1f ms; ids %s, text %s\n", ms(t0, t1), ms(t1, t2),
                            ms(t2, t3), path.ids == want_ids ? "equal" : "DIFFER", path_text == want_text ? "equal" : "DIFFERS");
                if (path_text != want_text) std::printf("    got  %s\n    want %s\n", path_text.c_str(), want_text.c_str());
                ok = ok && path_text == want_text;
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
