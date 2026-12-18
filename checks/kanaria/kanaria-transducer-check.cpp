// Checks Kanaria's decoder, joiner and decodings against the model card's example and Parapper's beam search on each
// dump of reference/kanaria/dump.py, in the order data flows: the decoder on the dump's contexts, the joiner on the
// dump's encoder frames and decoder outputs, the greedy decoding and the beam search from the dump's encoder output
// against the dump's tokens, frames and texts and those of its beam/, on the CPU's copy of the decoding's tensors and
// on a GPU on the GPU too, then the whole path from the dump's audio to
// the text with each, which it also times. The encoder attends as the device chooses; a last argument forces its
// attention. The dumps are those of the model, in <reference out dir>/<its general.name>/.
//
// usage: kanaria-transducer-check <model.gguf> <reference out dir> [gpu|cpu|device name] [flash|products]

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string>

#include "args.h"
#include "backend.h"
#include "compare.h"
#include "kanaria/layout.h"
#include "kanaria/recognizer.h"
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

using Clock = std::chrono::steady_clock;

double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

std::string ids_text(const std::vector<int32_t> & ids) {
    std::string s;
    for (int32_t id : ids) s += " " + std::to_string(id);
    return s;
}

std::vector<int64_t> wide(const std::vector<int32_t> & v) {
    return std::vector<int64_t>(v.begin(), v.end());
}

/** The share of rows of two [rows, classes] arrays whose largest element is the same. */
double argmax_agreement(const std::vector<float> & a, const std::vector<float> & b, int classes) {
    const size_t rows = a.size() / (size_t) classes;
    size_t same = 0;
    for (size_t r = 0; r < rows; r++) {
        int ia = 0, ib = 0;
        for (int c = 1; c < classes; c++) {
            if (a[r * classes + c] > a[r * classes + ia]) ia = c;
            if (b[r * classes + c] > b[r * classes + ib]) ib = c;
        }
        same += ia == ib;
    }
    return rows == 0 ? 0 : (double) same / (double) rows;
}

/**
 * Whether a decoding's tokens, frames and text are the dump's, printed with what differs. With weights in half
 * precision, `half`, a token may come one frame from the dump's, which is printed and not required: two alignments of
 * the same tokens can score within that arithmetic. Measured on an Apple M5 on 2026-12-12 with F16 weights, on the CPU
 * and on Metal, the beam search put the 17th token of 12677001980660723842 on frame 120 and the 64th of long-45s on
 * frame 322, where Parapper's search puts them on 119 and 321; with F32 weights every frame is Parapper's.
 */
bool same_decoding(const char * what, const Recognizer & recognizer, const Decoding & got, const std::vector<int32_t> & ids,
                   const std::vector<int32_t> & frames, const std::string & text, bool half) {
    const std::string got_text = recognizer.text(got.ids);
    const bool same_ids = got.ids == ids, same_text = got_text == text;
    bool same_frames = got.frames == wide(frames), near_frames = same_ids;
    std::printf("  %s: ids %s, frames %s, text %s, %zu graphs\n", what, same_ids ? "equal" : "DIFFER", same_frames ? "equal" : "DIFFER",
                same_text ? "equal" : "DIFFERS", got.graphs);
    if (!same_ids) std::printf("    got%s\n    want%s\n", ids_text(got.ids).c_str(), ids_text(ids).c_str());
    for (size_t i = 0; same_ids && i < ids.size(); i++) {
        if (got.frames[i] == frames[i]) continue;
        std::printf("    token %zu (%d): frame %lld, want %d\n", i + 1, ids[i], (long long) got.frames[i], frames[i]);
        near_frames = near_frames && std::llabs(got.frames[i] - frames[i]) <= 1;
    }
    if (!same_text) std::printf("    got  %s\n    want %s\n", got_text.c_str(), text.c_str());
    return same_ids && same_text && (same_frames || (half && near_frames));
}

}  // namespace

int main(int argc, char ** argv) {
    const std::vector<std::string> args = utf8_args(argc, argv);
    if (args.size() < 3) {
        std::fprintf(stderr, "usage: %s <model.gguf> <reference out dir> [gpu|cpu|device name] [flash|products]\n", args[0].c_str());
        return 2;
    }
    try {
        if (!takes_weights(args[1], layout, {"F32", "F16"},
                           "its bounds are those of float32 and half precision, and it wants the official tokens")) {
            return 2;
        }
        ggml_backend_t backend = init_backend(args.size() > 3 ? args[3] : "");
        std::printf("backend: %s\n", ggml_backend_name(backend));
        bool ok = true;
        {
            Recognizer recognizer(args[1], backend, default_threads(), forced_attention(args));
            std::printf("encoder: %s\n", attention_name(recognizer.encoder().attention()));
            const Transducer & t = recognizer.transducer();
            const int width = t.width(), vocab = t.vocab();
            ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
            for (const auto & d : reference_dumps(args[2], recognizer.model())) {
                const Npy encoded = read_npy((d / "encoded.npy").u8string());
                const Npy contexts = read_npy((d / "decoder_contexts.npy").u8string());
                const Npy decoder_output = read_npy((d / "decoder_output.npy").u8string());
                const Npy joint_frames = read_npy((d / "joint_frames.npy").u8string());
                const Npy joint_steps = read_npy((d / "joint_steps.npy").u8string());
                const Npy joint_output = read_npy((d / "joint_output.npy").u8string());
                const Npy audio = read_npy((d / "audio.npy").u8string());
                std::printf("%s (%.2f s, %lld frames, %lld decoder contexts, %lld joiner evaluations)\n", d.filename().u8string().c_str(),
                            (double) audio.f32.size() / recognizer.sample_rate(), (long long) encoded.shape[0], (long long) contexts.shape[0],
                            (long long) joint_frames.shape[0]);

                // The decoder on the dump's contexts.
                std::vector<Context> heard;
                for (size_t i = 0; i < contexts.i32.size(); i += 2) heard.push_back({contexts.i32[i], contexts.i32[i + 1]});
                Graph gd;
                ggml_tensor * dec = t.decoder(gd, heard);
                gd.output(dec);
                gd.compute(backend, allocr);
                const Diff dd = compare(Graph::read(dec), decoder_output.f32);
                print_diff("  decoder", dd);

                // The joiner on the dump's encoder frames and decoder outputs.
                Graph gj;
                const int64_t k = (int64_t) joint_frames.i32.size();
                ggml_tensor * f = ggml_get_rows(gj.ctx(), gj.input(encoded.f32, width, encoded.shape[0]), gj.input(joint_frames.i32, k));
                ggml_tensor * p = ggml_get_rows(gj.ctx(), gj.input(decoder_output.f32, width, decoder_output.shape[0]), gj.input(joint_steps.i32, k));
                ggml_tensor * logits = t.joiner(gj.ctx(), f, p);
                gj.output(logits);
                gj.compute(backend, allocr);
                const std::vector<float> got = Graph::read(logits);
                const Diff dj = compare(got, joint_output.f32);
                print_diff("  joiner logits", dj);
                std::printf("  argmax agreement: %.4f\n", argmax_agreement(got, joint_output.f32, vocab));
                // Measured on an Apple M5 on 2026-12-11: the decoder 132 dB and the joiner 130 dB on the CPU with F32
                // weights, 65 dB and 69 dB with F16, and 68 to 74 dB on Metal. A wrong group or tap falls far below.
                ok = ok && dd.snr_db > 40 && dj.snr_db > 40;

                // Each decoding from the dump's encoder output.
                const std::vector<int32_t> ids = read_npy((d / "ids.npy").u8string()).i32, frames = read_npy((d / "frames.npy").u8string()).i32;
                const std::vector<int32_t> beam_ids = read_npy((d / "beam" / "ids.npy").u8string()).i32;
                const std::vector<int32_t> beam_frames = read_npy((d / "beam" / "frames.npy").u8string()).i32;
                const std::string text = dump_text(d / "text.txt"), beam_text = dump_text(d / "beam" / "text.txt");
                const bool half = recognizer.model().tensor("joint.out.weight")->type != GGML_TYPE_F32;
                std::vector<DecodeOn> places{DecodeOn::Cpu};
                if (!recognizer.on_cpu()) places.push_back(DecodeOn::Device);
                for (const DecodeOn on : places) {
                    const std::string where = on == DecodeOn::Cpu ? " on the cpu" : " on the device";
                    ok = same_decoding(("greedy decoding" + where).c_str(), recognizer, recognizer.decode(encoded.f32, DecodingKind::Greedy, on), ids,
                                       frames, text, half) && ok;
                    const Decoding beam = recognizer.decode(encoded.f32, DecodingKind::Beam, on);
                    ok = same_decoding(("beam search" + where).c_str(), recognizer, beam, beam_ids, beam_frames, beam_text, half) && ok;
                    std::printf("    score %.6f\n", beam.score);
                }

                // The whole path with each decoding, timed after a first run that builds Metal's pipelines.
                recognizer.recognize(audio.f32);
                const auto t0 = Clock::now();
                const std::vector<float> path = recognizer.encode(audio.f32);
                const auto t1 = Clock::now();
                const Decoding greedy = recognizer.decode(path, DecodingKind::Greedy, DecodeOn::Cpu);
                const auto t2 = Clock::now();
                const Decoding searched = recognizer.decode(path, DecodingKind::Beam, DecodeOn::Cpu);
                const auto t3 = Clock::now();
                const bool same = recognizer.text(greedy.ids) == text && recognizer.text(searched.ids) == beam_text;
                std::printf("  audio to text: frontend and encoder %.1f ms, greedy %.1f ms (%zu graphs), beam %.1f ms (%zu graphs); texts %s\n",
                            ms(t0, t1), ms(t1, t2), greedy.graphs, ms(t2, t3), searched.graphs, same ? "equal" : "DIFFER");
                ok = ok && same;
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
