// Checks Haas-ja-v1.5 against offline F32 reference tensors: the encoder from the dump's mel features, the
// projection from its encoded frames, then KDA and the joint from its projected frames, and the greedy tokens.
// Give it the same prefix, mode and optional raw float32 voiceprint used for the reference.
//
// usage: fastconformer-haas-check <model.gguf> <dump-prefix> <verbatim|intended> [cpu|gpu|device name] [voiceprint.f32]

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>

#include "args.h"
#include "backend.h"
#include "compare.h"
#include "fastconformer/decoder-step.h"
#include "fastconformer/layout.h"
#include "fastconformer/recognizer.h"
#include "fastconformer/vocabulary.h"
#include "ggml-cpp.h"
#include "npy.h"
#include "weight-types.h"

using namespace fastconformer;

namespace {

/** The default boost counts distinct words. An explicit alpha stays fixed. */
void check_vocabulary() {
    std::vector<std::string> entries = {"Haas＝ハース、はあす", "Haas=ハアス，はーす"};
    const Vocabulary words(entries, 2, true, true);
    if (words.words().size() != 1 || words.words().front().readings.size() != 4) throw std::runtime_error("Japanese separators differ");
    for (const auto & [count, want] : std::vector<std::pair<size_t, float>>{{20, 2}, {21, 1.99f}, {100, 1.63f}, {500, 1.25f}, {501, 1.25f}}) {
        while (entries.size() <= count) entries.push_back("word" + std::to_string(entries.size()));
        if (Vocabulary(entries, 2, true, true).alpha() != want) throw std::runtime_error("wrong boost for " + std::to_string(count) + " words");
    }
    if (Vocabulary(entries, 3, true).alpha() != 3) throw std::runtime_error("explicit boost was reduced");
}

Npy matrix(const std::string & path, int width, int64_t rows = 0) {
    Npy data = read_npy(path);
    if (data.f32.empty() || data.shape.size() != 2 || data.shape[1] != width || (rows && data.shape[0] != rows)) {
        throw std::runtime_error(path + " does not hold the expected float32 matrix");
    }
    return data;
}

/** The dump records the raw joint logits, so its label and duration argmaxes give the inputs of the next row. */
bool check_logits(const Recognizer & r, ggml_backend_t backend, int mode, const Npy & projected, const Npy & logits, double threshold) {
    const int blank = r.decoder("greedy").blank(), hidden = r.joint().hidden(), width = r.joint().outputs();
    const auto durations = r.model().i32_array("fastconformer.decoder.tdt.durations");
    const uint32_t limit = r.model().u32("fastconformer.decoder.tdt.max_symbols");
    DecoderStep step(r.prediction(), r.joint(), backend, 1, mode);
    PredictionState state = r.prediction().initial_state();
    int32_t label = blank;
    int64_t frame = 0, worst_row = 0;
    uint32_t repeats = 0;
    std::vector<float> got;
    Diff worst;
    for (int64_t row = 0; row < logits.shape[0]; row++) {
        if (frame >= projected.shape[0]) throw std::runtime_error("logits.npy continues past the projected frames");
        const auto start = projected.f32.begin() + frame * hidden;
        step.compute(label, state, std::vector<float>(start, start + hidden));
        step.logits(got);
        const float * want = logits.f32.data() + row * width;
        const Diff diff = compare(got.data(), want, (size_t) width);
        if (row == 0) print_diff("  KDA and joint, initial blank", diff);
        if (keep_worst(worst, diff)) worst_row = row;

        // On a blank the joint uses the same prediction at the next frame, so replay the same label and state.
        const int next = first_argmax(want, blank + 1);
        const int duration = durations[(size_t) first_argmax(want + blank + 1, (int) durations.size())];
        if (next != blank) {
            label = next;
            state = step.state();
            repeats++;
        }
        if (duration || next == blank || repeats >= limit) {
            frame += std::max(1, duration);
            repeats = 0;
        }
    }
    if (frame < projected.shape[0]) throw std::runtime_error("logits.npy ends before the last projected frame");
    print_diff("  KDA and joint, worst row " + std::to_string(worst_row), worst);
    return worst.snr_db > threshold;
}

}  // namespace

int main(int argc, char ** argv) {
    const auto args = utf8_args(argc, argv);
    if (args.size() < 4 || args.size() > 6) {
        std::fprintf(stderr, "usage: %s <model.gguf> <dump-prefix> <verbatim|intended> [cpu|gpu|device name] [voiceprint.f32]\n", args[0].c_str());
        return 2;
    }
    try {
        check_vocabulary();
        if (!takes_weights(args[1], layout, {"F32"}, "the reference is an F32 dump")) return 2;
        ggml_backend_ptr backend(init_backend(args.size() > 4 ? args[4] : "cpu"));
        Recognizer r(args[1], backend.get(), default_threads());
        const auto tags = r.model().str_array("fastconformer.modes.tags");
        const auto tag = std::find(tags.begin(), tags.end(), args[3]);
        const int mode = args[3] == r.model().str("fastconformer.modes.default") ? -1 : (int) (tag - tags.begin());
        if (mode >= (int) tags.size()) throw std::runtime_error("unknown mode " + args[3]);
        std::vector<float> voiceprint;
        if (args.size() == 6) {
            voiceprint.resize((size_t) r.model().size("fastconformer.speaker.embedding_dim"));
            std::ifstream file(std::filesystem::u8path(args[5]), std::ios::binary);
            if (!file.read((char *) voiceprint.data(), (std::streamsize) (voiceprint.size() * sizeof(float))) || file.peek() != EOF) {
                throw std::runtime_error("cannot read exactly one voiceprint from " + args[5]);
            }
        }

        const std::string & prefix = args[2];
        const Npy mel = matrix(prefix + "mel.npy", r.frontend().mels());
        const int64_t frames = r.encoder().subsampled_frames(mel.shape[0]);
        const int d = r.encoder().d_model();
        const Npy sub = matrix(prefix + "subsampled.npy", d, frames), enc = matrix(prefix + "encoded.npy", d, frames);
        const Npy proj = matrix(prefix + "projected.npy", r.joint().hidden(), frames);
        const Npy logits = matrix(prefix + "logits.npy", r.joint().outputs());
        const Npy tokens = read_npy(prefix + "tokens.npy");
        if (tokens.shape != std::vector<int64_t>{(int64_t) tokens.i32.size()}) throw std::runtime_error("expected int32 tokens.npy");
        std::printf("%s, %s, %lld frames, %lld joint evaluations\n", ggml_backend_name(backend.get()), args[3].c_str(),
                    (long long) frames, (long long) logits.shape[0]);

        Graph g;
        EncoderStages stages;
        ggml_tensor * encoded = r.encoder().build(g, mel.f32, mel.shape[0], &stages, voiceprint);
        ggml_tensor * projected = r.project(g.ctx(), g.input(enc.f32, d, frames));
        g.output(encoded);
        g.output(stages.subsampled);
        g.output(projected);
        ggml_gallocr_ptr allocator(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend.get())));
        g.compute(backend.get(), allocator.get());
        const Diff ds = compare(Graph::read(stages.subsampled), sub.f32);
        const Diff de = compare(Graph::read(encoded), enc.f32);
        const Diff dp = compare(Graph::read(projected), proj.f32);
        print_diff("  subsampling", ds);
        print_diff("  encoder", de);
        print_diff("  encoder projection", dp);

        // As in the FastConformer encoder and transducer checks, GPU matrix products stage inputs in half precision.
        const bool cpu = r.on_cpu();
        const double encoder_db = cpu ? 80 : 25, step_db = cpu ? 80 : 40;
        const bool steps = check_logits(r, backend.get(), mode, proj, logits, step_db);
        bool ok = ds.snr_db > encoder_db && de.snr_db > encoder_db && dp.snr_db > step_db && steps;
        for (DecodeOn on : {DecodeOn::Device, DecodeOn::Cpu}) {
            if (cpu && on == DecodeOn::Cpu) continue;
            const Decoding greedy = r.decoding(proj.f32, "greedy", on, {}, mode);
            const bool same = greedy.ids == tokens.i32;
            std::printf("  greedy tokens on %s: %zu, %s\n", on == DecodeOn::Cpu ? "CPU copy" : "device", greedy.ids.size(),
                        same ? "equal" : "DIFFER");
            ok = ok && same;
        }
        return ok ? 0 : 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
