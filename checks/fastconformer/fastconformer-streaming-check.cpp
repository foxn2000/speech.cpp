// Checks a cache-aware streaming FastConformer against NeMo's cache-aware streaming on each dump of
// reference/fastconformer/dump_streaming.py, in the order data flows: the chunks the features are cut into, the
// subsampling, every conformer layer and the output of each chunk, computed chunk by chunk with the caches from the
// dump's features; the language prompt on the dump's encoder output; and the greedy decoding of the dump's prompted
// output, whose tokens and text must be NeMo's. The dumps are those of the model, in <reference out dir>/<its
// general.name>/.
//
// usage: fastconformer-streaming-check <model.gguf> <reference out dir> [gpu|cpu|device name]

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <limits>

#include "args.h"
#include "backend.h"
#include "compare.h"
#include "reference-dumps.h"
#include "fastconformer/layout.h"
#include "fastconformer/recognizer.h"
#include "json-reader.h"
#include "npy.h"
#include "weight-types.h"

using namespace fastconformer;

namespace {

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

std::vector<int64_t> ints(const Npy & npy) {
    std::vector<int64_t> out;
    for (int32_t v : npy.i32) out.push_back(v);
    return out;
}

}  // namespace

int main(int argc, char ** argv) {
    const std::vector<std::string> args = utf8_args(argc, argv);
    if (args.size() < 3) {
        std::fprintf(stderr, "usage: %s <model.gguf> <reference out dir> [gpu|cpu|device name]\n", args[0].c_str());
        return 2;
    }
    try {
        if (!takes_weights(args[1], layout, {"F32", "F16"}, "its thresholds are those of float32 and half precision")) return 2;
        ggml_backend_t backend = init_backend(args.size() > 3 ? args[3] : "");
        std::printf("backend: %s\n", ggml_backend_name(backend));
        bool ok = true;
        {
            Recognizer recognizer(args[1], backend, 4);
            const Encoder & encoder = recognizer.encoder();
            if (!encoder.streaming()) throw std::runtime_error(args[1] + " is not a streaming model");
            const ModelFile & model = recognizer.model();
            // The thresholds of the encoder check, whose arithmetic this is, chunk by chunk.
            const bool float32 = is_cpu_backend(backend) && model.tensor("blk.0.ff1_up.weight")->type == GGML_TYPE_F32;
            const double threshold_db = float32 ? 90 : 25;
            std::printf("encoder output and prompt threshold: %.0f dB\n", threshold_db);
            // The prompt each BCP 47 tag of a locale takes: the locale's own, with a script or an extension too, and for
            // the language alone the first of its locales.
            const std::vector<std::string> locales = model.str_array("fastconformer.prompt.locales");
            const std::vector<int32_t> ids = model.i32_array("fastconformer.prompt.ids");
            bool prompts = true;
            for (size_t i = 0; i < locales.size(); i++) {
                const std::string language = locales[i].substr(0, locales[i].find('-')), region = locales[i].substr(locales[i].find('-') + 1);
                const bool first = std::find_if(locales.begin(), locales.begin() + (long) i, [&](const std::string & l) {
                                       return l.substr(0, l.find('-')) == language;
                                   }) == locales.begin() + (long) i;
                for (const std::string & tag : {locales[i], language + "-Latn-" + region, locales[i] + "-u-ca-gregory", language + "-" + region}) {
                    prompts = prompts && recognizer.prompt(tag) == ids[i];
                }
                if (first) prompts = prompts && recognizer.prompt(language) == ids[i];
            }
            std::printf("the prompts of %zu locales: %s\n", locales.size(), prompts ? "each tag of a locale takes its own" : "a tag takes ANOTHER");
            ok = ok && prompts;
            ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
            std::unique_ptr<EncoderCaches> caches = encoder.caches();
            const size_t width = (size_t) encoder.d_model();
            for (const auto & d : reference_dumps(args[2], model)) {
                const Npy features = read_npy((d / "features.npy").u8string());
                const int64_t frames = features.shape[0];
                // The frontend on the audio the model hears, with the silence it appends and the frame of zeros after it.
                int64_t our_frames = 0;
                const std::vector<float> ours = recognizer.features(read_npy((d / "audio.npy").u8string()).f32, our_frames);
                const bool same_frames = our_frames == frames;
                std::printf("%s: %lld frames of features%s\n", d.filename().u8string().c_str(), (long long) our_frames,
                            same_frames ? ", as NeMo's" : ", NOT as NeMo's");
                ok = ok && same_frames;
                // The frontend computes on the host in double precision on every backend; the frontend check's bound.
                if (same_frames) {
                    const Diff df = compare(ours, features.f32);
                    print_diff("  features", df);
                    ok = ok && df.snr_db > 90;
                }
                std::vector<std::filesystem::path> settings;
                for (const auto & e : std::filesystem::directory_iterator(d)) {
                    if (e.is_directory() && std::filesystem::exists(e.path() / "chunk_start.npy")) settings.push_back(e.path());
                }
                std::sort(settings.begin(), settings.end());
                for (const auto & s : settings) {
                    const int chunk_ms = std::stoi(s.filename().u8string());
                    const int chunk_frames = chunk_ms / recognizer.frame_ms();
                    std::printf("%s %d ms (%lld frames of features)\n", d.filename().u8string().c_str(), chunk_ms, (long long) frames);
                    const std::vector<ChunkInput> chunks = encoder.chunks(frames, chunk_frames);
                    const std::vector<int64_t> starts = ints(read_npy((s / "chunk_start.npy").u8string()));
                    const std::vector<int64_t> fresh = ints(read_npy((s / "chunk_new.npy").u8string()));
                    const std::vector<int64_t> cached = ints(read_npy((s / "chunk_cached.npy").u8string()));
                    const std::vector<int64_t> drops = ints(read_npy((s / "chunk_drop.npy").u8string()));
                    bool cut = chunks.size() == starts.size();
                    for (size_t c = 0; cut && c < chunks.size(); c++) {
                        cut = chunks[c].start == starts[c] && chunks[c].fresh == fresh[c] && chunks[c].cached == cached[c] && chunks[c].drop == drops[c];
                    }
                    std::printf("  chunks: %zu, %s\n", chunks.size(), cut ? "cut as NeMo cuts them" : "NOT cut as NeMo cuts them");
                    ok = ok && cut;
                    if (!cut) continue;

                    const Npy subsampled = read_npy((s / "subsampled.npy").u8string());
                    const Npy layers = read_npy((s / "layers.npy").u8string());
                    const Npy encoded = read_npy((s / "encoded.npy").u8string());
                    const size_t n_layers = (size_t) layers.shape[0], t = (size_t) encoded.shape[0];
                    std::vector<float> got_sub, got_out;
                    std::vector<std::vector<float>> got_layers(n_layers);
                    caches->reset();
                    for (const ChunkInput & chunk : chunks) {
                        Graph g;
                        EncoderStages stages;
                        ggml_tensor * out = encoder.build_chunk(g, features.f32, chunk, *caches, &stages);
                        g.output(out);
                        g.output(stages.subsampled);
                        for (ggml_tensor * l : stages.layers) g.output(l);
                        g.compute(backend, allocr);
                        const std::vector<float> sub = Graph::read(stages.subsampled), y = Graph::read(out);
                        got_sub.insert(got_sub.end(), sub.begin(), sub.end());
                        got_out.insert(got_out.end(), y.begin(), y.end());
                        for (size_t l = 0; l < n_layers && l < stages.layers.size(); l++) {
                            const std::vector<float> r = Graph::read(stages.layers[l]);
                            got_layers[l].insert(got_layers[l].end(), r.begin(), r.end());
                        }
                    }
                    ok = ok && got_out.size() == t * width && got_sub.size() == (size_t) subsampled.shape[0] * width;
                    if (got_out.size() != t * width) {
                        std::printf("  encoder output: %zu frames, NeMo's %zu\n", got_out.size() / width, t);
                        continue;
                    }
                    print_diff("  subsampling", compare(got_sub, subsampled.f32));
                    for (size_t l = 0; l < n_layers; l++) {
                        print_diff("  layer " + std::to_string(l), compare(got_layers[l].data(), &layers.f32[l * t * width], t * width));
                    }
                    const Diff de = compare(got_out, encoded.f32);
                    print_diff("  encoder output", de);
                    ok = ok && de.snr_db > threshold_db;

                    for (const auto & e : std::filesystem::directory_iterator(s)) {
                        if (!e.is_directory() || !std::filesystem::exists(e.path() / "projected.npy")) continue;
                        const std::string language = e.path().filename().u8string();
                        const Npy projected = read_npy((e.path() / "projected.npy").u8string());
                        // The prompt from the dump's encoder output, so that its error is its own.
                        Graph g;
                        ggml_tensor * x = g.input(encoded.f32, (int64_t) width, (int64_t) t);
                        ggml_tensor * prompted = encoder.prompt(g.ctx(), x, recognizer.prompt(language));
                        ggml_tensor * joint_input = recognizer.joint().project_encoder(g.ctx(), g.input(projected.f32, (int64_t) width, (int64_t) t));
                        g.output(prompted);
                        g.output(joint_input);
                        g.compute(backend, allocr);
                        const std::vector<float> joint_frames_in = Graph::read(joint_input);
                        const Diff dp = compare(Graph::read(prompted), projected.f32);
                        print_diff("  " + language + " prompt", dp);
                        ok = ok && dp.snr_db > threshold_db;

                        // The joint on NeMo's prompted frames and prediction outputs, at each of its evaluations. As in
                        // the transducer check, whose bound this is, a wrong projection or activation falls far below.
                        const Npy pred_output = read_npy((e.path() / "pred_output.npy").u8string());
                        const Npy joint_frames = read_npy((e.path() / "joint_frames.npy").u8string());
                        const Npy joint_steps = read_npy((e.path() / "joint_steps.npy").u8string());
                        const Npy joint_output = read_npy((e.path() / "joint_output.npy").u8string());
                        const int classes = (int) joint_output.shape[1];
                        const int64_t evaluations = (int64_t) joint_frames.i32.size();
                        Graph j;
                        ggml_tensor * frames_in = ggml_get_rows(j.ctx(), j.input(joint_frames_in, joint_input->ne[0], joint_input->ne[1]),
                                                                j.input(joint_frames.i32, evaluations));
                        ggml_tensor * steps_in = recognizer.joint().project_prediction(
                            j.ctx(), j.input(pred_output.f32, pred_output.shape[1], pred_output.shape[0]));
                        steps_in = ggml_get_rows(j.ctx(), steps_in, j.input(joint_steps.i32, evaluations));
                        ggml_tensor * logits = recognizer.joint().build(j.ctx(), frames_in, steps_in);
                        j.output(logits);
                        j.compute(backend, allocr);
                        const std::vector<float> got = log_softmax(Graph::read(logits), classes);
                        const Diff dj = compare(got, joint_output.f32);
                        print_diff("  " + language + " joint log-probabilities", dj);
                        ok = ok && dj.snr_db > 40;
                        // The decoding of NeMo's prompted output, whose tokens are NeMo's exactly.
                        const Decoding decoding = recognizer.decoding(joint_frames_in);
                        const std::vector<int32_t> ids = read_npy((e.path() / "ids.npy").u8string()).i32;
                        bool same_ids = decoding.ids == ids;
                        // Where the decodings part, NeMo's choice at that evaluation may be one whose margin over the
                        // decoding's is smaller than the device's error in the log-probabilities of that evaluation: a near
                        // tie, which rounding decides either way, reported and taken; any other parting fails. The parting
                        // is the evaluation at the earlier frame of the two decodings' first differing tokens, after as many
                        // tokens as they share, where the decoding chose its token if it emitted it on that frame and the
                        // blank otherwise. The decoding runs on the CPU, so on a GPU its choice there can differ from the
                        // argmax of this device's joint.
                        bool near_tie = false;
                        if (!same_ids) {
                            size_t first = 0;
                            while (first < ids.size() && first < decoding.ids.size() && ids[first] == decoding.ids[first]) first++;
                            const int blank = classes - 1;
                            std::vector<int64_t> nemo_frames;
                            for (int64_t v = 0; v < evaluations; v++) {
                                const float * row = &joint_output.f32[(size_t) (v * classes)];
                                if (std::max_element(row, row + classes) - row != blank) nemo_frames.push_back(joint_frames.i32[(size_t) v]);
                            }
                            const int64_t none = std::numeric_limits<int64_t>::max();
                            const int64_t nemo_frame = first < nemo_frames.size() ? nemo_frames[first] : none;
                            const int64_t our_frame = first < decoding.frames.size() ? decoding.frames[first] : none;
                            const int64_t frame = std::min(nemo_frame, our_frame);
                            int64_t at = -1;
                            size_t emitted = 0;
                            for (int64_t v = 0; v < evaluations && at < 0; v++) {
                                if (joint_frames.i32[(size_t) v] == frame && emitted == first) at = v;
                                const float * row = &joint_output.f32[(size_t) (v * classes)];
                                emitted += std::max_element(row, row + classes) - row != blank;
                            }
                            if (at >= 0) {
                                const float * want = &joint_output.f32[(size_t) (at * classes)];
                                const float * ours = &got[(size_t) (at * classes)];
                                const int64_t nemo_label = std::max_element(want, want + classes) - want;
                                const int64_t our_label = our_frame == frame ? decoding.ids[first] : blank;
                                double error = 0;
                                for (int c = 0; c < classes; c++) error = std::max(error, std::fabs((double) want[c] - ours[c]));
                                const double margin = (double) want[nemo_label] - want[our_label];
                                near_tie = our_label != nemo_label && margin < error;
                                std::printf("    token %zu, at frame %d: NeMo's %lld leads this device's %lld by %.4f, its error there %.4f%s\n", first,
                                            joint_frames.i32[(size_t) at], (long long) nemo_label, (long long) our_label, margin, error,
                                            near_tie ? ": a near tie" : "");
                            }
                        }
                        const JsonValue meta = parse_json(dump_text(e.path() / "meta.json"));
                        const JsonValue * stripped = meta.member("text_stripped");
                        if (!stripped) throw std::runtime_error((e.path() / "meta.json").u8string() + " lacks text_stripped");
                        const std::string text = recognizer.text(decoding), expected = stripped->text;
                        const std::vector<std::string> found = recognizer.languages(decoding);
                        std::printf("  %s decoding: %zu tokens, %s; text %s; language %s\n", language.c_str(), decoding.ids.size(),
                                    same_ids ? "NeMo's" : "NOT NeMo's", text == expected ? "NeMo's" : "NOT NeMo's",
                                    found.empty() ? "none" : found[0].c_str());
                        if (text != expected) std::printf("    ours: %s\n    NeMo: %s\n", text.c_str(), expected.c_str());
                        ok = ok && ((same_ids && text == expected) || near_tie);
                    }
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
