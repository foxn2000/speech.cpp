#include <algorithm>
#include <cmath>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

#include "base64.h"
#include "engine.h"
#include "error.h"
#include "fastconformer/recognizer.h"

namespace {

/** A token of Haas-ja-v1.5 takes less time on the CPU than a Metal round trip, even in F16 and F32. */
bool decode_on_cpu(const ModelFile & model) {
    return model.boolean("fastconformer.haas_v15") || fastconformer::quantized_decoding(model);
}

/** A voiceprint is the enrollment network's unit vector. The encoder uses it without renormalizing. */
std::vector<float> voiceprint_of(const RequestValues & values, const ModelFile & file) {
    if (!values.has(SPEECH_OPT_VOICEPRINT) || values.string(SPEECH_OPT_VOICEPRINT).empty()) return {};
    const auto & text = values.string(SPEECH_OPT_VOICEPRINT);
    const size_t dim = file.u32("fastconformer.speaker.embedding_dim");
    const size_t bytes = dim * sizeof(float);
    std::string data;
    try {
        if (text.size() == (bytes + 2) / 3 * 4) data = base64_decode(text);
    } catch (const std::invalid_argument & e) {
        throw Error(Fault::InvalidArgument, std::string("invalid base64 voiceprint: ") + e.what(), "voiceprint");
    }
    if (data.size() != bytes) {
        throw Error(Fault::InvalidArgument, "give a voiceprint of " + std::to_string(dim) + " little-endian float32 values in base64", "voiceprint");
    }
    std::vector<float> result(dim);
    std::memcpy(result.data(), data.data(), bytes);
    double norm = 0;
    for (double x : result) norm += x * x;
    if (!(std::abs(std::sqrt(norm) - 1) <= 1e-3)) {
        throw Error(Fault::InvalidArgument, "give a finite voiceprint of unit length", "voiceprint");
    }
    return result;
}

/** The default mode has no learned row. The request setter has checked the name against the file's list. */
int prediction_mode(const RequestValues & values, const ModelFile & file) {
    if (!values.has(SPEECH_OPT_TRANSCRIPT_MODE)) return -1;
    const auto & mode = values.string(SPEECH_OPT_TRANSCRIPT_MODE);
    if (mode == file.str("fastconformer.modes.default")) return -1;
    const auto tags = file.str_array("fastconformer.modes.tags");
    return (int) (std::find(tags.begin(), tags.end(), mode) - tags.begin());
}

class FastConformerEngine : public Engine {
public:
    FastConformerEngine(const std::string & path, ggml_backend_t backend, int threads) : recognizer_(path, backend, threads) {}

    /**
     * The three stages report their progress in thirds, the decoding by the frames it has passed: the frontend takes
     * milliseconds, the encoder runs as one graph, and the decoding steps frame by frame.
     */
    Recognized transcribe(const std::vector<float> & samples, const RequestValues & values, Run & run) override {
        // Before the work passes anything to the caller, so that a request whose keywords are refused can be fixed and run.
        const std::optional<fastconformer::Vocabulary> vocabulary = vocabulary_of(values);
        const int mode = prediction_mode(values, recognizer_.model());
        const std::vector<float> projected = encode(samples, values, run);
        if (run.stopped() || !run.progress(2.0 / 3)) return {};
        const std::string & name = values.has(SPEECH_OPT_DECODING) ? values.string(SPEECH_OPT_DECODING) : recognizer_.decodings().front();
        const fastconformer::DecodeOn on = recognizer_.transducer() && values.boolean(SPEECH_OPT_DECODE_ON_CPU) ? fastconformer::DecodeOn::Cpu
                                                                                                                : fastconformer::DecodeOn::Device;
        const auto progress = [&](double done) { return run.progress((2 + done) / 3); };
        if (vocabulary) return with_keywords(*vocabulary, values, samples, projected, name, on, progress, run, mode);
        const fastconformer::Decoding found = recognizer_.decoding(projected, name, on, progress, mode);
        if (run.stopped()) return {};
        const fastconformer::Detokenizer & detokenizer = recognizer_.detokenizer();
        Recognized out;
        out.text = recognizer_.text(found);
        out.languages = recognizer_.languages(found);
        const fastconformer::Decoding decoding = recognizer_.without_tags(found);
        if (values.boolean(SPEECH_OPT_TIMESTAMPS)) {
            const std::vector<std::string> texts = recognizer_.token_texts(found);
            const std::vector<fastconformer::Span> spans = fastconformer::token_spans(decoding, detokenizer);
            for (size_t i = 0; i < texts.size(); i++) {
                out.tokens.push_back({recognizer_.audio_seconds(spans[i].start, samples.size()), recognizer_.audio_seconds(spans[i].end, samples.size()), texts[i]});
            }
            for (const fastconformer::Segment & s : recognizer_.segments(found)) {
                out.segments.push_back({recognizer_.audio_seconds(s.span.start, samples.size()), recognizer_.audio_seconds(s.span.end, samples.size()), s.text});
            }
        }
        run.progress(1);
        return out;
    }

    void warm_up() override {
        // The first recognition builds Metal's pipelines and compiles Vulkan's shaders, which take seconds, for the
        // encoder and for a decoding on the device, which a request can ask for. Where requests decode on the CPU by
        // default, a decoding there makes the CPU's copy of the decoding's tensors, which a model on a GPU makes when a
        // decoding first computes on the CPU.
        const std::vector<float> second((size_t) recognizer_.sample_rate(), 0.0f);
        int64_t frames = 0;
        const std::vector<float> features = recognizer_.features(second, frames);
        const std::vector<float> projected = recognizer_.streaming() ? recognizer_.encode(features, frames, recognizer_.default_streaming())
                                                                      : recognizer_.encode(features, frames);
        recognizer_.decoding(projected, recognizer_.decodings().front(), fastconformer::DecodeOn::Device);
        if (recognizer_.transducer() && decode_on_cpu(recognizer_.model())) {
            recognizer_.decoding(projected, recognizer_.decodings().front(), fastconformer::DecodeOn::Cpu);
        }
    }

    bool computes_on_cpu() const override { return true; }

private:
    std::vector<float> encode(const std::vector<float> & samples, const RequestValues & values, Run & run) {
        const auto & m = recognizer_.model();
        const auto voiceprint = voiceprint_of(values, m);
        if (values.has(SPEECH_OPT_STREAMING) && values.boolean(SPEECH_OPT_STREAMING)) {
            const fastconformer::HaasWindow window{(int) m.u32("fastconformer.unified.left"), (int) values.integer(SPEECH_OPT_CHUNK_LEN),
                                                    (int) values.integer(SPEECH_OPT_CHUNK_RIGHT_CONTEXT)};
            return recognizer_.encode_windows(samples, window, voiceprint, [&](double done) { return run.progress(done * 2 / 3); });
        }
        for (speech_option option : {SPEECH_OPT_CHUNK_LEN, SPEECH_OPT_CHUNK_RIGHT_CONTEXT}) {
            if (values.given(option)) {
                throw Error(Fault::InvalidArgument, std::string(speech_option_name(option)) + " requires streaming", speech_option_name(option));
            }
        }
        const auto streaming = streaming_of(values);
        int64_t frames = 0;
        const auto features = recognizer_.features(samples, frames);
        if (!run.progress(1.0 / 3)) return {};
        return streaming ? recognizer_.encode(features, frames, *streaming) : recognizer_.encode(features, frames, voiceprint);
    }

    /**
     * A streaming model's chunk and prompt for the request, or none for another model: the chunk of chunk_size_ms, one
     * the file holds, in encoder frames, and the prompt of its language.
     */
    std::optional<fastconformer::Streaming> streaming_of(const RequestValues & values) const {
        if (!recognizer_.streaming()) return std::nullopt;
        const ModelFile & m = recognizer_.model();
        const int64_t ms = values.integer(SPEECH_OPT_CHUNK_SIZE_MS), frame = recognizer_.frame_ms();
        const std::vector<int32_t> chunks = m.i32_array("fastconformer.streaming.chunk_frames");
        if (ms % frame != 0 || std::find(chunks.begin(), chunks.end(), (int32_t) (ms / frame)) == chunks.end()) {
            std::string sizes;
            for (int32_t c : chunks) sizes += (sizes.empty() ? "" : ", ") + std::to_string(c * frame);
            throw Error(Fault::OutOfRange, "the model streams in chunks of " + sizes + " ms, not " + std::to_string(ms) + " ms; give one of them",
                        speech_option_name(SPEECH_OPT_CHUNK_SIZE_MS));
        }
        const std::string language = values.has(SPEECH_OPT_LANGUAGE) ? values.string(SPEECH_OPT_LANGUAGE) : std::string("auto");
        return fastconformer::Streaming{(int) (ms / frame), recognizer_.prompt(language)};
    }

    /**
     * The vocabulary of the request's keywords, or none for a request without keywords, which takes no keywords_alpha or
     * keywords_guard. A request with keywords takes no timestamps, since the keywords write the text after the decoding,
     * so that no decoding's tokens make it. Keywords of blank lines alone are refused rather than read as none, so that a
     * request has keywords exactly where their value is not "", which a caller tells without the rules of whitespace.
     */
    std::optional<fastconformer::Vocabulary> vocabulary_of(const RequestValues & values) const {
        const std::string given = values.has(SPEECH_OPT_KEYWORDS) ? values.string(SPEECH_OPT_KEYWORDS) : std::string();
        const std::vector<std::string> keywords = fastconformer::word_entries(given);
        if (keywords.empty() && !given.empty()) {
            throw Error(Fault::InvalidArgument, "the option keywords holds blank lines alone; give a keyword on a line, or \"\" for none",
                        speech_option_name(SPEECH_OPT_KEYWORDS));
        }
        if (keywords.empty()) {
            for (speech_option unused : {SPEECH_OPT_KEYWORDS_ALPHA, SPEECH_OPT_KEYWORDS_GUARD}) {
                if (values.given(unused)) {
                    throw Error(Fault::InvalidArgument,
                                std::string("the option ") + speech_option_name(unused) + " applies only with keywords; leave it out or give keywords",
                                speech_option_name(unused));
                }
            }
            return std::nullopt;
        }
        if (values.boolean(SPEECH_OPT_TIMESTAMPS)) {
            throw Error(Fault::InvalidArgument,
                        "the option timestamps applies only without keywords, which write the text after the decoding, so that no tokens "
                        "carry its times; leave out timestamps or keywords",
                        speech_option_name(SPEECH_OPT_TIMESTAMPS));
        }
        const bool haas = recognizer_.model().boolean("fastconformer.haas_v15");
        const float alpha = (float) values.number(SPEECH_OPT_KEYWORDS_ALPHA);
        const bool adaptive = haas && !values.given(SPEECH_OPT_KEYWORDS_ALPHA);
        return naming(speech_option_name(SPEECH_OPT_KEYWORDS), [&] { return fastconformer::Vocabulary(keywords, alpha, haas, adaptive); });
    }

    /** A recognition with the custom vocabulary of the request's keywords: its text alone. */
    Recognized with_keywords(const fastconformer::Vocabulary & vocabulary, const RequestValues & values, const std::vector<float> & samples,
                             const std::vector<float> & projected, const std::string & name, fastconformer::DecodeOn on,
                             const fastconformer::DecodingProgress & progress, Run & run, int mode) {
        const fastconformer::WordsText found = recognizer_.words()->recognize(recognizer_, vocabulary, values.boolean(SPEECH_OPT_KEYWORDS_GUARD),
                                                                              samples, projected, name, on, progress, mode);
        if (run.stopped()) return {};
        Recognized out;
        out.text = found.text;
        run.progress(1);
        return out;
    }

    fastconformer::Recognizer recognizer_;
};

}  // namespace

/**
 * The table of the options FastConformer takes. The model has no input for a language, so a request's language is
 * checked against the model's and not used; parakeet-tdt-0.6b-v3 finds the language of the audio itself. A model with
 * more than one decoding, an RNN-T's beam search and greedy decoding, takes the decoding, the one NeMo's transcribe()
 * runs by default being the default; TDT's one decoding is no choice. Every transducer takes where its decoding
 * computes, which a model on the CPU takes too, so that a request does not depend on the device the model was loaded
 * on. It decodes on the CPU by default where the decoding's matrices are quantized, whose step the CPU computes in less
 * time than a GPU's round trip, and for Haas-ja-v1.5 in all types. On an i9-9900K with 4 threads, a step of
 * parakeet-tdt-0.6b-v3 took 228 us in Q8_0 and 562 us in F16, where a graph's round trip on Vulkan takes 0.6 to 0.7 ms
 * and Metal's 0.3 ms (2026-10-13). A CTC model's decoding takes the argmax of the logits of the encoder's graph on the
 * host, wherever the model is, so that it takes no such option.
 */
FamilyInfo describe_fastconformer(const std::shared_ptr<const ModelFile> & file) {
    FamilyInfo info;
    const bool prompted = !file->str_array("fastconformer.prompt.locales").empty();
    info.options = {
        {SPEECH_OPT_LANGUAGE, false, prompted, std::string("auto")},
        {SPEECH_OPT_TIMESTAMPS, false, true, false},
    };
    const std::vector<std::string> decodings = fastconformer::decodings(*file);
    if (decodings.size() > 1) {
        OptionSpec decoding{SPEECH_OPT_DECODING, false, true, decodings.front()};
        decoding.choices = decodings;
        info.options.push_back(decoding);
    }
    if (fastconformer::transducer(*file)) {
        info.options.push_back({SPEECH_OPT_DECODE_ON_CPU, false, true, decode_on_cpu(*file)});
    }
    const bool haas = file->boolean("fastconformer.haas_v15");
    if (haas) {
        const auto window = [&](speech_option option, const char * key) {
            const std::string p = "fastconformer.unified." + std::string(key);
            const auto trained = file->i32_array(p + "s");
            const auto [lo, hi] = std::minmax_element(trained.begin(), trained.end());
            info.options.push_back({option, false, true, (int64_t) file->u32(p), (double) *lo, (double) *hi});
        };
        window(SPEECH_OPT_CHUNK_LEN, "chunk");
        window(SPEECH_OPT_CHUNK_RIGHT_CONTEXT, "right");
    }
    if (fastconformer::WordsModel::offers(*file)) {
        info.options.push_back({SPEECH_OPT_KEYWORDS, false, true, std::string()});
        info.options.push_back({SPEECH_OPT_KEYWORDS_ALPHA, false, true, (double) file->f32("fastconformer.vocabulary.alpha"), 0, INFINITY, true});
        info.options.push_back({SPEECH_OPT_KEYWORDS_GUARD, false, true, true});
    } else if (file->layout_version() < 4 && file->str("general.name") == "Haas-ja-v1.0") {
        // Haas-ASR's vocabulary came with layout 4, the first whose files hold its settings.
        info.lacks.push_back({SPEECH_OPT_KEYWORDS, "",
                              file->path() + " has layout " + std::to_string(file->layout_version()) +
                                  ", which lacks the settings of Haas-ASR's custom vocabulary that keywords needs; " + file->remedy()});
    }
    if (file->str("fastconformer.encoder.attention") == "rel_pos_chunked") {
        // The milliseconds of an encoder frame: the hop length times the subsampling factor, at the model's rate.
        const int64_t frame = (int64_t) file->u32("fastconformer.frontend.hop_length") * file->u32("fastconformer.encoder.subsampling_factor") *
                              1000 / file->u32("speech.sample_rate");
        const std::vector<int32_t> chunks = file->i32_array("fastconformer.streaming.chunk_frames");
        const auto [least, most] = std::minmax_element(chunks.begin(), chunks.end());
        info.options.push_back({SPEECH_OPT_CHUNK_SIZE_MS, false, true, (int64_t) (file->u32("fastconformer.streaming.default_chunk_frames") * frame),
                                (double) (*least * frame), (double) (*most * frame)});
    }
    if (haas) {
        const auto fallback = file->str("fastconformer.modes.default");
        auto modes = file->str_array("fastconformer.modes.tags");
        modes.insert(modes.begin(), fallback);
        info.options.push_back({SPEECH_OPT_TRANSCRIPT_MODE, false, true, fallback, -INFINITY, INFINITY, false, modes});
        info.options.push_back({SPEECH_OPT_VOICEPRINT, false, true, std::string()});
        info.options.push_back({SPEECH_OPT_STREAMING, false, true, false});
    }
    return info;
}

std::unique_ptr<Engine> load_fastconformer(const std::string & path, ggml_backend_t backend, int threads) {
    return std::make_unique<FastConformerEngine>(path, backend, threads);
}
