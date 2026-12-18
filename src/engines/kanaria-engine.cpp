#include <algorithm>
#include <string>
#include <vector>

#include "engine.h"
#include "error.h"
#include "kanaria/recognizer.h"

namespace {

class KanariaEngine : public Engine {
public:
    KanariaEngine(const std::string & path, ggml_backend_t backend, int threads) : recognizer_(path, backend, threads) {}

    Recognized transcribe(const std::vector<float> & samples, const RequestValues & values, Run & run) override {
        if (samples.empty()) throw Error(Fault::OutOfRange, "the audio has no samples; the model needs at least one", "audio");
        const kanaria::DecodingKind kind = values.string(SPEECH_OPT_DECODING) == "beam" ? kanaria::DecodingKind::Beam : kanaria::DecodingKind::Greedy;
        const kanaria::DecodeOn on = values.boolean(SPEECH_OPT_DECODE_ON_CPU) ? kanaria::DecodeOn::Cpu : kanaria::DecodeOn::Device;
        const kanaria::Recognition found = recognizer_.transcribe(samples, kind, on, [&](double done) { return run.progress(done); });
        if (run.stopped()) return {};
        Recognized out;
        out.text = found.text;
        if (values.boolean(SPEECH_OPT_TIMESTAMPS) && !found.ids.empty()) {
            // Each token spans the encoder frame it was emitted on, as NeMo times an RNN-T's tokens, within the audio.
            const double frame = recognizer_.seconds(1), seconds = (double) samples.size() / recognizer_.sample_rate();
            for (size_t i = 0; i < found.ids.size(); i++) {
                out.tokens.push_back({found.starts[i], std::min(found.starts[i] + frame, seconds), found.token_texts[i]});
            }
            size_t first = 0;
            for (size_t end : recognizer_.segment_ends(found.ids, found.token_texts)) {
                TimedText s{out.tokens[first].start, out.tokens[end - 1].end, ""};
                for (size_t k = first; k < end; k++) s.text += found.token_texts[k];
                out.segments.push_back(s);
                first = end;
            }
        }
        run.progress(1);
        return out;
    }

    void warm_up() override {
        // The first recognition builds Metal's pipelines and compiles Vulkan's shaders, which take seconds, for the
        // encoder and for a decoding on the device, which a request can ask for. Where requests decode on the CPU by
        // default, a decoding there makes the CPU's copy of the decoding's tensors.
        const std::vector<float> encoded = recognizer_.encode(std::vector<float>((size_t) recognizer_.sample_rate(), 0.0f));
        recognizer_.decode(encoded, kanaria::DecodingKind::Greedy, kanaria::DecodeOn::Device);
        if (kanaria::quantized_decoding(recognizer_.model())) recognizer_.decode(encoded, kanaria::DecodingKind::Greedy, kanaria::DecodeOn::Cpu);
    }

    bool computes_on_cpu() const override { return true; }

private:
    kanaria::Recognizer recognizer_;
};

}  // namespace

/**
 * The table of the options Kanaria v1.0 takes: the language, checked against the model's alone, since the model has no
 * input for it; the decoding, the model card's greedy decoding by default or Parapper's modified beam search; and
 * timestamps, off by default; and where the decoding computes, as for a FastConformer transducer: on the CPU by default
 * where its matrices are quantized, whose step the CPU computes in less time than a GPU's round trip. On an Apple M5
 * with Metal, decoding 25.5 s of audio on the CPU rather than on Metal took the whole recognition from 99 to 84 ms
 * greedily and from 219 to 143 ms by beam search in Q8_0, and from 101 to 95 ms and from 233 to 161 ms in F16 (medians
 * of 3 rounds, 2026-12-11). Audio longer than kanaria.audio.chunk_samples is recognized in chunks
 * (Recognizer::transcribe()).
 */
FamilyInfo describe_kanaria(const std::shared_ptr<const ModelFile> & file) {
    FamilyInfo info;
    OptionSpec decoding{SPEECH_OPT_DECODING, false, true, std::string("greedy")};
    decoding.choices = {"greedy", "beam"};
    info.options = {
        {SPEECH_OPT_LANGUAGE, false, false, std::string("auto")},
        {SPEECH_OPT_TIMESTAMPS, false, true, false},
        decoding,
        {SPEECH_OPT_DECODE_ON_CPU, false, true, kanaria::quantized_decoding(*file)},
    };
    return info;
}

std::unique_ptr<Engine> load_kanaria(const std::string & path, ggml_backend_t backend, int threads) {
    return std::make_unique<KanariaEngine>(path, backend, threads);
}
