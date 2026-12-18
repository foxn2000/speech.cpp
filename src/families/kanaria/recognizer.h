#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "backend.h"
#include "encoder.h"
#include "energy-split.h"
#include "frontend.h"
#include "model-file.h"
#include "transducer.h"

namespace kanaria {

/** The decodings a request chooses from by the option decoding, the model card's first. */
enum class DecodingKind { Greedy, Beam };

/** Where a decoding computes: on the CPU, from a copy of the tensors it reads there, or on the model's device. */
enum class DecodeOn { Cpu, Device };

/** What recognize() found: the decoding's tokens and their text. */
struct Transcript {
    Decoding decoding;
    std::string text;
};

/** What transcribe() found: the text, and each token's text and the seconds of the frame it was emitted on. */
struct Recognition {
    std::string text;
    std::vector<int32_t> ids;
    std::vector<std::string> token_texts;
    std::vector<double> starts;
    /** The pieces the audio was cut into. */
    size_t pieces = 0;
};

/** Kanaria v1.0 from audio to text on one backend. */
class Recognizer {
public:
    /**
     * Loads the model at `path` onto `backend`. When `backend` is not the CPU, the first decoding on the CPU copies the
     * decoder's and the joiner's tensors from it onto a CPU backend of its own that computes with `threads` threads.
     */
    Recognizer(const std::string & path, ggml_backend_t backend, int threads, std::optional<Attention> attention = std::nullopt);
    ~Recognizer();
    Recognizer(const Recognizer &) = delete;
    Recognizer & operator=(const Recognizer &) = delete;

    /**
     * The encoder's output for `samples`, mono at sample_rate(), with the silence of Frontend::with_edges() around
     * them, [T, joint width] row-major.
     */
    std::vector<float> encode(const std::vector<float> & samples);

    /** The tokens of encode()'s output by `kind`, computed where `on` says, telling `progress` how far it has come. */
    Decoding decode(const std::vector<float> & encoded, DecodingKind kind, DecodeOn on = DecodeOn::Device, const DecodingProgress & progress = {});

    /** The text of `samples`, at most a chunk long, by `kind`. */
    Transcript recognize(const std::vector<float> & samples, DecodingKind kind = DecodingKind::Greedy);

    /**
     * The text of `samples` of any length, each chunk of the file's EnergySplitter recognized alone by `kind`, with the
     * silence of Frontend::with_edges() around it, and the texts joined without a space, as the model writes Japanese,
     * telling `progress` how far it has come.
     */
    Recognition transcribe(const std::vector<float> & samples, DecodingKind kind, DecodeOn on, const DecodingProgress & progress = {});

    /**
     * The text of tokens as the model card's example writes it: the pieces joined, each "▁" a space, and the whitespace
     * at either end removed as Python's str.strip() removes it.
     */
    std::string text(const std::vector<int32_t> & ids) const;

    /** Each token's piece with each "▁" a space, which together are text() before its ends are stripped. */
    std::vector<std::string> pieces(const std::vector<int32_t> & ids) const;

    /** The text of each token as it stands in text(ids), which they make when joined. */
    std::vector<std::string> token_texts(const std::vector<int32_t> & ids) const;

    /**
     * Where the segments of tokens `ids` with the texts `texts` end (segment_ends()), after a token whose text ends in
     * kanaria.segment.breaks.
     */
    std::vector<size_t> segment_ends(const std::vector<int32_t> & ids, const std::vector<std::string> & texts) const;

    /** The seconds of encoder frame `frame`: the frame times kanaria.decoder.frame_ms. */
    double seconds(int64_t frame) const;


    int sample_rate() const { return frontend_.sample_rate(); }
    const ModelFile & model() const { return model_; }
    const Frontend & frontend() const { return frontend_; }
    const Encoder & encoder() const { return encoder_; }
    const Transducer & transducer() const { return transducer_; }
    ggml_backend_t backend() const { return backend_; }
    /** Whether the model is on the CPU, where DecodeOn::Device decodes too. */
    bool on_cpu() const { return on_cpu_; }

private:
    /** The CPU's backend, with threads that wait between graphs, its copy of the decoding's tensors and its decoder. */
    struct OnCpu {
        OnCpu(const ModelFile & device, int threads);

        CpuThreadpool pool;
        std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend;
        ModelFile model;
        Transducer transducer;
        Decoder decoder;
    };

    ggml_backend_t backend_;
    bool on_cpu_;
    int threads_;
    ModelFile model_;
    Frontend frontend_;
    Encoder encoder_;
    Transducer transducer_;
    std::unique_ptr<Decoder> decoder_;
    /** The copy on the CPU, made when a decoding first computes there on a model on another device. */
    std::unique_ptr<OnCpu> cpu_;
    EnergySplitter splitter_;
    std::vector<std::string> pieces_;
    int frame_ms_;
    ggml_gallocr_t allocr_;
};

}  // namespace kanaria
