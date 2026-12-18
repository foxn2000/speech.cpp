#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "backend.h"
#include "ctc.h"
#include "decoder.h"
#include "detokenizer.h"
#include "encoder.h"
#include "nemo-frontend.h"
#include "model-file.h"
#include "times.h"
#include "transducer.h"
#include "words.h"

namespace fastconformer {

/**
 * `samples` with `edge` zero samples on either side, as ReazonSpeech's package pads the audio of reazonspeech-nemo-v2
 * before NeMo's transcribe() hears it (pad_audio() in pkg/nemo-asr/src/audio.py); no audio stays none.
 */
std::vector<float> with_edge_silence(const std::vector<float> & samples, size_t edge);

/** What recognize() found: the decoding's tokens and their text. */
struct Transcript {
    Decoding decoding;
    std::string text;
};

/** How a request has a streaming model encode: its chunk in encoder frames and the index of its language prompt. */
struct Streaming {
    int chunk_frames = 0;
    int prompt = 0;
};

/**
 * Where a transducer's decoding computes: on the CPU, from a copy of the tensors it reads there, or on the device the
 * model is on. Each step of a decoding is a small graph whose round trip to a GPU costs more than computing it on the
 * CPU. A CTC decoding computes on the host from the encoder's graph's logits wherever it is told to.
 */
enum class DecodeOn { Cpu, Device };

/**
 * A FastConformer checkpoint with a TDT, an RNN-T or a CTC decoder, from audio to text on one backend, and, for a
 * transducer on another device than the CPU, the tensors its decodings read on the CPU too.
 */
class Recognizer {
public:
    /**
     * Loads the model at `path` onto `backend`. When `backend` is not the CPU, the first decoding on the CPU copies the
     * tensors of decoding_tensor() from it onto a CPU backend of its own that computes with `threads` threads.
     */
    Recognizer(const std::string & path, ggml_backend_t backend, int threads);
    ~Recognizer();
    Recognizer(const Recognizer &) = delete;
    Recognizer & operator=(const Recognizer &) = delete;

    /** The names of the model's decodings, the default first (fastconformer::decodings()). */
    const std::vector<std::string> & decodings() const { return decoding_names_; }

    /** The text of mono samples at sample_rate(), decoded with the decoding of decodings() named `name` where `on` says. */
    Transcript recognize(const std::vector<float> & samples, const std::string & name, DecodeOn on = DecodeOn::Cpu);
    /** The same with the default decoding. */
    Transcript recognize(const std::vector<float> & samples) { return recognize(samples, decodings().front()); }

    /**
     * The encoder's output [d_model, T] as the decoding takes it: projected for a transducer's joint, [hidden, T], or a
     * CTC model's logits, [outputs, T].
     */
    ggml_tensor * project(ggml_context * ctx, ggml_tensor * encoded) const;

    /** The encoder's output for `features` ([frames, mels] row-major) through project(), [T, width] row-major. */
    std::vector<float> encode(const std::vector<float> & features, int64_t frames,
                              const std::vector<float> & voiceprint = {}, const HaasWindow * window = nullptr);

    /** The frames emitted by successive Haas windows, ready for a single continuous TDT decoding. */
    std::vector<float> encode_windows(const std::vector<float> & samples, HaasWindow window, const std::vector<float> & voiceprint,
                                      const DecodingProgress & progress);

    /**
     * A streaming model's output for `features` ([frames, mels] row-major), computed chunk by chunk with the encoder's
     * caches as `streaming` says, with its language prompt and through project(), [T, hidden] row-major.
     */
    std::vector<float> encode(const std::vector<float> & features, int64_t frames, const Streaming & streaming);

    /** Whether the model streams chunk by chunk (Encoder::streaming()), and takes a chunk and a language prompt. */
    bool streaming() const { return encoder_.streaming(); }

    /**
     * The samples the model hears of `samples`: a streaming model's with zero samples after them up to a whole number of
     * encoder frames, so that their features with the frame features() adds are one frame more than a multiple of the
     * subsampling factor and the stream, which stops before a last piece shorter than the factor, hears every frame;
     * another model's with_edge_silence() of them, edge_samples() on either side.
     */
    std::vector<float> heard(const std::vector<float> & samples) const;

    /**
     * The features the encoder takes for `samples`, [frames, mels] row-major, and their frames: the frontend's of
     * heard(samples), and for a streaming model one frame more of zeros. NeMo's preprocessor computes one frame of the
     * STFT past the audio's length and sets it to its pad value, 0 (FilterbankFeatures.forward() in
     * nemo/collections/asr/parts/preprocessing/features.py), which the transcription of a whole utterance leaves aside
     * by its length and the streaming buffer keeps as a frame of the audio: the model hears it, and writes the last mark
     * of a sentence on it.
     */
    std::vector<float> features(const std::vector<float> & samples, int64_t & frames) const;

    /** The zero samples heard() adds on either side of the audio of a model that does not stream. */
    size_t edge_samples() const { return edge_; }

    /** A streaming model's settings for a request that sets none: the file's default chunk and prompt. */
    Streaming default_streaming() const;

    /**
     * The index of the prompt a request's language takes, a BCP 47 tag of one of the model's languages or "auto": the
     * locale of fastconformer.prompt.locales the tag names, or, for a language alone or a region the model has no
     * prompt for, the first locale of the language; and for "auto" fastconformer.prompt.default.
     */
    int prompt(const std::string & language) const;

    /** The milliseconds of audio an encoder frame covers. */
    int frame_ms() const;

    /**
     * The text of a decoding, without the language tags a prompted model writes, removed with the whitespace before
     * them and the text's own around it as strip_lang_tags removes them; another model's as the detokenizer writes it.
     */
    std::string text(const Decoding & decoding) const;

    /** A decoding without its language tags, whose tokens are those of text(). */
    Decoding without_tags(const Decoding & decoding) const;

    /**
     * The text of each token of without_tags(decoding), which together make text(decoding): each token's own text,
     * less the whitespace before a language tag and around the whole that text() removes.
     */
    std::vector<std::string> token_texts(const Decoding & decoding) const;

    /**
     * The language the last language tag of a decoding names, as a tag of the file's languages, or none where the
     * decoding has no tag or the tag's language is not one of them, which the log names.
     */
    std::vector<std::string> languages(const Decoding & decoding) const;

    /**
     * The tokens of encode()'s output with the frames they were emitted on, by the decoding of decodings() named
     * `name`, computed where `on` says, telling `progress` how far it has come. Haas takes a row of pred.mode as
     * `mode`, or -1 for its default.
     */
    Decoding decoding(const std::vector<float> & projected, const std::string & name, DecodeOn on = DecodeOn::Cpu,
                      const DecodingProgress & progress = {}, int mode = -1);
    /** The same with `boost`'s words boosted, by a decoding that boosts them (TdtDecoder). */
    Decoding decoding(const std::vector<float> & projected, const std::string & name, DecodeOn on, const DecodingProgress & progress,
                      const Boost & boost, int mode = -1);
    /** The same with the default decoding. */
    Decoding decoding(const std::vector<float> & projected) { return decoding(projected, decodings().front()); }

    /** The token ids of encode()'s output, by the default decoding. */
    std::vector<int32_t> decode(const std::vector<float> & projected) { return decoding(projected).ids; }

    /**
     * The time in seconds of encoder frame `frame` as process_timestamp_outputs() computes it: the frame times the
     * window stride times the subsampling factor, in double precision and in that order. The window stride is the
     * hop length over the sample rate; NeMo's 0.01 s is 160 samples at 16 kHz, and the division gives the double of
     * the literal.
     */
    double seconds(int64_t frame) const;

    /**
     * The time in seconds of encoder frame `frame` in the `samples` samples heard() was given: seconds(frame) less the
     * silence heard() adds before them, held within the audio.
     */
    double audio_seconds(int64_t frame, size_t samples) const;

    /**
     * The segments of a decoding with its language tags, as without_tags() and token_texts() give its tokens, at the
     * frames they were emitted on, cut where the file's
     * fastconformer.segment.separators end a word and wherever its fastconformer.segment.breaks stand.
     */
    std::vector<Segment> segments(const Decoding & decoding) const;

    int sample_rate() const { return frontend_.sample_rate(); }
    const ModelFile & model() const { return model_; }
    const NemoFrontend & frontend() const { return frontend_; }
    const Encoder & encoder() const { return encoder_; }
    /** Whether the model decodes with a transducer (fastconformer::transducer()). */
    bool transducer() const { return device_ != nullptr; }
    /** A transducer's prediction network and joint on the model's device. */
    const PredictionNetwork & prediction() const;
    const Joint & joint() const;
    /** A CTC model's head. */
    const CtcHead & ctc() const;
    /** The decoding of decodings() named `name` on the model's device. */
    const Decoder & decoder(const std::string & name) const;
    const Detokenizer & detokenizer() const { return detokenizer_; }
    /** Whether the model is on the CPU, where DecodeOn::Device decodes too. */
    bool on_cpu() const { return on_cpu_; }
    /** Haas-ASR's custom vocabulary of a file that offers it (WordsModel::offers()), or null. */
    const WordsModel * words() const { return words_.get(); }

private:
    /** The prediction network, the joint and the decoders of decodings() over the tensors of one model file. */
    struct Transducer {
        Transducer(const ModelFile & m, const std::vector<std::string> & names);
        Transducer(const Transducer &) = delete;
        Transducer & operator=(const Transducer &) = delete;
        const Decoder & decoder(const std::string & name) const;

        PredictionNetwork prediction;
        Joint joint;
        const std::vector<std::string> & names;
        /** The decoders of `names`, in their order. */
        std::vector<std::unique_ptr<Decoder>> decoders;
    };

    /**
     * The CPU's backend and its copy of the tensors of decoding_tensor(), with the decoders over them. The backend
     * computes with threads of its own that wait between graphs, where ggml's CPU backend otherwise starts and joins
     * its threads for every graph: on an Apple M5 with reazonspeech-nemo-v2 in Q8_0 on Metal, recognitions of 6, 26 and
     * 28 s by beam search took 89, 357 and 410 ms with 4 such threads, 109, 420 and 422 ms with 4 threads started for
     * each graph, 116, 451 and 504 ms with 1 thread, and 119, 446 and 526 ms decoding on Metal (2026-10-13, medians).
     * They keep ggml's default of spinning a while before they sleep, which held up best while other processes kept the
     * cores busy: with 4 and 8 such processes on the M5's 10 cores, 8 recognitions took 1,867 and 2,604 ms with these
     * threads, 1,967 and 4,280 ms with threads that sleep at once, and 2,392 and 3,167 ms with threads started for each
     * graph (2026-10-13, sums of medians). A model on the CPU computes without such threads: there they gained 2 to
     * 3% on a quiet M5 but lost 62% with reazonspeech-nemo-v2 and 73% with parakeet-tdt_ctc-0.6b-ja, both in Q8_0 with
     * 4 threads, while 8 processes kept the cores busy (2026-10-13).
     */
    struct OnCpu {
        OnCpu(const ModelFile & device, int threads, const std::vector<std::string> & names);

        CpuThreadpool pool;
        std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend;
        ModelFile model;
        Transducer transducer;
    };

    /** The copy of the decoding's tensors on the CPU, made when a decoding first computes there. */
    OnCpu & cpu();

    ggml_backend_t backend_;
    bool on_cpu_;
    int threads_;
    ModelFile model_;
    NemoFrontend frontend_;
    size_t edge_;
    Encoder encoder_;
    std::vector<std::string> decoding_names_;
    /** A transducer's decoding on the model's device, or none for a CTC model, which has ctc_ and ctc_greedy_. */
    std::unique_ptr<Transducer> device_;
    std::unique_ptr<CtcHead> ctc_;
    std::unique_ptr<CtcGreedyDecoder> ctc_greedy_;
    /**
     * None for a model on the CPU, whose decodings compute on its own tensors, and for a model on another device until
     * a decoding first computes on the CPU: the copy takes the host's memory, 35 MB for parakeet-tdt-0.6b-v3's F16
     * file, which a model whose requests decode on its device never reads.
     */
    std::unique_ptr<OnCpu> cpu_;
    Detokenizer detokenizer_;
    std::unique_ptr<WordsModel> words_;
    std::vector<std::string> separators_, breaks_;
    /** The pieces that are language tags. */
    std::vector<int32_t> tags_;
    /** A streaming model's encoder caches, made for its first request. */
    std::unique_ptr<EncoderCaches> caches_;
    ggml_gallocr_t allocr_;
};

}  // namespace fastconformer
