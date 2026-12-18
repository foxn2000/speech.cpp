#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "graph.h"
#include "model-file.h"

namespace kanaria {

/** Whether the matrices a decoding multiplies by, the decoder's projection and the joiner's, are quantized in `m`. */
bool quantized_decoding(const ModelFile & m);

/** The last two tokens a stateless decoder hears, the older first; -1 stands for none. */
using Context = std::array<int32_t, 2>;

/**
 * The stateless decoder and the joiner of the ONNX export: the decoder embeds the context's two tokens, -1 as zeros,
 * convolves them in kanaria.decoder.groups groups with a ReLU, and projects; the joiner adds an encoder frame and a
 * decoder output, takes the tanh and projects to the vocabulary's logits.
 */
class Transducer {
public:
    explicit Transducer(const ModelFile & m);

    /** The decoder's outputs for `contexts`, [joint width, contexts]. */
    ggml_tensor * decoder(Graph & g, const std::vector<Context> & contexts) const;

    /** The logits of encoder frames `frames` ([joint width, n]) with decoder outputs `decoded` ([joint width, 1 or n]). */
    ggml_tensor * joiner(ggml_context * ctx, ggml_tensor * frames, ggml_tensor * decoded) const;

    Context initial_context() const { return initial_; }
    int blank() const { return blank_; }
    int vocab() const { return vocab_; }
    int width() const { return width_; }
    int beam_size() const { return beam_size_; }

private:
    const ModelFile & m_;
    Context initial_;
    int blank_, vocab_, width_, groups_, beam_size_;
};

/** The tokens a decoding emitted, in order, with the encoder frames it emitted them on. */
struct Decoding {
    std::vector<int32_t> ids;
    std::vector<int64_t> frames;
    /** The graphs the decoding computed, each a round trip to the backend. */
    size_t graphs = 0;
    /** The beam search's score of the hypothesis, its log-probability; 0 for greedy decoding. */
    float score = 0;
};

/** Told the fraction of the frames a decoding has passed; answering false stops it, which returns what it has found. */
using DecodingProgress = std::function<bool(double done)>;

/**
 * The decodings of a transducer's logits on one backend, each step a graph computed there: the decoder's outputs of the
 * contexts it has not computed yet, and the joiner's logits of frames with them.
 */
class Decoder {
public:
    Decoder(const Transducer & transducer, ggml_backend_t backend);
    ~Decoder();
    Decoder(const Decoder &) = delete;
    Decoder & operator=(const Decoder &) = delete;

    /**
     * The model card's greedy decoding of `encoded` ([T, joint width] row-major): from the initial context, the
     * argmax of each frame's logits, the first of equal ones as numpy's argmax takes it, emitted where it is not the
     * blank and heard by the decoder, one token at most on a frame. The decoder's output changes only when a token is
     * emitted, so one graph evaluates the joiner at a run of frames and the host takes the first frame whose argmax is
     * a token.
     */
    Decoding greedy(const std::vector<float> & encoded, const DecodingProgress & progress = {});

    /**
     * Parapper's modified beam search with Kanaria's configuration (StatelessRnntBeamConfig::model_reference() with
     * Kanaria's initial context, crates/parapper-models/src/asr/decoder/rnnt/beam.rs), the best hypothesis of a beam of
     * kanaria.decoder.beam_size: at each frame every hypothesis either hears the blank or emits one of its beam_size
     * best tokens; a hypothesis whose tokens another emits on the frame takes that path's probability too (log-add-exp),
     * keeping the better path's frames; of the hypotheses with the same number of tokens and the same last two the best
     * alone is kept, and the beam_size best by log-probability go on. At the end the best per token, counting the two
     * tokens of the initial context, is the result.
     */
    Decoding beam(const std::vector<float> & encoded, const DecodingProgress & progress = {});

private:
    /**
     * The decoder's outputs of the contexts one decoding has heard. A decoding holds its own, so that what a model
     * keeps does not grow with the requests it serves.
     */
    using Outputs = std::map<Context, std::vector<float>>;

    /**
     * Computes in one graph the decoder's outputs of those of `contexts` not in `outputs` yet, and adds them, so that a
     * context's output is computed once in a decoding whichever others share its graph.
     */
    void decode_new(Outputs & outputs, const std::vector<Context> & contexts, size_t & graphs);
    /** The logits of the frame at `frame` of `encoded` with each of `contexts`' outputs, [contexts, vocab] row-major. */
    std::vector<float> logits(Outputs & outputs, const std::vector<float> & encoded, int64_t frame, const std::vector<Context> & contexts,
                              size_t & graphs);

    const Transducer & t_;
    ggml_backend_t backend_;
    ggml_gallocr_t allocr_;
};

}  // namespace kanaria
