#pragma once

#include <vector>

#include "decoder.h"
#include "model-file.h"

namespace fastconformer {

/**
 * NeMo's ConvASRDecoder (nemo/collections/asr/modules/conv_asr.py), the head of a CTC checkpoint: a convolution of
 * width 1 from the encoder's frames to the tokens and the blank, the last class. NeMo returns its log-softmax, which
 * changes no argmax and is left out.
 */
class CtcHead {
public:
    explicit CtcHead(const ModelFile & m);

    /** The logits of the encoder's output [d_model, T], [outputs, T]. */
    ggml_tensor * build(ggml_context * ctx, ggml_tensor * encoded) const;

    int outputs() const { return outputs_; }

private:
    const ModelFile & m_;
    int outputs_;
};

/**
 * NeMo's greedy CTC decoding of one utterance, GreedyBatchedCTCInfer
 * (nemo/collections/asr/parts/submodules/ctc_greedy_decoding.py) and AbstractCTCDecoding.decode_hypothesis()
 * (ctc_decoding.py): the label of each frame is the argmax of its logits, the first of equal values as torch's argmax
 * takes it, and each run of one token is emitted once, on the frame it starts on, the blank emitting nothing. It
 * computes on the host from the logits the encoder's graph gives, so that it takes no graph.
 */
class CtcGreedyDecoder : public Decoder {
public:
    explicit CtcGreedyDecoder(const ModelFile & m);

    /** The tokens of `logits`, CtcHead's output, [T, outputs] row-major. */
    Decoding decode(const std::vector<float> & logits, ggml_backend_t backend, const DecodingProgress & progress) const override;

    int blank() const override { return blank_; }

private:
    int blank_;
};

}  // namespace fastconformer
