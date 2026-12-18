#include "ctc.h"

#include "graph.h"

namespace fastconformer {

CtcHead::CtcHead(const ModelFile & m) : m_(m), outputs_((int) m.tensor("ctc.weight")->ne[1]) {}

ggml_tensor * CtcHead::build(ggml_context * ctx, ggml_tensor * encoded) const {
    return ggml_add(ctx, mul_mat(ctx, m_.tensor("ctc.weight"), encoded), m_.tensor("ctc.bias"));
}

CtcGreedyDecoder::CtcGreedyDecoder(const ModelFile & m) : blank_((int) m.u32("fastconformer.decoder.blank_id")) {}

Decoding CtcGreedyDecoder::decode(const std::vector<float> & logits, ggml_backend_t, const DecodingProgress & progress) const {
    const int outputs = blank_ + 1;
    const int64_t frames = (int64_t) (logits.size() / (size_t) outputs);
    Decoding d;
    d.ctc = true;
    int previous = blank_;
    for (int64_t t = 0; t < frames; t++) {
        if (progress && t % 256 == 0 && !progress((double) t / (double) frames)) break;
        const int label = first_argmax(&logits[(size_t) t * (size_t) outputs], outputs);
        if (label != blank_ && label != previous) {
            d.ids.push_back(label);
            d.frames.push_back(t);
        }
        previous = label;
    }
    return d;
}

}  // namespace fastconformer
