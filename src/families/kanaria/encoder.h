#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "graph.h"
#include "model-file.h"
#include "modernbert.h"

namespace kanaria {

/** How the stacks attend: ggml_flash_attn_ext(), or two matrix products and a softmax. */
enum class Attention { Flash, Products };

const char * attention_name(Attention attention);

/** Intermediate results of the encoder, for the checks; each [width, frames]. */
struct EncoderStages {
    /** The frontend's convolutions with their SiLU and its ConvNeXt block, [mel bins, frames, channels] each. */
    ggml_tensor * convs = nullptr, * convnext = nullptr;
    /** The frontend's output after its norm, at the frontend's rate. */
    ggml_tensor * frontend = nullptr;
    /** Each stack's output after its norm, at the stack's rate. */
    std::vector<ggml_tensor *> stacks;
    /** The stream at the frontend's rate after each stack is combined into it; none for the first stack. */
    std::vector<ggml_tensor *> streams;
    /** The stream inside each stack after each of its layers, at the stack's rate. */
    std::vector<std::vector<ggml_tensor *>> layers;
    /** The stacks' output at the widest width, downsampled to the output's rate. */
    ggml_tensor * downsampled = nullptr;
    /** The branch's input, pooled and projected; its stream after the embedding norm and each layer; its output. */
    ggml_tensor * lm_input = nullptr;
    std::vector<ggml_tensor *> lm_layers;
    ggml_tensor * lm_output = nullptr;
};

/**
 * Kanaria v1.0's encoder, as its ONNX export computes it: a frontend of three convolutions with SiLU, a ConvNeXt block
 * and a linear layer with a layer norm, at half the features' rate; then stacks derived from Zipformer's, each at a
 * rate the stack's factor divides the frontend's by, whose layers are a GeGLU feed-forward layer, attention with
 * rotary embeddings over the two halves of each head, a convolution module (a GLU, a depthwise convolution and SiLU) and
 * another feed-forward layer, each after a layer norm and added to the stream; then the stacks' outputs joined at the
 * widest width and downsampled by 2, a ModernBERT-Ja-70M branch on them at half that rate added back, and a projection
 * to the joiner's width.
 *
 * The stream between the stacks keeps the frontend's rate. A stack takes it at its own width, padded with zeros or cut,
 * downsampled by a weighted sum of each run of `factor` frames, the last frame repeated to fill the last run; its output
 * is repeated `factor` times and combined into the stream as stream + combiner * (output - stream). The joined output
 * takes each width from the last stack at least that wide.
 *
 * The export masks the frames past each utterance's length in a batch; every frame of one utterance is within it, so
 * this computes the frames of one utterance without the masks.
 *
 * The stacks attend with flash attention on Metal, where it computes heads of the keys' width, the values padded with
 * zeros to it, and with two products on any other backend. On an Apple M5 with the Q8_0 file, flash attention took the
 * encoder from 57.4 to 54.7 ms on 25.5 s of audio and from 120.6 to 113.3 ms on 45 s, and left 10.5 s at 27.5 to 28.0
 * ms (medians of 5 rounds, 2026-12-11); Metal's matrix kernel rounds the keys and values to half precision, which put
 * the last stack's output 47 dB from the export with the products and 58 to 65 dB with flash attention.
 */
class Encoder {
public:
    /** The encoder of `m` on `backend`, attending as `attention` forces or as the backend chooses. */
    Encoder(const ModelFile & m, ggml_backend_t backend, std::optional<Attention> attention = std::nullopt);

    Attention attention() const { return flash_ ? Attention::Flash : Attention::Products; }

    /** The encoder's output for `features` ([frames, mels] row-major), [joint width, output_frames(frames)]. */
    ggml_tensor * build(Graph & g, const std::vector<float> & features, int64_t frames, EncoderStages * stages = nullptr) const;

    /** The frontend's frames for `frames` frames of features: (frames - 7) / 2. */
    int64_t frontend_frames(int64_t frames) const;

    /** The output's frames for `frames` frames of features, half the frontend's rounded up. */
    int64_t output_frames(int64_t frames) const;

    int joint_width() const { return joint_; }

private:
    ggml_tensor * linear(ggml_context * ctx, ggml_tensor * x, const std::string & name) const;
    ggml_tensor * layer_norm(ggml_context * ctx, ggml_tensor * x, const std::string & name) const;
    ggml_tensor * frontend(Graph & g, const std::vector<float> & features, int64_t frames, EncoderStages * stages) const;
    /** One layer of stack `s` on `x` [width, t], with the positions `pos` of its rotary embeddings. */
    ggml_tensor * layer(ggml_context * ctx, ggml_tensor * x, ggml_tensor * pos, int s, const std::string & name) const;
    ggml_tensor * feed_forward(ggml_context * ctx, ggml_tensor * x, const std::string & name) const;
    /** The weighted sum of each run of weights.size() frames of `x` [width, t], the last frame repeated to fill the last. */
    ggml_tensor * downsample(ggml_context * ctx, ggml_tensor * x, const std::vector<float> & weights) const;
    /** Each frame of `x` repeated `factor` times, the first `t` of them. */
    ggml_tensor * upsample(ggml_context * ctx, ggml_tensor * x, int factor, int64_t t) const;

    const ModelFile & m_;
    std::vector<int32_t> layers_, heads_, kernels_, factors_;
    std::vector<int64_t> widths_;
    /** The weights of each stack's downsampling (none for the first) and of the output's. */
    std::vector<std::vector<float>> downsample_;
    std::vector<float> output_downsample_;
    int head_width_, value_width_, joint_, lm_pool_;
    bool flash_;
    float theta_, eps_;
    std::unique_ptr<ModernBert> lm_;
};

}  // namespace kanaria
