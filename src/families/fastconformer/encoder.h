#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "graph.h"
#include "model-file.h"

namespace fastconformer {

/** Intermediate results of the encoder, for the checks. */
struct EncoderStages {
    /** The subsampling's output before the input scaling, after the frames a chunk drops, [d_model, frames / factor]. */
    ggml_tensor * subsampled = nullptr;
    /** The output of each conformer layer, [d_model, frames / factor] each. */
    std::vector<ggml_tensor *> layers;
};

/**
 * The part of a stream of features one chunk of a cache-aware streaming encoder takes (CacheAwareStreamingAudioBuffer
 * in nemo/collections/asr/parts/utils/streaming_utils.py): the frames it repeats from before it for the subsampling,
 * zeros before the first frame, then its new frames from `start`, and the subsampled frames it drops, which the
 * repeated ones give.
 */
struct ChunkInput {
    int64_t start = 0, cached = 0, fresh = 0, drop = 0;
};

/** Haas's streaming window in encoder frames. The chunk to decode starts at `offset` in the buffer. */
struct HaasWindow {
    int left = 0, chunk = 0, right = 0, offset = 0;
};

/**
 * The caches a cache-aware streaming encoder carries from one chunk into the next, on the encoder's backend: for each
 * layer the last inputs of its attention after the layer norm, as many as the left context, and the last inputs of
 * its depthwise convolution after the GLU, as many as it sees before its own frame, zeros before the first frame.
 */
class EncoderCaches {
public:
    EncoderCaches(int layers, int d_model, int attention, int convolution, ggml_backend_t backend);
    EncoderCaches(const EncoderCaches &) = delete;
    EncoderCaches & operator=(const EncoderCaches &) = delete;

    /** Empties the caches, for a new stream. */
    void reset();

    ggml_tensor * attention(int layer) const { return attention_[(size_t) layer]; }
    ggml_tensor * convolution(int layer) const { return convolution_[(size_t) layer]; }
    /** The rows of the attention caches the stream has filled, the last ones of each. */
    int64_t valid = 0;

private:
    std::unique_ptr<ggml_context, decltype(&ggml_free)> context_{nullptr, ggml_free};
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer_{nullptr, ggml_backend_buffer_free};
    std::vector<ggml_tensor *> attention_, convolution_;
};

/**
 * NeMo's ConformerEncoder with dw_striding subsampling and relative positional self-attention, with or without the
 * biases of its conformer layers (use_bias). The attention is fastconformer.encoder.attention: NeMo's
 * self_attention_model "rel_pos" over the whole utterance (att_context_size [-1, -1]), "rel_pos_local_attn",
 * Longformer's attention over the frames within fastconformer.encoder.attention_context of each frame on either side,
 * with fastconformer.encoder.global_tokens frames from the first on that every frame attends to and that attend to
 * every frame, or "rel_pos_chunked", a cache-aware streaming encoder's "rel_pos" with att_context_style
 * "chunked_limited", which runs a chunk at a time (build_chunk()) with a causal subsampling, causal depthwise
 * convolutions and a layer norm after each.
 *
 * ConformerEncoder.forward_internal() (nemo/collections/asr/modules/conformer_encoder.py) runs on a batch padded to
 * its longest utterance and masks the padding out of every convolution and attention; MaskedConvSequential
 * (parts/submodules/subsampling.py) zeroes the subsampling's padded frames between its layers. Every valid output
 * depends on the valid frames and on zeros alone, so this runs on the valid frames of one utterance.
 */
class Encoder {
public:
    Encoder(const ModelFile & m, ggml_backend_t backend);
    ~Encoder();

    /**
     * The encoder's output for `features` ([frames, mels] row-major), [d_model, subsampled_frames(frames)].
     * Haas can condition the first layer on a unit voiceprint and restrict every layer to a streaming window.
     */
    ggml_tensor * build(Graph & g, const std::vector<float> & features, int64_t frames, EncoderStages * stages = nullptr,
                        const std::vector<float> & voiceprint = {}, const HaasWindow * window = nullptr) const;

    /**
     * A streaming encoder's output for one chunk of `features` ([frames, mels] row-major) as `chunk` cuts it, its
     * attention and convolutions reading `caches` and writing the chunk's rows into them, [d_model, frames of the chunk].
     * The graph is computed before the next chunk's is built, which reads what it writes.
     */
    ggml_tensor * build_chunk(Graph & g, const std::vector<float> & features, const ChunkInput & chunk, EncoderCaches & caches,
                              EncoderStages * stages = nullptr) const;

    /**
     * How a streaming encoder cuts `frames` frames of features into chunks of `chunk_frames` encoder frames, as NeMo's
     * buffer cuts them: the first takes one frame and the subsampling factor's for each further encoder frame, each
     * later one the factor's for each of its encoder frames or what is left, but none fewer than the factor, which the
     * buffer stops before.
     */
    std::vector<ChunkInput> chunks(int64_t frames, int chunk_frames) const;

    /** Caches for a stream of this encoder. */
    std::unique_ptr<EncoderCaches> caches() const;

    /** The model's language prompt `prompt`, an index of prompt.up.prompts, applied to the encoder's output `x`. */
    ggml_tensor * prompt(ggml_context * ctx, ggml_tensor * x, int prompt) const;

    /** The frames after subsampling: calc_length() of the three stride-2 convolutions. */
    int64_t subsampled_frames(int64_t frames) const;

    /** Whether the encoder streams chunk by chunk with caches (attention "rel_pos_chunked"). */
    bool streaming() const { return chunked_; }

    int d_model() const { return d_model_; }
    int subsampling_factor() const { return 1 << sub_layers_; }

private:
    ggml_tensor * linear(ggml_context * ctx, ggml_tensor * x, const std::string & name, bool bias) const;
    ggml_tensor * layer_norm(ggml_context * ctx, ggml_tensor * x, const std::string & name) const;
    /** The subsampling of `frames` frames of features, [mels, frames] in ggml order. */
    ggml_tensor * subsample(Graph & g, const std::vector<float> & features, int64_t frames) const;
    /** The layers on the scaled subsampling's output, with build()'s attention inputs or, for a chunk, its caches. */
    ggml_tensor * conformer(Graph & g, ggml_tensor * x, EncoderCaches * caches, EncoderStages * stages,
                            const std::vector<float> & voiceprint, const HaasWindow * window) const;
    ggml_tensor * feed_forward(ggml_context * ctx, ggml_tensor * x, const std::string & name) const;
    /** The positional encodings and the mask for local or windowed attention, shared by every layer. */
    struct AttentionInputs {
        ggml_tensor * pos;
        ggml_tensor * mask;
    };
    AttentionInputs attention_inputs(Graph & g, int64_t t) const;
    ggml_tensor * attention(Graph & g, ggml_tensor * x, const AttentionInputs & in, const std::string & name) const;
    ggml_tensor * chunk_attention(Graph & g, ggml_tensor * x, const AttentionInputs & in, EncoderCaches & caches, int layer) const;
    ggml_tensor * local_attention(Graph & g, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v, const AttentionInputs & in,
                                  const std::string & name) const;
    /** The convolution module; with `cache`, a causal one whose frames before its input the cache holds. */
    ggml_tensor * convolution(Graph & g, ggml_tensor * x, const std::string & name, ggml_tensor * cache,
                              const std::vector<ggml_tensor *> & tap_masks) const;

    /** The projections of attention's fixed positions, shared by every utterance. */
    struct Positions;
    mutable std::unique_ptr<Positions> positions_;
    ggml_backend_t backend_;
    const ModelFile & m_;
    int mels_, d_model_, layers_, heads_, conv_kernel_, sub_layers_;
    /** The frames the depthwise convolution sees before its own; it sees as many after it as its kernel leaves. */
    int conv_before_;
    float eps_, pos_base_, xscale_, ff_factor_;
    /** Whether the conformer layers' linear layers and pointwise convolutions have biases; the subsampling's always do. */
    bool use_bias_;
    /** Whether the subsampling's convolutions are causal, and whether a layer norm follows each depthwise convolution. */
    bool causal_subsampling_, conv_layer_norm_;
    /** Whether the attention is local; the frames each frame sees on either side and the global tokens if it is. */
    bool local_;
    /** Whether it is chunked; the frames before a chunk its frames see, which the caches hold, as context_ if it is. */
    bool chunked_;
    int context_ = 0, global_tokens_ = 0;
    /** A chunked encoder's frames of features a chunk repeats from before it, and subsampled frames it drops. */
    int pre_encode_frames_ = 0, drop_frames_ = 0;
    int64_t cached_span_ = 0;
};

}  // namespace fastconformer
