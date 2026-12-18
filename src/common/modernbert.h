#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "graph.h"
#include "model-file.h"

/** The shape of a ModernBERT encoder, as its file's keys give it. */
struct ModernBertConfig {
    int hidden = 0, heads = 0, layers = 0;
    /** Local layers attend to the positions at most `window` away on either side. */
    int window = 0;
    float eps = 0, theta_global = 0, theta_local = 0;
    /** For each layer, whether it attends globally (1) or locally (0). */
    std::vector<int32_t> global;
};

/**
 * ModernBERT's encoder after its token embeddings (transformers' ModernBertModel): the embeddings' layer norm, then
 * pre-norm layers of attention with rotary embeddings over the two halves of each head (GGML_ROPE_TYPE_NEOX), whose
 * base differs in global and local layers, and a GeGLU feed-forward layer, then a final layer norm. The first layer
 * has no norm before its attention. Its norms and linear layers have no biases. The tensors are under `prefix`:
 * embd_norm, blk.<l>.attn_norm, attn_q, attn_k, attn_v, attn_out, ffn_norm, ffn_act, ffn_gate, ffn_down, final_norm.
 *
 * Activations are channel-first ([hidden, positions]), so a linear layer is one matrix product.
 */
class ModernBert {
public:
    ModernBert(const ModelFile & m, std::string prefix, ModernBertConfig config);

    /**
     * The encoder's output for `x`, the embeddings of `n` positions before their norm, [hidden, n]. When `layers` is
     * given it receives the hidden states: the embeddings after their norm, then the output of each layer, the last
     * after the final norm.
     */
    ggml_tensor * build(Graph & g, ggml_tensor * x, int64_t n, std::vector<ggml_tensor *> * layers = nullptr) const;

    const ModernBertConfig & config() const { return c_; }

private:
    const ModelFile & m_;
    std::string prefix_;
    ModernBertConfig c_;
    int head_dim_;
};
