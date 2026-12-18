#include "modernbert.h"

#include <cmath>
#include <cstdlib>
#include <utility>

ModernBert::ModernBert(const ModelFile & m, std::string prefix, ModernBertConfig config)
    : m_(m), prefix_(std::move(prefix)), c_(std::move(config)), head_dim_(c_.hidden / c_.heads) {}

ggml_tensor * ModernBert::build(Graph & g, ggml_tensor * x, int64_t n, std::vector<ggml_tensor *> * layers) const {
    ggml_context * ctx = g.ctx();
    auto layer_norm = [&](ggml_tensor * in, const std::string & w) { return ggml_mul(ctx, ggml_norm(ctx, in, c_.eps), m_.tensor(prefix_ + w)); };

    std::vector<int32_t> positions(n);
    for (int64_t i = 0; i < n; i++) positions[i] = (int32_t) i;
    ggml_tensor * pos = g.input(positions, n);
    std::vector<float> window(n * n);
    for (int64_t q = 0; q < n; q++)
        for (int64_t k = 0; k < n; k++) window[q * n + k] = std::llabs(q - k) <= c_.window ? 0.0f : -INFINITY;
    ggml_tensor * local_mask = g.input(window, n, n);

    x = layer_norm(x, "embd_norm");
    if (layers) layers->push_back(x);
    for (int l = 0; l < c_.layers; l++) {
        const std::string b = "blk." + std::to_string(l) + ".";
        const bool global = c_.global.at(l) != 0;
        ggml_tensor * h = l == 0 ? x : layer_norm(x, b + "attn_norm");
        ggml_tensor * q = ggml_reshape_3d(ctx, mul_mat(ctx, m_.tensor(prefix_ + b + "attn_q"), h), head_dim_, c_.heads, n);
        ggml_tensor * k = ggml_reshape_3d(ctx, mul_mat(ctx, m_.tensor(prefix_ + b + "attn_k"), h), head_dim_, c_.heads, n);
        ggml_tensor * v = ggml_reshape_3d(ctx, mul_mat(ctx, m_.tensor(prefix_ + b + "attn_v"), h), head_dim_, c_.heads, n);
        const float theta = global ? c_.theta_global : c_.theta_local;
        q = ggml_rope_ext(ctx, q, pos, nullptr, head_dim_, GGML_ROPE_TYPE_NEOX, 0, theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        k = ggml_rope_ext(ctx, k, pos, nullptr, head_dim_, GGML_ROPE_TYPE_NEOX, 0, theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        ggml_tensor * qh = ggml_cont(ctx, ggml_permute(ctx, q, 0, 2, 1, 3));
        ggml_tensor * kh = ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3));
        ggml_tensor * vt = ggml_cont(ctx, ggml_permute(ctx, v, 1, 2, 0, 3));
        ggml_tensor * kq = mul_mat(ctx, kh, qh);
        kq = ggml_soft_max_ext(ctx, kq, global ? nullptr : local_mask, 1.0f / std::sqrt((float) head_dim_), 0.0f);
        ggml_tensor * o = mul_mat(ctx, vt, kq);
        o = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, o, 0, 2, 1, 3)), c_.hidden, n);
        x = ggml_add(ctx, x, mul_mat(ctx, m_.tensor(prefix_ + b + "attn_out"), o));

        h = layer_norm(x, b + "ffn_norm");
        ggml_tensor * act = ggml_gelu_erf(ctx, mul_mat(ctx, m_.tensor(prefix_ + b + "ffn_act"), h));
        h = ggml_mul(ctx, act, mul_mat(ctx, m_.tensor(prefix_ + b + "ffn_gate"), h));
        x = ggml_add(ctx, x, mul_mat_f32_activations(ctx, m_.tensor(prefix_ + b + "ffn_down"), h));
        if (layers && l + 1 < c_.layers) layers->push_back(x);
    }
    x = layer_norm(x, "final_norm");
    if (layers) layers->push_back(x);
    return x;
}
