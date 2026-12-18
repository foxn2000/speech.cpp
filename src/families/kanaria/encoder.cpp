#include "encoder.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>

#include "error.h"
#include "layout.h"
#include "log.h"

namespace kanaria {

namespace {

std::vector<float> read_tensor(const ModelFile & m, const std::string & name) {
    ggml_tensor * t = m.tensor(name);
    std::vector<float> f(ggml_nelements(t));
    ggml_backend_tensor_get(t, f.data(), 0, ggml_nbytes(t));
    return f;
}

/**
 * The depthwise convolution of `x` [channels, width, height] by `kernel` [kw, kh, 1, channels], [channels, width',
 * height']: ggml_conv_2d_dw_direct() on the channel-fastest layout, which its result keeps, with the kernel's taps
 * channel-fastest as well, as the CPU asserts and Vulkan's shader reads them without looking at the strides.
 */
ggml_tensor * depthwise(ggml_context * ctx, ggml_tensor * x, ggml_tensor * kernel, int pad_w, int pad_h) {
    kernel = ggml_permute(ctx, ggml_cont(ctx, ggml_permute(ctx, kernel, 2, 3, 1, 0)), 3, 2, 0, 1);
    ggml_tensor * y = ggml_conv_2d_dw_direct(ctx, kernel, ggml_permute(ctx, x, 2, 0, 1, 3), 1, 1, pad_w, pad_h, 1, 1);
    return ggml_permute(ctx, y, 1, 2, 0, 3);
}

/** Whether `backend` computes flash attention of float32 heads of `width` without a mask. */
bool computes_flash_attention(ggml_backend_t backend, int64_t width) {
    ggml_init_params params = {ggml_tensor_overhead() * 8, nullptr, true};
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init(params), ggml_free);
    ggml_tensor * q = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, width, 2, 1, 1);
    ggml_tensor * k = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, width, 3, 1, 1);
    ggml_tensor * v = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, width, 3, 1, 1);
    ggml_tensor * attention = ggml_flash_attn_ext(ctx.get(), q, k, v, nullptr, 1.0f, 0.0f, 0.0f);
    ggml_prec_set_acc(attention, GGML_PREC_F32);
    return ggml_backend_supports_op(backend, attention);
}

ggml_tensor * positions(Graph & g, int64_t n) {
    std::vector<int32_t> p((size_t) n);
    for (int64_t i = 0; i < n; i++) p[(size_t) i] = (int32_t) i;
    return g.input(p, n);
}

}  // namespace

const char * attention_name(Attention attention) {
    return attention == Attention::Flash ? "flash attention" : "two matrix products";
}

Encoder::Encoder(const ModelFile & m, ggml_backend_t backend, std::optional<Attention> attention)
    : m_(m),
      layers_(m.i32_array("kanaria.encoder.stack_layers")),
      heads_(m.i32_array("kanaria.encoder.stack_heads")),
      kernels_(m.i32_array("kanaria.encoder.stack_kernels")),
      factors_(m.i32_array("kanaria.encoder.stack_factors")),
      head_width_((int) m.u32("kanaria.encoder.head_width")),
      value_width_((int) m.u32("kanaria.encoder.value_width")),
      joint_((int) m.tensor("enc.proj.weight")->ne[1]),
      lm_pool_((int) m.u32("kanaria.lm.pool")),
      theta_(m.f32("kanaria.encoder.rope_theta")),
      eps_(m.f32("kanaria.encoder.norm_eps")) {
    const bool metal = std::strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(ggml_backend_get_device(backend))), "MTL") == 0;
    const bool computes = computes_flash_attention(backend, head_width_);
    flash_ = attention ? *attention == Attention::Flash : metal && computes;
    if (flash_ && !computes) {
        throw Error(Fault::Device, std::string("the device ") + ggml_backend_name(backend) + " cannot compute flash attention over heads of " +
                                       std::to_string(head_width_));
    }
    log_message(LogLevel::Info, std::string("Kanaria's encoder attends with ") + attention_name(this->attention()) + " on " + ggml_backend_name(backend));
    for (size_t s = 0; s < layers_.size(); s++) {
        const std::string k = "stk." + std::to_string(s) + ".";
        widths_.push_back(m.tensor(k + "norm.weight")->ne[0]);
        downsample_.push_back(s == 0 ? std::vector<float>() : read_tensor(m, k + "downsample"));
    }
    output_downsample_ = read_tensor(m, "out.downsample");
    ModernBertConfig lm;
    lm.hidden = (int) m.tensor("lm.embd_norm")->ne[0];
    lm.heads = (int) m.u32("kanaria.lm.num_heads");
    lm.layers = (int) m.u32("kanaria.lm.num_layers");
    lm.window = (int) m.u32("kanaria.lm.window");
    lm.eps = m.f32("kanaria.lm.norm_eps");
    lm.theta_global = m.f32("kanaria.lm.rope_theta_global");
    lm.theta_local = m.f32("kanaria.lm.rope_theta_local");
    lm.global = m.i32_array("kanaria.lm.layer_global");
    lm_ = std::make_unique<ModernBert>(m, "lm.", lm);
}

int64_t Encoder::frontend_frames(int64_t frames) const {
    return (frames - 7) / 2;
}

int64_t Encoder::output_frames(int64_t frames) const {
    return (frontend_frames(frames) + 1) / 2;
}

ggml_tensor * Encoder::linear(ggml_context * ctx, ggml_tensor * x, const std::string & name) const {
    return ggml_add(ctx, mul_mat(ctx, m_.tensor(name + ".weight"), x), m_.tensor(name + ".bias"));
}

ggml_tensor * Encoder::layer_norm(ggml_context * ctx, ggml_tensor * x, const std::string & name) const {
    return ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, x, eps_), m_.tensor(name + ".weight")), m_.tensor(name + ".bias"));
}

ggml_tensor * Encoder::frontend(Graph & g, const std::vector<float> & features, int64_t frames, EncoderStages * stages) const {
    ggml_context * ctx = g.ctx();
    const int64_t mels = (int64_t) (features.size() / (size_t) frames);
    // The convolutions, each the product of its kernel with its input's im2col in float32, channel-fastest;
    // ggml_conv_2d() rounds the im2col to half precision, 54 dB from the export after the first convolution.
    ggml_tensor * x = ggml_reshape_4d(ctx, g.input(features, mels, frames), mels, frames, 1, 1);
    for (int i = 0; i < 3; i++) {
        const std::string c = "fe.conv" + std::to_string(i);
        ggml_tensor * w = m_.tensor(c + ".weight");
        if (i > 0) x = ggml_cont(ctx, ggml_permute(ctx, x, 2, 0, 1, 3));
        ggml_tensor * cols = ggml_im2col(ctx, w, x, kConvStrides[i][0], kConvStrides[i][1], i == 0 ? 1 : 0, 0, 1, 1, true, GGML_TYPE_F32);
        x = mul_mat(ctx, ggml_reshape_2d(ctx, w, w->ne[0] * w->ne[1] * w->ne[2], w->ne[3]),
                    ggml_reshape_2d(ctx, cols, cols->ne[0], cols->ne[1] * cols->ne[2]));
        x = ggml_reshape_3d(ctx, ggml_silu(ctx, ggml_add(ctx, x, m_.tensor(c + ".bias"))), w->ne[3], cols->ne[1], cols->ne[2]);
    }
    if (stages) stages->convs = ggml_cont(ctx, ggml_permute(ctx, x, 2, 0, 1, 3));
    // The ConvNeXt block, channel-fastest: a depthwise convolution, a pointwise one with GELU and another, added back.
    const int64_t c = x->ne[0], w = x->ne[1], h = x->ne[2];
    ggml_tensor * y = ggml_add(ctx, depthwise(ctx, x, m_.tensor("fe.dw.weight"), 3, 3), m_.tensor("fe.dw.bias"));
    y = ggml_gelu_erf(ctx, linear(ctx, ggml_reshape_2d(ctx, ggml_cont(ctx, y), c, w * h), "fe.pw1"));
    x = ggml_add(ctx, x, ggml_reshape_3d(ctx, linear(ctx, y, "fe.pw2"), c, w, h));
    if (stages) stages->convnext = ggml_cont(ctx, ggml_permute(ctx, x, 2, 0, 1, 3));
    // Each frame's channels and mel bins, the mel axis fastest, through a linear layer and a layer norm.
    x = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, x, 1, 0, 2, 3)), w * c, h);
    return layer_norm(ctx, linear(ctx, x, "fe.out"), "fe.norm");
}

ggml_tensor * Encoder::feed_forward(ggml_context * ctx, ggml_tensor * x, const std::string & name) const {
    ggml_tensor * h = layer_norm(ctx, x, name + "_norm");
    h = ggml_mul(ctx, ggml_gelu_erf(ctx, linear(ctx, h, name + "_act")), linear(ctx, h, name + "_gate"));
    return ggml_add(ctx, x, linear(ctx, h, name + "_down"));
}

ggml_tensor * Encoder::layer(ggml_context * ctx, ggml_tensor * x, ggml_tensor * pos, int s, const std::string & name) const {
    const int64_t t = x->ne[1], d = x->ne[0];
    const int heads = heads_[(size_t) s];
    x = feed_forward(ctx, x, name + "ffn_pre");

    ggml_tensor * h = layer_norm(ctx, x, name + "attn_norm");
    ggml_tensor * q = ggml_reshape_3d(ctx, linear(ctx, h, name + "attn_q"), head_width_, heads, t);
    ggml_tensor * k = ggml_reshape_3d(ctx, linear(ctx, h, name + "attn_k"), head_width_, heads, t);
    ggml_tensor * v = ggml_reshape_3d(ctx, linear(ctx, h, name + "attn_v"), value_width_, heads, t);
    q = ggml_rope_ext(ctx, q, pos, nullptr, head_width_, GGML_ROPE_TYPE_NEOX, 0, theta_, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    k = ggml_rope_ext(ctx, k, pos, nullptr, head_width_, GGML_ROPE_TYPE_NEOX, 0, theta_, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    const float scale = 1.0f / std::sqrt((float) head_width_);
    ggml_tensor * o;
    if (flash_) {
        // The values padded with zeros to the keys' width, whose extra channels the output leaves out.
        ggml_tensor * padded = ggml_pad(ctx, v, head_width_ - value_width_, 0, 0, 0);
        ggml_tensor * a = ggml_flash_attn_ext(ctx, ggml_permute(ctx, q, 0, 2, 1, 3), ggml_permute(ctx, k, 0, 2, 1, 3),
                                              ggml_permute(ctx, padded, 0, 2, 1, 3), nullptr, scale, 0.0f, 0.0f);
        ggml_prec_set_acc(a, GGML_PREC_F32);
        o = ggml_cont(ctx, ggml_view_3d(ctx, a, value_width_, heads, t, a->nb[1], a->nb[2], 0));
    } else {
        ggml_tensor * qh = ggml_cont(ctx, ggml_permute(ctx, q, 0, 2, 1, 3));
        ggml_tensor * kh = ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3));
        ggml_tensor * vt = ggml_cont(ctx, ggml_permute(ctx, v, 1, 2, 0, 3));
        o = mul_mat(ctx, vt, ggml_soft_max_ext(ctx, mul_mat(ctx, kh, qh), nullptr, scale, 0.0f));
        o = ggml_cont(ctx, ggml_permute(ctx, o, 0, 2, 1, 3));
    }
    o = ggml_reshape_2d(ctx, o, (int64_t) value_width_ * heads, t);
    x = ggml_add(ctx, x, linear(ctx, o, name + "attn_out"));

    h = layer_norm(ctx, x, name + "conv_norm");
    h = ggml_mul(ctx, linear(ctx, h, name + "conv_a"), ggml_sigmoid(ctx, linear(ctx, h, name + "conv_gate")));
    const int kernel = kernels_[(size_t) s];
    ggml_tensor * w = ggml_reshape_4d(ctx, m_.tensor(name + "conv_dw.weight"), kernel, 1, 1, d);
    h = ggml_reshape_2d(ctx, ggml_cont(ctx, depthwise(ctx, ggml_reshape_3d(ctx, h, d, t, 1), w, (kernel - 1) / 2, 0)), d, t);
    h = ggml_silu(ctx, ggml_add(ctx, h, m_.tensor(name + "conv_dw.bias")));
    x = ggml_add(ctx, x, linear(ctx, h, name + "conv_out"));

    return feed_forward(ctx, x, name + "ffn_post");
}

ggml_tensor * Encoder::downsample(ggml_context * ctx, ggml_tensor * x, const std::vector<float> & weights) const {
    const int64_t f = (int64_t) weights.size(), d = x->ne[0], t = x->ne[1], out = (t + f - 1) / f;
    x = ggml_cont(ctx, x);
    if (out * f > t) {
        ggml_tensor * last = ggml_view_2d(ctx, x, d, 1, x->nb[1], (size_t) (t - 1) * x->nb[1]);
        x = ggml_concat(ctx, x, ggml_repeat(ctx, last, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, out * f - t)), 1);
    }
    ggml_tensor * sum = nullptr;
    for (int64_t i = 0; i < f; i++) {
        ggml_tensor * frames = ggml_cont(ctx, ggml_view_2d(ctx, x, d, out, x->nb[1] * (size_t) f, x->nb[1] * (size_t) i));
        ggml_tensor * weighted = ggml_scale(ctx, frames, weights[(size_t) i]);
        sum = sum ? ggml_add(ctx, sum, weighted) : weighted;
    }
    return sum;
}

ggml_tensor * Encoder::upsample(ggml_context * ctx, ggml_tensor * x, int factor, int64_t t) const {
    const int64_t d = x->ne[0], n = x->ne[1];
    ggml_tensor * repeated = ggml_repeat(ctx, ggml_reshape_3d(ctx, x, d, 1, n), ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d, factor, n));
    return ggml_view_2d(ctx, ggml_reshape_2d(ctx, repeated, d, factor * n), d, t, (size_t) d * sizeof(float), 0);
}

ggml_tensor * Encoder::build(Graph & g, const std::vector<float> & features, int64_t frames, EncoderStages * stages) const {
    ggml_context * ctx = g.ctx();
    ggml_tensor * stream = frontend(g, features, frames, stages);
    const int64_t t = stream->ne[1];
    if (stages) stages->frontend = stream;
    const size_t count = layers_.size();
    std::vector<ggml_tensor *> streams(count);
    for (size_t s = 0; s < count; s++) {
        const int64_t d = widths_[s], width = stream->ne[0];
        ggml_tensor * in = d > width ? ggml_pad(ctx, stream, (int) (d - width), 0, 0, 0)
                                     : ggml_cont(ctx, ggml_view_2d(ctx, stream, d, t, stream->nb[1], 0));
        ggml_tensor * x = s == 0 ? in : downsample(ctx, in, downsample_[s]);
        ggml_tensor * pos = positions(g, x->ne[1]);
        const std::string k = "stk." + std::to_string(s) + ".";
        if (stages) stages->layers.emplace_back();
        for (int l = 0; l < layers_[s]; l++) {
            x = layer(ctx, x, pos, (int) s, k + "blk." + std::to_string(l) + ".");
            if (stages) stages->layers.back().push_back(x);
        }
        x = layer_norm(ctx, x, k + "norm");
        if (stages) stages->stacks.push_back(x);
        if (s == 0) {
            stream = x;
        } else {
            ggml_tensor * up = upsample(ctx, x, factors_[s], t);
            stream = ggml_add(ctx, in, ggml_mul(ctx, ggml_sub(ctx, up, in), m_.tensor(k + "combiner")));
            if (stages) stages->streams.push_back(stream);
        }
        streams[s] = stream;
    }
    // Each width of the widest from the last stack at least that wide.
    ggml_tensor * joined = streams[count - 1];
    for (size_t s = count - 1; s-- > 0;) {
        const int64_t have = joined->ne[0], d = widths_[s];
        if (d <= have) continue;
        ggml_tensor * part = ggml_view_2d(ctx, streams[s], d - have, t, streams[s]->nb[1], (size_t) have * sizeof(float));
        joined = ggml_concat(ctx, joined, part, 0);
    }
    ggml_tensor * x = downsample(ctx, joined, output_downsample_);
    if (stages) stages->downsampled = x;

    // The branch hears the mean of each run of lm_pool_ frames, the last frame repeated to fill the last run.
    const int64_t n = x->ne[1], pooled = (n + lm_pool_ - 1) / lm_pool_;
    ggml_tensor * lm = downsample(ctx, x, std::vector<float>((size_t) lm_pool_, 1.0f / (float) lm_pool_));
    lm = linear(ctx, lm, "lm.in");
    if (stages) stages->lm_input = lm;
    lm = lm_->build(g, lm, pooled, stages ? &stages->lm_layers : nullptr);
    lm = linear(ctx, lm, "lm.out");
    if (stages) stages->lm_output = lm;
    x = ggml_add(ctx, x, upsample(ctx, lm, lm_pool_, n));
    return linear(ctx, x, "enc.proj");
}

}  // namespace kanaria
