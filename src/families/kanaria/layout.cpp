#include "layout.h"

#include <algorithm>
#include <string>
#include <vector>

#include "error.h"

namespace kanaria {

namespace {

/**
 * How the layout stores a tensor in a file of each weight type: a matrix of a linear layer or an embedding, which
 * ggml_mul_mat() and ggml_get_rows() alone read, in the file's type, and the convolution kernels, which ggml's
 * convolutions read in F32 alone, the norms, the biases, the frontend's filters and the rest in F32.
 */
const Storage kMatrix = quantized_storage({{GGML_TYPE_F32, "0.17.0"},
                                           {GGML_TYPE_F16, "0.17.0"},
                                           {GGML_TYPE_Q8_0, "0.17.0"},
                                           {GGML_TYPE_Q6_K, "0.17.0"},
                                           {GGML_TYPE_Q5_K, "0.17.0"},
                                           {GGML_TYPE_Q4_K, "0.17.0"}});
const Storage kF32 = float32_storage();

/**
 * The stateless decoder's and the joiner's matrices, 3.2 MB of a file: as kMatrix, but in Q8_0 in a file of a K-quant.
 * In Q4_K they dropped the end of the texts of the reference recordings of 6, 10 and 25 s, greedily and by beam search;
 * in Q8_0 they leave every word of each (Apple M5, 2026-12-11).
 */
Storage transducer_storage() {
    Storage storage = kMatrix;
    for (Storage::Choice & choice : storage.choices) {
        if (choice.file == GGML_TYPE_Q6_K || choice.file == GGML_TYPE_Q5_K || choice.file == GGML_TYPE_Q4_K) {
            choice.types = {GGML_TYPE_Q8_0, GGML_TYPE_F16};
        }
    }
    return storage;
}
const Storage kTransducer = transducer_storage();

/** The ConvNeXt block's depthwise convolution of 7 by 7. */
constexpr int64_t kConvNextWidth = 7;

void require(bool condition, const ModelFile & m, const std::string & what) {
    if (!condition) throw Error(Fault::File, m.path() + ": " + what + "; " + m.remedy());
}

std::vector<TensorSpec> tensors(const ModelFile & m) {
    check_model_keys(m, "recognition", "checked");
    const std::string p = "kanaria.";
    const int frame = m.size(p + "frontend.frame_samples"), n_fft = m.size(p + "frontend.n_fft"), mels = m.size(p + "frontend.n_mels");
    m.size(p + "frontend.hop_samples");
    require(frame <= n_fft && n_fft % 2 == 0, m, "kanaria.frontend.n_fft is odd or shorter than kanaria.frontend.frame_samples");
    m.f32(p + "frontend.preemphasis");
    m.f32(p + "frontend.energy_floor");
    const int min_frames = m.size(p + "frontend.min_frames"), max_frames = m.size(p + "frontend.max_frames");
    require(frontend_frames(min_frames) > 0 && min_frames <= max_frames, m,
            "kanaria.frontend.min_frames is fewer frames than the frontend's convolutions take, or more than kanaria.frontend.max_frames");
    const int64_t edge = m.size(p + "frontend.edge_silence_samples");
    m.size(p + "frontend.edge_fade_samples");
    const int chunk = m.size(p + "audio.chunk_samples"), search = m.size(p + "audio.split_search_samples");
    m.size(p + "audio.split_window_samples");
    // Every piece, from one sample to a chunk, with the silence on either side, must give the frames the example takes.
    const int64_t hop = m.size(p + "frontend.hop_samples");
    const auto frames = [&](int64_t samples) { return (samples + hop / 2) / hop; };
    require(search <= chunk && frames(1 + 2 * edge) >= min_frames && frames(chunk + 2 * edge) <= max_frames, m,
            "kanaria.audio.split_search_samples exceeds kanaria.audio.chunk_samples, or a sample or a chunk with the edge silence "
            "gives fewer frames than kanaria.frontend.min_frames or more than kanaria.frontend.max_frames");

    const int stacks = m.count(p + "encoder.num_stacks");
    const std::vector<int32_t> layers = m.i32_array(p + "encoder.stack_layers"), heads = m.i32_array(p + "encoder.stack_heads");
    const std::vector<int32_t> kernels = m.i32_array(p + "encoder.stack_kernels"), factors = m.i32_array(p + "encoder.stack_factors");
    for (const auto * array : {&layers, &heads, &kernels, &factors}) {
        require((int) array->size() == stacks && std::all_of(array->begin(), array->end(), [](int32_t v) { return v > 0; }), m,
                "an array of kanaria.encoder.stack_* does not give each of kanaria.encoder.num_stacks stacks a positive value");
    }
    require(stacks > 0 && factors[0] == 1, m, "the first stack of kanaria.encoder.stack_factors is not at the frontend's rate");
    require(std::all_of(kernels.begin(), kernels.end(), [](int32_t k) { return k % 2 == 1; }), m, "a kernel of kanaria.encoder.stack_kernels is even");
    const int head = m.size(p + "encoder.head_width"), value = m.size(p + "encoder.value_width");
    // The rotary embeddings rotate the two halves of each head.
    require(head % 2 == 0, m, "kanaria.encoder.head_width is odd");
    m.f32(p + "encoder.rope_theta");
    m.f32(p + "encoder.norm_eps");
    const int lm_layers = m.count(p + "lm.num_layers"), lm_heads = m.size(p + "lm.num_heads");
    require((int) m.i32_array(p + "lm.layer_global").size() == lm_layers, m, "kanaria.lm.layer_global does not give each layer its attention");
    m.size(p + "lm.window");
    m.size(p + "lm.pool");
    for (const char * key : {"rope_theta_global", "rope_theta_local", "norm_eps"}) m.f32(p + "lm." + key);

    const int groups = m.size(p + "decoder.groups");
    const uint32_t blank = m.u32(p + "decoder.blank_id");
    const std::vector<int32_t> context = m.i32_array(p + "decoder.initial_context");
    const int64_t vocab = (int64_t) m.str_array(p + "tokenizer.tokens").size();
    require(blank < vocab, m, "kanaria.decoder.blank_id is not a token of kanaria.tokenizer.tokens");
    require(!context.empty() && std::all_of(context.begin(), context.end(), [&](int32_t t) { return t >= -1 && t < vocab; }), m,
            "kanaria.decoder.initial_context is empty or holds a token that is neither -1 nor one of kanaria.tokenizer.tokens");
    m.size(p + "decoder.frame_ms");
    m.str_array(p + "segment.breaks");
    m.size(p + "decoder.beam_size");

    // The widths no key gives are those of tensors: the frontend's channels, each stack's feed-forward layers, the
    // branch's, the decoder's and the joiner's.
    const int64_t c0 = m.width("fe.conv0.weight", 3), c1 = m.width("fe.conv1.weight", 3), c2 = m.width("fe.conv2.weight", 3);
    const int64_t convnext = m.width("fe.pw1.weight", 1);
    // The frequency axis after the convolutions: the first pads it by 1 on either side, the second and third halve it.
    const int64_t freq = ((mels - kConvWidth) / 2 + 1 - kConvWidth) / 2 + 1;
    require(freq > 0, m, "kanaria.frontend.n_mels leaves the frontend's convolutions no frequencies");
    const int64_t d0 = m.width("fe.out.weight", 1);
    std::vector<int64_t> widths;
    for (int s = 0; s < stacks; s++) widths.push_back(m.width("stk." + std::to_string(s) + ".norm.weight", 0));
    require(widths[0] == d0, m, "the first stack is not as wide as the frontend's output");
    const int64_t widest = *std::max_element(widths.begin(), widths.end());
    const int64_t lm_hidden = m.width("lm.embd_norm", 0), lm_ffn = m.width("lm.blk.0.ffn_act", 1), joint = m.width("enc.proj.weight", 1);
    require(lm_hidden % lm_heads == 0 && (lm_hidden / lm_heads) % 2 == 0, m,
            "the branch's width is not a multiple of kanaria.lm.num_heads of an even width");
    require(joint % groups == 0, m, "kanaria.decoder.groups does not divide the decoder's width");

    std::vector<TensorSpec> t = {{"fe.window", {frame}, kF32},
                                 {"fe.filterbank", {n_fft / 2 + 1, mels}, kF32},
                                 {"fe.conv0.weight", {kConvWidth, kConvWidth, 1, c0}, kF32},
                                 {"fe.conv0.bias", {c0}, kF32},
                                 {"fe.conv1.weight", {kConvWidth, kConvWidth, c0, c1}, kF32},
                                 {"fe.conv1.bias", {c1}, kF32},
                                 {"fe.conv2.weight", {kConvWidth, kConvWidth, c1, c2}, kF32},
                                 {"fe.conv2.bias", {c2}, kF32},
                                 {"fe.dw.weight", {kConvNextWidth, kConvNextWidth, 1, c2}, kF32},
                                 {"fe.dw.bias", {c2}, kF32},
                                 {"fe.pw1.weight", {c2, convnext}, kMatrix},
                                 {"fe.pw1.bias", {convnext}, kF32},
                                 {"fe.pw2.weight", {convnext, c2}, kMatrix},
                                 {"fe.pw2.bias", {c2}, kF32},
                                 {"fe.out.weight", {c2 * freq, d0}, kMatrix},
                                 {"fe.out.bias", {d0}, kF32},
                                 {"fe.norm.weight", {d0}, kF32},
                                 {"fe.norm.bias", {d0}, kF32},
                                 {"out.downsample", {2}, kF32},
                                 {"lm.in.weight", {widest, lm_hidden}, kMatrix},
                                 {"lm.in.bias", {lm_hidden}, kF32},
                                 {"lm.embd_norm", {lm_hidden}, kF32},
                                 {"lm.final_norm", {lm_hidden}, kF32},
                                 {"lm.out.weight", {lm_hidden, widest}, kMatrix},
                                 {"lm.out.bias", {widest}, kF32},
                                 {"enc.proj.weight", {widest, joint}, kMatrix},
                                 {"enc.proj.bias", {joint}, kF32},
                                 {"dec.embd", {joint, vocab}, kTransducer},
                                 {"dec.conv.weight", {(int64_t) context.size(), joint / groups, joint}, kF32},
                                 {"dec.proj.weight", {joint, joint}, kTransducer},
                                 {"dec.proj.bias", {joint}, kF32},
                                 {"joint.out.weight", {joint, vocab}, kTransducer},
                                 {"joint.out.bias", {vocab}, kF32}};
    for (int s = 0; s < stacks; s++) {
        const std::string k = "stk." + std::to_string(s) + ".";
        const int64_t d = widths[(size_t) s], ffn = m.width(k + "blk.0.ffn_pre_act.weight", 1), q = heads[(size_t) s] * head,
                      v = heads[(size_t) s] * value;
        add_block(t, k, {{"norm.weight", {d}, kF32}, {"norm.bias", {d}, kF32}});
        if (s > 0) add_block(t, k, {{"downsample", {factors[(size_t) s]}, kF32}, {"combiner", {d}, kF32}});
        std::vector<TensorSpec> layer;
        for (const char * ff : {"ffn_pre", "ffn_post"}) {
            const std::string f = ff;
            layer.insert(layer.end(), {{f + "_norm.weight", {d}, kF32},
                                       {f + "_norm.bias", {d}, kF32},
                                       {f + "_act.weight", {d, ffn}, kMatrix},
                                       {f + "_act.bias", {ffn}, kF32},
                                       {f + "_gate.weight", {d, ffn}, kMatrix},
                                       {f + "_gate.bias", {ffn}, kF32},
                                       {f + "_down.weight", {ffn, d}, kMatrix},
                                       {f + "_down.bias", {d}, kF32}});
        }
        layer.insert(layer.end(), {{"attn_norm.weight", {d}, kF32},     {"attn_norm.bias", {d}, kF32},     {"attn_q.weight", {d, q}, kMatrix},
                                   {"attn_q.bias", {q}, kF32},          {"attn_k.weight", {d, q}, kMatrix}, {"attn_k.bias", {q}, kF32},
                                   {"attn_v.weight", {d, v}, kMatrix},  {"attn_v.bias", {v}, kF32},         {"attn_out.weight", {v, d}, kMatrix},
                                   {"attn_out.bias", {d}, kF32},        {"conv_norm.weight", {d}, kF32},   {"conv_norm.bias", {d}, kF32},
                                   {"conv_a.weight", {d, d}, kMatrix},  {"conv_a.bias", {d}, kF32},        {"conv_gate.weight", {d, d}, kMatrix},
                                   {"conv_gate.bias", {d}, kF32},       {"conv_dw.weight", {kernels[(size_t) s], d}, kF32},
                                   {"conv_dw.bias", {d}, kF32},         {"conv_out.weight", {d, d}, kMatrix},
                                   {"conv_out.bias", {d}, kF32}});
        for (int l = 0; l < layers[(size_t) s]; l++) {
            for (const TensorSpec & spec : layer) t.push_back({k + "blk." + std::to_string(l) + "." + spec.name, spec.shape, spec.storage});
        }
    }
    for (int l = 0; l < lm_layers; l++) {
        const std::string b = "lm.blk." + std::to_string(l) + ".";
        if (l > 0) t.push_back({b + "attn_norm", {lm_hidden}, kF32});
        add_block(t, b, {{"attn_q", {lm_hidden, lm_hidden}, kMatrix},
                         {"attn_k", {lm_hidden, lm_hidden}, kMatrix},
                         {"attn_v", {lm_hidden, lm_hidden}, kMatrix},
                         {"attn_out", {lm_hidden, lm_hidden}, kMatrix},
                         {"ffn_norm", {lm_hidden}, kF32},
                         {"ffn_act", {lm_hidden, lm_ffn}, kMatrix},
                         {"ffn_gate", {lm_hidden, lm_ffn}, kMatrix},
                         {"ffn_down", {lm_ffn, lm_hidden}, kMatrix}});
    }
    return t;
}

/**
 * Brings layout 1, the one before, up: layout 2 adds the silence and the fades around an utterance, which layout 1's
 * reader did not add. Layout 1's converter took Kanaria v1.0 alone, whose values are those of Parapper's offline
 * transcription, 320 ms and 10 ms (ASR_EDGE_SILENCE_MS and ASR_EDGE_FADE_MS of
 * crates/parapper-stt-engine/src/transcription/preprocess.rs).
 */
void upgrade(ModelFile & m) {
    const uint32_t rate = m.u32("speech.sample_rate");
    m.upgrade_u32("kanaria.frontend.edge_silence_samples", rate * 320 / 1000);
    m.upgrade_u32("kanaria.frontend.edge_fade_samples", rate * 10 / 1000);
}

}  // namespace

const Layout layout = {"kanaria", 2, "convert it again with reference/kanaria/convert.py, or download it again from its Hugging Face repository",
                       tensors, upgrade};

}  // namespace kanaria
