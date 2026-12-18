#include "layout.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "error.h"
namespace fastconformer {

namespace {

/**
 * How the layout stores a tensor in a file of each weight type: a matrix of a linear layer or the
 * prediction network's embedding, which ggml_mul_mat() and ggml_get_rows() alone read, in the file's type, which 0.7's
 * reader took in F16 and F32 alone, so that a file of it in Q8_0 is read from 0.8.0; and the convolution kernels, which
 * ggml's direct and depthwise convolutions and ggml_ssm_conv() read in F32 alone, the norms, the biases, the frontend and
 * the rest in F32.
 */
const Storage kMatrix = quantized_storage({{GGML_TYPE_F32, kFirstLayoutRelease},
                                           {GGML_TYPE_F16, kFirstLayoutRelease},
                                           {GGML_TYPE_Q8_0, "0.8.0"},
                                           {GGML_TYPE_Q6_K, "0.8.0"},
                                           {GGML_TYPE_Q5_K, "0.8.0"},
                                           {GGML_TYPE_Q4_K, "0.8.0"}});
const Storage kF32 = float32_storage();

/** The width of the subsampling's convolutions, NeMo's default, which the encoder pads by 1 on either side. */
constexpr int64_t kSubsamplingWidth = 3;

void require(bool condition, const ModelFile & m, const std::string & what) {
    if (!condition) throw Error(Fault::File, m.path() + ": " + what + "; " + m.remedy());
}

/** Haas uses no prediction offset for the default mode, and one learned row per other mode. */
void add_haas_v15(std::vector<TensorSpec> & tensors, const ModelFile & m, int64_t d, int64_t predicted) {
    const std::string p = "fastconformer.";
    const std::string mode = m.str(p + "modes.default");
    const auto tags = m.str_array(p + "modes.tags");
    std::set<std::string> modes = {mode};
    require(!mode.empty() && !tags.empty(), m, "fastconformer.modes.default or fastconformer.modes.tags is empty");
    for (const auto & tag : tags) {
        require(!tag.empty() && modes.insert(tag).second, m, "fastconformer.modes.tags has an empty or repeated mode");
    }
    // The training contexts need not include the inference defaults. Haas-ja-v1.5 uses a right context of 8
    // frames but trains with 0, 1, 3, 7 or 13.
    const auto maximum = [&](const std::string & key, int minimum) {
        const auto trained = m.i32_array(key + "s");
        require(!trained.empty(), m, key + "s is empty");
        const auto [lo, hi] = std::minmax_element(trained.begin(), trained.end());
        const int64_t value = m.u32(key);
        require(*lo >= minimum && *lo <= value && value <= *hi, m, key + " or its range is invalid");
        return *hi;
    };
    const int64_t left = m.size(p + "unified.left");
    require(left + maximum(p + "unified.chunk", 1) + maximum(p + "unified.right", 0) <= INT_MAX,
            m, "fastconformer.unified window exceeds the frame index range");
    const int dim = m.size(p + "speaker.embedding_dim");
    add_block(tensors, "", {{"pred.mode", {predicted, (int64_t) tags.size()}, kF32},
                            {"encoder.film.weight", {dim, 2 * d}, kF32},
                            {"encoder.film.bias", {2 * d}, kF32}});
}

/** Reads every key of the layout, checks the ones that must agree, and names the tensors they call for. */
std::vector<TensorSpec> tensors(const ModelFile & m) {
    // A model with a language prompt steers by the language; the others only check it.
    check_model_keys(m, "recognition", m.str_array("fastconformer.prompt.locales").empty() ? "checked" : "steers");
    const std::string p = "fastconformer.";
    const int n_fft = m.size(p + "frontend.n_fft"), mels = m.size(p + "frontend.n_mels");
    m.size(p + "frontend.hop_length");
    for (const char * key : {"preemphasis", "log_guard"}) m.f32(p + "frontend." + key);
    if (m.one_of(p + "frontend.normalize", {"per_feature", "none"}) == "per_feature") m.f32(p + "frontend.std_guard");
    // The frontend's real FFT packs the frame's values in pairs.
    require(n_fft % 2 == 0, m, "fastconformer.frontend.n_fft is odd");
    const int d = m.size(p + "encoder.d_model"), heads = m.size(p + "encoder.num_heads"), kernel = m.size(p + "encoder.conv_kernel");
    // The relative positions are encoded as a sine and a cosine for each pair of channels.
    require(d % 2 == 0 && d % heads == 0, m, "fastconformer.encoder.d_model is odd or not a multiple of fastconformer.encoder.num_heads");
    require(kernel % 2 == 1, m, "fastconformer.encoder.conv_kernel is not odd");
    for (const char * key : {"norm_eps", "pos_base", "xscale", "ff_factor"}) m.f32(p + "encoder." + key);
    const std::string attention = m.one_of(p + "encoder.attention", {"rel_pos", "rel_pos_local_attn", "rel_pos_chunked"});
    if (attention == "rel_pos_local_attn") {
        m.size(p + "encoder.attention_context");
        m.size(p + "encoder.global_tokens");
    }
    if (attention == "rel_pos_chunked") {
        const int left = m.size(p + "encoder.attention_context");
        const std::vector<int32_t> chunks = m.i32_array(p + "streaming.chunk_frames");
        // The cache of each layer's attention holds the left context, which must hold whole chunks for the stream to
        // attend as the whole utterance's chunked attention does.
        require(!chunks.empty() && std::all_of(chunks.begin(), chunks.end(), [&](int32_t c) { return c > 0 && left % c == 0; }), m,
                "fastconformer.streaming.chunk_frames is empty or holds a chunk that does not divide fastconformer.encoder.attention_context");
        const uint32_t chunk = m.u32(p + "streaming.default_chunk_frames");
        require(std::find(chunks.begin(), chunks.end(), (int32_t) chunk) != chunks.end(), m,
                "fastconformer.streaming.default_chunk_frames is not one of fastconformer.streaming.chunk_frames");
        m.u32(p + "streaming.pre_encode_frames");
        m.u32(p + "streaming.drop_frames");
    }
    const bool causal = m.boolean(p + "encoder.causal_subsampling");
    // The encoder computes a symmetric convolution over a whole utterance and a causal one, whose frames before a chunk
    // its cache holds, chunk by chunk; the chunks' frames assume a causal subsampling.
    const bool chunked = attention == "rel_pos_chunked";
    const std::vector<int32_t> conv_context = m.i32_array(p + "encoder.conv_context");
    const std::vector<int32_t> computed = chunked ? std::vector<int32_t>{kernel - 1, 0} : std::vector<int32_t>{(kernel - 1) / 2, (kernel - 1) / 2};
    require(conv_context == computed, m,
            chunked ? "fastconformer.encoder.conv_context is not the causal [conv_kernel - 1, 0] a streaming encoder computes"
                    : "fastconformer.encoder.conv_context is not the symmetric context an encoder over the whole utterance computes");
    require(!chunked || causal, m, "a streaming encoder's fastconformer.encoder.causal_subsampling is false");
    // A stream hears its audio as it comes, with nothing before it.
    const uint32_t edge = m.u32(p + "audio.edge_silence_samples");
    require(!chunked || edge == 0, m, "a streaming model's fastconformer.audio.edge_silence_samples is not 0");
    const bool conv_layer_norm = m.one_of(p + "encoder.conv_norm", {"batch_norm", "layer_norm"}) == "layer_norm";
    const uint32_t factor = m.u32(p + "encoder.subsampling_factor");
    int halvings = 0;
    for (uint32_t f = factor; f > 1; f /= 2) halvings++;
    require(factor >= 2 && (1u << halvings) == factor, m, "fastconformer.encoder.subsampling_factor is not a power of two");
    const bool use_bias = m.boolean(p + "encoder.use_bias");
    const int layers = m.count(p + "encoder.num_layers");

    const std::string kind = m.one_of(p + "decoder.kind", {"tdt", "rnnt", "rnnt_greedy", "ctc"});
    const bool tdt = kind == "tdt", ctc = kind == "ctc";
    const uint32_t blank = m.u32(p + "decoder.blank_id");
    int64_t outputs = (int64_t) blank + 1;
    if (tdt) {
        const std::vector<int32_t> durations = m.i32_array(p + "decoder.tdt.durations");
        require(!durations.empty() && std::all_of(durations.begin(), durations.end(), [](int32_t duration) { return duration >= 0; }), m,
                "fastconformer.decoder.tdt.durations is empty or holds a negative duration");
        outputs += (int64_t) durations.size();
        m.size(p + "decoder.tdt.max_symbols");
    } else if (kind == "rnnt_greedy") {
        m.size(p + "decoder.rnnt.max_symbols");
    } else if (!ctc) {
        // BeamRNNTInfer runs greedy_search() instead with a beam of 1.
        require(m.size(p + "decoder.rnnt.beam_size") >= 2, m, "fastconformer.decoder.rnnt.beam_size is less than 2");
        m.boolean(p + "decoder.rnnt.score_norm");
        const float ratio = m.f32(p + "decoder.rnnt.max_target_ratio");
        require(ratio >= 0 && std::isfinite(ratio), m, "fastconformer.decoder.rnnt.max_target_ratio is negative or not finite");
        m.size(p + "decoder.rnnt.max_symbols");
    }
    const int prediction_layers = ctc ? 0 : m.count(p + "decoder.prediction_layers");
    const bool kda = !ctc && m.one_of(p + "decoder.prediction", {"lstm", "kda"}) == "kda";
    int64_t kda_heads = 0;
    bool final_norm = false;
    if (kda) {
        kda_heads = m.size(p + "decoder.kda.num_heads");
        for (const char * key : {"norm_eps", "gate_norm_eps", "qk_norm_eps"}) m.f32(p + "decoder.kda." + key);
        final_norm = m.boolean(p + "decoder.kda.final_norm");
    }
    m.str_array(p + "segment.separators");
    m.str_array(p + "segment.breaks");
    require(m.str_array(p + "tokenizer.tokens").size() == blank, m, "the blank does not follow the last of fastconformer.tokenizer.tokens");
    require(m.u32(p + "tokenizer.unknown_id") < blank, m, "fastconformer.tokenizer.unknown_id is not a piece");
    const std::vector<int32_t> byte_pieces = m.i32_array(p + "tokenizer.byte_pieces");
    require(byte_pieces.empty() || byte_pieces.size() == 256, m, "fastconformer.tokenizer.byte_pieces holds neither none nor 256 pieces");
    require(std::all_of(byte_pieces.begin(), byte_pieces.end(), [&](int32_t id) { return id >= 0 && (uint32_t) id < blank; }), m,
            "fastconformer.tokenizer.byte_pieces holds an id that is not a piece");
    const std::vector<int32_t> tags = m.i32_array(p + "tokenizer.language_tags");
    require(std::all_of(tags.begin(), tags.end(), [&](int32_t id) { return id >= 0 && (uint32_t) id < blank; }), m,
            "fastconformer.tokenizer.language_tags holds an id that is not a piece");
    m.str(p + "tokenizer.unknown_surface");
    m.boolean(p + "tokenizer.strip_leading_space");
    m.str_array(p + "tokenizer.punctuation");
    if (m.one_of(p + "vocabulary.kind", {"none", "haas-asr"}) == "haas-asr") {
        require(m.f32_array(p + "tokenizer.scores").size() == blank, m, "fastconformer.tokenizer.scores does not score every piece");
        m.u8_array(p + "tokenizer.charsmap");
        for (const char * key : {"add_dummy_prefix", "remove_extra_whitespaces", "escape_whitespaces"}) m.boolean(p + "tokenizer." + key);
        for (const char * key : {"context_score", "depth_scaling", "unk_score", "alpha", "speech_rms"}) {
            const float value = m.f32(p + "vocabulary." + key);
            require(std::isfinite(value), m, p + "vocabulary." + key + " is not finite");
        }
        m.size(p + "vocabulary.speech_frame");
    }

    // The window's length and the widths of the subsampling's channels, the feed-forward layers, the prediction network
    // and the joint have no key: each is the width of one tensor, which the others are checked against.
    const int64_t window = m.width("frontend.window", 0), channels = m.width("sub.conv.0.weight", 3);
    require(window <= n_fft, m, "frontend.window is longer than fastconformer.frontend.n_fft");
    const int64_t ffn = m.width("blk.0.ff1_up.weight", 1);
    const int64_t predicted = ctc ? 0 : m.width("pred.embed.weight", 0), joint = ctc ? 0 : m.width("joint.enc.weight", 1);
    // The language prompt of a model that takes one: the locales of its languages with their prompts' indices.
    const std::vector<std::string> locales = m.str_array(p + "prompt.locales");
    int64_t prompt_hidden = 0, prompts = 0;
    if (!locales.empty()) {
        prompt_hidden = m.width("prompt.up.weight", 1);
        prompts = m.width("prompt.up.prompts", 1);
        const std::vector<int32_t> ids = m.i32_array(p + "prompt.ids");
        require(ids.size() == locales.size(), m, "fastconformer.prompt.ids does not give each of fastconformer.prompt.locales a prompt");
        require(std::all_of(ids.begin(), ids.end(), [&](int32_t id) { return id >= 0 && id < prompts; }) && m.u32(p + "prompt.auto_id") < prompts, m,
                "fastconformer.prompt.ids or fastconformer.prompt.auto_id is not a prompt of prompt.up.prompts");
        const std::string fallback = m.str(p + "prompt.default");
        require(fallback == "auto" || std::find(locales.begin(), locales.end(), fallback) != locales.end(), m,
                "fastconformer.prompt.default is neither auto nor one of fastconformer.prompt.locales");
    }
    // Each stride-2 convolution of the subsampling halves the mel axis, rounding up when it pads 1 on either side, and
    // adding one to the half rounded down when it pads causally, 2 before and 1 after.
    int64_t subsampled_mels = mels;
    for (int i = 0; i < halvings; i++) subsampled_mels = causal ? subsampled_mels / 2 + 1 : (subsampled_mels - 1) / 2 + 1;

    const int64_t k = kSubsamplingWidth;
    std::vector<TensorSpec> t = {{"frontend.window", {window}, kF32},
                                 {"frontend.filterbank", {n_fft / 2 + 1, mels}, kF32},
                                 {"sub.conv.0.weight", {k, k, 1, channels}, kF32},
                                 {"sub.conv.0.bias", {channels}, kF32},
                                 {"sub.out.weight", {channels * subsampled_mels, d}, kMatrix},
                                 {"sub.out.bias", {d}, kF32}};
    if (ctc) {
        add_block(t, "ctc.", {{"weight", {d, outputs}, kMatrix}, {"bias", {outputs}, kF32}});
    } else {
        add_block(t, "", {{"pred.embed.weight", {predicted, (int64_t) blank + 1}, kMatrix},
                          {"joint.enc.weight", {d, joint}, kMatrix},
                          {"joint.enc.bias", {joint}, kF32},
                          {"joint.pred.weight", {predicted, joint}, kMatrix},
                          {"joint.pred.bias", {joint}, kF32},
                          {"joint.out.weight", {joint, outputs}, kMatrix},
                          {"joint.out.bias", {outputs}, kF32}});
    }
    for (int i = 1; i < halvings; i++) {
        add_block(t, "sub.conv." + std::to_string(i) + ".",
                  {{"dw.weight", {k, k, 1, channels}, kF32},
                   {"dw.bias", {channels}, kF32},
                   {"pw.weight", {channels, channels}, kMatrix},
                   {"pw.bias", {channels}, kF32}});
    }
    add_numbered(t, "blk.", layers,
                 {{"ff1_norm.weight", {d}, kF32},          {"ff1_norm.bias", {d}, kF32},
                  {"ff2_norm.weight", {d}, kF32},          {"ff2_norm.bias", {d}, kF32},
                  {"attn_norm.weight", {d}, kF32},         {"attn_norm.bias", {d}, kF32},
                  {"conv_norm.weight", {d}, kF32},         {"conv_norm.bias", {d}, kF32},
                  {"out_norm.weight", {d}, kF32},          {"out_norm.bias", {d}, kF32},
                  {"attn_pos.weight", {d, d}, kMatrix},    {"attn_pos_bias_u", {d / heads, heads}, kF32},
                  {"attn_pos_bias_v", {d / heads, heads}, kF32}, {"conv_dw.weight", {kernel, d}, kF32},
                  {"ff1_up.weight", {d, ffn}, kMatrix},
                  {"ff1_down.weight", {ffn, d}, kMatrix},  {"ff2_up.weight", {d, ffn}, kMatrix},
                  {"ff2_down.weight", {ffn, d}, kMatrix},  {"attn_q.weight", {d, d}, kMatrix},
                  {"attn_k.weight", {d, d}, kMatrix},      {"attn_v.weight", {d, d}, kMatrix},
                  {"attn_out.weight", {d, d}, kMatrix},    {"conv_pw1_a.weight", {d, d}, kMatrix},
                  {"conv_pw1_gate.weight", {d, d}, kMatrix}, {"conv_pw2.weight", {d, d}, kMatrix}});
    // A batch norm after the depthwise convolution is folded into its weights and bias; a layer norm is not.
    if (conv_layer_norm) {
        add_numbered(t, "blk.", layers, {{"conv_dw_norm.weight", {d}, kF32}, {"conv_dw_norm.bias", {d}, kF32}});
    }
    if (!conv_layer_norm || use_bias) add_numbered(t, "blk.", layers, {{"conv_dw.bias", {d}, kF32}});
    if (!locales.empty()) {
        add_block(t, "prompt.", {{"up.weight", {d, prompt_hidden}, kMatrix},
                                 {"up.prompts", {prompt_hidden, prompts}, kF32},
                                 {"up.bias", {prompt_hidden}, kF32},
                                 {"down.weight", {prompt_hidden, d}, kMatrix},
                                 {"down.bias", {d}, kF32}});
    }
    if (use_bias) {
        add_numbered(t, "blk.", layers,
                     {{"ff1_up.bias", {ffn}, kF32},    {"ff1_down.bias", {d}, kF32},   {"ff2_up.bias", {ffn}, kF32},
                      {"ff2_down.bias", {d}, kF32},    {"attn_q.bias", {d}, kF32},     {"attn_k.bias", {d}, kF32},
                      {"attn_v.bias", {d}, kF32},      {"attn_out.bias", {d}, kF32},   {"conv_pw1_a.bias", {d}, kF32},
                      {"conv_pw1_gate.bias", {d}, kF32}, {"conv_pw2.bias", {d}, kF32}});
    }
    if (m.boolean(p + "haas_v15")) {
        require(tdt && kda && attention == "rel_pos" && !causal && locales.empty(), m,
                "fastconformer.haas_v15 requires a KDA TDT with regular relative attention, symmetric subsampling and no language prompt");
        add_haas_v15(t, m, d, predicted);
    }
    if (ctc) return t;
    if (!kda) {
        // An LSTM layer's four gates, input, forget, cell and output, are stacked in its matrices and its summed biases.
        add_numbered(t, "pred.lstm.", prediction_layers,
                     {{"ih.weight", {predicted, 4 * predicted}, kMatrix}, {"hh.weight", {predicted, 4 * predicted}, kMatrix},
                      {"bias", {4 * predicted}, kF32}});
        return t;
    }
    // A KDA layer's head width is the width of its output norm and its convolutions' taps those of their kernels. Its
    // keys and values are as wide (expand_v 1) and as many (num_v_heads num_heads), and its gate's low rank is the
    // head width, as KimiDeltaAttention makes them.
    const int64_t head = m.width("pred.kda.0.o_norm.weight", 0), taps = m.width("pred.kda.0.q_conv.weight", 0), width = kda_heads * head;
    // The widths ggml_gated_delta_net() takes on every backend: Vulkan computes heads of 16, 32, 64 and 128 values,
    // and Metal multiples of 32.
    require(head == 32 || head == 64 || head == 128, m, "the heads of the KDA layers are not 32, 64 or 128 wide");
    add_numbered(t, "pred.kda.", prediction_layers,
                 {{"norm.weight", {predicted}, kF32},          {"norm.bias", {predicted}, kF32},
                  {"q.weight", {predicted, width}, kMatrix},   {"k.weight", {predicted, width}, kMatrix},
                  {"v.weight", {predicted, width}, kMatrix},   {"q_conv.weight", {taps, width}, kF32},
                  {"k_conv.weight", {taps, width}, kF32},      {"v_conv.weight", {taps, width}, kF32},
                  {"f_a.weight", {predicted, head}, kMatrix},  {"f_b.weight", {head, width}, kMatrix},
                  {"b.weight", {predicted, kda_heads}, kMatrix}, {"a_log", {kda_heads}, kF32},
                  {"dt_bias", {width}, kF32},                  {"g_a.weight", {predicted, head}, kMatrix},
                  {"g_b.weight", {head, width}, kMatrix},      {"g_b.bias", {width}, kF32},
                  {"o_norm.weight", {head}, kF32},             {"o.weight", {width, predicted}, kMatrix}});
    if (final_norm) add_block(t, "pred.norm.", {{"weight", {predicted}, kF32}, {"bias", {predicted}, kF32}});
    return t;
}

/**
 * Brings layouts 1 to 7 up. Layout 2 adds fastconformer.decoder.rnnt.max_symbols, the most tokens greedy RNN-T
 * decoding emits on one frame: layout 1's converter took one RNN-T checkpoint, reazonspeech-nemo-v2, whose
 * decoding.greedy.max_symbols is 10. Layout 3 adds fastconformer.decoder.prediction, LSTM layers for every checkpoint
 * before it, and fastconformer.tokenizer.byte_pieces, which no tokenizer before it had: their converters refused byte
 * pieces. Layout 4 adds fastconformer.vocabulary.kind, none for a file before it, which holds no custom vocabulary's
 * settings. Layout 5 adds what a cache-aware streaming model needs, which no model before it was: the frontend's
 * normalization, per_feature for every file before it, whether the subsampling is causal, the frames the depthwise
 * convolution sees on either side of its own and the norm after it, the batch norm folded into it, the language
 * prompt's locales, none, and the pieces that are language tags, none. Layout 6 adds the decoder kind ctc, which no
 * file before it has, so that a file of layout 5 keeps every key it holds. Layout 7 adds the silence heard on either
 * side of the audio: half a second for reazonspeech-nemo-v2, whose package pads its audio so (PAD_SECONDS in
 * pkg/nemo-asr/src/decode.py of reazon-research/ReazonSpeech), and none for every other model, which NeMo's
 * transcribe() hears as it is. Layout 8 adds the modes, speaker conditioning and streaming windows of Haas-ja-v1.5.
 */
void upgrade(ModelFile & m) {
    if (m.layout_version() < 8) m.upgrade_bool("fastconformer.haas_v15", false);
    if (m.layout_version() < 7) {
        const uint32_t rate = m.u32("speech.sample_rate");
        m.upgrade_u32("fastconformer.audio.edge_silence_samples", m.str("general.name") == "reazonspeech-nemo-v2" ? rate / 2 : 0);
    }
    if (m.layout_version() >= 5) return;
    const int32_t half = (int32_t) (m.u32("fastconformer.encoder.conv_kernel") - 1) / 2;
    m.upgrade_str("fastconformer.frontend.normalize", "per_feature");
    m.upgrade_bool("fastconformer.encoder.causal_subsampling", false);
    m.upgrade_i32_array("fastconformer.encoder.conv_context", {half, half});
    m.upgrade_str("fastconformer.encoder.conv_norm", "batch_norm");
    m.upgrade_str_array("fastconformer.prompt.locales", {});
    m.upgrade_i32_array("fastconformer.tokenizer.language_tags", {});
    if (m.layout_version() >= 4) return;
    m.upgrade_str("fastconformer.vocabulary.kind", "none");
    if (m.layout_version() >= 3) return;
    m.upgrade_str("fastconformer.decoder.prediction", "lstm");
    m.upgrade_i32_array("fastconformer.tokenizer.byte_pieces", {});
    if (m.layout_version() >= 2 || m.one_of("fastconformer.decoder.kind", {"tdt", "rnnt"}) == "tdt") return;
    require(m.str("general.name") == "reazonspeech-nemo-v2", m, "it is an RNN-T model of layout 1 other than reazonspeech-nemo-v2");
    m.upgrade_u32("fastconformer.decoder.rnnt.max_symbols", 10);
}

}  // namespace

const Layout layout = {"fastconformer", 8,
                       "convert it again with reference/fastconformer/convert.py, or download it again from its Hugging Face "
                       "repository",
                       tensors, upgrade};

}  // namespace fastconformer
