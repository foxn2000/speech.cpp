"""Converts Kanaria v1.0's FP32 ONNX models to the one GGUF file the C++ port reads.

usage: uv run python convert.py <out dir>

Writes Kanaria-<size>-v1.0-F32.gguf, named under GGUF's naming convention, in layout 2: the Kaldi filterbank's window
and mel filters, the silence around an utterance, the encoder (its frontend, its six stacks with their downsampling
weights and combiners, the downsampling of its output, the ModernBERT-Ja-70M branch and its projection), the stateless
decoder and the joiner, the vocabulary, the settings of the decoding that the model card's example and Parakeet's
Parapper run, every other constant the C++ reads, and the model's identity in the GGUF specification's general keys.

The model is published as ONNX alone, so its weights are read from the graphs. The export names its convolutions,
norms and biases, and holds the matrices of its linear layers as unnamed constants: each is named after the bias the
graph adds to its product, and in the ModernBERT branch, whose layers have no biases, after its place in the layer, the
attention's input and output and the feed-forward layer's input and output, in that order. Every tensor of the graph
that the C++ reads is written, and the graph's other constants are checked against what the C++ computes in their place:
the tables of the rotary embeddings, the relative positions of the branch's local attention and the indices of its
reshapes.

Tensor shapes follow ggml, whose ne[0] is the last numpy axis: a MatMul's [in, out] constant is written transposed,
[out, in] as a linear layer's weight (ne = [in, out]), and a convolution's kernel as it is. The queries, keys and values
of each attention, the halves of each GeGLU feed-forward layer and of each convolution module's GLU are written apart.
Every tensor is written in float32; `speech quantize` makes the other weight types of the file, each tensor in the type
src/families/kanaria/layout.cpp gives it.
"""

import argparse
import json
import os

import numpy as np
import onnx
from gguf import GGUFValueType, GGUFWriter, LlamaFileType, naming_convention, size_label
from onnx import numpy_helper

import pins

ARCH = "kanaria"
# Each layout this converter has written, with the first release of speech.cpp whose reader takes it; it writes the last.
RELEASES = {1: "0.17.0", 2: "0.18.0"}
LAYOUT = max(RELEASES)

parser = argparse.ArgumentParser()
parser.add_argument("out_dir")
args = parser.parse_args()
os.makedirs(args.out_dir, exist_ok=True)

description = json.load(open(pins.path("description"), encoding="utf-8"))
encoder = onnx.load(pins.path("encoder"))
decoder = onnx.load(pins.path("decoder"))
joiner = onnx.load(pins.path("joiner"))
nodes = list(encoder.graph.node)
constants = {i.name: numpy_helper.to_array(i) for i in encoder.graph.initializer}
produced = {o: n for n in nodes for o in n.output}
consumers = {}
for n in nodes:
    for i in n.input:
        consumers.setdefault(i, []).append(n)

w = GGUFWriter(None, ARCH)
written = set()


def add(name, data):
    w.add_tensor(name, np.ascontiguousarray(data, dtype=np.float32))


def add_array(key, values, element):
    w.add_key_value(key, list(values), GGUFValueType.ARRAY, sub_type=element)


def constant(name):
    written.add(name)
    return constants[name]


def biased_matrix(bias):
    """The [out, in] weight of the linear layer whose product the graph adds `bias` to."""
    adds = [n for n in consumers[bias] if n.op_type == "Add"]
    assert len(adds) == 1, bias
    product = produced[adds[0].input[0] if adds[0].input[1] == bias else adds[0].input[1]]
    assert product.op_type == "MatMul" and product.input[1] in constants, bias
    return constant(product.input[1]).T


def linear(onnx_name, gguf_name):
    """A linear layer of the graph, `onnx_name`.weight and .bias, written as `gguf_name`."""
    add(gguf_name + ".weight", biased_matrix(onnx_name + ".bias"))
    add(gguf_name + ".bias", constant(onnx_name + ".bias"))


def norm(onnx_name, gguf_name):
    add(gguf_name + ".weight", constant(onnx_name + ".weight"))
    add(gguf_name + ".bias", constant(onnx_name + ".bias"))


def norm_node(gamma):
    found = [n for n in nodes if n.op_type in ("LayerNormalization", "SkipLayerNormalization")
             and n.input[2 if n.op_type == "SkipLayerNormalization" else 1] == gamma]
    assert len(found) == 1, gamma
    return found[0]


def epsilon(node):
    return [a.f for a in node.attribute if a.name == "epsilon"][0]


def attribute(node, name):
    return [onnx.helper.get_attribute_value(a) for a in node.attribute if a.name == name][0]


def rope_theta(cos, sin, dim):
    """The base of the rotary embedding whose tables are `cos` and `sin` [positions, dim / 2]: the whole number nearest
    the base the angles of position 1 give, checked against the tables, which the export computed from it in float32
    as PyTorch's rotary embeddings do (1 / base ** (arange(0, dim, 2) / dim), times each position, then cos and sin).
    NumPy's float32 cosine of an angle of thousands of radians differs from PyTorch's by up to 1.5e-5; a base off by a
    millionth moves the angles of the last positions by thousandths."""
    angle = np.arctan2(sin[1].astype(np.float64), cos[1].astype(np.float64))
    theta = float(np.round(angle[1] ** (-dim / 2.0)))
    inv = (1.0 / (np.float32(theta) ** (np.arange(0, dim, 2, dtype=np.float32) / np.float32(dim)))).astype(np.float32)
    angles = np.arange(cos.shape[0], dtype=np.float32)[:, None] * inv[None, :]
    assert np.abs(np.cos(angles) - cos).max() < 1e-4 and np.abs(np.sin(angles) - sin).max() < 1e-4, theta
    return theta


# The Kaldi filterbank of the model card's example: kaldi-native-fbank's FbankOptions with the description's settings
# and the library's defaults for the rest, a frame of 25 ms every 10 ms padded to a power of two, its DC offset removed,
# pre-emphasized and windowed, its power spectrum through Kaldi's mel filters (MelBanks in mel-computations.cc), and the
# log of each filter's energy, floored at float32's epsilon.
p = description["preprocessing"]
assert (p["type"], p["sample_rate_hz"], p["channels"], p["dither"], p["snip_edges"]) == ("kaldi_fbank", 16000, 1, 0, False)
assert p["window_type"] == "povey" and description["model_type"] == "rnnt" and description["max_symbols_per_frame"] == 1
rate = p["sample_rate_hz"]
frame = rate * p["frame_length_ms"] // 1000
hop = rate * p["frame_shift_ms"] // 1000
n_fft = 1 << (frame - 1).bit_length()
mels = p["num_mel_bins"]
# Povey's window: a Hann window raised to 0.85, over the frame's samples (FeatureWindowFunction).
window = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(frame) / (frame - 1))) ** 0.85


def mel(f):
    """Kaldi's MelScale(), in float32 as kaldi-native-fbank computes it."""
    return np.float32(1127.0) * np.log(np.float32(1.0) + np.float32(f) / np.float32(700.0))


# MelBanks over the n_fft / 2 bins below Nyquist, in float32; the power spectrum's last bin has no weight.
f32 = np.float32
low, high = f32(p["low_freq_hz"]), f32(p["high_freq_hz"])
bins = n_fft // 2
mel_low, mel_high = mel(low), mel(high)
delta = (mel_high - mel_low) / f32(mels + 1)
bin_width = f32(rate) / f32(n_fft)
filters = np.zeros((mels, bins + 1), dtype=np.float32)
for m in range(mels):
    left, center, right = mel_low + f32(m) * delta, mel_low + f32(m + 1) * delta, mel_low + f32(m + 2) * delta
    for k in range(bins):
        f = mel(bin_width * f32(k))
        if left < f < right:
            filters[m, k] = (f - left) / (center - left) if f <= center else (right - f) / (right - center)

w.add_uint32("speech.layout", LAYOUT)
w.add_string("speech.requires", RELEASES[LAYOUT])
w.add_string("speech.task", "recognition")
w.add_uint32("speech.sample_rate", rate)
w.add_string("speech.language_use", "checked")
w.add_uint32("kanaria.frontend.frame_samples", frame)
w.add_uint32("kanaria.frontend.hop_samples", hop)
w.add_uint32("kanaria.frontend.n_fft", n_fft)
w.add_uint32("kanaria.frontend.n_mels", mels)
w.add_float32("kanaria.frontend.preemphasis", float(p["preemphasis_coefficient"]))
# The floor of each filter's energy before its log, std::numeric_limits<float>::epsilon() in kaldi-native-fbank.
w.add_float32("kanaria.frontend.energy_floor", float(np.finfo(np.float32).eps))
# The utterances the example takes, in feature frames: (samples + 80) // 160 from 9 to 6000, about 0.09 to 60 s.
w.add_uint32("kanaria.frontend.min_frames", 9)
w.add_uint32("kanaria.frontend.max_frames", 6000)
# The silence Parapper adds on either side of an utterance and the fades over its first and last samples (pins.py).
w.add_uint32("kanaria.frontend.edge_silence_samples", rate * pins.EDGE_SILENCE_MS // 1000)
w.add_uint32("kanaria.frontend.edge_fade_samples", rate * pins.EDGE_FADE_MS // 1000)
# speech.cpp's cut of longer audio, which neither the example nor Parapper makes: chunks of at most 30 s, the longest
# Parapper's offline transcription takes (MAX_OFFLINE_DURATION_SECONDS in crates/parapper-stt-engine/src/offline.rs),
# each ending at the quietest 0.1 s, by its RMS, of its last 5 s, as Cohere Transcribe's processor cuts its audio. On
# eight joined TEDxJP-10K talks of 3 minutes, chunks of at most 30 s gave a CER of 6.82% (6.77% by beam search), 60 s
# 7.02% (6.79%), 20 s 7.47% (7.42%) and Silero VAD's regions 6.89% (6.70%), with the Q8_0 file on an Apple M5
# (2026-12-11).
w.add_uint32("kanaria.audio.chunk_samples", 30 * rate)
w.add_uint32("kanaria.audio.split_search_samples", 5 * rate)
w.add_uint32("kanaria.audio.split_window_samples", rate // 10)
add("fe.window", window)
add("fe.filterbank", filters)

# The frontend: three convolutions with SiLU, the second halving both axes and the third the mel axis alone, a ConvNeXt
# block, and a linear layer over each frame's channels and mel bins, then a layer norm.
convs = [n for n in nodes if n.op_type == "Conv" and n.input[1] in [f"encoder.frontend.conv{i}.weight" for i in range(3)]]
assert [(attribute(c, "strides"), attribute(c, "pads")) for c in convs] == [([1, 1], [0, 1, 0, 1]), ([2, 2], [0, 0, 0, 0]), ([1, 2], [0, 0, 0, 0])]
for i in range(3):
    add(f"fe.conv{i}.weight", constant(f"encoder.frontend.conv{i}.weight"))
    add(f"fe.conv{i}.bias", constant(f"encoder.frontend.conv{i}.bias"))
dw = [n for n in nodes if n.op_type == "Conv" and n.input[1] == "encoder.frontend.convnext_depthwise.weight"][0]
assert attribute(dw, "pads") == [3, 3, 3, 3] and attribute(dw, "group") == constants["encoder.frontend.convnext_depthwise.weight"].shape[0]
add("fe.dw.weight", constant("encoder.frontend.convnext_depthwise.weight"))
add("fe.dw.bias", constant("encoder.frontend.convnext_depthwise.bias"))
for i in (1, 2):
    add(f"fe.pw{i}.weight", constant(f"encoder.frontend.convnext_pointwise{i}.weight")[:, :, 0, 0])
    add(f"fe.pw{i}.bias", constant(f"encoder.frontend.convnext_pointwise{i}.bias"))
linear("encoder.frontend.out", "fe.out")
norm("encoder.frontend.norm", "fe.norm")
norm_eps = epsilon(norm_node("encoder.frontend.norm.weight"))

# The stacks: their layers, widths, heads, convolution kernels and downsampling factors, each layer a feed-forward
# layer, attention with rotary embeddings, a convolution module and another feed-forward layer, each after a layer norm
# and added to the stream.
stacks = []
while f"encoder.stacks.{len(stacks)}.norm.weight" in constants:
    s = len(stacks)
    layers = 0
    while f"encoder.stacks.{s}.layers.{layers}.norm_attn.weight" in constants:
        layers += 1
    stacks.append(layers)
widths = [constants[f"encoder.stacks.{s}.norm.weight"].shape[0] for s in range(len(stacks))]
heads, kernels, factors = [], [], [1]
for s, layers in enumerate(stacks):
    a = f"encoder.stacks.{s}.layers.0."
    kernels.append(constants[a + "conv.depthwise.weight"].shape[2])
    if s > 0:
        # The weights of the downsampling into the stack: the Mul before the ReduceSum that the stack's first norm reads.
        summed = produced[norm_node(a + "norm_ffn_pre.weight").input[0]]
        assert summed.op_type == "ReduceSum"
        weights = constant(produced[summed.input[0]].input[1]).ravel()
        factors.append(len(weights))
        add(f"stk.{s}.downsample", weights)
        add(f"stk.{s}.combiner", constant(f"encoder.stacks.{s}.out_combiner"))
    for l in range(layers):
        a, o = f"encoder.stacks.{s}.layers.{l}.", f"stk.{s}.blk.{l}."
        for ffn in ("ffn_pre", "ffn_post"):
            norm(a + "norm_" + ffn, o + ffn + "_norm")
            # GeGLU: the first half of the input projection, gated by the GELU of the second.
            up, up_bias = biased_matrix(a + ffn + ".in_proj.bias"), constant(a + ffn + ".in_proj.bias")
            half = up.shape[0] // 2
            add(o + ffn + "_gate.weight", up[:half])
            add(o + ffn + "_gate.bias", up_bias[:half])
            add(o + ffn + "_act.weight", up[half:])
            add(o + ffn + "_act.bias", up_bias[half:])
            linear(a + ffn + ".out_proj", o + ffn + "_down")
        norm(a + "norm_attn", o + "attn_norm")
        qkv, qkv_bias = biased_matrix(a + "attn.in_proj.bias"), constant(a + "attn.in_proj.bias")
        mha = [n for n in nodes if n.op_type == "MultiHeadAttention"][sum(stacks[:s]) + l]
        n_heads = attribute(mha, "num_heads")
        split = [n for n in consumers[[m for m in consumers[a + "attn.in_proj.bias"] if m.op_type == "Add"][0].output[0]] if n.op_type == "Split"][0]
        q_width, k_width, v_width = constants[split.input[1]].tolist()
        assert q_width == k_width and q_width + k_width + v_width == qkv.shape[0]
        for part, (begin, end) in (("q", (0, q_width)), ("k", (q_width, 2 * q_width)), ("v", (2 * q_width, qkv.shape[0]))):
            add(o + f"attn_{part}.weight", qkv[begin:end])
            add(o + f"attn_{part}.bias", qkv_bias[begin:end])
        linear(a + "attn.out_proj", o + "attn_out")
        norm(a + "norm_conv", o + "conv_norm")
        # GLU: the first half of the input projection, gated by the sigmoid of the second.
        pw, pw_bias = biased_matrix(a + "conv.in_proj.bias"), constant(a + "conv.in_proj.bias")
        d = pw.shape[0] // 2
        add(o + "conv_a.weight", pw[:d])
        add(o + "conv_a.bias", pw_bias[:d])
        add(o + "conv_gate.weight", pw[d:])
        add(o + "conv_gate.bias", pw_bias[d:])
        add(o + "conv_dw.weight", constant(a + "conv.depthwise.weight")[:, 0, :])
        add(o + "conv_dw.bias", constant(a + "conv.depthwise.bias"))
        linear(a + "conv.out_proj", o + "conv_out")
        if l == 0:
            heads.append(n_heads)
            head_width, value_width = q_width // n_heads, v_width // n_heads
        assert (n_heads, q_width // n_heads, v_width // n_heads) == (heads[s], head_width, value_width)
    norm(f"encoder.stacks.{s}.norm", f"stk.{s}.norm")
rotary = [n for n in nodes if n.op_type == "RotaryEmbedding" and n.input[2] == "encoder.rope_cos"]
assert all(attribute(r, "interleaved") == 0 and attribute(r, "rotary_embedding_dim") == head_width for r in rotary)
encoder_theta = rope_theta(constant("encoder.rope_cos"), constant("encoder.rope_sin"), head_width)
written.add("encoder.rope_sin")

# The output: the stacks' outputs joined to the widest width, the stream of each narrower stack after it continued by
# the wider ones before it, downsampled by 2, then the ModernBERT branch at half that rate added to it, and the
# projection to the joiner's width.
projection = produced[[n for n in nodes if n.op_type == "Add" and "encoder.encoder_proj.bias" in n.input][0].input[0]]
joined = produced[projection.input[0]]
summed = produced[joined.input[0]]
assert summed.op_type == "ReduceSum"
output_weights = constant(produced[summed.input[0]].input[1]).ravel()
add("out.downsample", output_weights)

lm_layers = 0
while f"lm_branch.model.layers.{lm_layers}.mlp_norm.weight" in constants:
    lm_layers += 1
linear("lm_branch.input_proj", "lm.in")
add("lm.embd_norm", constant("lm_branch.model.embeddings.norm.weight"))
# The branch is ModernBERT-Ja-70M after its embeddings, under the names of src/common/modernbert.h. Its MatMuls, in the
# order of the graph, four to a layer: the attention's input and output, and the
# feed-forward layer's input and output.
first = nodes.index(norm_node("lm_branch.model.embeddings.norm.weight"))
last = nodes.index(norm_node("lm_branch.model.final_norm.weight"))
matrices = [constant(n.input[1]).T for n in nodes[first:last] if n.op_type == "MatMul" and n.input[1] in constants]
assert len(matrices) == 4 * lm_layers
lm_attention = [n for n in nodes[first:last] if n.op_type == "MultiHeadAttention"]
lm_rotary = [n for n in nodes[first:last] if n.op_type == "RotaryEmbedding"]
lm_heads = attribute(lm_rotary[0], "num_heads")
lm_hidden = matrices[0].shape[1]
lm_head_width = lm_hidden // lm_heads
assert all(attribute(r, "rotary_embedding_dim") == lm_head_width and attribute(r, "interleaved") == 0 for r in lm_rotary)
# A layer is global when its rotary embedding reads the global tables.
layer_global = [int(lm_rotary[2 * l].input[2] == "lm_branch.model.global_cos") for l in range(lm_layers)]
for l in range(lm_layers):
    a, o = f"lm_branch.model.layers.{l}.", f"lm.blk.{l}."
    if l > 0:
        add(o + "attn_norm", constant(a + "attn_norm.weight"))
    qkv, out, up, down = matrices[4 * l: 4 * l + 4]
    assert qkv.shape == (3 * lm_hidden, lm_hidden) and out.shape == (lm_hidden, lm_hidden) and down.shape[0] == lm_hidden
    for i, part in enumerate("qkv"):
        add(o + f"attn_{part}", qkv[i * lm_hidden:(i + 1) * lm_hidden])
    add(o + "attn_out", out)
    add(o + "ffn_norm", constant(a + "mlp_norm.weight"))
    # GeGLU: the GELU of the first half of the input projection, gating the second.
    half = up.shape[0] // 2
    add(o + "ffn_act", up[:half])
    add(o + "ffn_gate", up[half:])
    add(o + "ffn_down", down)
add("lm.final_norm", constant("lm_branch.model.final_norm.weight"))
linear("lm_branch.output_proj", "lm.out")
linear("encoder.encoder_proj", "enc.proj")
lm_theta_global = rope_theta(constant("lm_branch.model.global_cos"), constant("lm_branch.model.global_sin"), lm_head_width)
lm_theta_local = rope_theta(constant("lm_branch.model.local_cos"), constant("lm_branch.model.local_sin"), lm_head_width)
written.update({"lm_branch.model.global_sin", "lm_branch.model.local_sin"})
# The local layers' window: the positions within it of either side of a query, which the mask's LessOrEqual compares the
# distance with.
window = sorted({int(constants[n.input[1]]) for n in nodes[first:last] if n.op_type == "LessOrEqual" and n.input[1] in constants})
assert len(window) == 1
lm_eps = epsilon(norm_node("lm_branch.model.final_norm.weight"))
assert all(epsilon(n) == norm_eps for n in nodes if n.op_type in ("LayerNormalization", "SkipLayerNormalization") and n not in [norm_node("lm_branch.model.final_norm.weight")])

w.add_uint32("kanaria.encoder.num_stacks", len(stacks))
add_array("kanaria.encoder.stack_layers", stacks, GGUFValueType.INT32)
add_array("kanaria.encoder.stack_heads", heads, GGUFValueType.INT32)
add_array("kanaria.encoder.stack_kernels", kernels, GGUFValueType.INT32)
add_array("kanaria.encoder.stack_factors", factors, GGUFValueType.INT32)
w.add_uint32("kanaria.encoder.head_width", head_width)
w.add_uint32("kanaria.encoder.value_width", value_width)
w.add_float32("kanaria.encoder.rope_theta", encoder_theta)
w.add_float32("kanaria.encoder.norm_eps", norm_eps)
w.add_uint32("kanaria.lm.num_layers", lm_layers)
w.add_uint32("kanaria.lm.num_heads", lm_heads)
add_array("kanaria.lm.layer_global", layer_global, GGUFValueType.INT32)
w.add_uint32("kanaria.lm.window", window[0])
w.add_float32("kanaria.lm.rope_theta_global", lm_theta_global)
w.add_float32("kanaria.lm.rope_theta_local", lm_theta_local)
w.add_float32("kanaria.lm.norm_eps", lm_eps)
# The branch hears the downsampled stacks at half their rate, a frame for each two, the last alone where they are odd.
w.add_uint32("kanaria.lm.pool", 2)

# The stateless decoder: an embedding of the last two tokens, -1 standing for none with a zero embedding, a grouped
# convolution over them with a ReLU, and a projection; the joiner adds it to the encoder's frame, takes the tanh and
# projects to the vocabulary.
dec = {i.name: numpy_helper.to_array(i) for i in decoder.graph.initializer}
dec_conv = [n for n in decoder.graph.node if n.op_type == "Conv"][0]
assert attribute(dec_conv, "pads") == [1, 0] and dict(p_.split("=") for p_ in [f"{m.key}={m.value}" for m in decoder.metadata_props])["context_size"] == "2"
add("dec.embd", dec["decoder.embedding.weight"])
add("dec.conv.weight", dec["decoder.conv.weight"])
add("dec.proj.weight", dec["decoder_proj.weight"])
add("dec.proj.bias", dec["decoder_proj.bias"])
join = {i.name: numpy_helper.to_array(i) for i in joiner.graph.initializer}
assert [n.op_type for n in joiner.graph.node] == ["Add", "Tanh", "Gemm"]
add("joint.out.weight", join["output_linear.weight"])
add("joint.out.bias", join["output_linear.bias"])
w.add_uint32("kanaria.decoder.groups", attribute(dec_conv, "group"))
w.add_uint32("kanaria.decoder.blank_id", description["blank_id"])
add_array("kanaria.decoder.initial_context", description["decoder_initial_context"], GGUFValueType.INT32)
w.add_uint32("kanaria.decoder.frame_ms", description["encoder_frame_shift_ms"])
# The beam of the modified beam search that Parapper's Accurate mode runs (KANARIA.beam_size in
# crates/parapper-models/src/asr/contracts.rs) and the model card's beam-search results were measured with.
w.add_uint32("kanaria.decoder.beam_size", 4)

pieces = {}
for line in open(pins.path("tokens"), encoding="utf-8").read().splitlines():
    piece, index = line.rsplit(" ", 1)
    pieces[int(index)] = piece
assert sorted(pieces) == list(range(description["vocab_size"])) == list(range(join["output_linear.weight"].shape[0]))
add_array("kanaria.tokenizer.tokens", [pieces[i] for i in range(len(pieces))], GGUFValueType.STRING)
# speech.cpp's own segments of a recognition with times: they end after a token whose text ends in a mark that ends a
# sentence, as those of FastConformer's Japanese models do; the model and its example give none.
add_array("kanaria.segment.breaks", ["。", "？", "！", "?", "!"], GGUFValueType.STRING)

# Every constant of the encoder's graph is written above, or is one the C++ computes: a scalar or shape of the graph's
# arithmetic, the relative positions of the local attention, or one of the small index constants.
left = {name: a.shape for name, a in constants.items() if name not in written and a.size > 64}
assert all(name.startswith("sub_") and shape == (64, 192) for name, shape in left.items()), sorted(left)

# The model's identity in the GGUF specification's general keys, which name the file.
label = size_label(*w.get_total_parameter_count())
repository = f"https://huggingface.co/{pins.REPOSITORY}"
w.add_name("Kanaria-v1.0")
w.add_organization("Parakeet-Inc")
w.add_basename("Kanaria")
w.add_size_label(label)
w.add_version("v1.0")
w.add_license("Apache-2.0")
w.add_source_url(f"{repository}/tree/{pins.REVISION}")
w.add_source_repo_url(repository)
w.add_file_type(LlamaFileType.ALL_F32)
w.add_languages(["ja"])
w.kv_data[0] = dict(sorted(w.kv_data[0].items(), key=lambda item: not item[0].startswith("general.")))

path = os.path.join(args.out_dir, naming_convention(None, "Kanaria", None, "v1.0", label, "f32") + ".gguf")
w.write_header_to_file(path)
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
print("wrote", path)
