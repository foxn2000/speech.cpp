"""Converts a pinned Haru checkpoint, its codec included, to the one GGUF file the C++ port reads.

usage: uv run python convert.py <out dir>                                  Haru-4B, in float32
       uv run python convert.py <out dir> --build NVFP4|IQ2_S-IQ4_XS [--folder DIR]
                                                                           a build of Haru-122B-A10B-Preview

Writes the model's file, named under GGUF's naming convention, in layout 2: the language model (a Qwen3.5 text model of
Gated DeltaNet and gated attention layers, whose feed-forward layers are dense in Haru-4B and a mixture of experts in
Haru-122B-A10B-Preview), the projections of the model's and the user's audio latents into it, the MeanFlow head that
draws a frame's audio latent from its hidden state, the VibeVoice acoustic codec, the tokenizer, the character card's
wording in each language, the hash of the codec's tensors, which voice files carry, and every constant the C++ reads,
with the model's identity in the GGUF specification's general keys. Each key says where its value comes from: the
checkpoint's config.json, a buffer of the checkpoint, or a constant of the official code at the commit pyproject.toml
pins.

Haru-4B comes from its checkpoint, every tensor written in float32, about 21 GB, a tensor at a time; `speech quantize`
makes the other weight types, each tensor in the type src/families/haru/layout.cpp gives it.

Haru-122B-A10B-Preview comes from the official GGUF repository (DIR, or the pinned revision downloaded): its experts
were trained in the types they are stored in, which no quantization of other weights gives again, so the language
model's tensors keep their type and their bytes, and the file is the build's own, of about 77 GB (NVFP4) or 52 GB
(IQ2_S-IQ4_XS). The build's MeanFlow head and audio projections and the shared codec, held in bfloat16, are written in
float16 where the layout stores them so and in float32 elsewhere. The official files are llama.cpp's, which stores a
few tensors differently than the checkpoint does; the conversion restores the checkpoint's form:

- The Gated DeltaNet's value heads, which the checkpoint groups by the key head they share ([key head, value head of
  it, dims]), are in llama.cpp's tiled order ([value head of a key head, key head, dims]) in the rows of in_proj_qkv's
  values, in_proj_z, in_proj_a and in_proj_b, in the values' channels of the convolution, in dt_bias and A, and in the
  columns of out_proj. Rows and columns move whole blocks of any type: a head spans 128 values, 4 blocks of Q8_0.
- A, which llama.cpp stores as -exp(A_log), is stored as A_log = log(-A), the value the C++ exponentiates again.
- The attention's query and output gate, in one matrix whose rows give each head its query and then its gate, are
  split into two, as below.
- The experts' `.input_scale`, the calibrated scale of their inputs in the quantization-aware training, is left out:
  llama.cpp quantizes the experts' inputs itself, and so does ggml.

What both models share:

- A zero-centred RMS norm of the language model, which scales by 1 + weight, is stored as 1 + weight, the float32 sum
  the official code computes on every call (llama.cpp's files hold it so). The Gated DeltaNet's gated norm and every
  other norm scale by the weight.
- An attention's query projection, whose rows give each head its query and then its output gate, is stored as two
  matrices.
- The rows of the output layer of the two tokens a frame is silent with, PAD and EOP, are stored again as
  `output_silent`, which every weight type keeps in float32: the official code computes their logits in float32, since
  the choice between staying silent and starting to speak is often closer than bfloat16 resolves. Haru-4B's output
  layer is its token embedding; Haru-122B-A10B-Preview has one of its own, `output`.
- The MeanFlow head's adaptive norms keep their one projection [3 x hidden, hidden] (shift, scale and gate) or
  [2 x hidden, hidden] (shift and scale), whose output the C++ cuts into its parts.
- The codec is channel-first, as ggml's matrix products want it. A convolution's weight [out, in, k] is stored as numpy
  [k, out, in] (ne = [in, out, k]), so that tap k is a plain [in, out] matrix; a depthwise one [channels, 1, k] as
  [k, channels]; a transposed convolution's [in, out, k] as [k, out, in]. A strided convolution of width 2s is stored as
  its two halves, each [out, s * in] with the input channel fastest.

Tensor shapes follow ggml, whose ne[0] is the last numpy axis: a Linear weight [out, in] is stored as is (ne = [in,
out]).
"""

import argparse
import hashlib
import json
import math
import os
import struct

import numpy as np
import torch
from gguf import GGML_QUANT_SIZES, GGMLQuantizationType, GGUFReader, GGUFValueType, GGUFWriter, LlamaFileType
from gguf import naming_convention
from safetensors import safe_open

import haru.audio as haru_audio
import haru.server as haru_server
from haru.models import meanflow_head
from haru.prompt import CARD_FIELDS, card_templates
from haru.sampling import DryConfig
from haru.session import DuplexConfig

import pins

ARCH = "haru"
# Each layout this converter has written, with the first release of speech.cpp whose reader takes it; it writes the
# last.
RELEASES = {1: "0.11.0", 2: "0.12.0"}
LAYOUT = max(RELEASES)
# The values of the card's two fields that are chosen rather than written, in the order the official template lists them.
CARD_CHOICES = {"gender": ["female", "male"], "backchannel": ["low", "mid", "high"]}
# Each build of Haru-122B-A10B-Preview with gguf-py's name of its file type, the type of its gate and up experts, which
# holds most of the file's bytes.
FILE_TYPES = {"NVFP4": LlamaFileType.MOSTLY_NVFP4, "IQ2_S-IQ4_XS": LlamaFileType.MOSTLY_IQ2_S}
F32, F16, BF16 = GGMLQuantizationType.F32, GGMLQuantizationType.F16, GGMLQuantizationType.BF16

parser = argparse.ArgumentParser()
parser.add_argument("out_dir")
parser.add_argument("--build", choices=pins.BUILDS, help="a build of Haru-122B-A10B-Preview, rather than Haru-4B")
parser.add_argument("--folder", help="a folder that holds the pinned files of Haru-122B-A10B-Preview-GGUF")
args = parser.parse_args()
if args.folder and not args.build:
    parser.error("--folder names the files of Haru-122B-A10B-Preview, which --build chooses a build of")
os.makedirs(args.out_dir, exist_ok=True)
moe = args.build is not None
pin = pins.MOE if moe else pins.MODEL
folder = pins.snapshot(pin, args.folder, args.build) if moe else pins.snapshot()
config = json.load(open(os.path.join(folder, "config.json"), encoding="utf-8"))
text, codec, head = config["lm"], config["codec"], config["head"]
assert config["model_type"] == "haru" and text["model_type"] == ("qwen3_5_moe_text" if moe else "qwen3_5_text")
assert text["attn_output_gate"] and text["hidden_act"] == "silu" and not text["attention_bias"]
assert text["tie_word_embeddings"] != moe, "Haru-4B ties its output layer to its token embedding, Haru-122B-A10B-Preview does not"
assert text["rope_parameters"]["rope_type"] == "default" and text["rope_parameters"]["mrope_interleaved"]
assert "partial_rotary_factor" not in text or text["partial_rotary_factor"] == text["rope_parameters"]["partial_rotary_factor"]
assert text["linear_key_head_dim"] == text["linear_value_head_dim"], "ggml_gated_delta_net() takes keys and values of one width"
assert head["num_steps"] == 1, "the head's sampling is one step of the mean flow"
if moe:
    # haru.models.router.BiasedTopKRouter: the experts are chosen by the router's logits plus a bias of each, and mixed
    # by the softmax of the chosen experts' logits without it.
    assert config["router_bias"]["applies_to"] == "expert selection only"
    assert not text["mlp_only_layers"], "every layer of the language model is a mixture of experts"
card_lines = open(os.path.join(folder, "README.md"), encoding="utf-8").read().split("---\n")[1].split("\n")
languages = []
for line in card_lines[card_lines.index("language:") + 1:]:
    if not line.startswith("- "):
        break
    languages.append(line[2:].strip())
assert languages and all(2 <= len(code) <= 3 and code.isalpha() and code.islower() for code in languages)
languages = sorted(languages)
tokenizer = json.load(open(os.path.join(folder, "tokenizer.json"), encoding="utf-8"))
assert tokenizer["model"]["type"] == "BPE" and tokenizer["normalizer"] == {"type": "NFC"}
pre = tokenizer["pre_tokenizer"]["pretokenizers"]
assert pre[0]["type"] == "Split" and pre[0]["behavior"] == "Isolated" and pre[1]["type"] == "ByteLevel" and not pre[1]["use_regex"]
templates = card_templates()
assert [entry["code"] for entry in templates["languages"]] == list(templates["templates"])

# The safetensors files of the checkpoint: Haru-4B's one, or the build's head and projections and the shared codec.
if moe:
    audio_file = os.path.join(folder, args.build, f"Haru-122B-A10B-Preview-{args.build}-audio.safetensors")
    sources = [safe_open(audio_file, "pt"), safe_open(os.path.join(folder, "codec.safetensors"), "pt")]
else:
    sources = [safe_open(os.path.join(folder, "model.safetensors"), "pt")]
holder = {name: source for source in sources for name in source.keys()}
assert len(holder) == sum(len(list(source.keys())) for source in sources), "two files hold a tensor of one name"
read = set()
# The tensors of the build's GGUF files the conversion has read.
taken = set()


def checkpoint(name):
    read.add(name)
    return holder[name].get_tensor(name)


def f32(name):
    return checkpoint(name).to(torch.float32).numpy()


def zero_centred(name):
    """A zero-centred RMS norm's weight w, by which it scales as 1 + w; stored as 1 + w, the float32 sum it computes."""
    return np.float32(1.0) + f32(name)


if moe:
    basename, finetune, size_label, encoding = "Haru", "Preview", "122B-A10B", args.build
else:
    basename, finetune, size_label, encoding = "Haru", None, "4B", "f32"
path = os.path.join(args.out_dir, naming_convention(None, basename, finetune, None, size_label, encoding) + ".gguf")
w = GGUFWriter(path, ARCH)
plan = []


def add_array(key, values, element):
    """An array with its element type given, not inferred from its first value."""
    w.add_key_value(key, list(values), GGUFValueType.ARRAY, sub_type=element)


def add(name, shape, make, half=False):
    """A tensor of numpy shape `shape` whose float32 values `make` gives when the tensor is written: in float32, or in
    float16 in a file of Haru-122B-A10B-Preview where `half`, a tensor the layout stores in F16."""
    plan.append((name, tuple(int(d) for d in shape), F16 if half and moe else F32, make))


def add_raw(name, shape, kind, make):
    """A tensor of numpy shape `shape` (in values) and ggml type `kind`, whose bytes `make` gives, a row of each type's
    blocks a row of the array."""
    plan.append((name, tuple(int(d) for d in shape), kind, make))


repository = f"https://huggingface.co/{pin['repository']}"
w.add_name("haru-122b-a10b-preview" if moe else "haru-4b")
w.add_organization(pin["repository"].split("/")[0])
w.add_basename(basename)
if finetune:
    w.add_finetune(finetune)
w.add_size_label(size_label)
w.add_license("apache-2.0")
w.add_source_url(f"{repository}/tree/{pin['revision']}")
w.add_source_repo_url(repository)
w.add_file_type(FILE_TYPES[args.build] if moe else LlamaFileType.ALL_F32)
if moe:
    w.add_quantization_version(2)
w.add_languages(languages)
w.add_uint32("speech.layout", LAYOUT)
w.add_string("speech.requires", RELEASES[LAYOUT])
w.add_string("speech.task", "dialogue")
w.add_uint32("speech.sample_rate", int(config["sample_rate"]))
# A request's language chooses the wording of the character card, which steers what the model says.
w.add_string("speech.language_use", "steers")

p = f"{ARCH}."
# config.json.
w.add_uint32(p + "frame_samples", int(config["frame_samples"]))
w.add_uint32(p + "latent_dim", int(config["latent_dim"]))
w.add_uint32(p + "pad_token_id", int(config["pad_token_id"]))
w.add_uint32(p + "eop_token_id", int(config["eop_token_id"]))
w.add_uint32(p + "eos_token_id", int(text["eos_token_id"]))
# The checkpoint's buffers, by which the codec's latents are normalized for the head and the projections:
# (latent + bias) x scale.
w.add_float32(p + "latent_scale", float(checkpoint("latent_scale").float()))
w.add_float32(p + "latent_bias", float(checkpoint("latent_bias").float()))

t = p + "text."
for key in ["hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim",
            "linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim", "linear_value_head_dim",
            "linear_conv_kernel_dim", "vocab_size", "max_position_embeddings"]:
    w.add_uint32(t + key, int(text[key]))
w.add_bool(t + "tie_word_embeddings", bool(text["tie_word_embeddings"]))
if moe:
    w.add_uint32(t + "num_experts", int(text["num_experts"]))
    for key in ["num_experts_per_tok", "moe_intermediate_size", "shared_expert_intermediate_size"]:
        w.add_uint32(t + key, int(text[key]))
    # haru.models.router.biased_topk() mixes the chosen experts by the softmax of their logits, the softmax over every
    # expert renormalized over the chosen.
    w.add_bool(t + "norm_topk_prob", True)
    w.add_bool(t + "expert_selection_bias", True)
    # The NVFP4 experts' outputs are scaled by a factor of each expert, which the IQ2_S and IQ4_XS ones are not.
    w.add_bool(t + "expert_scales", args.build == "NVFP4")
else:
    w.add_uint32(t + "num_experts", 0)
    w.add_uint32(t + "intermediate_size", int(text["intermediate_size"]))
add_array(t + "layer_types", text["layer_types"], GGUFValueType.STRING)
assert set(text["layer_types"]) == {"linear_attention", "full_attention"}
w.add_float32(t + "rms_norm_eps", float(text["rms_norm_eps"]))
w.add_float32(t + "rope_theta", float(text["rope_parameters"]["rope_theta"]))
w.add_uint32(t + "rotary_dim", int(text["head_dim"] * text["rope_parameters"]["partial_rotary_factor"]))

# haru.models.haru.AudioProjector, whose RMSNorm the official code builds with this epsilon.
w.add_float32(p + "audio_in.norm_eps", 1e-6)

h = p + "head."
H = int(text["hidden_size"])
assert int(head["hidden_size"]) == H and int(head["latent_dim"]) == int(config["latent_dim"])
w.add_uint32(h + "num_layers", int(head["num_layers"]))
w.add_uint32(h + "ffn_size", int(H * float(head["ffn_ratio"])))
w.add_float32(h + "norm_eps", float(head["norm_eps"]))
w.add_float32(h + "interval_embed", float(head["interval_embed"]))
w.add_float32(h + "guidance_scale", float(head["guidance_scale"]))
w.add_float32(h + "guidance_min", float(head["guidance_range"][0]))
w.add_float32(h + "guidance_max", float(head["guidance_range"][1]))
# haru.models.meanflow_head: the sinusoidal features of a scalar, cos then sin of value x base^(-i / half) for i < half.
w.add_uint32(h + "frequency_dim", meanflow_head._FREQUENCY_DIM)
w.add_float32(h + "frequency_base", 10000.0)


def codec_sha256():
    """SHA-256 over the checkpoint's codec tensors, which voice files carry: for each in ascending order of its name, the
    name in UTF-8, a 0 byte, the number of dimensions as a little-endian u32, each dimension as a little-endian u64, and the
    values as little-endian float32 in row-major order."""
    digest = hashlib.sha256()
    for name in sorted(k for k in holder if k.startswith("codec.")):
        values = np.ascontiguousarray(holder[name].get_tensor(name).to(torch.float32).numpy(), dtype="<f4")
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(struct.pack("<I", values.ndim) + struct.pack(f"<{values.ndim}Q", *values.shape))
        digest.update(values.tobytes())
    return digest.hexdigest()


c = p + "codec."
w.add_string(c + "sha256", codec_sha256())
for key in ["latent_dim", "base_channels"]:
    w.add_uint32(c + key, int(codec[key]))
for key in ["ratios", "encoder_depths", "decoder_depths"]:
    add_array(c + key, [int(v) for v in codec[key]], GGUFValueType.INT32)
assert math.prod(codec["ratios"]) == int(config["frame_samples"])
w.add_float32(c + "norm_eps", float(codec["norm_eps"]))
# VibeVoiceCodec.sample(): a latent drawn about its mean as mean + s x latent_std / 0.8 x noise, s one normal draw per
# clip and noise one per value.
w.add_float32(c + "noise_std", float(codec["latent_std"]) / 0.8)
# haru.models.vibevoice_codec: the width of the stems, the heads and the blocks' depthwise convolutions, and the
# blocks' MLP, 4 x the channels.
w.add_uint32(c + "kernel", 7)
w.add_uint32(c + "ffn_ratio", 4)

s = p + "sampling."
defaults, dry = DuplexConfig(), DryConfig()
w.add_float32(s + "temperature", float(defaults.temperature))
w.add_uint32(s + "top_k", int(defaults.top_k))
w.add_float32(s + "top_p", float(defaults.top_p))
w.add_float32(s + "eop_bias", float(defaults.eop_bias))
# DRY's penalty, min(max_penalty, multiplier x base^(length - allowed_length)), is computed in double by the official
# code and rounded to float32 where it is subtracted; its constants are kept in double to give the same float.
w.add_float64(s + "dry_multiplier", float(dry.multiplier))
w.add_float64(s + "dry_base", float(dry.base))
w.add_uint32(s + "dry_allowed_length", int(dry.allowed_length))
w.add_uint32(s + "dry_lookback", int(dry.lookback))
w.add_uint32(s + "dry_max_match_length", int(dry.max_match_length))
w.add_float64(s + "dry_max_penalty", float(dry.max_penalty))

d = p + "dialogue."
# DuplexConfig: the most frames a conversation runs (60 minutes) and the most seconds of a voice reference it keeps.
w.add_uint32(d + "max_frames", int(defaults.max_frames))
w.add_float32(d + "reference_max_seconds", float(defaults.reference_seconds))
# haru.server: the shortest voice reference it takes, and the longest character card in characters.
w.add_float32(d + "reference_min_seconds", float(haru_server.REFERENCE_MIN_SECONDS))
assert haru_server.REFERENCE_MAX_SECONDS == defaults.reference_seconds
w.add_uint32(d + "card_max_chars", int(haru_server.SYSTEM_PROMPT_MAX_CHARS))
# haru.audio.trim_silence(), which prepare_reference() cuts a voice reference's leading and trailing silence with: windows
# of 1/50 s quieter than this level in dBFS, keeping this many seconds of margin.
w.add_float32(d + "silence_dbfs", float(haru_audio._SILENCE_DBFS))
w.add_float32(d + "silence_margin_seconds", float(haru_audio._SILENCE_MARGIN_SECONDS))
w.add_uint32(d + "silence_window_divisor", 50)
# haru.prompt.silence_latent(): the latent of digital silence is the last of this many frames of zeros.
w.add_uint32(d + "silence_frames", 16)
# haru.prompt.system_prompt_ids(): the card is a ChatML system turn.
w.add_string(d + "system_open", "<|im_start|>system\n")
w.add_string(d + "system_close", "<|im_end|>\n")

# haru.prompt.render_card(): the lead sentence, then each field that has a value, its header and its value on lines of
# their own; the gender and the backchannels are chosen from labels.
k = p + "card."
add_array(k + "fields", CARD_FIELDS, GGUFValueType.STRING)
add_array(k + "languages", list(templates["templates"]), GGUFValueType.STRING)
for field, values in CARD_CHOICES.items():
    add_array(k + field + "_values", values, GGUFValueType.STRING)
for code, template in templates["templates"].items():
    assert sorted(template["headers"]) == sorted(CARD_FIELDS)
    w.add_string(f"{k}{code}.lead", template["lead"])
    add_array(f"{k}{code}.headers", [template["headers"][f] for f in CARD_FIELDS], GGUFValueType.STRING)
    for field, values in CARD_CHOICES.items():
        assert sorted(template[field]) == sorted(values)
        add_array(f"{k}{code}.{field}", [template[field][v] for v in values], GGUFValueType.STRING)

z = p + "tokenizer."
vocab = tokenizer["model"]["vocab"]
added = {entry["id"]: entry for entry in tokenizer["added_tokens"]}
size = max([*vocab.values(), *added]) + 1
tokens = [""] * size
for token, id_ in vocab.items():
    tokens[id_] = token
for id_, entry in added.items():
    assert not tokens[id_], f"the added token {entry['content']} takes the id of a token of the vocabulary"
    tokens[id_] = entry["content"]
assert all(tokens) and size <= int(text["vocab_size"])
add_array(z + "tokens", tokens, GGUFValueType.STRING)
add_array(z + "merges", [m if isinstance(m, str) else " ".join(m) for m in tokenizer["model"]["merges"]], GGUFValueType.STRING)
# Every added token, special or not, which the tokenizers library finds in a text before its pre-tokenizer runs.
assert all(not (e["lstrip"] or e["rstrip"] or e["single_word"] or e["normalized"]) for e in added.values()), \
    "an added token strips space, matches whole words or matches the normalized text, which the C++ does not"
add_array(z + "added_ids", sorted(added), GGUFValueType.INT32)
w.add_string(z + "pre_tokenizer", pre[0]["pattern"]["Regex"])

# The language model.
V = int(text["vocab_size"])
heads, kv, hd = int(text["num_attention_heads"]), int(text["num_key_value_heads"]), int(text["head_dim"])
nk, nv = int(text["linear_num_key_heads"]), int(text["linear_num_value_heads"])
dk, dv = int(text["linear_key_head_dim"]), int(text["linear_value_head_dim"])
conv = 2 * nk * dk + nv * dv
silent = [int(config["pad_token_id"]), int(config["eop_token_id"])]


def dense_language_model():
    """Haru-4B's language model, from its checkpoint in float32."""
    m = "lm."
    I = int(text["intermediate_size"])
    add("token_embd", (V, H), lambda: f32(m + "embed_tokens.weight"))
    add("output_silent", (len(silent), H), lambda: f32(m + "embed_tokens.weight")[silent])
    add("output_norm", (H,), lambda: zero_centred(m + "norm.weight"))
    for i, kind in enumerate(text["layer_types"]):
        s_, o = f"{m}layers.{i}.", f"blk.{i}."
        add(o + "attn_norm", (H,), lambda s_=s_: zero_centred(s_ + "input_layernorm.weight"))
        add(o + "post_attn_norm", (H,), lambda s_=s_: zero_centred(s_ + "post_attention_layernorm.weight"))
        if kind == "full_attention":
            a_ = s_ + "self_attn."
            add(o + "attn_q", (heads * hd, H), lambda a_=a_: f32(a_ + "q_proj.weight").reshape(heads, 2, hd, H)[:, 0].reshape(-1, H))
            add(o + "attn_gate", (heads * hd, H), lambda a_=a_: f32(a_ + "q_proj.weight").reshape(heads, 2, hd, H)[:, 1].reshape(-1, H))
            for part, name in (("attn_k", "k_proj"), ("attn_v", "v_proj")):
                add(o + part, (kv * hd, H), lambda a_=a_, name=name: f32(a_ + name + ".weight"))
            add(o + "attn_output", (H, heads * hd), lambda a_=a_: f32(a_ + "o_proj.weight"))
            add(o + "attn_q_norm", (hd,), lambda a_=a_: zero_centred(a_ + "q_norm.weight"))
            add(o + "attn_k_norm", (hd,), lambda a_=a_: zero_centred(a_ + "k_norm.weight"))
        else:
            l_ = s_ + "linear_attn."
            add(o + "ssm_in_qkv", (conv, H), lambda l_=l_: f32(l_ + "in_proj_qkv.weight"))
            add(o + "ssm_in_z", (nv * dv, H), lambda l_=l_: f32(l_ + "in_proj_z.weight"))
            add(o + "ssm_in_b", (nv, H), lambda l_=l_: f32(l_ + "in_proj_b.weight"))
            add(o + "ssm_in_a", (nv, H), lambda l_=l_: f32(l_ + "in_proj_a.weight"))
            add(o + "ssm_conv1d", (conv, int(text["linear_conv_kernel_dim"])), lambda l_=l_: f32(l_ + "conv1d.weight")[:, 0, :])
            add(o + "ssm_dt_bias", (nv,), lambda l_=l_: f32(l_ + "dt_bias"))
            add(o + "ssm_a_log", (nv,), lambda l_=l_: f32(l_ + "A_log"))
            add(o + "ssm_norm", (dv,), lambda l_=l_: f32(l_ + "norm.weight"))
            add(o + "ssm_out", (H, nv * dv), lambda l_=l_: f32(l_ + "out_proj.weight"))
        x = s_ + "mlp."
        add(o + "ffn_gate", (I, H), lambda x=x: f32(x + "gate_proj.weight"))
        add(o + "ffn_up", (I, H), lambda x=x: f32(x + "up_proj.weight"))
        add(o + "ffn_down", (H, I), lambda x=x: f32(x + "down_proj.weight"))


def expert_language_model():
    """Haru-122B-A10B-Preview's language model, from the build's GGUF files, each tensor in its type and bytes."""
    gguf_tensors = {}
    for part in sorted(name for name in pin["files"] if name.startswith(f"{args.build}/") and name.endswith(".gguf")):
        for tensor in GGUFReader(os.path.join(folder, part)).tensors:
            assert tensor.name not in gguf_tensors, f"two files of the build hold {tensor.name}"
            gguf_tensors[tensor.name] = tensor

    def gguf(name, ne):
        """The tensor `name` of the build, whose ggml shape must be `ne`: its type, and its data as numpy holds it, the
        values of a float type and the bytes of each row of blocks of a quantized one."""
        tensor = gguf_tensors[name]
        assert [int(n) for n in tensor.shape] == list(ne), (name, tensor.shape, ne)
        taken.add(name)
        return GGMLQuantizationType(tensor.tensor_type), tensor.data

    def values(name, ne, rows=slice(None)):
        """A tensor of a float type as float32, or the rows `rows` of it."""
        kind, data = gguf(name, ne)
        if kind == BF16:
            return (np.asarray(data)[rows].view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        assert kind == F32, (name, kind)
        return np.asarray(data)[rows]

    def raw(name, ne):
        """A tensor's type and its bytes, a row of the array for each row of the tensor's last ggml dimensions."""
        kind, data = gguf(name, ne)
        bytes_ = np.asarray(data).view(np.uint8)
        return kind, bytes_.reshape(*[int(n) for n in reversed(ne[1:])], -1)

    def copy(name, out, ne):
        kind, _ = gguf(name, ne)
        add_raw(out, tuple(reversed(ne)), kind, lambda: raw(name, ne)[1])

    def grouped(rows, size):
        """Rows of value heads in llama.cpp's tiled order, [value head of a key head, key head, size, ...], in the
        checkpoint's grouped order, [key head, value head of it, size, ...]."""
        shape = rows.shape
        tiled = rows.reshape(nv // nk, nk, size, *shape[1:])
        return np.ascontiguousarray(tiled.swapaxes(0, 1)).reshape(shape)

    def grouped_rows(name, out, ne, size):
        kind, _ = gguf(name, ne)
        add_raw(out, tuple(reversed(ne)), kind, lambda: grouped(raw(name, ne)[1], size))

    copy("token_embd.weight", "token_embd", (H, V))
    copy("output.weight", "output", (H, V))
    add("output_silent", (len(silent), H), lambda: values("output.weight", (H, V), silent))
    add("output_norm", (H,), lambda: values("output_norm.weight", (H,)))
    E = int(text["num_experts"])
    F, S = int(text["moe_intermediate_size"]), int(text["shared_expert_intermediate_size"])
    for i, kind in enumerate(text["layer_types"]):
        g, o = f"blk.{i}.", f"blk.{i}."
        add(o + "attn_norm", (H,), lambda g=g: values(g + "attn_norm.weight", (H,)))
        add(o + "post_attn_norm", (H,), lambda g=g: values(g + "post_attention_norm.weight", (H,)))
        if kind == "full_attention":
            # The query's rows give each head its query and then its output gate, [head, 2, head_dim].
            for part, half in (("attn_q", 0), ("attn_gate", 1)):
                kind_, _ = gguf(g + "attn_q.weight", (H, 2 * heads * hd))
                add_raw(o + part, (heads * hd, H), kind_, lambda g=g, half=half: np.ascontiguousarray(
                    raw(g + "attn_q.weight", (H, 2 * heads * hd))[1].reshape(heads, 2, hd, -1)[:, half]).reshape(heads * hd, -1))
            copy(g + "attn_k.weight", o + "attn_k", (H, kv * hd))
            copy(g + "attn_v.weight", o + "attn_v", (H, kv * hd))
            copy(g + "attn_output.weight", o + "attn_output", (heads * hd, H))
            add(o + "attn_q_norm", (hd,), lambda g=g: values(g + "attn_q_norm.weight", (hd,)))
            add(o + "attn_k_norm", (hd,), lambda g=g: values(g + "attn_k_norm.weight", (hd,)))
        else:
            qk = 2 * nk * dk
            kind_, _ = gguf(g + "attn_qkv.weight", (H, conv))
            add_raw(o + "ssm_in_qkv", (conv, H), kind_, lambda g=g: np.concatenate(
                [raw(g + "attn_qkv.weight", (H, conv))[1][:qk], grouped(raw(g + "attn_qkv.weight", (H, conv))[1][qk:], dv)]))
            grouped_rows(g + "attn_gate.weight", o + "ssm_in_z", (H, nv * dv), dv)
            grouped_rows(g + "ssm_beta.weight", o + "ssm_in_b", (H, nv), 1)
            grouped_rows(g + "ssm_alpha.weight", o + "ssm_in_a", (H, nv), 1)
            width = int(text["linear_conv_kernel_dim"])
            add(o + "ssm_conv1d", (conv, width), lambda g=g: np.concatenate(
                [values(g + "ssm_conv1d.weight", (width, conv))[:qk], grouped(values(g + "ssm_conv1d.weight", (width, conv))[qk:], dv)]))
            add(o + "ssm_dt_bias", (nv,), lambda g=g: grouped(values(g + "ssm_dt.bias", (nv,)), 1))
            # A float32 log differs in its last bit between NumPy on an Apple M5 and on an x86 CPU, which changed the
            # file's bytes; through float64 both round to the same float32.
            add(o + "ssm_a_log", (nv,), lambda g=g: np.log(-grouped(values(g + "ssm_a", (nv,)), 1).astype(np.float64)).astype(np.float32))
            add(o + "ssm_norm", (dv,), lambda g=g: values(g + "ssm_norm.weight", (dv,)))
            # The columns of out_proj are the value heads' channels: the bytes of each row's blocks, a head 128 values.
            kind_, _ = gguf(g + "ssm_out.weight", (nv * dv, H))
            block, _ = GGML_QUANT_SIZES[kind_]
            assert dv % block == 0, "a value head spans whole blocks"
            add_raw(o + "ssm_out", (H, nv * dv), kind_, lambda g=g: grouped(
                raw(g + "ssm_out.weight", (nv * dv, H))[1].reshape(H, nv, -1).swapaxes(0, 1), 1).swapaxes(0, 1).reshape(H, -1))
        add(o + "ffn_gate_inp", (E, H), lambda g=g: values(g + "ffn_gate_inp.weight", (H, E)))
        add(o + "ffn_exp_probs_b", (E,), lambda g=g: values(g + "exp_probs_b.bias", (E,)))
        for part, ne in (("ffn_gate_exps", (H, F, E)), ("ffn_up_exps", (H, F, E)), ("ffn_down_exps", (F, H, E))):
            copy(g + part + ".weight", o + part, ne)
            if args.build == "NVFP4":
                add(o + part + "_scale", (E,), lambda g=g, part=part: values(g + part + ".scale", (E,)))
                taken.add(g + part + ".input_scale")
        copy(g + "ffn_gate_shexp.weight", o + "ffn_gate_shexp", (H, S))
        copy(g + "ffn_up_shexp.weight", o + "ffn_up_shexp", (H, S))
        copy(g + "ffn_down_shexp.weight", o + "ffn_down_shexp", (S, H))
        add(o + "ffn_gate_inp_shexp", (1, H), lambda g=g: values(g + "ffn_gate_inp_shexp.weight", (H, 1)))
    return gguf_tensors


gguf_tensors = expert_language_model() if moe else {}
if not moe:
    dense_language_model()

# The projections of the audio latents into the language model.
L = int(config["latent_dim"])
for side in ("model", "user"):
    src, dst = f"{side}_audio_proj.", f"audio_in.{side}."
    add(dst + "fc1.weight", (H, L), lambda src=src: f32(src + "fc1.weight"), half=True)
    add(dst + "fc1.bias", (H,), lambda src=src: f32(src + "fc1.bias"))
    add(dst + "norm", (H,), lambda src=src: f32(src + "norm.weight"))
    add(dst + "fc2.weight", (H, H), lambda src=src: f32(src + "fc2.weight"), half=True)
    add(dst + "fc2.bias", (H,), lambda src=src: f32(src + "fc2.bias"))

# The MeanFlow head.
F = int(H * float(head["ffn_ratio"]))
add("head.cond_proj", (H, H), lambda: f32("head.cond_proj.weight"), half=True)
add("head.latent_proj", (H, L), lambda: f32("head.latent_proj.weight"), half=True)
for embed in ("t_embed", "dt_embed", "h_embed", "omega_embed"):
    add(f"head.{embed}.fc1", (H, meanflow_head._FREQUENCY_DIM), lambda e=embed: f32(f"head.{e}.fc1.weight"), half=True)
    add(f"head.{embed}.fc2", (H, H), lambda e=embed: f32(f"head.{e}.fc2.weight"), half=True)
for i in range(int(head["num_layers"])):
    s_, o = f"head.layers.{i}.", f"head.blk.{i}."
    add(o + "norm", (H,), lambda s_=s_: f32(s_ + "norm.weight"))
    add(o + "ada", (3 * H, H), lambda s_=s_: f32(s_ + "ada.weight"), half=True)
    add(o + "ffn_gate", (F, H), lambda s_=s_: f32(s_ + "ffn.gate_proj.weight"), half=True)
    add(o + "ffn_up", (F, H), lambda s_=s_: f32(s_ + "ffn.up_proj.weight"), half=True)
    add(o + "ffn_down", (H, F), lambda s_=s_: f32(s_ + "ffn.down_proj.weight"), half=True)
add("head.final.ada", (2 * H, H), lambda: f32("head.final.ada.weight"), half=True)
add("head.final.proj", (L, H), lambda: f32("head.final.proj.weight"), half=True)


# The codec.
def conv_weight(name):
    """A convolution's weight [out, in, k] as numpy [k, out, in]."""
    return np.ascontiguousarray(f32(name).transpose(2, 0, 1))


def depthwise_weight(name):
    """A depthwise convolution's weight [channels, 1, k] as numpy [k, channels]."""
    return np.ascontiguousarray(f32(name)[:, 0, :].T)


def transposed_weight(name):
    """A transposed convolution's weight [in, out, k] as numpy [k, out, in]."""
    return np.ascontiguousarray(f32(name).transpose(2, 1, 0))


def halves(name, stride, half):
    """Half `half` of a strided convolution of width 2s, [out, in, 2s], as [out, s * in] with the input channel fastest."""
    weight = f32(name)
    out, inp, width = weight.shape
    assert width == 2 * stride
    return np.ascontiguousarray(weight.transpose(0, 2, 1).reshape(out, 2, stride * inp)[:, half])


def conv_layer(src, dst, inp, out, kernel):
    add(dst + ".weight", (kernel, out, inp), lambda: conv_weight(src + ".weight"), half=True)
    add(dst + ".bias", (out,), lambda: f32(src + ".bias"))


def block(src, dst, ch):
    add(dst + ".norm", (ch,), lambda: f32(src + ".norm.weight"))
    add(dst + ".conv.weight", (7, ch), lambda: depthwise_weight(src + ".conv.weight"))
    add(dst + ".conv.bias", (ch,), lambda: f32(src + ".conv.bias"))
    add(dst + ".gamma", (ch,), lambda: f32(src + ".gamma"))
    add(dst + ".ffn_norm", (ch,), lambda: f32(src + ".ffn_norm.weight"))
    add(dst + ".fc1.weight", (4 * ch, ch), lambda: f32(src + ".fc1.weight"), half=True)
    add(dst + ".fc1.bias", (4 * ch,), lambda: f32(src + ".fc1.bias"))
    add(dst + ".fc2.weight", (ch, 4 * ch), lambda: f32(src + ".fc2.weight"), half=True)
    add(dst + ".fc2.bias", (ch,), lambda: f32(src + ".fc2.bias"))
    add(dst + ".ffn_gamma", (ch,), lambda: f32(src + ".ffn_gamma"))


base, ratios = int(codec["base_channels"]), [int(r) for r in codec["ratios"]]
n = len(ratios)
strides = ratios[::-1]
conv_layer("codec.encoder.stem", "codec.enc.stem", 1, base, 7)
for i, depth in enumerate(codec["encoder_depths"]):
    if i > 0:
        src, dst, st = f"codec.encoder.down.{i - 1}", f"codec.enc.down.{i - 1}", strides[i - 1]
        inp, out = base << (i - 1), base << i
        add(dst + ".first", (out, st * inp), lambda src=src, st=st: halves(src + ".weight", st, 0), half=True)
        add(dst + ".second", (out, st * inp), lambda src=src, st=st: halves(src + ".weight", st, 1), half=True)
        add(dst + ".bias", (out,), lambda src=src: f32(src + ".bias"))
    for j in range(int(depth)):
        block(f"codec.encoder.stages.{i}.{j}", f"codec.enc.blk.{i}.{j}", base << i)
conv_layer("codec.encoder.head", "codec.enc.head", base << n, L, 7)
conv_layer("codec.decoder.stem", "codec.dec.stem", L, base << n, 7)
for i, depth in enumerate(codec["decoder_depths"]):
    if i > 0:
        src, dst = f"codec.decoder.up.{i - 1}", f"codec.dec.up.{i - 1}"
        inp, out, st = base << (n - i + 1), base << (n - i), ratios[i - 1]
        add(dst + ".weight", (2 * st, out, inp), lambda src=src: transposed_weight(src + ".weight"), half=True)
        add(dst + ".bias", (out,), lambda src=src: f32(src + ".bias"))
    for j in range(int(depth)):
        block(f"codec.decoder.stages.{i}.{j}", f"codec.dec.blk.{i}.{j}", base << (n - i))
conv_layer("codec.decoder.head", "codec.dec.head", base, 1, 7)
names = [name for name, _, _, _ in plan]
assert len(names) == len(set(names)), "a tensor is written twice"


def nbytes(shape, kind):
    block, size = GGML_QUANT_SIZES[kind]
    assert shape[-1] % block == 0
    return int(np.prod(shape[:-1])) * shape[-1] // block * size


# Every tensor's info first, so that the values are written a tensor at a time.
for name, shape, kind, _ in plan:
    if kind in (F32, F16):
        w.add_tensor_info(name, shape, np.dtype(np.float32 if kind == F32 else np.float16), nbytes(shape, kind))
    else:
        block, size = GGML_QUANT_SIZES[kind]
        w.add_tensor_info(name, (*shape[:-1], shape[-1] // block * size), np.dtype(np.uint8), nbytes(shape, kind), raw_dtype=kind)
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_ti_data_to_file()
for name, shape, kind, make in plan:
    data = make()
    if kind in (F32, F16):
        values_ = np.asarray(data, dtype=np.float32)
        assert values_.shape == shape and np.isfinite(values_).all(), name
        if kind == F16:
            assert np.abs(values_).max() <= np.finfo(np.float16).max, f"{name} has a value float16 does not hold"
        data = np.ascontiguousarray(values_.astype(np.float16 if kind == F16 else np.float32))
    else:
        data = np.ascontiguousarray(data)
        assert data.dtype == np.uint8 and data.nbytes == nbytes(shape, kind), name
    w.write_tensor_data(data)
w.close()

unread = (set(holder) - read) | (set(gguf_tensors) - taken)
assert not unread, f"the conversion leaves out {sorted(unread)[:5]}"
print(f"{path}: layout {LAYOUT}, {len(plan)} tensors, code {pins.CODE['repository']}@{pins.CODE['commit'][:7]}")
