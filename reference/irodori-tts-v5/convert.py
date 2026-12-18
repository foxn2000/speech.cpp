"""Converts the pinned official Irodori-TTS v5-Small, v5-Small-MF or one of DeNA's PDD distillations of v5-Small with its
codec to the one GGUF file the C++ port reads.

usage: uv run python convert.py (small | small-mf | small-pdd4 | small-pdd2) <out dir>

Writes the model's file, named under GGUF's naming convention from its identity and the parameters of its tensors, in
the layout of reference/irodori-tts/parts.py, which v4's converter shares: the tokenizer with v5's control tokens,
ModernBERT-ja and the projector of the text, a second ModernBERT-ja of the captions with the projectors of the voice
caption and of the style caption, the speaker encoder, the encoder of the preceding audio, the duration predictor with
its tags, the DiT with the keys and values of every condition, and Semantic-DACVAE-Japanese-32dim, the codec, with every
constant the C++ reads, and the decoders DeNA distilled from the codec's at its 48 kHz, which a request may choose.

The voice caption keeps the names of v4's caption (caption.*, the DiT's attn_k_caption), as the official model keeps
caption_encoder and caption_norm for it, so that one reader serves both. v5-Small-MF was distilled without voice
captions, which the official runtime refuses for it: its voice caption's projector, norm and DiT keys and values are
the teacher's, never trained, and are left out with caption_condition false.

A PDD distillation is v5-Small with its DiT distilled: its configuration is v5-Small's, and its output layer holds a
velocity head for each of its steps, which its model card's sample_pdd() takes on a cosine grid without guidance. The
card's code, which replaces the runtime's model and sampler, is the official implementation of that sampler.
"""

import argparse
import dataclasses
import inspect
import json
import os
import re
import sys

import numpy as np
import yaml
from gguf import GGUFValueType
from irodori_tts import codec as official_codec
from irodori_tts import duration_predictor, generation, inference_runtime, request
from irodori_tts import reference as official_reference
from irodori_tts.checkpoint import (InferenceDefaults, meanflow_supports_voice_caption, read_export_header, read_inference_config,
                                    read_v5_model_config, split_export_config)
from irodori_tts.duration_units import bracket_code, scope_token_pairs
from irodori_tts.guidance import CfgGuidance
from irodori_tts.layers import precompute_freqs_cis
from safetensors import safe_open

from pins import CODEC, MODELS, distilled_decoders, model_files, snapshot

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "irodori-tts"))
import parts  # noqa: E402
from parts import LAYOUT, P, RELEASES  # noqa: E402

# The finetune names the distillation, as v4.1-Small-MF's file does.
NAMES = {"small": {"basename": "Irodori-TTS", "finetune": None, "version": "v5"},
         "small-mf": {"basename": "Irodori-TTS", "finetune": "MF", "version": "v5"},
         "small-pdd4": {"basename": "Irodori-TTS", "finetune": "PDD-4step", "version": "v5"},
         "small-pdd2": {"basename": "Irodori-TTS", "finetune": "PDD-2step", "version": "v5"}}
# The bounds of OpenAI's speed, as for v4 (reference/irodori-tts/convert.py says where they come from).
MIN_SPEED, MAX_SPEED = 0.25, 4.0

parser = argparse.ArgumentParser()
parser.add_argument("model", choices=sorted(MODELS))
parser.add_argument("out_dir")
args = parser.parse_args()
os.makedirs(args.out_dir, exist_ok=True)

pin = MODELS[args.model]
model_dir = model_files(args.model)
checkpoint = safe_open(os.path.join(model_dir, "model.safetensors"), "np")
config = json.loads(checkpoint.metadata()["config_json"])
# Whether the runtime takes a voice caption, decided as load_exported_checkpoint() reads the file's header.
model_config, inference_config = split_export_config(read_export_header(os.path.join(model_dir, "model.safetensors"))[1])
voice_caption = meanflow_supports_voice_caption(read_v5_model_config(model_config), read_inference_config(inference_config) or None)
text_config = json.loads(checkpoint.metadata()["text_encoder_config_json"])
assert text_config["model_type"] == "modernbert"
assert config.get("text_encoder_type", "pretrained") == "pretrained" and config.get("pretrained_projector_type", "residual_mlp") == "residual_mlp"
assert config.get("latent_patch_size", 1) == 1
readme = open(os.path.join(model_dir, "README.md"), encoding="utf-8").read()
card = yaml.safe_load(readme.split("---\n")[1])
codec, sha256 = parts.load_codec(os.path.join(snapshot(CODEC), "weights.pth"), config["latent_dim"])
hop, sample_rate = int(codec.hop_length), int(codec.sample_rate)
assert official_codec.FRAMES_PER_SECOND * hop == sample_rate

# The official runtime's defaults: SamplingRequest's, the limits the checkpoint was trained with, and the steps a
# request that names none takes.
defaults = {f.name: f.default for f in dataclasses.fields(request.SamplingRequest)}
limits = InferenceDefaults.from_train_config(config)
meanflow = config.get("flow_parameterization", "rf_velocity") == "meanflow"
default_steps = request.DEFAULT_MEANFLOW_STEPS if meanflow else request.DEFAULT_RF_STEPS
# A PDD distillation's output layer holds STEPS heads of latent_dim channels, step after step, which the card's
# sample_pdd() takes from times on the cosine grid of 128 intervals, the first of every 128 // STEPS.
heads = checkpoint.get_slice("out_proj.weight").get_shape()[0] // int(config["latent_dim"])
pdd = heads > 1
if pdd:
    assert not meanflow and re.search(rf"^STEPS = {heads}$", readme, re.M), "the card's STEPS is not the output's heads"
    assert "grid = torch.cos(torch.arange(129, dtype=torch.float64) * math.pi / 256)" in readme
    assert "grid[0], grid[-1] = 1.0, 0.0" in readme and "return grid.float()[:: 128 // steps]" in readme
    assert "velocity = out.reshape(*x.shape[:2], STEPS, x.shape[2])[:, :, i].float()" in readme
    assert "x = x + (times[i + 1] - times[i]) * velocity" in readme
    PDD_INTERVALS = 128
    default_steps = heads
assert pdd == args.model.startswith("small-pdd")
guidance = CfgGuidance()
assert defaults["cfg_scale_tag"] == guidance.scale_tag and defaults["cfg_min_t_tag"] == guidance.min_t_tag
# The longest request is one pass over a training clip (resolve_duration_bounds()), which a continuation shares with its
# history.
assert defaults["max_seconds"] is None
max_seconds = limits.max_clip_frames * hop / sample_rate
assert "max_seconds = (\n        clip_seconds if req.max_seconds is None" in inspect.getsource(request.resolve_duration_bounds)
# A continuation decodes the last second of its history before the new frames and cuts it from the audio.
assert "history[-FRAMES_PER_SECOND:]" in inspect.getsource(inference_runtime.InferenceRuntime._decode)
assert "max_clip_frames - count" in inspect.getsource(generation._crop_histories)

out = parts.Writer(checkpoint)
w = out.w
w.add_uint32("speech.layout", LAYOUT)
w.add_string("speech.requires", RELEASES[LAYOUT])
w.add_string("speech.task", "synthesis")
w.add_uint32("speech.sample_rate", sample_rate)
w.add_string("speech.language_use", "checked")

w.add_string(P + "flow", "pdd" if pdd else "meanflow" if meanflow else "rf_velocity")
w.add_uint32(P + "latent_dim", int(config["latent_dim"]))
w.add_float32(P + "norm_eps", float(config["norm_eps"]))
# The RoPE base of the latent encoders, which call precompute_freqs_cis() without one, and of the DiT, whose rotary()
# writes it out.
theta = float(inspect.signature(precompute_freqs_cis).parameters["theta"].default)
assert "10000.0 ** (-torch.arange" in inspect.getsource(sys.modules["irodori_tts.layers"].rotary)
w.add_float32(P + "rope_theta", theta)
# patch_sequence_with_mask() pads the last patch with zeros, so every frame reaches the encoders.
w.add_bool(P + "pad_last_patch", True)

w.add_string(P + "text.backbone", "modernbert")
w.add_uint32(P + "text.hidden_size", int(text_config["hidden_size"]))
w.add_uint32(P + "text.num_heads", int(text_config["num_attention_heads"]))
w.add_uint32(P + "text.num_layers", int(text_config["num_hidden_layers"]))
out.array(P + "text.layer_global", [int(t == "full_attention") for t in text_config["layer_types"]], GGUFValueType.INT32)
w.add_float32(P + "text.rope_theta_global", float(text_config["rope_parameters"]["full_attention"]["rope_theta"]))
w.add_float32(P + "text.rope_theta_local", float(text_config["rope_parameters"]["sliding_attention"]["rope_theta"]))
parts.write_modernbert_keys(out, text_config)
w.add_uint32(P + "text.dim", int(config["text_dim"]))
w.add_uint32(P + "text.max_tokens", int(limits.max_text_len))
# v5's normalize_text(preserve_tags=True), which keeps every annotation tag ([...] and <...>) as it is written.
w.add_string(P + "text.normalizer", "v5")
w.add_bool(P + "text.tags", True)

w.add_uint32(P + "speaker.dim", int(config["speaker_dim"]))
w.add_uint32(P + "speaker.num_layers", int(config["speaker_layers"]))
w.add_uint32(P + "speaker.num_heads", int(config["speaker_heads"]))
w.add_uint32(P + "speaker.patch_size", int(config["speaker_patch_size"]))
assert config["use_duration_predictor"]
w.add_uint32(P + "duration.num_layers", int(config["duration_layers"]))
w.add_bool(P + "duration.null_speaker", True)
# The voice and the style modulate without a bias, so that a missing caption, whose mean is 0, adds nothing.
w.add_bool(P + "duration.null_caption", False)
special = config["text_special_tokens"]
base_vocab = int(config["text_vocab_size"])
pairs = scope_token_pairs(special, base_vocab)
out.array(P + "duration.scope_open_ids", [o for o, _ in pairs], GGUFValueType.INT32)
out.array(P + "duration.scope_close_ids", [c for _, c in pairs], GGUFValueType.INT32)
# The largest log rate by which the scopes around a token may scale its frames, either way.
w.add_float32(P + "duration.max_log_rate", float(duration_predictor.DURATION_MAX_LOG_RATE))
# Each closed [...] span is one unit of frames; which tokens hold "[" or "]" follows from their strings, which the
# reader codes as duration_units.bracket_code() does.
w.add_bool(P + "duration.bracket_units", True)

# The voice caption with the caption's own backbone, projector and norm; the style caption with the same backbone and
# its own projector and norm. Each is encoded after its prefix ("Voice: ", "Style: "), as encode_text_conditions()
# writes it.
caption_dim = int(config["caption_dim"])
w.add_uint32(P + "caption.dim", caption_dim)
w.add_bool(P + "caption_condition", voice_caption)
w.add_string(P + "caption.backbone", "own")
if voice_caption:
    w.add_uint32(P + "caption.max_tokens", int(limits.max_voice_len))
    w.add_string(P + "caption.prefix", "Voice: ")
assert 'name.title() + ": " + caption' in inspect.getsource(sys.modules["irodori_tts.tokenizer"].encode_text_conditions)
w.add_bool(P + "style_condition", True)
w.add_uint32(P + "style.max_tokens", int(limits.max_style_len))
w.add_string(P + "style.prefix", "Style: ")

# The preceding audio of a continuation: a latent encoder over its frames in patches, attended to by the DiT with each
# patch at its first frame on the target's axis of positions.
w.add_bool(P + "prefix_condition", True)
w.add_uint32(P + "prefix.dim", int(config["prefix_dim"]))
w.add_uint32(P + "prefix.num_layers", int(config["prefix_layers"]))
w.add_uint32(P + "prefix.num_heads", int(config["prefix_heads"]))
w.add_uint32(P + "prefix.patch_size", int(config["prefix_patch_size"]))
# The most frames of history the DiT attends to, the most frames of history and target together, the frames of history
# a continuation keeps room for, and the frames of history decoded before the new ones.
w.add_uint32(P + "prefix.max_frames", int(limits.max_prefix_frames))
w.add_uint32(P + "prefix.clip_frames", int(limits.max_clip_frames))
w.add_uint32(P + "prefix.min_frames", int(limits.min_frames))
w.add_uint32(P + "prefix.decode_frames", int(official_codec.FRAMES_PER_SECOND))
# The loudness, in LUFS, that a continuation's audio is brought to before the codec encodes it: the codec's default,
# which load_continuation_latent() leaves to encode_waveform().
assert "codec.encode_waveform(wav, sample_rate=sr)" in inspect.getsource(official_reference.load_continuation_latent)
assert "normalize_db" not in inspect.getsource(inference_runtime.InferenceRuntime.from_key)
w.add_float32(P + "prefix.lufs", float(inspect.signature(official_codec.DACVAECodec.load).parameters["normalize_db"].default))

w.add_uint32(P + "dit.dim", int(config["model_dim"]))
w.add_uint32(P + "dit.num_layers", int(config["num_layers"]))
w.add_uint32(P + "dit.num_heads", int(config["num_heads"]))
w.add_uint32(P + "dit.timestep_dim", int(config["timestep_embed_dim"]))

# RF's guidance: a scale and the earliest time of each condition's, all up to one latest time, the scale and earliest
# time of the tags', and no joint guidance; MeanFlow and PDD folded the guidance into their training and take none. PDD
# takes the steps it has heads for, over equal blocks of its grid's intervals.
w.add_uint32(P + "sampler.default_steps", default_steps)
if pdd:
    w.add_uint32(P + "sampler.pdd_intervals", PDD_INTERVALS)
if not meanflow and not pdd:
    w.add_float32(P + "sampler.cfg_text", float(defaults["cfg_scale_text"]))
    w.add_float32(P + "sampler.cfg_speaker", float(defaults["cfg_scale_speaker"]))
    w.add_float32(P + "sampler.cfg_min_t", float(defaults["cfg_min_t"]))
    w.add_float32(P + "sampler.cfg_max_t", float(defaults["cfg_max_t"]))
    w.add_float32(P + "sampler.speaker_kv_min_t", float(request.DEFAULT_SPEAKER_KV_MIN_T))
    w.add_bool(P + "sampler.joint_guidance", False)
    w.add_float32(P + "sampler.cfg_caption", float(defaults["cfg_scale_voice"]))
    w.add_float32(P + "sampler.cfg_min_t_caption", float(defaults["cfg_min_t_voice"]))
    w.add_float32(P + "sampler.cfg_style", float(defaults["cfg_scale_style"]))
    w.add_float32(P + "sampler.cfg_min_t_style", float(defaults["cfg_min_t_style"]))
    w.add_float32(P + "sampler.cfg_tag", float(defaults["cfg_scale_tag"]))
    w.add_float32(P + "sampler.cfg_min_t_tag", float(defaults["cfg_min_t_tag"]))
w.add_float32(P + "length.min_seconds", float(defaults["min_seconds"]))
w.add_float32(P + "length.max_seconds", max_seconds)
w.add_float32(P + "length.min_speed", MIN_SPEED)
w.add_float32(P + "length.max_speed", MAX_SPEED)
w.add_float32(P + "reference.max_seconds", float(limits.max_ref_seconds))
w.add_float32(P + "reference.lufs", float(defaults["ref_normalize_db"]))
w.add_uint32(P + "tail.window", int(defaults["tail_window_size"]))
w.add_float32(P + "tail.std_threshold", float(defaults["tail_std_threshold"]))
w.add_float32(P + "tail.mean_threshold", float(defaults["tail_mean_threshold"]))

tokens = parts.write_tokenizer(out, os.path.join(model_dir, "tokenizer"))
assert tokens[base_vocab : base_vocab + len(special)] == special and len(tokens) == base_vocab + len(special)
codes = out.tensor("duration_predictor.bracket_codes").astype(np.int64)
assert codes.tolist() == [bracket_code(t) for t in tokens], "the bracket codes are not those of the tokens' strings"

# Both backbones are ModernBERT-ja of one configuration; the caption's starts as a copy of the text's.
parts.write_modernbert(out, "pretrained_text_backbone.backbone.", "text.", text_config)
parts.write_modernbert(out, "pretrained_caption_backbone.backbone.", "caption.", text_config)
parts.write_projector(out, "text_encoder.", "text.proj")
out.add("text.norm", out.tensor("text_norm.weight"))
if voice_caption:
    parts.write_projector(out, "caption_encoder.", "caption.proj")
    out.add("caption.norm", out.tensor("caption_norm.weight"))
else:
    for key in checkpoint.keys():
        if key.startswith(("caption_encoder.", "caption_norm.")):
            out.leave_out(key)
parts.write_projector(out, "style_encoder.", "style.proj")
out.add("style.norm", out.tensor("style_norm.weight"))

parts.write_latent_encoder(out, "speaker_encoder.", "speaker.", int(config["speaker_layers"]))
out.add("speaker.norm", out.tensor("speaker_norm.weight"))
parts.write_latent_encoder(out, "prefix_encoder.", "prefix.", int(config["prefix_layers"]))
out.add("prefix.norm", out.tensor("prefix_norm.weight"))

# The duration predictor: SwiGLU blocks modulated by the speaker's summary, the voice caption's mean and the style
# caption's mean; per token softplus frames, scaled by the scopes around it, and per [...] unit the frames of its
# tokens' mean.
d = "duration_predictor."
out.add("duration.in_proj.weight", out.tensor(d + "token_input_proj.weight"))
out.add("duration.in_proj.bias", out.tensor(d + "token_input_proj.bias"))
for i in range(int(config["duration_layers"])):
    a, o = f"{d}token_blocks.{i}.", f"duration.blk.{i}."
    out.add(o + "norm", out.tensor(a + "norm.weight"))
    out.add(o + "mod.weight", out.tensor(a + "modulation.weight"))
    out.add(o + "mod.bias", out.tensor(a + "modulation.bias"))
    out.add(o + "caption_mod.weight", out.tensor(a + "voice_modulation.weight"))
    out.add(o + "style_mod.weight", out.tensor(a + "style_modulation.weight"))
    parts.write_swiglu(out, a + "mlp.", o)
for name, norm, proj in (("out", "token_out_norm", "token_out_proj"), ("scope", "scope_rate_norm", "scope_rate_out_proj"),
                         ("unit", "unit_out_norm", "unit_out_proj")):
    out.add(f"duration.{name}_norm", out.tensor(f"{d}{norm}.weight"))
    out.add(f"duration.{name}_proj.weight", out.tensor(f"{d}{proj}.weight"))
    out.add(f"duration.{name}_proj.bias", out.tensor(f"{d}{proj}.bias"))
out.add("duration.null_speaker", out.tensor(d + "null_speaker"))

for i, layer in enumerate((0, 2, 4)):
    out.add(f"dit.cond.{i}", out.tensor(f"cond_module.{layer}.weight"))
    if meanflow:
        out.add(f"dit.delta_cond.{i}", out.tensor(f"delta_cond_module.{layer}.weight"))
out.add("dit.in_proj.weight", out.tensor("in_proj.weight"))
out.add("dit.in_proj.bias", out.tensor("in_proj.bias"))
for i in range(int(config["num_layers"])):
    a, o = f"blocks.{i}.", f"dit.blk.{i}."
    for x in ("q", "k", "v", "o"):
        out.add(o + f"attn_{x}", out.tensor(a + f"attention.w{x}.weight"))
    out.add(o + "attn_gate", out.tensor(a + "attention.gate.weight"))
    for x in ("k", "v"):
        for source, name in (("text", "text"), ("speaker", "speaker"), ("voice", "caption"), ("style", "style"), ("latent", "prefix")):
            if source == "voice" and not voice_caption:
                out.leave_out(a + f"attention.w{x}_{source}.weight")
                continue
            out.add(o + f"attn_{x}_{name}", out.tensor(a + f"attention.w{x}_{source}.weight"))
    out.add(o + "q_norm", out.tensor(a + "attention.q_norm.weight"))
    out.add(o + "k_norm", out.tensor(a + "attention.k_norm.weight"))
    parts.write_swiglu(out, a + "mlp.", o)
    for ada, name in (("attention_adaln", "attn_ada"), ("mlp_adaln", "ffn_ada")):
        for part in ("shift", "scale", "gate"):
            out.add(o + f"{name}.{part}.down", out.tensor(a + f"{ada}.{part}_down.weight"))
            out.add(o + f"{name}.{part}.up.weight", out.tensor(a + f"{ada}.{part}_up.weight"))
            out.add(o + f"{name}.{part}.up.bias", out.tensor(a + f"{ada}.{part}_up.bias"))
out.add("dit.out_norm", out.tensor("out_norm.weight"))
out.add("dit.out_proj.weight", out.tensor("out_proj.weight"))
out.add("dit.out_proj.bias", out.tensor("out_proj.bias"))

parts.write_codec(out, codec, sha256, distilled_decoders())
out.check_converted()
path = parts.write_identity_and_save(out, pin, card, NAMES[args.model], args.out_dir)
print("wrote", path, "with the codec", sha256)
