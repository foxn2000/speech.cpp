"""Runs a pinned cache-aware streaming FastConformer on the CPU in float32, chunk by chunk as NeMo's
examples/asr/asr_cache_aware_streaming/speech_to_text_cache_aware_streaming_infer.py runs it, and saves the tensors
the C++ port is checked against.

usage: uv run python dump_streaming.py <model> <out dir> --languages <tag>,... <audio.wav>... [--right-contexts 0,3,6,13]

Each WAVE file, mono at the model's sample rate, goes to <out dir>/<model>/<file name without .wav>/, and is streamed
at each right context r of the attention, a chunk of r + 1 encoder frames (80 ms each), those of the chunks the model's
card lists unless --right-contexts names fewer, with the prompt of each language given, a locale of the prompt
dictionary or "auto", which has the model detect it. The example script's settings are kept: RNNTDecodingConfig's
defaults with fused_batch_size -1 (greedy_batch, at most 10 tokens on one frame), the language tags left in the text
(strip_lang_tags false), no online normalization, pad_and_drop_preencoded false, batch size 1. Every tensor is in
float32 but for the ids and counts, int32.

The audio is streamed with the silence speech.cpp appends: zero samples up to a whole number of encoder frames
(hop length times subsampling factor), so that the features are one frame more than a multiple of the subsampling
factor and the buffer, which stops before a last piece shorter than the factor, hears them all.

In <file>/, the audio as the streaming buffer hears it:

  audio      the samples as read, before the silence, [N]
  features   the log-mel features of the audio with its silence, which the buffer computes once and then cuts into
             chunks: no dither, no normalization, [frames, mels]

In <file>/<r + 1 times 80>ms/, the encoder, whose input does not depend on the language:

  chunk_start    the index in features of each chunk's first new frame, [C]
  chunk_new      the new feature frames of each chunk, [C]; the buffer stops before a last piece shorter than the
                 subsampling factor, so that up to factor - 1 frames at the end are never heard
  chunk_cached   the frames each chunk repeats before its new ones for the subsampling, the pre-encode cache, zeros
                 where the features start later; 0 for the first chunk, [C]
  chunk_input    each chunk's input as conformer_stream_step() receives it, the cached frames then the new ones, the
                 chunks one after another, [sum of chunk_cached + chunk_new, mels]
  chunk_drop     the subsampled frames dropped from the start of each chunk (drop_extra_pre_encoded), [C]
  chunk_frames   the encoder frames each chunk gives, [C]
  subsampled     the subsampling's output after the drop, the chunks one after another, [T, d_model]
  layers         the output of each conformer layer, [layers, T, d_model]
  encoded        the encoder's output, which equals the last layer's, [T, d_model]
  attn_rows      the input of each layer's attention after its layer norm, the rows each chunk appends to the attention
                 cache, [layers, T, d_model]
  conv_rows      the input of each layer's depthwise convolution after the GLU and the padding mask, the rows each
                 chunk appends to the convolution cache, [layers, T, d_model]
  attn_cache_len the valid rows of the attention cache before each chunk and after the last, [C + 1]

The caches a chunk carries into the next are the last rows up to its end: the attention cache of a layer is the last
last_channel_cache_size rows of its attn_rows, zeros before the first frame and only attn_cache_len of them valid,
[cache, d_model]; the convolution cache is the last conv_context[0] rows of its conv_rows, zeros before the first
frame, as NeMo keeps it transposed, [d_model, conv_context[0]]. The dump asserts at every chunk that these are the
caches NeMo returns, bit for bit.

offline/encoded holds the encoder's output for the whole of the features in one call, without caches, with the same
attention context, as the example script's compare_vs_offline runs it, [T', d_model]. The streamed T can be shorter by
the frames of the piece the buffer does not hear. The two differ by the float32 of their arithmetic but at 80 ms, where
the second chunk repeats 9 frames of which only one exists: its zeros go through the subsampling's convolutions,
biases and ReLUs as features, where the whole utterance's subsampling pads with zeros after each convolution, so that
its subsampled frame differs and the frames that attend to it after it differ a little.

In <file>/<r + 1 times 80>ms/<language>/, the decoding with that language's prompt:

  projected      the encoder's output after the prompt: the one-hot language concatenated to each frame and put through
                 prompt_kernel, which the joint takes, [T, d_model]
  pred_labels    the label of each step of the prediction network in decoding order, the blank first, [n]; the
                 decoding of every chunk ends with one more step, on the blank, whose state and output NeMo throws
                 away once no frame of the chunk is left, so that no evaluation of the joint uses it and no step
                 continues it
  pred_parents   the step whose state each step continues, -1 for the zero state at the start, [n]
  pred_output    the prediction network's output for each, before the joint's projection, [n, hidden]
  joint_frames   the encoder frame of each evaluation of the joint, [k]
  joint_steps    the index in pred_labels of the prediction network's output each evaluation used, [k]
  joint_output   the joint's output for each, a log-softmax over the tokens and the blank as the joint returns it on
                 the CPU, [k, vocabulary + 1]
  ids            the token ids of the decoding, the language tag among them, [m]
  chunk_tokens   the tokens decoded once each chunk is done, [C]
  state_h        the prediction network's LSTM hidden state carried out of each chunk, [C, layers, hidden]
  state_c        its cell state, [C, layers, hidden]
  state_label    the last label, which the next chunk's prediction continues from, [C]
  state_output   the prediction network's output for it after the joint's projection, which the next chunk's first
                 evaluation of the joint takes, [C, joint hidden]

texts.json holds the text NeMo gives after each chunk, text.txt the last in UTF-8 without a newline, and meta.json the
settings, the counts, the text without its language tag as strip_lang_tags removes it, and the offline decoding.
offline/ holds the ids and text of the offline encoder output decoded with the prompt, which are asserted to be what
transcribe() gives for the file.
"""

import argparse
import json
import os
import re

import numpy as np
import soundfile
import torch
from omegaconf import OmegaConf
from nemo.collections.asr.models.rnnt_bpe_models_prompt import RNNTPromptTranscribeConfig
from nemo.collections.asr.parts.submodules.rnnt_decoding import RNNTDecodingConfig
from nemo.collections.asr.parts.utils.streaming_utils import CacheAwareStreamingAudioBuffer

from pins import CHUNK_FRAMES, NEMO, STREAMING_MODELS, restore
# A language tag as the decoding's set_strip_lang_tags() matches it by default, without the spaces before it.
LANGUAGE_TAG = re.compile(r"<[a-z]{2}-[A-Z]{2}>")

parser = argparse.ArgumentParser()
parser.add_argument("model", choices=sorted(STREAMING_MODELS))
parser.add_argument("out_dir")
parser.add_argument("--languages", required=True, help="the prompts to stream with, as the prompt dictionary names them")
parser.add_argument("--right-contexts")
parser.add_argument("audio", nargs="+")
args = parser.parse_args()
card_contexts = [n - 1 for n in CHUNK_FRAMES[args.model]]
right_contexts = [int(r) for r in args.right_contexts.split(",")] if args.right_contexts else card_contexts
assert set(right_contexts) <= set(card_contexts), right_contexts
languages = args.languages.split(",")

# PyTorch 2.10's depthwise conv1d on the CPU spends 11 ms on each call with its default four OpenMP threads, against
# 0.8 ms with one (Apple M5, 2026-10-08), and the streaming step makes 24 such calls per chunk.
torch.set_num_threads(1)
pin = STREAMING_MODELS[args.model]
model = restore(pin)
encoder = model.encoder
prompts = dict(model.cfg.model_defaults.prompt_dictionary)
for language in languages:
    assert language in prompts, f"{language} is not in the model's prompt dictionary"
left_context = int(encoder.att_context_size[0])
assert encoder.att_context_style == "chunked_limited"
assert all(c[0] == left_context and c[1] + 1 in CHUNK_FRAMES["nemotron-3.5-asr-streaming-0.6b"] for c in encoder.att_context_size_all)
sample_rate = int(model.cfg.preprocessor.sample_rate)
frame_ms = round(1000 * float(model.cfg.preprocessor.window_stride) * int(encoder.subsampling_factor))
# The samples of an encoder frame: the hop length times the subsampling factor.
frame_samples = round(float(model.cfg.preprocessor.window_stride) * sample_rate) * int(encoder.subsampling_factor)

# The example script's decoding: RNNTDecodingConfig's defaults with fused_batch_size -1, the language tags kept.
model.change_decoding_strategy(OmegaConf.structured(RNNTDecodingConfig(fused_batch_size=-1)), verbose=False)
assert type(model.decoding.decoding).__name__ == "GreedyBatchedRNNTInfer" and model.decoding.decoding.loop_labels
computer = model.decoding.decoding.decoding_computer
assert type(computer).__name__ == "GreedyBatchedRNNTLabelLoopingComputer" and not computer.has_fusion_models()
model.eval()


def row_key(x):
    return x.detach().contiguous().numpy().tobytes()


# What the hooks below record while `recording` holds the lists of a stream.
recording = {}
predict, project_encoder, project_prednet, joint_after_projection = (
    model.decoder.predict, model.joint.project_encoder, model.joint.project_prednet, model.joint.joint_after_projection)
apply_prompt = model._apply_prompt_to_encoded


def recording_apply_prompt(encoded):
    out = apply_prompt(encoded)
    if recording:
        recording["encoded"].append(encoded[0].T.clone())
        recording["projected"].append(out[0].T.clone())
        for x in out[0].T:
            recording["frames"].setdefault(row_key(x), len(recording["frames"]))
    return out


def recording_predict(y, state, *a, **k):
    out = predict(y, state, *a, **k)
    if recording:
        calls = recording["calls"]
        assert y.shape == (1, 1)
        parent = -1
        if state is not None and any(bool(s.any()) for s in state):
            parent = calls["states"][row_key(torch.cat([s[:, 0] for s in state]))]
        calls["states"].setdefault(row_key(torch.cat([s[:, 0] for s in out[1]])), len(calls["pred"]))
        calls["pred"].append((int(y[0, 0]), parent, out[0][0, 0].clone()))
        calls["outputs"].setdefault(row_key(out[0][0, 0]), len(calls["pred"]) - 1)
    return out


def recording_project_encoder(f):
    out = project_encoder(f)
    if recording:
        for x, p in zip(f.reshape(-1, f.shape[-1]), out.reshape(-1, out.shape[-1])):
            recording["calls"]["projected_frames"][row_key(p)] = recording["frames"][row_key(x)]
    return out


def recording_project_prednet(g):
    out = project_prednet(g)
    if recording:
        calls = recording["calls"]
        for x, p in zip(g.reshape(-1, g.shape[-1]), out.reshape(-1, out.shape[-1])):
            calls["projected_steps"][row_key(p)] = calls["outputs"][row_key(x)]
    return out


def recording_joint(f, g):
    out = joint_after_projection(f, g)
    if recording:
        calls = recording["calls"]
        f, g, o = f.reshape(-1, f.shape[-1]), g.reshape(-1, g.shape[-1]), out.reshape(-1, out.shape[-1])
        for r in range(o.shape[0]):
            calls["joint"].append((calls["projected_frames"][row_key(f[r])], calls["projected_steps"][row_key(g[r])], o[r].clone()))
    return out


model._apply_prompt_to_encoded = recording_apply_prompt
model.decoder.predict, model.joint.project_encoder, model.joint.project_prednet, model.joint.joint_after_projection = (
    recording_predict, recording_project_encoder, recording_project_prednet, recording_joint)


def on_layer(m, a, o):
    if recording:
        recording["layers"].append(o[0][0].clone())


def on_attention(m, a, k):
    if recording:
        recording["attn_rows"].append(k["query"][0].clone())


def on_depthwise(m, a):
    if recording:
        recording["conv_rows"].append(a[0][0].T.clone())


def on_subsampling(m, a, o):
    if recording:
        recording["subsampled"].append(o[0][0].clone())


encoder.pre_encode.register_forward_hook(on_subsampling)
for layer in encoder.layers:
    layer.register_forward_hook(on_layer)
    layer.self_attn.register_forward_pre_hook(on_attention, with_kwargs=True)
    layer.conv.depthwise_conv.register_forward_pre_hook(on_depthwise)


def save(out, arrays):
    os.makedirs(out, exist_ok=True)
    for key, value in arrays.items():
        array = value.detach().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)
        np.save(os.path.join(out, f"{key}.npy"), np.ascontiguousarray(array).astype(np.int32 if array.dtype.kind in "iu" else np.float32))


def write_text(path, text):
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)


def stripped(ids):
    """The text of `ids` with its language tags removed, as the decoding writes it with strip_lang_tags true."""
    decoding = model.decoding
    decoding.set_strip_lang_tags(True)
    try:
        return decoding.decode_tokens_to_str_with_strip_punctuation(ids)
    finally:
        decoding.set_strip_lang_tags(False)


def stream(samples, language):
    """Runs perform_streaming() of the example script on `samples` with the model's current attention context and the
    prompt of `language`, recording every stage."""
    model.set_inference_prompt(language)
    model.decoding.set_strip_lang_tags(False)
    buffer = CacheAwareStreamingAudioBuffer(model=model, online_normalization=False, pad_and_drop_preencoded=False)
    buffer.append_audio(samples, stream_id=-1)
    cfg = encoder.streaming_cfg
    cache_last_channel, cache_last_time, cache_last_channel_len = encoder.get_initial_cache_state(batch_size=1)
    lengths = [int(cache_last_channel_len[0])]
    chunks = {k: [] for k in ("start", "new", "cached", "input", "drop", "frames", "tokens", "texts", "h", "c", "label", "output")}
    recording.update(encoded=[], projected=[], frames={}, layers=[], attn_rows=[], conv_rows=[], subsampled=[],
                     calls=dict(pred=[], states={}, outputs={}, projected_frames={}, projected_steps={}, joint=[]))
    previous_hypotheses, pred_out_stream = None, None
    start = 0
    for step, (chunk_audio, chunk_lengths) in enumerate(iter(buffer)):
        drop = 0 if step == 0 else cfg.drop_extra_pre_encoded
        cached = chunk_audio.shape[-1] - (min(buffer.buffer_idx, buffer.buffer.shape[-1]) - start)
        assert int(chunk_lengths[0]) == chunk_audio.shape[-1]
        assert torch.equal(chunk_audio[0, :, cached:], buffer.buffer[0, :, start:start + chunk_audio.shape[-1] - cached])
        layers_before = len(recording["layers"])
        with torch.inference_mode():
            (pred_out_stream, transcribed, cache_last_channel, cache_last_time, cache_last_channel_len,
             previous_hypotheses) = model.conformer_stream_step(
                processed_signal=chunk_audio, processed_signal_length=chunk_lengths,
                cache_last_channel=cache_last_channel, cache_last_time=cache_last_time,
                cache_last_channel_len=cache_last_channel_len, keep_all_outputs=buffer.is_buffer_empty(),
                previous_hypotheses=previous_hypotheses, previous_pred_out=pred_out_stream,
                drop_extra_pre_encoded=drop, return_transcription=True)
        assert len(recording["layers"]) == layers_before + len(encoder.layers)
        frames = recording["encoded"][-1].shape[0]
        assert recording["subsampled"][-1].shape[0] - drop == recording["layers"][-1].shape[0] == frames
        hypothesis = transcribed[0]
        state = hypothesis.dec_state
        h, c = state.predictor_state
        chunks["start"].append(start)
        chunks["new"].append(chunk_audio.shape[-1] - cached)
        chunks["cached"].append(cached)
        chunks["input"].append(chunk_audio[0].T.clone())
        chunks["drop"].append(drop)
        chunks["frames"].append(frames)
        chunks["tokens"].append(len(hypothesis.y_sequence))
        chunks["texts"].append(hypothesis.text)
        chunks["h"].append(h[:, 0].clone() if h.dim() == 3 else h.clone())
        chunks["c"].append(c[:, 0].clone() if c.dim() == 3 else c.clone())
        chunks["label"].append(int(state.label))
        chunks["output"].append(state.predictor_output.reshape(-1).clone())
        lengths.append(int(cache_last_channel_len[0]))
        check_caches(cache_last_channel, cache_last_time, lengths[-1], sum(chunks["frames"]))
        start = buffer.buffer_idx
    n_layers = len(encoder.layers)
    layer_outputs = recording["layers"]
    stages = {
        "chunk_start": chunks["start"], "chunk_new": chunks["new"], "chunk_cached": chunks["cached"],
        "chunk_input": torch.cat(chunks["input"]), "chunk_drop": chunks["drop"], "chunk_frames": chunks["frames"],
        "subsampled": torch.cat([s[d:] for s, d in zip(recording["subsampled"], chunks["drop"])]),
        "layers": torch.stack([torch.cat(layer_outputs[l::n_layers]) for l in range(n_layers)]),
        "encoded": torch.cat(recording["encoded"]),
        "attn_rows": rows("attn_rows"), "conv_rows": rows("conv_rows"), "attn_cache_len": lengths,
    }
    assert torch.equal(stages["layers"][-1], stages["encoded"])
    # Every frame's projected encoder output is told apart by its bytes.
    assert len(recording["frames"]) == stages["encoded"].shape[0]
    calls = recording["calls"]
    ids = [int(i) for i in previous_hypotheses[0].y_sequence.tolist()]
    decoding = {
        "projected": torch.cat(recording["projected"]),
        "pred_labels": [label for label, _, _ in calls["pred"]],
        "pred_parents": [parent for _, parent, _ in calls["pred"]],
        "pred_output": torch.stack([g for _, _, g in calls["pred"]]),
        "joint_frames": [frame for frame, _, _ in calls["joint"]],
        "joint_steps": [step for _, step, _ in calls["joint"]],
        "joint_output": torch.stack([o for _, _, o in calls["joint"]]),
        "ids": ids, "chunk_tokens": chunks["tokens"],
        "state_h": torch.stack(chunks["h"]), "state_c": torch.stack(chunks["c"]),
        "state_label": chunks["label"], "state_output": torch.stack(chunks["output"]),
    }
    recording.clear()
    assert model.decoding.decode_tokens_to_str_with_strip_punctuation(ids) == chunks["texts"][-1]
    return buffer, stages, decoding, chunks["texts"]


def rows(key):
    """The rows of one kind recorded for every chunk, as [layers, frames, d_model]."""
    n_layers = len(encoder.layers)
    return torch.stack([torch.cat(recording[key][l::n_layers]) for l in range(n_layers)])


def last_rows(key, count):
    """The last `count` rows of one kind recorded so far for each layer, zeros before the first, as
    [layers, count, d_model]."""
    n_layers = len(encoder.layers)
    entries = recording[key]
    tails = []
    for l in range(n_layers):
        taken, parts = 0, []
        for chunk in reversed(entries[l::n_layers]):
            if taken >= count:
                break
            parts.insert(0, chunk)
            taken += chunk.shape[0]
        tail = torch.cat(parts) if parts else torch.zeros(0, encoder.d_model)
        tail = torch.cat([torch.zeros(max(0, count - tail.shape[0]), tail.shape[1]), tail])[-count:]
        tails.append(tail)
    return torch.stack(tails)


def check_caches(cache_last_channel, cache_last_time, valid, frames):
    """Asserts that the caches NeMo carries into the next chunk are the last rows recorded so far."""
    size, context = cache_last_channel.shape[2], cache_last_time.shape[3]
    attn_cache = last_rows("attn_rows", size)
    conv_cache = last_rows("conv_rows", context).transpose(1, 2)
    assert torch.equal(cache_last_channel[:, 0], attn_cache), "the attention cache is not the last attention inputs"
    assert torch.equal(cache_last_time[:, 0], conv_cache), "the convolution cache is not the last convolution inputs"
    assert valid == min(frames, size)


def offline(buffer, language):
    """The example script's compare_vs_offline: the whole of the buffer's features through conformer_stream_step()
    without caches, decoded with the prompt of `language`."""
    model.set_inference_prompt(language)
    signal, length = buffer.get_all_audios()
    seen = []
    hook = encoder.register_forward_hook(lambda m, a, o: seen.append(o[0][0, :, :int(o[1][0])].T.clone()))
    try:
        with torch.inference_mode():
            _, transcribed, *_ = model.conformer_stream_step(
                processed_signal=signal, processed_signal_length=length, return_transcription=True)
    finally:
        hook.remove()
    assert len(seen) == 1
    hypothesis = transcribed[0]
    return seen[0], [int(i) for i in hypothesis.y_sequence.tolist()], hypothesis.text


def transcribe_config(language):
    """transcribe()'s settings for `language`, read without Lhotse. Its Lhotse dataset gives each file the prompt of
    its default_prompt_mode "unified", auto or else the language of the file's manifest entry, at random, and the
    entries transcribe() writes have no language, so that half the files fail with "Unknown prompt key: 'None'"; the
    other dataset leaves the prompt to target_lang."""
    return RNNTPromptTranscribeConfig(batch_size=1, num_workers=0, use_lhotse=False, verbose=False, target_lang=language)


def dump(path):
    samples, rate = soundfile.read(path, dtype="float32")
    assert rate == sample_rate and samples.ndim == 1, f"{path} is not mono at {sample_rate} Hz"
    heard = np.concatenate([samples, np.zeros(-len(samples) % frame_samples, dtype=np.float32)])
    name = os.path.splitext(os.path.basename(path))[0]
    root = os.path.join(args.out_dir, args.model, name)
    clip = {"nemo": NEMO, "model": pin, "audio": os.path.basename(path), "languages": languages,
            "samples": int(samples.shape[0]), "heard_samples": int(heard.shape[0]), "seconds": samples.shape[0] / sample_rate,
            "settings": []}
    # transcribe() reads the audio with its silence from a WAVE file of float samples, which holds them exactly.
    heard_path = os.path.join(root, "heard.wav")
    os.makedirs(root, exist_ok=True)
    soundfile.write(heard_path, heard, sample_rate, subtype="FLOAT")
    for right in right_contexts:
        encoder.set_default_att_context_size([left_context, right])
        out = os.path.join(root, f"{(right + 1) * frame_ms}ms")
        cfg = encoder.streaming_cfg
        setting = {
            "att_context_size": [left_context, right], "chunk_ms": (right + 1) * frame_ms,
            "chunk_size": list(cfg.chunk_size), "shift_size": list(cfg.shift_size), "valid_out_len": int(cfg.valid_out_len),
            "pre_encode_cache_size": list(cfg.pre_encode_cache_size), "drop_extra_pre_encoded": int(cfg.drop_extra_pre_encoded),
            "last_channel_cache_size": int(cfg.last_channel_cache_size), "conv_context_size": list(encoder.conv_context_size),
            "languages": {},
        }
        encoder_stages = None
        for language in languages:
            buffer, stages, decoding, texts = stream(heard, language)
            if encoder_stages is None:
                features = buffer.buffer[0].T.clone()
                if right == right_contexts[0]:
                    save(root, {"audio": samples, "features": features})
                save(out, stages)
                encoder_stages = stages
                off_encoded = None
            else:
                for key in ("chunk_input", "encoded", "attn_rows", "conv_rows"):
                    assert torch.equal(stages[key], encoder_stages[key]), f"the encoder's {key} depends on the prompt"
            encoded, off_ids, off_text = offline(buffer, language)
            if off_encoded is None:
                off_encoded = encoded
                save(os.path.join(out, "offline"), {"encoded": encoded})
                common = min(encoded.shape[0], stages["encoded"].shape[0])
                difference = (encoded[:common] - stages["encoded"][:common]).abs()
                unheard = int(features.shape[0] - stages["chunk_start"][-1] - stages["chunk_new"][-1])
                assert unheard == 0, f"the buffer does not hear the last {unheard} feature frames"
                setting.update(frames=int(stages["encoded"].shape[0]), offline_frames=int(encoded.shape[0]),
                               chunks=len(stages["chunk_start"]),
                               offline_max_difference=float(difference.max()),
                               offline_max_relative_difference=float(difference.max() / encoded[:common].abs().max()))
            else:
                assert torch.equal(encoded, off_encoded)
            transcript = model.transcribe([heard_path], override_config=transcribe_config(language))[0]
            # transcribe() ends with the encoder's unfreeze(), which puts the model in training.
            model.eval()
            transcribed = transcript.text if hasattr(transcript, "text") else transcript
            assert transcribed == off_text, f"transcribe() gives {transcribed!r}, the offline step {off_text!r}"
            folder = os.path.join(out, language)
            save(folder, decoding)
            save(os.path.join(folder, "offline"), {"ids": off_ids})
            write_text(os.path.join(folder, "offline", "text.txt"), off_text)
            write_text(os.path.join(folder, "text.txt"), texts[-1])
            with open(os.path.join(folder, "texts.json"), "w", encoding="utf-8") as f:
                json.dump(texts, f, ensure_ascii=False, indent=1)
            ids = decoding["ids"]
            meta = {
                "language": language, "prompt": int(prompts[language]), "text": texts[-1], "text_stripped": stripped(ids),
                "tags": [p for p in model.decoding.decode_ids_to_tokens(ids) if LANGUAGE_TAG.fullmatch(p)],
                "tokens": len(ids), "prediction_steps": len(decoding["pred_labels"]),
                "joint_evaluations": len(decoding["joint_frames"]),
                "offline_text": off_text, "offline_text_stripped": stripped(off_ids), "offline_ids_equal": off_ids == ids,
            }
            json.dump(meta, open(os.path.join(folder, "meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            setting["languages"][language] = meta
            print(json.dumps({"dump": folder, **{k: meta[k] for k in ("text", "offline_text", "tokens")}}, ensure_ascii=False))
        json.dump(setting, open(os.path.join(out, "meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        clip["settings"].append({k: v for k, v in setting.items() if k != "languages"})
    os.remove(heard_path)
    json.dump(clip, open(os.path.join(root, "meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


for path in args.audio:
    dump(path)
