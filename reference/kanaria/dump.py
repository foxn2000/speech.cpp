"""Runs Kanaria v1.0's FP32 ONNX models through ONNX Runtime on the CPU as the model card's recognize.py runs them, on
the audio with the silence Parakeet's Parapper adds around an utterance (pins.with_edges()), and saves the tensors the
C++ port is checked against.

usage: uv run python dump.py <out dir> <audio.wav>...

Each WAVE file, mono at 16 kHz and short enough that the example takes it with its silence, at most 59.36 s, goes to
<out dir>/Kanaria-v1.0/<file name without .wav>/, the model's general.name.
The example hears the audio with its silence from a WAVE file of float32 samples, which it reads exactly. The features
are the example's audio_features(), and the encoder's stages its graph's own values, which the dump adds
to the graph's outputs; the encoder's output of that graph is asserted to be within rounding of the unmodified graph's,
which encoded.npy holds. The greedy
decoding is the example's recognize() on the encoder's output, with every evaluation of the decoder and the joiner
recorded:

  audio            the samples as read, [N]
  heard            the samples with the silence around them, as the example hears them, [N + 2 * 5120]
  features         the Kaldi filterbank features, [frames, 80]
  convs            the frontend's convolutions with their SiLU, [channels, T50, mel bins]
  convnext         the frontend's ConvNeXt block's output, [channels, T50, mel bins]
  frontend         the frontend's output after its norm, at 50 Hz, [T50, 192]
  stack<s>         the output of stack s after its norm, at its own rate, [Ts, width of s]
  stream<s>        the full-rate stream after stack s is combined into it, [T50, width of s]
  layers<s>        the stream inside stack s after each of its layers, before the stack's norm, [layers, Ts, width]
  downsampled      the stacks' output joined to full width and downsampled to 25 Hz, [T25, 768]
  lm_input         the language model branch's input, pooled to 12.5 Hz and projected, [T12, 384]
  lm_layers        the branch's stream after its embedding norm and after each of its layers, the last after the
                   branch's final norm, [layers + 1, T12, 384]
  lm_output        the branch's output after its final norm and projection, [T12, 768]
  encoded          the encoder's output, [T25, 512]
  decoder_contexts the two tokens of each evaluation of the decoder, -1 for none, [n, 2]
  decoder_output   the decoder's output for each, [n, 512]
  joint_frames     the encoder frame of each evaluation of the joiner, [k]
  joint_steps      the index in decoder_contexts of the decoder output it used, [k]
  joint_output     the joiner's logits, [k, vocabulary]
  ids              the token ids the decoding emitted, [m]
  frames           the encoder frame each was emitted on, [m]

text.txt holds the example's text in UTF-8 without a newline, and meta.json the lengths and the text.

beam/ holds the modified beam search of Parakeet's Parapper on the encoder's output, as its Accurate mode runs it, the
beam of the file's kanaria.decoder.beam_size: beam/main.rs runs Parapper's search, at the commit beam/Cargo.toml pins,
over the official decoder and joiner through this environment's ONNX Runtime. It holds ids.npy and frames.npy of the
best hypothesis, text.txt, and meta.json with every hypothesis of the final beam and its score.
"""

import argparse
import glob
import json
import os
import pathlib
import subprocess
import tempfile

import numpy as np
import onnx
import onnxruntime as ort
import soundfile

import pins

parser = argparse.ArgumentParser()
parser.add_argument("out_dir")
parser.add_argument("audio", nargs="+")
args = parser.parse_args()

example = pins.example()
model_dir = os.path.dirname(pins.path("encoder"))
for name in ("decoder", "joiner", "tokens"):
    assert os.path.dirname(pins.path(name)) == model_dir
graph = onnx.load(pins.path("encoder"))
nodes = graph.graph.node


def norm_output(gamma, index):
    """The output `index` of the one LayerNormalization or SkipLayerNormalization whose scale is `gamma`."""
    found = [n for n in nodes if n.op_type in ("LayerNormalization", "SkipLayerNormalization") and n.input[2 if n.op_type == "SkipLayerNormalization" else 1] == gamma]
    assert len(found) == 1, gamma
    return found[0].output[index]


def consumer_output(input_name, op_type):
    """The output of the one node of `op_type` that reads `input_name`."""
    found = [n for n in nodes if n.op_type == op_type and input_name in n.input]
    assert len(found) == 1, (input_name, op_type)
    return found[0].output[0]


def producer(output_name):
    found = [n for n in nodes if output_name in n.output]
    assert len(found) == 1, output_name
    return found[0]


# The stacks' layers and widths, from the names of their norms.
initializers = {i.name: list(i.dims) for i in graph.graph.initializer}
stacks = []
while f"encoder.stacks.{len(stacks)}.norm.weight" in initializers:
    s = len(stacks)
    layers = 0
    while f"encoder.stacks.{s}.layers.{layers}.norm_attn.weight" in initializers:
        layers += 1
    stacks.append(layers)
lm_layers = 0
while f"lm_branch.model.layers.{lm_layers}.mlp_norm.weight" in initializers:
    lm_layers += 1

# The values each stage is, by the norms and projections around it. A SkipLayerNormalization's fourth output is the sum
# of its input and skip, the stream after the layer whose output it adds.
# The ConvNeXt block's depthwise convolution reads the masked output of the convolutions, and its residual adds the
# second pointwise convolution to them.
depthwise = [n for n in nodes if n.op_type == "Conv" and n.input[1] == "encoder.frontend.convnext_depthwise.weight"][0]
pointwise = [n for n in nodes if n.op_type == "Conv" and n.input[1] == "encoder.frontend.convnext_pointwise2.weight"][0]
stages = {"convs": [depthwise.input[0]], "convnext": [consumer_output(pointwise.output[0], "Add")],
          "frontend": [norm_output("encoder.frontend.norm.weight", 0)]}
for s, layers in enumerate(stacks):
    stages[f"stack{s}"] = [norm_output(f"encoder.stacks.{s}.norm.weight", 0)]
    after = [f"encoder.stacks.{s}.layers.{l + 1}.norm_ffn_pre.weight" for l in range(layers - 1)] + [f"encoder.stacks.{s}.norm.weight"]
    stages[f"layers{s}"] = [norm_output(gamma, 3) for gamma in after]
    if s > 0:
        # The stream after stack s: what adds the stack's output, weighted by its out_combiner, to the stream before it.
        weighted = [n for n in nodes if n.op_type == "Mul" and f"encoder.stacks.{s}.out_combiner" in n.input]
        assert len(weighted) == 1
        stages[f"stream{s}"] = [consumer_output(weighted[0].output[0], "Add")]
stages["lm_input"] = [producer(norm_output("lm_branch.model.embeddings.norm.weight", 0)).input[0]]
stages["lm_layers"] = [norm_output("lm_branch.model.embeddings.norm.weight", 0)]
for l in range(lm_layers):
    # Each layer ends adding its feed-forward output to the stream that its mlp_norm read; the last is taken after the
    # final norm.
    stream_in = producer(norm_output(f"lm_branch.model.layers.{l}.mlp_norm.weight", 0)).input[0]
    stages["lm_layers"].append(consumer_output(stream_in, "Add") if l + 1 < lm_layers else norm_output("lm_branch.model.final_norm.weight", 0))
output_proj = [n for n in nodes if n.op_type == "Add" and "lm_branch.output_proj.bias" in n.input]
stages["lm_output"] = [output_proj[0].output[0]]
# The encoder's projection reads the downsampled stacks' output plus the branch's output repeated to their rate.
projection = producer([n for n in nodes if n.op_type == "Add" and "encoder.encoder_proj.bias" in n.input][0].input[0])
joined = producer(projection.input[0])
assert projection.op_type == "MatMul" and joined.op_type == "Add"
stages["downsampled"] = [joined.input[0]]

exposed = [v for values in stages.values() for v in values]
for v in exposed:
    graph.graph.output.append(onnx.helper.make_tensor_value_info(v, onnx.TensorProto.FLOAT, None))
options = ort.SessionOptions()
options.intra_op_num_threads = 4
staged = ort.InferenceSession(graph.SerializeToString(), options, providers=["CPUExecutionProvider"])
encoder = example.session(pins.path("encoder"), threads=4)
decoder = example.session(pins.path("decoder"), threads=1)
joiner = example.session(pins.path("joiner"), threads=1)
tokens = {int(index): token for token, index in (line.rsplit(" ", 1) for line in open(pins.path("tokens"), encoding="utf-8").read().splitlines())}


def decode(frames, length):
    """The example's greedy decoding of the encoder's output, each evaluation recorded."""
    contexts, outputs, joint = [], [], []
    context = np.array([[-1, 0]], dtype=np.int64)

    def run_decoder():
        contexts.append(context[0].copy())
        outputs.append(decoder.run(["decoder_out"], {"y": context})[0][0])
        return outputs[-1][None]

    decoder_out = run_decoder()
    ids, emitted = [], []
    for index in range(length):
        logits = joiner.run(["logit"], {"encoder_out": frames[0, index : index + 1], "decoder_out": decoder_out})[0]
        joint.append((index, len(outputs) - 1, logits[0]))
        token = int(logits.argmax())
        if token != 0:
            ids.append(token)
            emitted.append(index)
            context[0] = [context[0, 1], token]
            decoder_out = run_decoder()
    return contexts, outputs, joint, ids, emitted


# The beam that Parapper's Accurate mode searches with (KANARIA.beam_size).
BEAM = 4
beam_tool = os.path.join(os.path.dirname(os.path.abspath(__file__)), "beam")
subprocess.run(["cargo", "build", "--release", "--quiet"], cwd=beam_tool, check=True)
onnxruntime_library = glob.glob(os.path.join(os.path.dirname(ort.__file__), "capi", "libonnxruntime*.dylib")) + glob.glob(
    os.path.join(os.path.dirname(ort.__file__), "capi", "libonnxruntime.so*")) + glob.glob(os.path.join(os.path.dirname(ort.__file__), "capi", "onnxruntime.dll"))
assert onnxruntime_library, "this environment's onnxruntime holds no shared library"


def text_of(ids):
    return "".join(tokens[i] for i in ids).replace("▁", " ").strip()


def beam_search(encoded):
    """Parapper's modified beam search on `encoded` [frames, 512], its hypotheses best first."""
    with tempfile.TemporaryDirectory() as tmp:
        raw = os.path.join(tmp, "encoded.f32")
        np.ascontiguousarray(encoded, dtype="<f4").tofile(raw)
        found = subprocess.run([os.path.join(beam_tool, "target", "release", "kanaria-beam"), onnxruntime_library[0], pins.path("decoder"),
                                pins.path("joiner"), raw, str(encoded.shape[0]), str(BEAM)], check=True, capture_output=True, text=True)
    return json.loads(found.stdout)


heard_dir = tempfile.TemporaryDirectory()
for path in args.audio:
    samples, rate = soundfile.read(path, dtype="float32")
    assert rate == 16000 and samples.ndim == 1, f"{path} is not mono at 16 kHz"
    name = os.path.splitext(os.path.basename(path))[0]
    out = os.path.join(args.out_dir, "Kanaria-v1.0", name)
    os.makedirs(out, exist_ok=True)
    heard = pins.with_edges(samples, rate)
    heard_path = os.path.join(heard_dir.name, "heard.wav")
    soundfile.write(heard_path, heard, rate, subtype="FLOAT")
    features = example.audio_features(heard_path)
    feeds = {"x": features[None], "x_lens": np.array([len(features)], dtype=np.int64)}
    values = staged.run(["encoder_out", "encoder_out_lens"] + exposed, feeds)
    official, official_lens = encoder.run(["encoder_out", "encoder_out_lens"], feeds)
    # The graph with more outputs fuses fewer of its nodes, which rounds otherwise: 137 dB from the official graph's
    # output on the first dump (ONNX Runtime 1.24.4, Apple M5, 2026-12-11). The stages are its values, the encoder's
    # output the official graph's.
    staged_snr = 10 * np.log10((official.astype(np.float64) ** 2).sum() / max(((values[0] - official).astype(np.float64) ** 2).sum(), 1e-300))
    assert staged_snr > 120 and np.array_equal(values[1], official_lens), f"exposing the stages moves the encoder's output to {staged_snr:.1f} dB"
    by_name = dict(zip(exposed, values[2:]))
    length = int(official_lens[0])
    saved = {"audio": samples, "heard": heard, "features": features, "encoded": official[0, :length]}
    for stage, names in stages.items():
        arrays = [by_name[v][0] for v in names]
        saved[stage] = arrays[0] if len(arrays) == 1 else np.stack(arrays)
    contexts, outputs, joint, ids, emitted = decode(official, length)
    text = text_of(ids)
    assert text == example.recognize(pathlib.Path(heard_path), pathlib.Path(model_dir), "fp32"), f"the recorded decoding of {path} is not the example's"
    saved.update(
        decoder_contexts=np.array(contexts, dtype=np.int32),
        decoder_output=np.array(outputs, dtype=np.float32),
        joint_frames=np.array([f for f, _, _ in joint], dtype=np.int32),
        joint_steps=np.array([s for _, s, _ in joint], dtype=np.int32),
        joint_output=np.array([o for _, _, o in joint], dtype=np.float32),
        ids=np.array(ids, dtype=np.int32),
        frames=np.array(emitted, dtype=np.int32),
    )
    for key, value in saved.items():
        array = np.asarray(value)
        np.save(os.path.join(out, f"{key}.npy"), np.ascontiguousarray(array).astype(np.int32 if array.dtype.kind in "iu" else np.float32))
    with open(os.path.join(out, "text.txt"), "w", encoding="utf-8", newline="") as f:
        f.write(text)
    meta = {"repository": pins.REPOSITORY, "revision": pins.REVISION, "onnxruntime": ort.__version__, "audio": os.path.basename(path),
            "seconds": samples.shape[0] / rate, "edge_silence_ms": pins.EDGE_SILENCE_MS,
            "edge_fade_ms": pins.EDGE_FADE_MS, "feature_frames": int(features.shape[0]), "encoded_frames": length,
            "stack_frames": [int(saved[f"stack{s}"].shape[0]) for s in range(len(stacks))], "lm_frames": int(saved["lm_input"].shape[0]),
            "staged_snr_db": float(staged_snr), "tokens": len(ids), "text": text}
    json.dump(meta, open(os.path.join(out, "meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    searched = beam_search(saved["encoded"])
    best = searched["hypotheses"][0]
    beam_out = os.path.join(out, "beam")
    os.makedirs(beam_out, exist_ok=True)
    np.save(os.path.join(beam_out, "ids.npy"), np.array(best["ids"], dtype=np.int32))
    np.save(os.path.join(beam_out, "frames.npy"), np.array(best["frames"], dtype=np.int32))
    with open(os.path.join(beam_out, "text.txt"), "w", encoding="utf-8", newline="") as f:
        f.write(text_of(best["ids"]))
    json.dump({"parapper": "88f91f47b455d60bb4bba8e6362e25aaa4324c65", "beam": BEAM, "text": text_of(best["ids"]), **searched},
              open(os.path.join(beam_out, "meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    meta["beam_text"] = text_of(best["ids"])
    print(json.dumps({k: meta[k] for k in ("audio", "seconds", "encoded_frames", "stack_frames", "lm_frames", "tokens", "text", "beam_text")}, ensure_ascii=False))
