"""Runs a Haru-4B conversation of dump.py through Haru-122B-A10B-Preview's official modules on the CPU in float32, a
layer of the language model at a time, and saves the tensors the C++ port's text and head checks take.

usage: uv run python dump_moe.py OUT --model FILE --conversation DIR [--folder GGUF_DIR]

Haru-122B-A10B-Preview's weights take 488 GB in float32, more than any machine runs its official conversation in, so
this dump takes the conversation's streams from a dump of dump.py (DIR): the prompt's tokens, latents and masks, and at
each step the token and latent the model drew and the user's latent. Each step's row is what the official session
embeds for it, whatever Haru-122B-A10B-Preview would have drawn. Its rows are embedded by the official HaruModel, and
each layer of the language model, an official Qwen3_5MoeDecoderLayer with haru's BiasedTopKRouter, is built from FILE,
a file convert.py wrote for one build, its tensors dequantized to float32 by gguf-py; the experts' scales of an NVFP4
file multiply their weights, as they multiply the official products. A layer runs the prompt at once and then each
step's row alone with the official cache, as the official session runs them, and is freed before the next is built,
so that about 25 GB of memory suffice. The output layer, the final norm and the MeanFlow head then give each frame's
logits and latent from the dump's noise. The norms, the embeddings and the output layer come from FILE too, the
MeanFlow head, the projections and the codec from the build's pinned official files.

It writes OUT/*.npy and meta.json, the names and shapes of dump.py's:

  prompt_tokens        the prompt's tokens, [rows]
  embeddings           the language model's input rows: the prompt's, then each step's, [rows + N - 1, 3072]
  lm_layers            the residual stream after each layer, [48, rows + N - 1, 3072]
  lm_mixer             the gated attention's or the Gated DeltaNet's output of each layer, [48, rows + N - 1, 3072]
  lm_hidden            the final norm's output, [rows + N - 1, 3072]
  delta_state          each Gated DeltaNet layer's recurrent state after the prompt, [36, 64, 128, 128]
  conv_state           each Gated DeltaNet layer's convolution state after the prompt, [36, 12288, 4]
  logits               the text logits of each frame's hidden state, from the prompt's last row and each step, [N, vocab]
  silent_logits        the float32 logits of PAD and EOP, [N, 2]
  head_noise           the head's noise, the conversation's, [N, 64]
  head_cond            the head's condition after its SiLU, [N, 3072]
  head_layers          the head's stream after each of its 4 layers, [N, 4, 3072]
  head_latents         the head's normalized latents, [N, 64]
  latents              the latents the head gives, unnormalized as the codec takes them, [N, 64]
"""

import argparse
import dataclasses
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from gguf import GGMLQuantizationType, GGUFReader
from gguf.quants import dequantize
from safetensors import safe_open
from transformers import DynamicCache
from transformers.initialization import no_init_weights
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeDecoderLayer, Qwen3_5MoeTextRotaryEmbedding

from haru.config import HaruConfig
from haru.models.haru import HaruModel, lm_config
from haru.models.router import BiasedTopKRouter

import pins

parser = argparse.ArgumentParser()
parser.add_argument("out")
parser.add_argument("--model", required=True, help="a file of Haru-122B-A10B-Preview that convert.py wrote")
parser.add_argument("--conversation", required=True, help="a dump of dump.py, whose conversation this one runs")
parser.add_argument("--folder", help="a folder that holds the pinned files of Haru-122B-A10B-Preview-GGUF")
args = parser.parse_args()
os.makedirs(args.out, exist_ok=True)
torch.set_grad_enabled(False)

reader = GGUFReader(args.model)
gguf = {t.name: t for t in reader.tensors}
build = {int(GGMLQuantizationType.NVFP4): "NVFP4", int(GGMLQuantizationType.IQ2_S): "IQ2_S-IQ4_XS"}[
    int(gguf["blk.0.ffn_gate_exps"].tensor_type)]
folder = pins.snapshot(pins.MOE, args.folder, build)
config = HaruConfig.from_file(os.path.join(folder, "config.json"))
text = lm_config(config.lm)
# Eager attention takes the additive causal mask built below for the prompt; a step's row attends to every row before it.
text._attn_implementation = "eager"
H, layers = text.hidden_size, text.num_hidden_layers


def weight(name):
    """A tensor of FILE as float32 torch, in numpy's order of its shape, dequantized a few thousand rows at a time, since
    gguf-py's dequantization holds several times a tensor's values in its intermediates."""
    tensor = gguf[name]
    shape = tuple(int(n) for n in reversed(tensor.shape))
    data = np.asarray(tensor.data)
    data = data.reshape(-1, data.shape[-1])
    out = np.empty(shape, dtype=np.float32)
    flat = out.reshape(-1, shape[-1])
    for start in range(0, flat.shape[0], 4096):
        flat[start:start + 4096] = dequantize(data[start:start + 4096], GGMLQuantizationType(tensor.tensor_type))
    return torch.from_numpy(out)


def zero_centred(name):
    """The weight w of a zero-centred norm, which FILE holds as 1 + w."""
    return weight(name) - 1.0


# The official model around the language model's layers, as haru_llama builds it: the embedding, the output layer, the
# final norm, the audio projections, the MeanFlow head and the codec.
with no_init_weights():
    model = HaruModel(dataclasses.replace(config, lm={**config.lm, "num_hidden_layers": 0, "layer_types": []}))
state = {}
for path in (os.path.join(folder, build, f"Haru-122B-A10B-Preview-{build}-audio.safetensors"), os.path.join(folder, "codec.safetensors")):
    with safe_open(path, "pt") as f:
        state.update({name: f.get_tensor(name).to(torch.float32) for name in f.keys()})
state["lm.embed_tokens.weight"] = weight("token_embd")
state["lm_head.weight"] = weight("output")
state["lm.norm.weight"] = zero_centred("output_norm")
model.load_state_dict(state, strict=True, assign=True)
del state
model = model.float().eval()

conversation = {name: np.load(os.path.join(args.conversation, name + ".npy"))
                for name in ("prompt_tokens", "prompt_model", "prompt_user", "prompt_model_mask", "prompt_user_mask",
                             "tokens", "latents", "user_latents", "head_noise")}
with open(os.path.join(args.conversation, "meta.json"), encoding="utf-8") as f:
    conversation_meta = json.load(f)
t = lambda name, dtype=torch.float32: torch.from_numpy(conversation[name]).to(dtype)
prompt = model.embed(t("prompt_tokens", torch.long)[None], t("prompt_model")[None], t("prompt_user")[None],
                     t("prompt_model_mask", torch.long)[None], t("prompt_user_mask", torch.long)[None])[0]
steps = len(conversation["user_latents"])
# The official session embeds at each step the token and latent it drew at the frame before and the user's latent.
step_rows = torch.cat([model.embed(t("tokens", torch.long)[i:i + 1][None], t("latents")[i:i + 1][None], t("user_latents")[i:i + 1][None])[0]
                       for i in range(steps)])
x = torch.cat([prompt, step_rows])[None]
rows, total = prompt.shape[0], x.shape[1]
embeddings = x[0].clone()
model.lm.embed_tokens = None

# The rotary embedding of the text positions, the same in each of the three sections of the interleaved rotation.
positions = torch.arange(total)[None]
rotary = Qwen3_5MoeTextRotaryEmbedding(text)
cos, sin = rotary(x, positions[None].expand(3, 1, -1))
causal = torch.full((rows, rows), torch.finfo(torch.float32).min).triu(1)[None, None]
cache = DynamicCache(config=text)


def build_layer(i):
    """Layer i, an official decoder layer whose router is haru's, with FILE's weights."""
    with no_init_weights():
        layer = Qwen3_5MoeDecoderLayer(text, i)
        layer.mlp.gate = BiasedTopKRouter(text)
    p = f"blk.{i}."
    sd = {"input_layernorm.weight": zero_centred(p + "attn_norm"),
          "post_attention_layernorm.weight": zero_centred(p + "post_attn_norm")}
    if text.layer_types[i] == "full_attention":
        heads, hd = text.num_attention_heads, text.head_dim
        # The official query projection's rows give each head its query and then its output gate.
        q, gate = weight(p + "attn_q").reshape(heads, hd, H), weight(p + "attn_gate").reshape(heads, hd, H)
        sd.update({"self_attn.q_proj.weight": torch.stack([q, gate], 1).reshape(2 * heads * hd, H),
                   "self_attn.k_proj.weight": weight(p + "attn_k"), "self_attn.v_proj.weight": weight(p + "attn_v"),
                   "self_attn.o_proj.weight": weight(p + "attn_output"),
                   "self_attn.q_norm.weight": zero_centred(p + "attn_q_norm"),
                   "self_attn.k_norm.weight": zero_centred(p + "attn_k_norm")})
    else:
        sd.update({"linear_attn.in_proj_qkv.weight": weight(p + "ssm_in_qkv"), "linear_attn.in_proj_z.weight": weight(p + "ssm_in_z"),
                   "linear_attn.in_proj_b.weight": weight(p + "ssm_in_b"), "linear_attn.in_proj_a.weight": weight(p + "ssm_in_a"),
                   "linear_attn.conv1d.weight": weight(p + "ssm_conv1d")[:, None, :], "linear_attn.dt_bias": weight(p + "ssm_dt_bias"),
                   "linear_attn.A_log": weight(p + "ssm_a_log"), "linear_attn.norm.weight": weight(p + "ssm_norm"),
                   "linear_attn.out_proj.weight": weight(p + "ssm_out")})

    def experts(part):
        values = weight(p + part)
        if p + part + "_scale" in gguf:
            values.mul_(weight(p + part + "_scale")[:, None, None])
        return values

    # The official experts hold each one's gate and up projections in one matrix, the gate's rows first.
    gate_up = experts("ffn_gate_exps")
    gate_up = torch.cat([gate_up, experts("ffn_up_exps")], 1)
    sd.update({"mlp.gate.weight": weight(p + "ffn_gate_inp"), "mlp.gate.expert_bias": weight(p + "ffn_exp_probs_b"),
               "mlp.experts.gate_up_proj": gate_up, "mlp.experts.down_proj": experts("ffn_down_exps"),
               "mlp.shared_expert.gate_proj.weight": weight(p + "ffn_gate_shexp"),
               "mlp.shared_expert.up_proj.weight": weight(p + "ffn_up_shexp"),
               "mlp.shared_expert.down_proj.weight": weight(p + "ffn_down_shexp"),
               "mlp.shared_expert_gate.weight": weight(p + "ffn_gate_inp_shexp")})
    layer.load_state_dict(sd, strict=True, assign=True)
    return layer.float().eval()


lm_layers, lm_mixer, delta_state, conv_state = [], [], [], []
started = time.time()
for i in range(layers):
    layer = build_layer(i)
    mixer = layer.self_attn if text.layer_types[i] == "full_attention" else layer.linear_attn
    mixed = []
    hook = mixer.register_forward_hook(lambda m, inputs, output: mixed.append((output[0] if isinstance(output, tuple) else output)[0].clone()))
    full = text.layer_types[i] == "full_attention"
    outs = [layer(x[:, :rows], position_embeddings=(cos[:, :rows], sin[:, :rows]), attention_mask=causal if full else None,
                  position_ids=positions[:, :rows], past_key_values=cache, use_cache=True)]
    if not full:
        delta_state.append(cache.layers[i].recurrent_states[0][0].clone().numpy())
        conv_state.append(cache.layers[i].conv_states[0][0].clone().numpy())
    for r in range(rows, total):
        outs.append(layer(x[:, r:r + 1], position_embeddings=(cos[:, r:r + 1], sin[:, r:r + 1]), attention_mask=None,
                          position_ids=positions[:, r:r + 1], past_key_values=cache, use_cache=True))
    hook.remove()
    x = torch.cat(outs, 1)
    lm_layers.append(x[0].numpy().copy())
    lm_mixer.append(torch.cat(mixed).numpy().copy())
    del layer, mixer
    print(f"layer {i:2d} ({text.layer_types[i]}): {time.time() - started:.0f} s", flush=True)

hidden = model.lm.norm(x)[0]
# Each frame's hidden state: the prompt's last row, then each step's.
frames = hidden[rows - 1:]
silent = torch.tensor([config.pad_token_id, config.eop_token_id])
logits = model.logits(frames)
silent_logits = model.logits_fp32(frames, silent)
guidance = float(conversation_meta["guidance_scale"])
head = model.head
noise = t("head_noise")
layer_outputs = []
for block in head.layers:
    block.register_forward_hook(lambda m, inputs, output: layer_outputs.append(output[0].clone()))
head_cond, head_layers, head_latents = [], [], []
for n in range(frames.shape[0]):
    del layer_outputs[:]
    h, z = frames[n:n + 1], noise[n:n + 1]
    result = head.sample(h, z, guidance)
    g = torch.full((1,), guidance)
    one = lambda v: torch.full((1,), v, dtype=z.dtype)
    c = head.cond_proj(h) + head.t_embed(one(0.0)) + head.dt_embed(one(head.config.interval_embed))
    c = F.silu(c + head.h_embed(one(1.0)) + head.omega_embed(1.0 - 1.0 / g))
    head_cond.append(c[0])
    head_layers.append(torch.stack(layer_outputs))
    head_latents.append(result[0])
head_latents = torch.stack(head_latents)

saved = {
    "prompt_tokens": conversation["prompt_tokens"],
    "embeddings": embeddings.numpy(),
    "lm_layers": np.stack(lm_layers),
    "lm_mixer": np.stack(lm_mixer),
    "lm_hidden": hidden.numpy(),
    "delta_state": np.stack(delta_state),
    "conv_state": np.stack(conv_state),
    "logits": logits.numpy(),
    "silent_logits": silent_logits.numpy(),
    "head_noise": conversation["head_noise"],
    "head_cond": torch.stack(head_cond).numpy(),
    "head_layers": torch.stack(head_layers).numpy(),
    "head_latents": head_latents.numpy(),
    "latents": model.unscale_latents(head_latents).numpy(),
}
for name, value in saved.items():
    np.save(os.path.join(args.out, name + ".npy"), np.ascontiguousarray(value))
meta = {
    "model": {"repository": pins.MOE["repository"], "revision": pins.MOE["revision"], "build": build},
    "file": os.path.basename(args.model),
    "code": pins.CODE,
    "torch": torch.__version__,
    "conversation": {"dump": os.path.basename(os.path.normpath(args.conversation)), "model": conversation_meta["model"]},
    "card": conversation_meta["card"],
    "guidance_scale": guidance,
    "prompt_rows": rows,
    "frames": int(frames.shape[0]),
    "shapes": {name: list(value.shape) for name, value in saved.items()},
}
with open(os.path.join(args.out, "meta.json"), "w", encoding="utf-8") as f:
    json.dump(meta, f, ensure_ascii=False, indent=1)
print(f"{args.out}: {rows} prompt rows, {steps} steps, {time.time() - started:.0f} s")
