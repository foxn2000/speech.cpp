"""The pinned weights every script in this folder runs, and the commit of the code pyproject.toml pins. The official
code of v5 reads no checkpoint of v4, so v5 has this folder of its own beside reference/irodori-tts/."""

import importlib.metadata
import json
import os
import re

from huggingface_hub import snapshot_download

_installed = json.loads(importlib.metadata.distribution("irodori-tts").read_text("direct_url.json"))
CODE = {"repository": _installed["url"], "commit": _installed["vcs_info"]["commit_id"]}
MODELS = {
    "small": {"repository": "Aratako/Irodori-TTS-v5-Small", "revision": "c3d7e80b0a139367c55c366b1b66106fed10ba06"},
    "small-mf": {"repository": "Aratako/Irodori-TTS-v5-Small-MF", "revision": "add78d8687cf8b99808ca79adf2212e1c3ee2aa6"},
    "small-pdd4": {"repository": "dena-ai/Irodori-TTS-v5-Small-PDD-4step", "revision": "a18e2a2f21398e3b870af86110804d551a6d216c"},
    "small-pdd2": {"repository": "dena-ai/Irodori-TTS-v5-Small-PDD-2step", "revision": "13233a00063cfd5fd7b8252fcc9a489771fba70e"},
}
CODEC = {"repository": "Aratako/Semantic-DACVAE-Japanese-32dim", "revision": "47376ee24834d7a05a48ebabfe3cde29b3c5e214"}
# DeNA's decoders distilled from the codec's, and the ones of them the files hold: those at the codec's 48 kHz.
DECODERS = {"repository": "dena-ai/Semantic-DACVAE-Japanese-32dim-Distilled-Decoder", "revision": "6f0939ff6f9b87319d0d813390e1b08f8cdf64b1"}
DECODER_NAMES = ["w768-48k", "w384-48k"]


def snapshot(pin, patterns=None):
    """The local folder of a pinned Hugging Face repository, downloaded on first use: the files that match patterns, or
    all of them."""
    return snapshot_download(pin["repository"], revision=pin["revision"], allow_patterns=patterns)


def model_files(name):
    """The folder of a pinned model with its weights, tokenizer and card, without its sample audio."""
    return snapshot(MODELS[name], ["model.safetensors", "tokenizer/*", "README.md"])


def card_code(name):
    """For a PDD model, runs the code of its pinned model card up to its download of the checkpoint, which replaces the
    runtime's DiT with one of a velocity head per step and its sampler with sample_pdd(), before the runtime loads a
    model, and returns the names it defines; for another model, None."""
    if not name.startswith("small-pdd"):
        return None
    readme = open(os.path.join(model_files(name), "README.md"), encoding="utf-8").read()
    code = re.search(r"```python\n(import math\n.*?)\ncheckpoint = download_hf_checkpoint", readme, re.S).group(1)
    names = {}
    exec(compile(code, name + "'s model card", "exec"), names)
    return names


def distilled_decoders():
    """DeNA's distilled decoders of DECODER_NAMES, by name: each the DistilledDecoder of the pinned card's code, run as
    it is, with its folder's configuration and weights, in float32 on the CPU."""
    folder = snapshot(DECODERS, ["README.md"] + [name + "/*" for name in DECODER_NAMES])
    readme = open(os.path.join(folder, "README.md"), encoding="utf-8").read()
    code = re.search(r"```python\n(import json\n.*?)\n# The encoder is that of the original codec", readme, re.S).group(1)
    names = {}
    exec(compile(code, "the distilled decoders' model card", "exec"), names)
    decoders = {}
    for name in DECODER_NAMES:
        decoder, config = names["DistilledDecoder"].from_pretrained(os.path.join(folder, name))
        assert config["sample_rate"] == 48000
        decoders[name] = decoder
    return decoders
