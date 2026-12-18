"""The pinned checkpoints the scripts in this folder read, each file checked against its size and SHA-256, and the commit
of the code pyproject.toml pins: Haru-4B, and the official GGUF files of Haru-122B-A10B-Preview, a folder for each build
of its quantization-aware training with the language model and the MeanFlow head and audio projections trained with it,
beside the codec, configuration and tokenizer the builds share."""

import hashlib
import importlib.metadata
import json
import os

from huggingface_hub import snapshot_download

_installed = json.loads(importlib.metadata.distribution("haru-speech").read_text("direct_url.json"))
CODE = {"repository": _installed["url"], "commit": _installed["vcs_info"]["commit_id"]}
MODEL = {
    "repository": "higurashi-ai/Haru-4B",
    "revision": "8d6e83bcd3701a76fc27a764965665da1df7da78",
    "files": {
        "config.json": (2735, "ff29b2dab25780d33fe1ea8efc3d1364d31e7bef95b0b08514b935305ba2f427"),
        "model.safetensors": (10540113510, "ad2c3534ef6bd88525e22e5da3ac4fb739368406bf3b1c852cbafbade647c0fa"),
        "tokenizer.json": (19989325, "06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523"),
        "tokenizer_config.json": (496, "7df4f800f74978c0ede927b5938f137ec112f872059adf76ddb9918f3281668a"),
        "README.md": (4113, "c39e053e4b08954c1f809a2e77430c6e3878e35eb46a1e514c845de953bd8f93"),
    },
}
MOE = {
    "repository": "higurashi-ai/Haru-122B-A10B-Preview-GGUF",
    "revision": "97aac210069b78574ab89e7be5c2f31525f4274b",
    "files": {
        "config.json": (3386, "0af8c11820138528b1b596f8dbf90f5b4e696f1343270e8869e6718c5ee1cbe0"),
        "tokenizer.json": (12807982, "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"),
        "tokenizer_config.json": (469, "9c8fe47219b006f4e0c48194411bc01c6f5a40fbea32b180e677e9228b33e68f"),
        "README.md": (10057, "4df39d6e380bd5176aee5992f50f0b6a766965ca6125bf7c2036fe83f4466fd6"),
        "codec.safetensors": (1374843134, "18ba7d8e48034f7ffc5ecd91c95f1d1756d17bca4c0593644143ad556a3222f3"),
        "NVFP4/Haru-122B-A10B-Preview-NVFP4-00001-of-00002.gguf":
            (39873797568, "22aa48f4a6f8dd04e0d45b706d009be77900f5173899ffa3a67143929c42f243"),
        "NVFP4/Haru-122B-A10B-Preview-NVFP4-00002-of-00002.gguf":
            (37742151136, "df0ab069cf76a9a11001f9668b658b7716e84daff5a04c3b1f1c958c0f18b571"),
        "NVFP4/Haru-122B-A10B-Preview-NVFP4-audio.safetensors":
            (1083769096, "e1b7ab92cae51169d61e71d05f919a817dacd0eba6db3108a35b9951d2d76c78"),
        "IQ2_S-IQ4_XS/Haru-122B-A10B-Preview-IQ2_S-IQ4_XS-00001-of-00002.gguf":
            (39869307936, "823425ba5af2246a7be1cf9f466d499fb6e57ca86e9f50c60dd9f6ff8c683006"),
        "IQ2_S-IQ4_XS/Haru-122B-A10B-Preview-IQ2_S-IQ4_XS-00002-of-00002.gguf":
            (12232164320, "54958330ca0a138bcefbd4992115f4651fd9b23eff30529c4a811a3677dd539a"),
        "IQ2_S-IQ4_XS/Haru-122B-A10B-Preview-IQ2_S-IQ4_XS-audio.safetensors":
            (1083769096, "4e7e89ea757a36612daa7910dc65fc6286c21f20fd296fe973d70b339a48bbf8"),
    },
}
BUILDS = ("NVFP4", "IQ2_S-IQ4_XS")


def check(path, size, sha256):
    """Fails unless the file at `path` has the pinned size and SHA-256."""
    actual = os.path.getsize(path)
    if actual != size:
        raise SystemExit(f"{path} has {actual} bytes, not the pinned {size}")
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            digest.update(block)
    if digest.hexdigest() != sha256:
        raise SystemExit(f"{path} has the SHA-256 {digest.hexdigest()}, not the pinned {sha256}")


def snapshot(model=MODEL, folder=None, build=None):
    """The local folder of a pinned checkpoint, downloaded and checked on first use, or `folder` if given, which must
    hold its files; of Haru-122B-A10B-Preview, the shared files and those of `build` alone. A folder already checked
    holds a file that says so, since hashing tens of GB takes a while."""
    files = {name: pin for name, pin in model["files"].items() if "/" not in name or name.startswith(f"{build}/")}
    if folder is None:
        folder = snapshot_download(model["repository"], revision=model["revision"], allow_patterns=list(files))
    stamp = os.path.join(folder, f".pins-checked-{build}" if build else ".pins-checked")
    if not os.path.exists(stamp):
        for name, (size, sha256) in files.items():
            check(os.path.join(folder, name), size, sha256)
        with open(stamp, "w") as f:
            f.write(model["revision"] + "\n")
    return folder


if __name__ == "__main__":
    print(snapshot())
