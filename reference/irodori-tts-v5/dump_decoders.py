"""Runs DeNA's distilled decoders, as the pinned model card's code defines them, on the latent each given dump of dump.py
decodes, on the CPU in float32, and saves their stages beside it for irodori-codec-check.

usage: uv run python dump_decoders.py <dump dir>...

Writes <dump dir>/decoder-<name>/ for each decoder of pins.DECODER_NAMES:
  codec_in, codec_conv_in, codec_block{0..3}
                 the decoder's stages on the dump's decode_latent, named as dump.py names the codec's own: its
                 projection of the latent, its first convolution and each upsampling block
  wav            the decoded audio
  meta.json      the decoders' pin and the decoder's name
"""

import json
import os
import sys

import numpy as np
import torch

from pins import DECODERS, distilled_decoders

torch.set_grad_enabled(False)
decoders = distilled_decoders()
for dump in sys.argv[1:]:
    z = torch.from_numpy(np.load(os.path.join(dump, "decode_latent.npy"))).float().T[None]
    for name, decoder in decoders.items():
        out = os.path.join(dump, "decoder-" + name)
        os.makedirs(out, exist_ok=True)
        h = decoder.projection(z)
        np.save(os.path.join(out, "codec_in.npy"), h[0].numpy())
        h = decoder.intro(h)
        np.save(os.path.join(out, "codec_conv_in.npy"), h[0].numpy())
        for i, block in enumerate(decoder.blocks):
            h = block(h)
            np.save(os.path.join(out, f"codec_block{i}.npy"), h[0].numpy())
        audio = decoder.post(h)
        assert torch.equal(audio, decoder(z))
        np.save(os.path.join(out, "wav.npy"), audio.reshape(-1).numpy())
        json.dump({"decoders": DECODERS, "decoder": name}, open(os.path.join(out, "meta.json"), "w"), indent=1)
        print(out, audio.shape[-1], "samples")
