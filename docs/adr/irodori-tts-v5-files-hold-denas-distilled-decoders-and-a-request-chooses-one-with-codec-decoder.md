# Irodori-TTS v5 files hold DeNA's distilled decoders, and a request chooses one with codec_decoder

## Context

On an Apple M5 with Metal (2026-12-16), Irodori-TTS v5-Small-MF in F16 spent 1.84 s of a 2.13 s synthesis of 19.2 s of
speech in the codec's decoder and 0.25 s in its 4 sampler steps; a sampler of fewer steps leaves most of the time where
it is. DeNA distilled the decoder of Semantic-DACVAE-Japanese-32dim, the codec of every Irodori-TTS model, into smaller
ones (`dena-ai/Semantic-DACVAE-Japanese-32dim-Distilled-Decoder`): the same layers with 768 or 384 channels in place of
1536, at 48 kHz or, with a smaller stride, 24 kHz, each with its own projection of the latent. They take the latent the
codec's encoder and the DiT give, unchanged, and were trained on v4.1-Small's latents. DeNA measured UTMOS 3.071 for the
codec's own decoder, 3.065 for `w768-48k` and 2.990 for `w384-48k`. On 40 latents of v5's PDD in 4 steps (speech-bench's
20 Japanese sentences, with a reference and without), UTMOS was 2.410, 2.428 and 2.367, and the same sentences were heard.
In speech.cpp on the M5, v5's PDD in 4 steps with F32 weights speaks 14.6 s at an RTFx of 8.4, 15.2 and 19.7 with
each.

## Decision

- **A file of v5 holds the 48 kHz distilled decoders beside the codec's own**, named in
  `irodori-tts.codec.distilled_decoders` with their tensors under `codec.distilled.<name>.`, in F32 in every type as the
  codec, about 100 MB. `reference/irodori-tts-v5/convert.py` writes them into every file it converts.
- **A request chooses the decoder with `codec_decoder`**: `original`, the codec's own, by default, `w768-48k` or
  `w384-48k`. A request that sets nothing decodes as the official runtime does.
- **The voice files keep their binding to the codec's hash**: the encoder that makes their latent is the codec's own in
  every file, and the distilled decoders read that latent unchanged.
- **The 24 kHz decoders are not taken**: their audio would be at another rate than the encoder's, and a model has one
  rate.
- **The released v5 and v5-MF files are not converted again** for the decoders.

The alternatives were turned down:

- A distilled decoder as the default of a file. The audio would differ from the official runtime's for a caller that
  did not ask for speed.
- A file of each model for each decoder. Each type of a model would be repeated for 100 MB of decoders.
- The decoders in a file of their own, beside the model's. A model is one file with its codec.
- The decoder chosen when the model loads. The worker and the server hold one model for every caller, and the C API
  takes what changes the audio as an option of the request.
- The 24 kHz decoders. A model of two rates would change the C API, and `w384-48k` already decodes three times as fast
  as the codec's own decoder.
- The released v5 and v5-MF files converted again. Their users would download each file again for an option, and v5's
  PDD in 4 steps reads more accurately than v5-MF at its speed.

## Consequences

`codec_decoder` is declared by files that hold distilled decoders: the PDD files. A v5 or v5-MF file converted again
would hold them too.
