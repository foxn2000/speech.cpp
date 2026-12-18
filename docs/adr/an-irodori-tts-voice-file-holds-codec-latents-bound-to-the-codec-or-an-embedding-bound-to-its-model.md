# An Irodori-TTS voice file holds codec latents bound to the codec, or an embedding bound to its model

## Context

Irodori-TTS speaks in the voice of reference recordings: its codec encodes each to a latent, and its speaker encoder
turns the joined latents into the condition the DiT attends to. The official runtime takes several references, each
brought to a loudness or left as recorded, and cuts the joined latent at `max_ref_seconds`. It may instead take a
speaker-inversion embedding, a `.speaker.safetensors` file of vectors learned through one checkpoint's DiT and duration
predictor, which records nothing of that checkpoint. The models of one codec share it and the speaker encoder bit for
bit, but not their DiTs.

The worker and the server add their voices when they start. Measured in October 2026 for a 10.74 s reference, a voice
file loads in 0.016 s where the WAVE file takes 0.72 s on an Apple M5 (Metal) and 5.05 s on its CPU. A GPU computes the
encoder in less precision than the CPU, so the same WAVE file gives a slightly different latent on each kind of device.

## Decision

- **A voice file is made once**, from one or more WAVE files, on the CPU unless told otherwise, and adding a voice takes
  one file, a voice file or a WAVE file.
- **It holds the codec's latent**, which depends only on the codec, rather than the speaker encoder's output, which takes
  milliseconds.
- **It binds to the codec by `irodori-tts.codec.sha256`**, the SHA-256 of the official codec's tensors, which the
  converter writes into the model file, so that a voice works with every model and weight type of that codec and a
  model of another codec refuses it.
- **Several references and their loudness belong to the voice file**, not to a request, and joined references longer
  than the model's `irodori-tts.reference.max_seconds` are refused, where the runtime cuts them.
- **An embedding is a voice file too**, made from the vectors, which the tools read from `.speaker.safetensors`. It binds
  to the model it was made for by `general.source.url`, the checkpoint's repository and revision, which every weight
  type of one checkpoint shares.
- **The voice file has a layout of its own**, which says whether it holds references or an embedding and how the
  references were made. A voice file of layout 1 reads as one of a single recording brought to -16 LUFS, the loudness
  every model file of layout 1 gives.

The alternatives were turned down:

- The speaker encoder's output in the voice file. It would save milliseconds and bind the voice to a model's weights
  rather than to the codec alone.
- Several references and the loudness as options of a request, or adding a voice from several paths. The worker would
  encode them at every start or with every request, and the protocol's voice would be a list.
- Cutting joined references at the model's bound, as the runtime does. The voice would lose the end of what the caller
  gave.
- A hash of the codec's tensors as the file stores them, or the URL of the file it came from. An F16 and an F32 copy of
  one codec would refuse each other's voices, and a URL changes when a repository moves and says nothing of the weights.
- An embedding without a binding, as the runtime has none. A voice learned against one model would speak through
  another model's DiT without a word.
- A hash of the DiT's speaker keys and values for an embedding. It would differ between the weight types of one
  checkpoint unless the converter wrote it as a key for this one use.
- Reading `.speaker.safetensors` in the library. The library would read a third format for one family, and a program
  can hand it the vectors.

## Consequences

A model with a new codec means making the voices again from their WAVE files. The caller says which model an embedding
belongs to when it makes the voice file, since the embedding does not say.
