# A FastConformer request recognizes long audio whole, as transcribe() does, with local attention in blocks

## Context

NeMo's `transcribe()` runs a file through a FastConformer encoder in one piece, however long; it does not cut it.
reazonspeech-nemo-v2, whose card says it transcribes Japanese audio of up to several hours, attends locally, as
Longformer does: NeMo's `rel_pos_local_attn` with 128 frames of 80 ms on either side of each frame and one global
token. NeMo computes that attention in blocks, so its time and memory grow with the length of the audio, where the
attention of the parakeet models and Haas over the whole utterance grows with its square. Haas-ASR offers
`transcribe_longform()`, which cuts a recording at quiet points found by volume.

## Decision

- **A recognition request runs the whole of its audio through the encoder in one graph**, as `transcribe()` does, but
  for a cache-aware streaming model, which goes chunk by chunk
  ([its record](nemotron-3.5-asr-streaming-recognizes-chunk-by-chunk-as-nemos-streaming-script-does-and-hears-the-end-of-the-audio.md)).
  A FastConformer model does not cut long audio into segments; a caller that wants it does it before the request, and
  the tools recognize a long recording by the regions where someone speaks (`speech asr --vad`,
  `chunking_strategy`).
- **Local attention runs in blocks, as NeMo computes it**: a band of 2w + 1 frames per query plus the global tokens,
  the queries in blocks of w frames, each against a window of 3w keys.

The alternatives were turned down:

- Masking the attention over the whole utterance to the band. It gives the same numbers, but each of its score tensors
  takes T² × 8 heads in float32: 0.48 GB for 311 s, and 65 GB for an hour.
- Cutting long audio into segments with overlaps inside the model, as some recognizers do, or at quiet points, as
  Haas-ASR's `transcribe_longform()` does. It changes the text where the cuts fall, no NeMo dump checks it, and
  `transcribe()` does not do it.

## Consequences

ReazonSpeech recognizes minutes of audio in one request, with memory that grows linearly with its length; that of
the parakeet models and Haas grows with its square. The encoder runs as one graph, so a cancel takes effect before or after it, which
on long audio runs for seconds, or between the decoder's steps. The server takes a file of at most 25 MB, about 13
minutes of 16-bit audio at 16 kHz.
