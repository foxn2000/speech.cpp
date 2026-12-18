# Synthesis passes audio in chunks of fixed sizes, and Irodori-TTS in windows sized by its speed

## Context

A player starts on the first audio a synthesis passes and runs dry when the next comes later than the audio it holds
lasts. Small chunks bring the first audio sooner and keep the player fed; large ones cost fewer calls of the codec and
bound how long a cancel and the worker's silence between chunks wait. Chunks sized by the measured speed would suit
every machine, but they change with the machine's load, so they may follow the clock only where the audio does not
depend on them.

Qwen3-TTS and Drama 3 decode their codes a few frames at a time with the codec's state carried from call to call, and
their samples still depend, by rounding, on how the frames are grouped into calls. Irodori-TTS makes a sentence's whole
latent first, and its decoder is convolutions without a cache: a window that decodes the frames its receptive field
reaches on either side and drops them gives the samples of one decode, bit for bit, as long as each window decodes
more than the 16 columns that ggml's few-row kernels on Metal sum in another order.

## Decision

- **Qwen3-TTS passes chunks of 1, 1, 2 and then 4 frames, fixed in advance.** The first frame alone lets audio start
  once one frame is made, the small chunks feed the player while the speech gets ahead of it, and 4 frames bound a
  cancel and the codec's calls, which cost about the same whether they decode 1 frame or 4.
- **Drama 3 passes windows of 4, 8, 16, 32, 64 and then 128 frames of each chunk of a text, fixed in advance.**
- **Irodori-TTS sizes its decoder's windows by its measured speed**: 12 frames first, then the largest from 24 to 48
  frames that it expects to finish while the listener still has 0.1 s in hand, 24 where decoding still gains on the
  listener and 48 where it is slower than real time. Every window decodes at least 17 frames, its margins included, so
  that its samples are those of one decode on every device, and a seed repeats them whatever the machine's load.
- The same request with the same seed gives the same samples on every run, in each family.

The alternatives were turned down:

- Qwen3-TTS or Drama 3 chunks that follow the measured speed. The same seed would give samples that differ by rounding
  from run to run.
- A Qwen3-TTS codec whose samples do not depend on the grouping, with calls of one shape and its state kept by
  position. It rewrites the codec's state for a difference far below what anyone hears.
- A first Qwen3-TTS chunk of 2 frames, which brings the first audio a frame later, or chunks of 1 frame throughout,
  each paying a call of the codec.
- A fixed later Irodori-TTS window smaller than 48, or a floor of 12. Fast machines would decode 25% or 75% more per
  second of audio for nothing, which a machine that decodes 48-frame windows barely faster than real time cannot
  afford.
- Later Irodori-TTS windows past 48 frames, up to 96. v4.1-Small-MF F16 spoke speech-bench's 20 sentences 7.0% faster on
  an Apple M5 (2026-10-13), but only by spending the listener's slack: its second window arrived with 0.05 to 0.1 s of
  audio left instead of 0.16 to 0.19 s, and each frame a window decodes adds about 3.5 MiB to the codec's buffers.
- Metal multiplying few columns in the order of its longer products, in the ggml fork. ggml runs products of 2 to 16
  columns on its few-row kernels for their speed, and Qwen3-ASR's checks of a draft five tokens at a time make such
  products, where the codec needs at most 8 frames more, once per latent.
- Irodori-TTS window sizes that never leave a last window of 8 frames or fewer, so that no window decodes more than its
  margins. It complicates the sizing to save at most 8 frames once per latent: no measurable time on a GPU, and about
  0.3 s at most on the CPU of an Apple M5.

## Consequences

A machine that makes frames more slowly than the player needs still runs it dry, and the player then buffers.
Irodori-TTS's windows of one request depend on the machine and its load, and its samples do not.
