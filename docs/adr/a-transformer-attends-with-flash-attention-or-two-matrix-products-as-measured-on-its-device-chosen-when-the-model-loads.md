# A transformer attends with flash attention or two matrix products as measured on its device, chosen when the model loads

## Context

A transformer can attend through two matrix products and a softmax, or through `ggml_flash_attn_ext`, which holds no
scores. Which is faster and nearer the official implementation depends on the device and the model. Metal's matrix
kernel rounds both operands to half precision, keys and values included, where its flash attention reads keys and values
of float32 as they are; Vulkan's matrix product rounds its operands as well on a GPU that computes in half precision;
on the CPU flash attention sums the values in half precision. Three stacks have been measured both ways: the Qwen3
decoder of `src/common/`, which runs Qwen3-TTS's talker and code predictor and Qwen3-ASR's decoder, Irodori-TTS's DiT,
which attends every step of the sampler for every branch of the guidance at once, and Kanaria's encoder stacks, whose
heads have values of 12 channels and keys of 32.

## Decision

Each stack chooses its attention once, when the model loads, from its backend and what that backend computes for its
heads and cache (`ggml_backend_supports_op`), and logs the choice. The choice is no fallback after a failure: it is made
before anything runs, the stage checks take an argument that forces either attention so that both are checked on a GPU,
and flash attention forced where the backend cannot compute it throws.

- **The Qwen3 decoder attends with flash attention on any GPU that computes it**, and with the two products on the CPU.
  Its cache keeps the values a row per position for flash attention, read in whole blocks of 64 positions with a mask,
  the positions not yet written set to zero since a mask cannot hide a NaN; for the products it keeps them transposed,
  so that a step reads the cache once and copies none of it.
- **Irodori-TTS's DiT attends with flash attention on Metal alone**, and with the two products on Vulkan, the CPU and
  any other backend. Its speaker encoder, which runs once for a voice, keeps the products everywhere.
- **Kanaria's encoder stacks attend with flash attention on Metal alone**, their values padded with zeros to the keys'
  width, which Metal's kernel takes alone, and with the two products elsewhere. On an Apple M5 with the Q8_0 file
  (2026-12-11) it took the encoder from 57.4 to 54.7 ms on 25.5 s of audio and from 120.6 to 113.3 ms on 45 s, and the
  last stack's output from 47 dB of the export to 58 to 65 dB. Its ModernBERT branch keeps the products.

The alternatives were turned down:

- Flash attention on every device. On the CPU the Qwen3 decoder took 51 ms against 22 ms for 28 layers at 8,000
  positions (Apple M5, 2026-10-07), a length a long recognition or speech reaches, and the DiT was neither faster nor
  more precise.
- The products on every device. On Metal they are slower for the Qwen3 decoder at every length once the positions fill
  whole blocks, and for the DiT they round the keys and values, which put the worst step of a request that scales the
  speaker's keys 31 dB from the official instead of 48 dB (Apple M5, F16, 2026-10-13).
- Flash attention for the DiT on every GPU that computes it. On an RTX 2080 it was no faster and about 4 dB further from
  the official (2026-10-13).
- Choosing the DiT's attention by the latent's length. RF's guidance spends 15 to 30 ms more on 0.8 to 1.2 s of speech
  with flash attention on Metal, but two attentions chosen by length would make the audio of a request depend on a
  threshold, for a few percent of a short request.
- Refusing a GPU that cannot compute flash attention. A GPU that runs these models with the products would stop running
  them.

## Consequences

The audio and text of a request on Metal follow the attention chosen, within the rounding the checks allow: every stage
check passes with the same thresholds with either. Where ggml runs flash attention through Metal's tensor API for a
graph whose rows fill enough of the GPU and through its simdgroup kernel otherwise, a prefill in blocks and in one graph
differ by that rounding. The Qwen3 decoder's flash attention on Vulkan has not been timed against the products.
