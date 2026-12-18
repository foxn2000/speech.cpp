# Live transcription gives each recognition the reading before as a draft, which Qwen3-ASR checks several tokens at a time

## Context

Live transcription recognizes an utterance again from its start each time audio comes, and once more whole when it
ends, so most of its work writes again the text the reading before wrote. Qwen3-ASR writes a token a step, and its
decoding is most of a recognition: 104 of 178 ms for 6.4 s of Japanese with the 0.6B model in Q8_0 on an Apple M5. On a
GPU a step of five rows costs little more than one, since it reads every weight once whatever the rows.

A step that computes several rows rounds differently from a step of each, on every backend (Metal and the CPU take other
kernels, and Vulkan on NVIDIA quantizes the activations of products of two to eight columns to 8 bits and not those of
one), so where two tokens score almost the same, the two can choose different ones.

## Decision

- **A recognition takes a request option `draft`, the text it is likely to write,** and Qwen3-ASR checks it several
  tokens a step, keeps those its own picks agree with, and rewinds the cache past the rest. The option steers nothing:
  the text is the one written without it but at near ties.
- **Live transcription gives each reading the text of the reading before, and the recognition of the whole utterance
  its last reading**, where the model takes the option. A one-off recognition has no draft.
- **A draft may change a token where two score almost the same, and the documentation says so.** On readings simulated
  from the checks' dumps (2026-10-15), with Qwen3-ASR 0.6B and 1.7B in Q8_0, no reading changed on the M5's GPU, 3 of
  135 and 7 of 135 changed on an RTX 2080 with Vulkan and 1 of 52 on the M5's CPU, each at the end of a reading cut
  within a word or between a comma and a full stop; over `/v1/realtime`, 2 of 58 completed transcripts on the RTX 2080
  differed from the same samples recognized without a draft, and none of 58 on the M5.

With drafts, the p50 from the end of speech to the completed transcript over `/v1/realtime` (`measure/live_latency.py`,
FLEURS ja and en, Q8_0, 2026-10-15) went from 0.93 to 0.81 s with the 0.6B model and from 1.29 to 0.99 s with the 1.7B
in Japanese on an Apple M5, and from 0.97 to 0.81 s with the 1.7B on an RTX 2080 with Vulkan.

The alternatives were turned down:

- The model keeping the tokens it wrote last as the next recognition's draft, with no option. Requests would hold state
  between them, and a server's sessions on one model would draft from one another's text.
- Computing every step with the same number of rows, padded, so that a draft changes nothing. Every recognition's text
  would change at near ties, and a step without a draft would cost about a tenth more.
- Quantizing the activations of Vulkan's one-column Q8_0 products to 8 bits as those of several columns are, so that
  the two round alike on NVIDIA. It changes every model's output on Vulkan.
- No drafts on Vulkan. Live transcription there would stay 1.7 to 2 times slower to its final text.

## Consequences

A model that does not take `draft` refuses it, so the tools set it only where the model takes it.
