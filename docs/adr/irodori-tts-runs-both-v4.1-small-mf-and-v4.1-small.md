# Irodori-TTS runs both v4.1-Small-MF and v4.1-Small

## Context

v4.1-Small-MF is the MeanFlow distillation of v4.1-Small: it speaks in 4 steps, where v4.1-Small takes 40 Euler steps
with guidance. Measured in October 2026 with the official runtime on speech-bench's 20 Japanese sentences
(prompts/speak-ja-JP.json) in one reference's voice, transcribed by Qwen3-ASR 1.7B, v4.1-Small's character error rate
was 2.16% with two seeds and MF's 2.99% to 5.80% over six seeds and noises, 4.8% on average. MF's extra errors were
words that came out wrong, more often English words and long sentences, on MPS and on the CPU alike. In speech.cpp on
the same sentences, the p50 time to first audio was 0.23 s with MF and 1.12 s with v4.1-Small at 16 steps on an Apple
M5 (Metal, F16), and 0.13 s and 0.49 s on an RTX 2080 (Vulkan, F16).

## Decision

speech.cpp runs both, and a caller chooses between MF's speed and v4.1-Small's accuracy and settings. They share every
stage but the sampler, so v4.1-Small adds the Euler steps, the guidance and a file of its own. The steps are a request
option, `steps`, whose default the file gives: 4 for MF and 40 for v4.1-Small.

## Consequences

Only v4.1-Small takes the guidance's options ([the record of the runtime's
settings](irodori-tts-requests-take-the-runtimes-guidance-schedule-and-tail-settings.md)).
