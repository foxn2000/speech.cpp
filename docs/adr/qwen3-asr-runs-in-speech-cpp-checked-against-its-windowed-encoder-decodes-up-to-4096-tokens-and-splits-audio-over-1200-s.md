# Qwen3-ASR runs in speech.cpp, checked against its windowed encoder, decodes up to 4096 tokens and splits audio over 1200 s

## Context

Qwen3-ASR (0.6B and 1.7B) is a Whisper-style encoder, a projector and a Qwen3 decoder, the same block as Qwen3-TTS's
talker. llama.cpp runs it, but b11246 differs from the official implementation: its prompt has no system turn, its
log-mel has one frame more, and its last 1 s chunk gives 13 audio tokens from zero padding.

The model was trained to attend within windows of 1 to 8 s and runs with windows of 8 s. qwen-asr 0.0.6, Qwen's
package, hands those windows only to FlashAttention 2, so on the CPU, and on CUDA without flash-attn, every frame
attends to the whole utterance; its vLLM backend, transformers 5.18 and llama.cpp attend within the windows on every
path. Measured on the CPU in float32 on 2026-10-06 on FLEURS, both sizes, four requests each: for one window the two
are equal; for two windows the encoder outputs differ at 9 to 10 dB and no text differs; for three or four windows they
differ at 7 to 9 dB and 14 of 16 texts differ, the windowed one as close to FLEURS' transcription or closer on the
0.6B model.

## Decision

- speech.cpp runs Qwen3-ASR as a family of its own, sharing the Qwen3 decoder and the tokenizer with Qwen3-TTS.
- The reference is transformers 5.18's windowed encoder on the CPU in float32, with qwen-asr's own code for what
  transformers does not do: the normalization of the audio, the prompt with its system turn, the forced language, the
  parse of the output and the split of long audio. qwen-asr as released is run beside it to check that its processor
  gives the same features, prompts and decoded text.
- Decoding is greedy to at most 4096 new tokens, the default of the model's `generate()` and of qwen-asr's vLLM
  backend; a request that reaches the limit reports it.
- Audio over 1200 s is split as qwen-asr's `transcribe()` splits it, at the quietest point within 5 s of each 1200 s,
  each part recognized alone and the texts joined.
- No timestamps: they need Qwen3-ForcedAligner-0.6B, a second model, and for Japanese a port of nagisa's word
  segmenter.

The alternatives were turned down:

- Running Qwen3-ASR in llama.cpp. A program that speaks and recognizes would run two runtimes with two file layouts,
  with a prompt and audio tokens that differ from the official.
- qwen-asr on the CPU as the reference. Its attention over the whole utterance comes from a fallback that drops the
  windows it computes; every other path of the official code, and the training, uses them.
- 512 new tokens, the default of qwen-asr's transformers backend. At the 2.6 to 3.0 tokens per second of speech
  measured on FLEURS, it cuts a recording after about three minutes, where 4096 cover the 1200 s the model takes.
- Refusing audio over 1200 s. qwen-asr's `transcribe()` splits it.

## Consequences

The text equals transformers' on the CPU, which for audio over 8 s is not qwen-asr's on the CPU. A model that loops
runs on to the limit and says so: on 1203 s joined from FLEURS, the 0.6B model repeats three sentences from the first
minute on until it reaches 4096 tokens.
