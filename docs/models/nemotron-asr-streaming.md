# Nemotron 3.5 ASR Streaming

This page describes speech.cpp's port of NVIDIA's Nemotron 3.5 ASR Streaming, an NVIDIA NeMo
[FastConformer](https://arxiv.org/abs/2305.05084) recognizer that computes the audio a chunk at a time and writes the
text of 28 languages, and of DeNA's Japanese fine-tune of it for the replies of a voice dialogue.

| Name | Upstream | Languages | File |
|---|---|---|---|
| `nemotron-3.5-asr-streaming-0.6b` | [nvidia/nemotron-3.5-asr-streaming-0.6b](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) | 28 languages, with punctuation and capitals | `nemotron-3.5-asr-streaming-0.6B-Q8_0.gguf`, 0.68 GB |
| `nemotron-3.5-asr-streaming-0.6b-ja-dialogue` | [dena-ai/nemotron-3.5-asr-streaming-0.6b-ja-dialogue](https://huggingface.co/dena-ai/nemotron-3.5-asr-streaming-0.6b-ja-dialogue) | ja, with punctuation | `nemotron-3.5-asr-streaming-0.6B-ja-dialogue-Q8_0.gguf`, 0.68 GB |

```sh
speech asr nemotron-3.5-asr-streaming-0.6b utterance.wav                 # the language found by the model
speech asr nemotron-3.5-asr-streaming-0.6b --language en reply.wav       # English, in chunks of 1.12 s
speech asr nemotron-3.5-asr-streaming-0.6b-ja-dialogue --chunk-size-ms 320 reply.wav  # in chunks of 0.32 s
speech asr nemotron-3.5-asr-streaming-0.6b --timestamps utterance.wav    # with the times of its segments
speech worker nemotron-3.5-asr-streaming-0.6b                            # a recognition worker
speech serve nemotron-3.5-asr-streaming-0.6b                             # POST /v1/audio/transcriptions
```

## What it does

- It hears the audio a chunk at a time, as NeMo's cache-aware streaming does ([Streaming](#streaming)), and is told its
  language ([Languages](#languages)).
- `nemotron-3.5-asr-streaming-0.6b-ja-dialogue` is DeNA's fine-tune for the replies of a voice dialogue. It writes
  backchannels, short replies and numbers more accurately.
- `--vad silero-vad` and the server's `chunking_strategy` recognize a recording by the regions where someone speaks.
- On a GPU, the encoder runs on the GPU and the decoding where `decode_on_cpu` says. The first request that decodes on
  the CPU copies the weights the decoding reads into the CPU's memory and keeps them. The CPU then computes with
  `--threads`. Its arithmetic differs from the GPU's, so a long recording can come out a word different where two words
  score almost the same.

## Streaming

The models compute the audio a chunk at a time, as NeMo's cache-aware streaming does, and write NeMo's streamed text for
the same chunk. Each frame of 80 ms sees the 4.48 s before its chunk and the frames of its chunk after it. A request is
recognized whole, however long, in a time that grows with its length and a memory that does not.

## Languages

`language` tells the model its language:

- A tag with a region picks that locale where the model has one (`en-GB`).
- A language alone picks the first locale the model card lists: `en` is `en-US`, `es` is `es-US`, `fr` is `fr-FR`, and
  `pt` is `pt-BR`.
- With `auto`, `nemotron-3.5-asr-streaming-0.6b` finds the language itself, and the result says which it heard.

The languages of `nemotron-3.5-asr-streaming-0.6b` are those of the 32 locales its card says it transcribes: `ar` `bg`
`cs` `da` `de` `en` `es` `et` `fi` `fr` `hi` `hr` `hu` `it` `ja` `ko` `nb` `nl` `pl` `pt` `ro` `ru` `sk` `sv` `tr` `uk`
`vi` `zh`. `nemotron-3.5-asr-streaming-0.6b-ja-dialogue` recognizes Japanese alone and writes numbers in kanji
(二十四時間); convert them afterwards where you need digits.

## Options

| Option | Default | Notes |
|---|---|---|
| `language` | `auto` | one of the model's languages, which the model is told ([Languages](#languages)) |
| `timestamps` | false | add the tokens and segments with their times in seconds. A segment ends at a full stop, a question mark or an exclamation mark |
| `decode_on_cpu` | true for Q8_0 and K-quant files, false for F16 and F32 | for a model on a GPU, decode on the CPU (true) or on the GPU (false). A model on the CPU decodes there either way |
| `chunk_size_ms` | 1120, or 560 for `nemotron-3.5-asr-streaming-0.6b-ja-dialogue` | the audio computed at a time, 80, 160, 320, 560 or 1120 ms for `nemotron-3.5-asr-streaming-0.6b` and 80, 320, 560 or 1120 ms for the ja-dialogue model. A larger chunk sees further ahead, so it is more accurate, and computes fewer chunks for the same audio, so it is faster |

## Accuracy

Every stage is checked against NeMo's tensors on utterances of FLEURS' test split, on an Apple M5:

| Check | Result |
|---|---|
| `nemotron-3.5-asr-streaming-0.6b`, 3 ja_jp utterances, 6 to 26 s, and 1 en_us, each told its language and `auto`, at every chunk, on the CPU in F32 and on Metal | NeMo's streamed text on all forty |
| `nemotron-3.5-asr-streaming-0.6b-ja-dialogue`, 3 ja_jp utterances, 6 to 26 s, at every chunk, on the CPU in F32 and on Metal | NeMo's streamed text on all twelve |

The times of tokens and segments are NeMo's exactly with F32 weights, and with F16 weights decoding on Metal. Decoding
on the CPU with F16 weights, a token can fall one frame (80 ms) from NeMo's where two frames score almost the same. On
FLEURS' Japanese test split, the CER of both models in Q8_0 is within 0.05 points of NeMo's streaming script.

Japanese recognition is measured on [asr-ja-bench](https://huggingface.co/datasets/third-intelligence/asr-ja-bench)
v1.1: the 18,318 utterances (23.4 hours) of five public test sets (JSUT, JVNV, TEDxJP-10K, FLEURS and SpeechBSD), each
heard whole and scored with jacer 1.2.0 as Haas-ja-v1.0's card scores it, each set's CER weighted by its hours.

The CER on asr-ja-bench of the file each name fetches, told `ja`, at its default chunk, with the CER that accepts other
spellings of the same words in parentheses:

| Model | CER on asr-ja-bench |
|---|---|
| `nemotron-3.5-asr-streaming-0.6b`, 1120 ms | 11.99% (9.83%) |
| `nemotron-3.5-asr-streaming-0.6b-ja-dialogue`, 560 ms | 11.95% (9.39%) |

DeNA's model card measures what the dialogue fine-tune was made for: backchannels, conversational sentences and noise.

## Weight types

Each model comes in five types; `NAME:TYPE` fetches one (`speech asr nemotron-3.5-asr-streaming-0.6b:q4_k`). In the
Q6_K, Q5_K and Q4_K files the prediction network and the joint stay Q8_0.

The CER is on asr-ja-bench as in [Accuracy](#accuracy), at each model's default chunk, with the CER that accepts other
spellings after the slash; the memory is the process's peak on the M5, whose GPU shares it:

| Model | Type | File | CER | Memory, M5 | VRAM, RTX 2080 | RTFx, M5 / RTX 2080 |
|---|---|---|---|---|---|---|
| `nemotron-3.5-asr-streaming-0.6b` | F16 | 1.28 GB | 11.99% / 9.83% | 1.35 GiB | - | - |
| `nemotron-3.5-asr-streaming-0.6b` | Q8_0 | 0.68 GB | 11.99% / 9.83% | 0.82 GiB | - | - |
| `nemotron-3.5-asr-streaming-0.6b` | Q6_K | 0.53 GB | 12.01% / 9.84% | 0.67 GiB | - | - |
| `nemotron-3.5-asr-streaming-0.6b` | Q5_K | 0.45 GB | 12.43% / 10.26% | 0.59 GiB | - | - |
| `nemotron-3.5-asr-streaming-0.6b` | Q4_K | 0.37 GB | 13.01% / 10.86% | 0.52 GiB | - | - |
| `nemotron-3.5-asr-streaming-0.6b-ja-dialogue` | F16 | 1.28 GB | 11.94% / 9.35% | 1.34 GiB | - | - |
| `nemotron-3.5-asr-streaming-0.6b-ja-dialogue` | Q8_0 | 0.68 GB | 11.95% / 9.39% | 0.80 GiB | - | - |
| `nemotron-3.5-asr-streaming-0.6b-ja-dialogue` | Q6_K | 0.53 GB | 11.96% / 9.38% | 0.67 GiB | - | - |
| `nemotron-3.5-asr-streaming-0.6b-ja-dialogue` | Q5_K | 0.45 GB | 12.20% / 9.64% | 0.59 GiB | - | - |
| `nemotron-3.5-asr-streaming-0.6b-ja-dialogue` | Q4_K | 0.37 GB | 12.71% / 10.31% | 0.52 GiB | - | - |

The dialogue model runs at the speed of the model it was fine-tuned from, at the same chunk.

## Speed

speech-bench, on the 650 utterances of FLEURS' Japanese test split, one at a time, with the file each name fetches at
its default chunk; the RTFx is the seconds of audio over the seconds they took, so that larger is faster:

| Model | Device | p50 latency | p90 latency | RTFx |
|---|---|---|---|---|
| `nemotron-3.5-asr-streaming-0.6b`, 1120 ms | Apple M5 | 0.150 s | 0.227 s | 60 |
| `nemotron-3.5-asr-streaming-0.6b-ja-dialogue`, 560 ms | Apple M5 | 0.220 s | 0.340 s | 40 |
