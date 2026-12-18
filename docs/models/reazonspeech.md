# ReazonSpeech

This page describes speech.cpp's port of Reazon Research's ReazonSpeech, an NVIDIA NeMo
[FastConformer](https://arxiv.org/abs/2305.05084) recognizer that writes the text of Japanese speech with punctuation.

| Name | Upstream | Languages | File |
|---|---|---|---|
| `reazonspeech-v2` | [reazon-research/reazonspeech-nemo-v2](https://huggingface.co/reazon-research/reazonspeech-nemo-v2) | ja, with punctuation | `reazonspeech-nemo-619M-v2-Q8_0.gguf`, 0.66 GB |

```sh
speech asr reazonspeech-v2 utterance.wav                    # the text on stdout
speech asr reazonspeech-v2 --timestamps utterance.wav       # with the times of its segments
speech asr reazonspeech-v2 --vad silero-vad meeting.wav     # a recording of minutes, by its regions of speech
speech asr reazonspeech-v2 --decoding greedy meeting.wav    # faster, with greedy decoding
speech worker reazonspeech-v2                               # a recognition worker
speech serve reazonspeech-v2                                # POST /v1/audio/transcriptions
```

## What it does

- It writes the text of Reazon Research's `reazonspeech` package, which the model card runs it with: NeMo's
  `transcribe()` with its default beam search, on the audio with 0.5 s of silence on either side.
- A request is recognized whole, however long. Its time and memory grow with the length of the audio, since it attends
  to a fixed window around each frame.
- A long stretch that holds several sentences loses whole sentences, as in NeMo itself: on minutes of Common Voice ja
  clips joined with pauses, `reazonspeech-v2` dropped 522 of 600 sentences. Recognize a long recording by the regions
  where someone speaks, with `--vad silero-vad` or the server's `chunking_strategy`.
- On a GPU, the encoder runs on the GPU and the decoding where `decode_on_cpu` says. The first request that decodes on
  the CPU copies the weights the decoding reads into the CPU's memory and keeps them: 12 MB for the Q8_0 file. The CPU
  then computes with `--threads`. Its arithmetic differs from the GPU's, so a long recording can come out a word
  different where two words score almost the same.

## Options

| Option | Default | Notes |
|---|---|---|
| `language` | `auto` | `ja` or `auto`. The model is not told it; it is only checked |
| `timestamps` | false | add the tokens and segments with their times in seconds. A segment ends at a full stop, a question mark or an exclamation mark |
| `decoding` | `beam` | `beam` or `greedy`. Greedy is faster and can write another text, often with fewer commas and full stops |
| `decode_on_cpu` | true for Q8_0 and K-quant files, false for F16 and F32 | for a model on a GPU, decode on the CPU (true) or on the GPU (false). A model on the CPU decodes there either way |

## Accuracy

Every stage is checked against NeMo's tensors on utterances of FLEURS' test split, with the package's silence around
them, on an Apple M5:

| Check | Result |
|---|---|
| 8 ja_jp utterances and 2 joined inputs of 65 s and 311 s, on the CPU in F32 and F16 and on Metal | NeMo's text on all ten, with beam search and with greedy decoding |

The times of tokens and segments are NeMo's exactly with F32 weights, and with F16 weights decoding on Metal. Decoding
on the CPU with F16 weights, a token can fall one frame (80 ms) from NeMo's where two frames score almost the same: one
token in 2 of 20 decodings.

Japanese recognition is measured on [asr-ja-bench](https://huggingface.co/datasets/third-intelligence/asr-ja-bench)
v1.1: the 18,318 utterances (23.4 hours) of five public test sets (JSUT, JVNV, TEDxJP-10K, FLEURS and SpeechBSD), each
heard whole and scored with jacer 1.2.0 as Haas-ja-v1.0's card scores it, each set's CER weighted by its hours.

The CER on asr-ja-bench of the file the name fetches, with the CER that accepts other spellings of the same words in
parentheses:

| Model | CER on asr-ja-bench |
|---|---|
| `reazonspeech-v2`, beam search | 9.85% (5.37%) |
| `reazonspeech-v2`, greedy | 9.83% (5.55%) |

## Weight types

The model comes in five types; `NAME:TYPE` fetches one (`speech asr reazonspeech-v2:q4_k`). In the Q6_K, Q5_K and Q4_K
files the prediction network and the joint stay Q8_0.

The CER is on asr-ja-bench as in [Accuracy](#accuracy), with beam search, with the CER that accepts other spellings
after the slash; the memory is the process's peak on the M5, whose GPU shares it, the VRAM the video memory in use on
the RTX 2080, and the RTFx the seconds of audio over the seconds they took, so that larger is faster:

| Model | Type | File | CER | Memory, M5 | VRAM, RTX 2080 | RTFx, M5 / RTX 2080 |
|---|---|---|---|---|---|---|
| `reazonspeech-v2` | F16 | 1.24 GB | 9.85% / 5.36% | 1.35 GiB | 1.25 GiB | 38 / 24 |
| `reazonspeech-v2` | Q8_0 | 0.66 GB | 9.85% / 5.37% | 0.81 GiB | 0.71 GiB | 50 / 31 |
| `reazonspeech-v2` | Q6_K | 0.51 GB | 9.86% / 5.38% | 0.67 GiB | 0.58 GiB | 56 / 29 |
| `reazonspeech-v2` | Q5_K | 0.43 GB | 9.91% / 5.38% | 0.60 GiB | 0.51 GiB | 47 / 33 |
| `reazonspeech-v2` | Q4_K | 0.36 GB | 10.10% / 5.45% | 0.53 GiB | 0.43 GiB | 52 / 29 |

## Speed

speech-bench, on the 4,483 utterances of Common Voice 8.0's Japanese test set, one at a time, with the file the name
fetches:

| Model | Device | p50 latency | p90 latency | RTFx |
|---|---|---|---|---|
| `reazonspeech-v2`, beam search | Apple M5 | 0.073 s | 0.110 s | 50 |
| `reazonspeech-v2`, beam search | RTX 2080 | 0.109 s | 0.188 s | 31 |
| `reazonspeech-v2`, greedy | Apple M5 | 0.038 s | 0.058 s | 92 |
| `reazonspeech-v2`, greedy | RTX 2080 | 0.042 s | 0.083 s | 65 |
