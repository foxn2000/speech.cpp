# KLab-ASR

This page describes speech.cpp's port of TUT-SLP-lab's KLab-ASR, an NVIDIA NeMo
[FastConformer](https://arxiv.org/abs/2305.05084) recognizer with a CTC head that writes the text of Japanese speech
without punctuation.

| Name | Upstream | Languages | File |
|---|---|---|---|
| `klab-asr-v1.0` | [TUT-SLP-lab/KLab-ASR-v1.0](https://huggingface.co/TUT-SLP-lab/KLab-ASR-v1.0) | ja, without punctuation | `KLab-ASR-613M-v1.0-Q8_0.gguf`, 0.65 GB |

```sh
speech asr klab-asr-v1.0 utterance.wav                        # the text on stdout
speech asr klab-asr-v1.0 --timestamps utterance.wav           # with the time of each token
speech asr klab-asr-v1.0 --vad silero-vad meeting.wav         # a long recording, by the regions where someone speaks
speech worker klab-asr-v1.0                                   # a recognition worker
speech serve klab-asr-v1.0                                    # POST /v1/audio/transcriptions
```

## What it does

- It writes the text NeMo's `transcribe()` writes, with greedy CTC decoding: kanji and kana, without punctuation.
- A request is recognized whole, however long. The model attends over the whole request, so its time and memory grow
  with the square of its length. The model's card asks for audio over about 30 s to be cut first: recognize a long
  recording by the regions where someone speaks, with `--vad silero-vad` or the server's `chunking_strategy`.
- On a GPU, the encoder and the CTC head run on the GPU, and the CPU takes each frame's most likely token.
- With `timestamps`, each token spans the frames it was heard on, 80 ms each, as in NeMo. The model writes no
  punctuation, so a request's text is one segment.
- The weights are under the Creative Commons Attribution-NonCommercial 4.0 license: they may be used for
  non-commercial purposes only ([models.md](../models.md#licenses)).

## Options

| Option | Default | Notes |
|---|---|---|
| `language` | `auto` | `ja` or `auto`. The model is not told it; it is only checked |
| `timestamps` | false | add the tokens and segments with their times in seconds |

## Accuracy

Every stage is checked against NeMo's tensors on four Japanese recordings of FLEURS' test split, of 6 to 65 s:

| Check | Result |
|---|---|
| on the CPU in F32 on an Apple M5 | NeMo's frame labels, tokens, text and times on all four |
| on the CPU in F16, and on Metal in F32 and F16 | NeMo's text on all four |
| on Vulkan in F16 on an RTX 2080, the recordings of 6 and 10 s | NeMo's text on both |

Japanese recognition is measured on [asr-ja-bench](https://huggingface.co/datasets/third-intelligence/asr-ja-bench)
v1.1: the 18,318 utterances (23.4 hours) of five public test sets (JSUT, JVNV, TEDxJP-10K, FLEURS and SpeechBSD), each
heard whole and scored with jacer 1.2.0 as Haas-ja-v1.0's card scores it, each set's CER weighted by its hours.

The CER on asr-ja-bench of the file the name fetches and of NeMo 3.0.0 with the official checkpoint in FP32 on an
NVIDIA L40S, measured the same way, with the CER that accepts other spellings of the same words in parentheses:

| Model | CER on asr-ja-bench |
|---|---|
| `klab-asr-v1.0` | 6.07% (3.80%) |
| NeMo, FP32 | 6.06% (3.79%) |

## Weight types

The model comes in five types; `NAME:TYPE` fetches one (`speech asr klab-asr-v1.0:q4_k`).

The CER is on asr-ja-bench as in [Accuracy](#accuracy), with the CER that accepts other spellings after the slash; the
memory is the process's peak on the M5, whose GPU shares it, the VRAM the video memory in use on the RTX 2080, and the
RTFx the seconds of audio over the seconds they took, so that larger is faster:

| Model | Type | File | CER | Memory, M5 | VRAM, RTX 2080 | RTFx, M5 / RTX 2080 |
|---|---|---|---|---|---|---|
| `klab-asr-v1.0` | F16 | 1.23 GB | 6.06% / 3.79% | 1.29 GiB | 1.27 GiB | 248 / 148 |
| `klab-asr-v1.0` | Q8_0 | 0.65 GB | 6.07% / 3.80% | 0.75 GiB | 0.74 GiB | 241 / 136 |
| `klab-asr-v1.0` | Q6_K | 0.50 GB | 6.07% / 3.79% | 0.61 GiB | 0.60 GiB | 220 / 137 |
| `klab-asr-v1.0` | Q5_K | 0.42 GB | 6.09% / 3.81% | 0.53 GiB | 0.53 GiB | 217 / 137 |
| `klab-asr-v1.0` | Q4_K | 0.35 GB | 6.09% / 3.81% | 0.47 GiB | 0.45 GiB | 234 / 140 |

## Speed

speech-bench, on the 650 utterances of FLEURS' Japanese test split, one at a time, with the file the name fetches, and
NeMo 3.0.0 with the official checkpoint in FP32 on the M5's GPU through PyTorch's MPS:

| Model | Device | p50 latency | p90 latency | RTFx |
|---|---|---|---|---|
| `klab-asr-v1.0` | Apple M5 | 0.035 s | 0.054 s | 241 |
| `klab-asr-v1.0` | RTX 2080 | 0.058 s | 0.098 s | 136 |
| NeMo, FP32 | Apple M5 | 0.184 s | 0.330 s | 48 |

NeMo takes 11.4 s to load the model and 8.95 GiB of memory at its peak on the M5; speech.cpp takes 0.2 s and 0.75 GiB.
