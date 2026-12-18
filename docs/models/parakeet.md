# Parakeet

This page describes speech.cpp's port of NVIDIA's Parakeet, NVIDIA NeMo
[FastConformer](https://arxiv.org/abs/2305.05084) recognizers that write the text of Japanese speech or of 25 European
languages, and of DeNA's fine-tune of the Japanese one for the replies of a voice dialogue.

| Name | Upstream | Languages | File |
|---|---|---|---|
| `parakeet-tdt_ctc-0.6b-ja` | [nvidia/parakeet-tdt_ctc-0.6b-ja](https://huggingface.co/nvidia/parakeet-tdt_ctc-0.6b-ja) | ja | `parakeet-tdt_ctc-0.6B-ja-Q8_0.gguf`, 0.66 GB |
| `parakeet-tdt-0.6b-v3` | [nvidia/parakeet-tdt-0.6b-v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) | 25 European languages, with punctuation and capitals | `parakeet-tdt-0.6B-v3-F16.gguf`, 1.26 GB |
| `parakeet-tdt_ctc-0.6b-ja-dialogue` | [dena-ai/parakeet-tdt_ctc-0.6b-ja-dialogue](https://huggingface.co/dena-ai/parakeet-tdt_ctc-0.6b-ja-dialogue) | ja, with punctuation | `parakeet-tdt_ctc-0.6B-ja-dialogue-Q8_0.gguf`, 0.66 GB |

```sh
speech asr parakeet-tdt_ctc-0.6b-ja utterance.wav                       # the text on stdout
speech asr parakeet-tdt-0.6b-v3 --timestamps utterance.wav              # with the times of its segments
speech asr parakeet-tdt_ctc-0.6b-ja-dialogue --vad silero-vad reply.wav  # a reply in a voice dialogue
speech asr parakeet-tdt_ctc-0.6b-ja --vad silero-vad meeting.wav        # a recording of minutes, by its regions of speech
speech worker parakeet-tdt_ctc-0.6b-ja                                  # a recognition worker
speech serve parakeet-tdt-0.6b-v3                                       # POST /v1/audio/transcriptions
```

## What it does

- Each model writes the text NeMo's `transcribe()` writes by default, with greedy decoding.
- A request is recognized whole, however long. The models attend over the whole request, so their time and memory grow
  with the square of its length.
- A long stretch that holds several sentences loses whole sentences, as in NeMo itself: on minutes of Common Voice ja
  clips joined with pauses, `parakeet-tdt_ctc-0.6b-ja` dropped 266 of 600 sentences. Recognize a long recording by the
  regions where someone speaks, with `--vad silero-vad` or the server's `chunking_strategy`.
- `parakeet-tdt-0.6b-v3` finds the language of the audio itself. Its languages are those of its model card: `bg` `cs`
  `da` `de` `el` `en` `es` `et` `fi` `fr` `hr` `hu` `it` `lt` `lv` `mt` `nl` `pl` `pt` `ro` `ru` `sk` `sl` `sv` `uk`.
- `parakeet-tdt_ctc-0.6b-ja-dialogue` is DeNA's fine-tune for the replies of a voice dialogue. It writes backchannels,
  short replies and numbers more accurately, and writes nothing for audio that holds only noise. DeNA measured it behind
  Silero VAD, which `--vad silero-vad` and the server's `server_vad` run.
- On a GPU, the encoder runs on the GPU and the decoding where `decode_on_cpu` says. The first request that decodes on
  the CPU copies the weights the decoding reads into the CPU's memory and keeps them: 12 MB for the Q8_0 file of
  `parakeet-tdt_ctc-0.6b-ja`, and 35 MB for the F16 file of `parakeet-tdt-0.6b-v3`. The CPU then computes with
  `--threads`. Its arithmetic differs from the GPU's, so a long recording can come out a word different where two words
  score almost the same.

Not supported: the CTC head of `parakeet-tdt_ctc-0.6b-ja` and `parakeet-tdt_ctc-0.6b-ja-dialogue`, which NeMo does not
decode with by default.

## Options

| Option | Default | Notes |
|---|---|---|
| `language` | `auto` | one of the model's languages. The models are not told it; it is only checked |
| `timestamps` | false | add the tokens and segments with their times in seconds. A segment ends at a full stop, a question mark or an exclamation mark |
| `decode_on_cpu` | true for Q8_0 and K-quant files, false for F16 and F32 | for a model on a GPU, decode on the CPU (true) or on the GPU (false). A model on the CPU decodes there either way |

## Accuracy

Every stage is checked against NeMo's tensors on utterances of FLEURS' test split, on an Apple M5:

| Check | Result |
|---|---|
| `parakeet-tdt_ctc-0.6b-ja`, 3 ja_jp utterances, 6 to 26 s, on the CPU in F32 and F16 and on Metal | NeMo's text on all three |
| `parakeet-tdt-0.6b-v3`, 12 utterances of en_us, de_de, fr_fr and es_419, 6 to 23 s, on the CPU in F32 and F16 and on Metal | NeMo's text on all twelve |
| `parakeet-tdt_ctc-0.6b-ja-dialogue`, 3 ja_jp utterances, 6 to 26 s, on the CPU in F32 and on Metal | NeMo's text on all three |

The times of tokens and segments are NeMo's exactly with F32 weights, and with F16 weights decoding on Metal. Decoding
on the CPU with F16 weights, a token can fall one frame (80 ms) from NeMo's where two frames score almost the same.

Japanese recognition is measured on [asr-ja-bench](https://huggingface.co/datasets/third-intelligence/asr-ja-bench)
v1.1: the 18,318 utterances (23.4 hours) of five public test sets (JSUT, JVNV, TEDxJP-10K, FLEURS and SpeechBSD), each
heard whole and scored with jacer 1.2.0 as Haas-ja-v1.0's card scores it, each set's CER weighted by its hours. Measured
on the M5 as well, the Parakeet models give the same CER within 0.01 points.

The CER on asr-ja-bench of the file each name fetches, with the CER that accepts other spellings of the same words in
parentheses; and the WER of `parakeet-tdt-0.6b-v3` in F16 on 300 English utterances of FLEURS on the M5, which is 8.78%
on the RTX 2080:

| Model | CER on asr-ja-bench | WER on FLEURS en |
|---|---|---|
| `parakeet-tdt_ctc-0.6b-ja` | 7.23% (3.93%) | - |
| `parakeet-tdt-0.6b-v3` | - | 8.76% |
| `parakeet-tdt_ctc-0.6b-ja-dialogue` | 6.59% (3.86%) | - |

DeNA's model card measures what the dialogue fine-tune was made for: backchannels, conversational sentences and noise.

## Weight types

Each model comes in five types; `NAME:TYPE` fetches one (`speech asr parakeet-tdt-0.6b-v3:q8_0`). In the Q6_K, Q5_K
and Q4_K files the prediction network and the joint stay Q8_0.

The error is the CER on asr-ja-bench as in [Accuracy](#accuracy), with the CER that accepts other spellings after the
slash, or for `parakeet-tdt-0.6b-v3` the WER on FLEURS en; the memory is the process's peak on the M5, whose GPU shares
it, the VRAM the video memory in use on the RTX 2080, and the RTFx the seconds of audio over the seconds they took, so
that larger is faster:

| Model | Type | File | Error | Memory, M5 | VRAM, RTX 2080 | RTFx, M5 / RTX 2080 |
|---|---|---|---|---|---|---|
| `parakeet-tdt_ctc-0.6b-ja` | F16 | 1.24 GB | 7.23% / 3.93% | 1.28 GiB | 1.23 GiB | 113 / 80 |
| `parakeet-tdt_ctc-0.6b-ja` | Q8_0 | 0.66 GB | 7.23% / 3.93% | 0.74 GiB | 0.69 GiB | 143 / 74 |
| `parakeet-tdt_ctc-0.6b-ja` | Q6_K | 0.51 GB | 7.23% / 3.94% | 0.60 GiB | 0.56 GiB | 136 / 80 |
| `parakeet-tdt_ctc-0.6b-ja` | Q5_K | 0.43 GB | 7.20% / 3.92% | 0.53 GiB | 0.48 GiB | 130 / 79 |
| `parakeet-tdt_ctc-0.6b-ja` | Q4_K | 0.36 GB | 7.50% / 4.01% | 0.45 GiB | 0.41 GiB | 143 / 73 |
| `parakeet-tdt-0.6b-v3` | F16 | 1.26 GB | 8.76% | 1.31 GiB | 1.35 GiB | 151 / 97 |
| `parakeet-tdt-0.6b-v3` | Q8_0 | 0.67 GB | 9.04% | 0.77 GiB | 0.80 GiB | 195 / 95 |
| `parakeet-tdt-0.6b-v3` | Q6_K | 0.52 GB | 8.87% | 0.63 GiB | 0.67 GiB | 181 / 100 |
| `parakeet-tdt-0.6b-v3` | Q5_K | 0.44 GB | 9.12% | 0.56 GiB | 0.60 GiB | 177 / 94 |
| `parakeet-tdt-0.6b-v3` | Q4_K | 0.36 GB | 9.51% | 0.49 GiB | 0.52 GiB | 193 / 92 |
| `parakeet-tdt_ctc-0.6b-ja-dialogue` | F16 | 1.24 GB | 6.58% / 3.86% | 1.30 GiB | - | - |
| `parakeet-tdt_ctc-0.6b-ja-dialogue` | Q8_0 | 0.66 GB | 6.59% / 3.86% | 0.76 GiB | - | - |
| `parakeet-tdt_ctc-0.6b-ja-dialogue` | Q6_K | 0.51 GB | 6.61% / 3.88% | 0.62 GiB | - | - |
| `parakeet-tdt_ctc-0.6b-ja-dialogue` | Q5_K | 0.43 GB | 6.60% / 3.87% | 0.54 GiB | - | - |
| `parakeet-tdt_ctc-0.6b-ja-dialogue` | Q4_K | 0.36 GB | 6.63% / 3.93% | 0.47 GiB | - | - |

The dialogue model runs at the speed of the model it was fine-tuned from.

## Speed

speech-bench, one request at a time, with the file each name fetches: `parakeet-tdt_ctc-0.6b-ja` on the 4,483
utterances of Common Voice 8.0's Japanese test set, and `parakeet-tdt-0.6b-v3` on 300 English utterances of FLEURS:

| Model | Device | p50 latency | p90 latency | RTFx |
|---|---|---|---|---|
| `parakeet-tdt_ctc-0.6b-ja` | Apple M5 | 0.025 s | 0.032 s | 149 |
| `parakeet-tdt_ctc-0.6b-ja` | RTX 2080 | 0.047 s | 0.071 s | 81 |
| `parakeet-tdt-0.6b-v3` | Apple M5 | 0.050 s | 0.076 s | 152 |
| `parakeet-tdt-0.6b-v3` | RTX 2080 | 0.083 s | 0.113 s | 99 |
