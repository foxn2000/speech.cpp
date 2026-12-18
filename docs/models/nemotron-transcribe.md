# Nemotron 3.5 Transcribe

This page describes speech.cpp's port of NVIDIA's
[Nemotron 3.5 Transcribe](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B), a speech model of 30B
parameters with 4B active, which writes speech word for word in 40 languages, can be told the names and terms the audio
holds, and tells who speaks and when each word is said.

| Name | Upstream | Languages | File |
|---|---|---|---|
| `nemotron-3.5-transcribe` | [nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B) | 40 languages, with punctuation and capitals | `NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-IQ4_NL.gguf`, 19.0 GB |

```sh
speech asr nemotron-3.5-transcribe meeting.wav                    # the text on stdout
speech asr nemotron-3.5-transcribe --prompt "Nemotron, FLEURS" meeting.wav   # with the terms the audio holds
speech asr nemotron-3.5-transcribe --speakers meeting.wav         # FILE, START, END, SPEAKER, TEXT
speech asr nemotron-3.5-transcribe --timestamps --format json meeting.wav   # each word with its times
speech asr nemotron-3.5-transcribe --vad silero-vad --diarize nemotron-3-diarization meeting.wav
speech serve nemotron-3.5-transcribe silero-vad                  # POST /v1/audio/transcriptions, with "prompt"
```

## What it does

- It writes what the model card's verbatim instruction asks: the words as spoken, fillers and repetitions included,
  with punctuation and capitals, in the language spoken, which may change within a recording. It does not translate.
- It writes the text NeMo's `SALMAutomodel.generate()` writes with greedy decoding, after the model card's guard against
  loops: a character repeated more than 20 times, or a block repeated 20 times or more, is kept once. A text that falls
  into such a loop ends there, and its stop is `model_limit`.
- It takes up to an hour of audio at once.
- It names no language in the result.
- Its languages are `ar` `bg` `bn` `cs` `da` `de` `el` `en` `es` `et` `fi` `fr` `he` `hi` `hr` `hu` `id` `it` `ja`
  `ko` `lt` `lv` `mr` `mt` `nl` `pl` `pt` `ro` `ru` `sk` `sl` `sv` `ta` `te` `th` `tl` `tr` `uk` `vi` `zh`.
- Where the alignment cannot time the text, the result keeps the text, has no tokens and no segments, and says why
  (`speech_result_untimed()`, `"untimed"` in JSON). This happens with a character the CTC head cannot spell, such as 鬱
  or full-width digits, a speaker the model wrote whose voice the speaker branch does not hear, more words than the
  audio holds, and Thai, whose words are not segmented.
- On near silence the model can write words no one said, as the official implementation does: on a quiet recording of
  noise, it wrote `Um, I think I'm gonna go- go ahead and start with the first one.` Give it the regions where someone
  speaks (`--vad silero-vad`) for recordings with long silences.

Not supported: the card's other tasks (translation, questions about the audio and instructions of one's own), and its
multi-token prediction, which speeds up decoding on a GPU server.

## Devices and memory

The model needs its whole file in memory and, from its load, about 2.0 GB more for the keys and values of an hour of
audio and the buffers of its largest graphs.

- A GPU that holds the whole model computes it all, as an Apple M5 with 32 GB does with the IQ4_NL file: 18.3 GiB of
  Metal's memory at the load, and 18.4 GiB through an hour of audio.
- A GPU that does not hold it keeps the experts of as many layers as its free memory holds, beside the rest of the
  model and what the largest request needs. The CPU computes the experts of the other layers with the load's threads
  (`--threads`). In IQ4_NL the model then needs about 3.7 GB free on the GPU for its weights outside the experts
  (1.7 GB), the caches and the graphs, and each of its 23 layers of experts takes 0.72 GB more on the GPU or in the
  CPU's memory. The load says so:

  ```
  Nemotron 3.5 Transcribe computes the experts of 18 of its 23 layers of experts on the CPU, since Vulkan0 holds those of 5 beside the rest of the model; a GPU with more memory free runs it faster
  ```

- To refuse such a load's requests instead, set `experts_on_cpu` to false ([Options](#options)).

## Options

| Option | Default | Notes |
|---|---|---|
| `prompt` | `""` | names and terms the audio may hold, as the card's contextual transcription takes them: `Nemotron, FLEURS`. Not with `speakers` |
| `speakers` | `false` | ask with the card's prompt for speaker tags. The tags leave the text, and each segment carries its speaker, numbered from 0 in the order they first speak. A segment ends where the speaker changes or a sentence ends |
| `timestamps` | `false` | give each token its start and end in seconds, to the millisecond, and segments. A token is a word, or a letter or number of Japanese or Chinese, with the spaces before it and the marks after it, so the tokens joined are the text, in its order, where two speakers' words may overlap in time |
| `language` | `auto` | one of the 40 languages, a region or script of one, or `auto`. It is checked and steers nothing: the model writes the language spoken |
| `experts_on_cpu` | `true` | `false` refuses a request to a model whose GPU leaves some of its experts to the CPU, for a caller that wants the GPU's speed or nothing ([Devices and memory](#devices-and-memory)) |

## Accuracy

Every stage is checked against NeMo's official modules and Transformers' NemotronH on an Apple M5, on seven requests
made of FLEURS clips (a Japanese and an English utterance, a meeting of 98 s with five voices, and quiet noise) with the
card's instructions:

| Check | Result |
|---|---|
| The audio's rows the language model takes | 79.2 dB SNR on the CPU in F32, 52.3 dB on Metal in F32 |
| The language model's 52 layers, each from its own input | 115.4 dB over the prompt and 97.4 dB decoding on the CPU in F32; 67.8 dB and 74.0 dB on Metal in F32 |
| The recognition of the five requests of the verbatim and contextual instructions | the official tokens and text of every one |
| The times, against NeMo's alignment of the same requests' transcripts, the meeting's with speaker tags and five changed to fail or to move a speaker | NeMo's values at every stage of the alignment; from the audio, NeMo's times for every one of 2,573 words on the CPU, and 10 differ on Metal |

Where two of a layer's experts score within float32's rounding of each other, the port may choose the other, as the
official code may on another machine; the checks leave out such rows, 45 of 76,521 on the CPU and 1,550 on Metal.

Japanese recognition is measured on [asr-ja-bench](https://huggingface.co/datasets/third-intelligence/asr-ja-bench)
v1.1: the 18,318 utterances (23.4 hours) of five public test sets (JSUT, JVNV, TEDxJP-10K, FLEURS and SpeechBSD), each
heard whole and scored with jacer 1.2.0 as Haas-ja-v1.0's card scores it, each set's CER weighted by its hours.

The CER on asr-ja-bench in IQ4_NL, the type the name fetches, with the CER that accepts other spellings of the same
words in parentheses:

| Model | CER on asr-ja-bench |
|---|---|
| `nemotron-3.5-transcribe` | 7.17% (5.00%) |

## Weight types

The model comes in three types; `nemotron-3.5-transcribe` fetches IQ4_NL, and `NAME:TYPE` another
(`speech asr nemotron-3.5-transcribe:q8_0`). There are no Q6_K, Q5_K and Q4_K files; IQ4_NL, of 4.5 bits a weight,
takes their place.

The CER is on asr-ja-bench as in [Accuracy](#accuracy), with the CER that accepts other spellings after the slash. On
an H100 with Vulkan, the WER is on the first 100 utterances of FLEURS' English test set, trimmed to the voice, and the
GPU's memory and the RTFx, the seconds of audio over the seconds they took, so that larger is faster, on the first 100
of its Japanese test set:

| Model | Type | File | CER | WER on FLEURS en | GPU memory, H100 | RTFx, H100 |
|---|---|---|---|---|---|---|
| `nemotron-3.5-transcribe` | F16 | 67.4 GB | 6.91% / 4.75% | 8.73% | 61.6 GiB | 17 |
| `nemotron-3.5-transcribe` | Q8_0 | 35.8 GB | 6.96% / 4.80% | 8.64% | 33.4 GiB | 23 |
| `nemotron-3.5-transcribe` | IQ4_NL | 19.0 GB | 7.17% / 5.00% | 8.77% | 18.4 GiB | 24 |

On an Apple M5 with Metal, the IQ4_NL file gives a WER of 8.68% on FLEURS en.

## Speed

speech-bench, one utterance at a time through the worker, in IQ4_NL, on the first 100 utterances of FLEURS' Japanese
and English test sets and of Common Voice 8.0's Japanese test set, trimmed to the voice:

| Device | Set | p50 latency | RTFx |
|---|---|---|---|
| Apple M5 (32 GB), Metal | FLEURS ja | 1.29 s | 7.0 |
| Apple M5 (32 GB), Metal | Common Voice ja | 0.61 s | 5.4 |
| Apple M5 (32 GB), Metal | FLEURS en | 0.88 s | 8.5 |
| H100 (80 GB), Vulkan | FLEURS ja | 0.39 s | 24 |
| H100 (80 GB), Vulkan | Common Voice ja | 0.22 s | 13 |
| H100 (80 GB), Vulkan | FLEURS en | 0.29 s | 26 |

The process's peak memory on the M5 is 17.2 GiB, and the load takes 5 to 6 s on the M5 and 7 s on the H100. A
recognition writes a token at a time, so a short utterance with many words takes longest for its length.

On an RTX 2080 (8 GB) with Vulkan and an i9-9900K, which leaves the experts of 18 of the 23 layers to the CPU,
`speech asr` wrote 9 s of English in 3.2 s and a 98 s meeting in 46 s, RTFx 2.8 and 2.1, with 6.1 GiB of the GPU's
memory and 13 GB of the CPU's for the experts, after a load of 40 to 48 s.

The first request after a GPU's driver first meets the model, after an install or a driver update, also waits for its
shaders to compile: 5 to 11 s on the H100.
