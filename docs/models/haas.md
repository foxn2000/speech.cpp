# Haas

This page describes speech.cpp's port of Third Intelligence's Haas, an NVIDIA NeMo
[FastConformer](https://arxiv.org/abs/2305.05084) recognizer that writes the text of Japanese speech with punctuation
and takes a custom vocabulary, and of DeNA's fine-tune of it for the replies of a voice dialogue.

| Name | Upstream | Languages | File |
|---|---|---|---|
| [Haas-ja-v1.5](#haas-ja-v15) | [Holy-fox/haas-ja-v1.5-GGUF](https://huggingface.co/Holy-fox/haas-ja-v1.5-GGUF) | ja, with punctuation | `Haas-616M-ja-v1.5-Q8_0.gguf`, 0.66 GB |
| `haas-ja-v1.0` | [third-intelligence/Haas-ja-v1.0](https://huggingface.co/third-intelligence/Haas-ja-v1.0) | ja, with punctuation | `Haas-616M-ja-v1.0-Q8_0.gguf`, 0.66 GB |
| `haas-ja-v1.0-dialogue` | [dena-ai/Haas-ja-v1.0-dialogue](https://huggingface.co/dena-ai/Haas-ja-v1.0-dialogue) | ja, with punctuation | `Haas-616M-ja-dialogue-v1.0-Q8_0.gguf`, 0.66 GB |

```sh
speech asr haas-ja-v1.0 utterance.wav                              # the text on stdout
speech asr haas-ja-v1.0 --timestamps utterance.wav                 # Japanese with punctuation, with times
speech asr haas-ja-v1.0 --keywords $'Haas=ハース\nAIモデル' talk.wav    # with a custom vocabulary of two keywords
speech asr haas-ja-v1.0-dialogue --vad silero-vad reply.wav        # a reply in a voice dialogue
speech worker haas-ja-v1.0                                         # a recognition worker
speech serve haas-ja-v1.0                                          # POST /v1/audio/transcriptions
```

## Haas-ja-v1.5

Download the [Haas-ja-v1.5 GGUF](https://huggingface.co/Holy-fox/haas-ja-v1.5-GGUF) and pass its local
path to a build of this fork with Haas-ja-v1.5 support.

```sh
hf download Holy-fox/haas-ja-v1.5-GGUF Haas-616M-ja-v1.5-Q8_0.gguf --local-dir models \
    --revision e15adeb0457df44b70fa6b0d3dfcd61d1126b516
model=models/Haas-616M-ja-v1.5-Q8_0.gguf
speech asr "$model" talk.wav
speech asr "$model" --transcript-mode intended talk.wav
speech asr "$model" --streaming --chunk-len 2 --chunk-right-context 8 talk.wav
speech asr "$model" --keywords "Haas=ハース" talk.wav
```

The default, `verbatim`, keeps fillers and repetitions. In `intended` mode the model itself can leave them out
and correct false starts. Check the recording when the exact wording matters.

To focus on one speaker, supply a voiceprint from a compatible speaker encoder. Save its unit vector as
192 little-endian float32 values in a raw file.

```sh
speech asr "$model" --voiceprint @me.f32 --transcript-mode intended talk.wav
```

Keep the recording and voiceprint private. The command above reads the 768 bytes of `me.f32`.
For the C API, encode those bytes in standard base64 without line breaks. Set
`SPEECH_OPT_VOICEPRINT` and `SPEECH_OPT_TRANSCRIPT_MODE` with `speech_request_set_string()`. An empty voiceprint
turns focus off. Other voices may still be heard, especially when they sound alike.

With `streaming` on, the encoder hears a window at a time with up to 70 frames of past speech. It advances by
`chunk_len` frames and looks ahead by `chunk_right_context` frames. Each frame is 80 ms. The default window
needs 800 ms of audio for its first step. Shorter lookahead can cost accuracy. Each request starts a new sequence
and returns the transcript when the request ends.

## What it does

- Each model writes the text NeMo's `transcribe()` writes by default, with greedy decoding. Haas writes a rare
  character that its vocabulary lacks from its UTF-8 bytes, as its tokenizer does.
- By default the models attend over the whole request, so their time and memory grow
  with the square of its length.
- A long stretch that holds several sentences loses whole sentences, as in NeMo itself. Recognize a long recording by
  the regions where someone speaks, with `--vad silero-vad` or the server's `chunking_strategy`.
- `haas-ja-v1.0-dialogue` is DeNA's fine-tune for the replies of a voice dialogue. It writes backchannels, short replies
  and numbers more accurately, and writes nothing for audio that holds only noise. DeNA measured it behind Silero VAD,
  which `--vad silero-vad` and the server's `server_vad` run.
- On a GPU, the encoder runs on the GPU and the decoding where `decode_on_cpu` says. The first request that decodes on
  the CPU copies the weights the decoding reads into the CPU's memory and keeps them. The CPU then computes with
  `--threads`. Its arithmetic differs from the GPU's, so a long recording can come out a word different where two words
  score almost the same.

Not supported: `transcribe_longform()` of Haas's Python package; recognize a long recording by its regions instead.

## A custom vocabulary

The Haas models take the custom vocabulary of Haas's Python package, Haas-ASR. You list names and terms the model
rarely heard in training in `keywords`, and it then recognizes them more often and writes them as given:

- The decoding boosts each keyword's readings and written form. The text then writes each keyword it holds in its
  written form, whether the model wrote it in hiragana or katakana, full-width or not, and in any case or spacing. The
  result is Haas-ASR's text for the same words.
- Boosting can also change text where no listed word was said. As in Haas-ASR, audio without speech is not boosted, and
  `keywords_guard` keeps a change only where it holds a whole keyword. List only the keywords you need: each adds a
  small chance that a word is written where it was not said.
- A recognition with keywords gives its text alone, without times.
- Over HTTP, OpenAI's `keywords` array carries one keyword with its readings in each string
  ([server.md](../server.md)).

Files of Haas from before speech.cpp 0.9.4 hold no vocabulary; fetch the file again (`speech pull haas-ja-v1.0`) to
use one.

## Options

| Option | Default | Notes |
|---|---|---|
| `language` | `auto` | `ja` or `auto`. The model is not told it; it is only checked |
| `timestamps` | false | add the tokens and segments with their times in seconds. A segment ends at a full stop, a question mark or an exclamation mark. Refused with `keywords` |
| `decode_on_cpu` | true for v1.5 and for quantized v1.0 files | for a model on a GPU, decode on the CPU (true) or on the GPU (false). A model on the CPU decodes there either way |
| `transcript_mode` | `verbatim` | v1.5 also takes `intended` to omit fillers and repetitions |
| `voiceprint` | `""` | v1.5 follows the speaker of this unit vector of 192 little-endian float32 values in base64 |
| `streaming` | false | v1.5 encodes successive windows of the request |
| `chunk_len`, `chunk_right_context` | 2, 8 | with v1.5 streaming, advance by 1 to 13 frames and look ahead by 0 to 13 |
| `keywords` | `""` | the custom vocabulary, one keyword a line: its written form, then `=` and the readings Haas would write for it, usually in kana (`Haas=ハース,ハウス`). A keyword Haas already writes as listed needs no readings (`AIモデル`) |
| `keywords_alpha` | 2 | how strongly the keywords are boosted. For v1.5 the default falls from 2 at 20 distinct words to 1.25 at 500. An explicit value overrides it |
| `keywords_guard` | true | also decode without the keywords, and keep a change the keywords made only where it holds a whole keyword |

## Accuracy

For v1.5 the F32 encoder, projection and decoder were checked against reference tensors.
All 90 greedy tokens across four cases matched on CPU and Metal, including intended mode and an overlapping
pair of voices with focus. The first eight recordings in the FLEURS Japanese test archive (90.90 s) gave six
edits in 366 characters on all six weight types, after NFKC and removal of punctuation and whitespace.
This small sample checks the conversion. It cannot establish equal accuracy across weight types.

For v1.0 every stage is checked against NeMo's tensors on utterances of FLEURS' test split, on an Apple M5:

| Check | Result |
|---|---|
| `haas-ja-v1.0`, 5 ja_jp utterances, 6 to 26 s, two of them with characters it writes from their bytes, on the CPU in F32 and F16 and on Metal | NeMo's text on all five |
| `haas-ja-v1.0-dialogue`, 11 ja_jp utterances, 6 to 26 s, on the CPU in F32 and on Metal | NeMo's text on all eleven |

The times of tokens and segments are NeMo's exactly with F32 weights, and with F16 weights decoding on Metal. Decoding
on the CPU with F16 weights, a token can fall one frame (80 ms) from NeMo's where two frames score almost the same.

Japanese recognition is measured on [asr-ja-bench](https://huggingface.co/datasets/third-intelligence/asr-ja-bench)
v1.1: the 18,318 utterances (23.4 hours) of five public test sets (JSUT, JVNV, TEDxJP-10K, FLEURS and SpeechBSD), each
heard whole and scored with jacer 1.2.0 as Haas-ja-v1.0's card scores it, each set's CER weighted by its hours. Measured
on the M5 as well, the Haas models give the same CER within 0.01 points.

The CER on asr-ja-bench of the file each name fetches, with the CER that accepts other spellings of the same words in
parentheses:

| Model | CER on asr-ja-bench |
|---|---|
| `haas-ja-v1.0` | 6.13% (3.85%) |
| `haas-ja-v1.0-dialogue` | 6.71% (4.54%) |

DeNA's model card measures what the dialogue fine-tune was made for: backchannels, conversational sentences and noise.

## Weight types

Each model comes in five types; `NAME:TYPE` fetches one (`speech asr haas-ja-v1.0:q4_k`). In the Q6_K, Q5_K and Q4_K
files the prediction network and the joint stay Q8_0.

The CER is on asr-ja-bench as in [Accuracy](#accuracy), with the CER that accepts other spellings after the slash; the
memory is the process's peak on the M5, whose GPU shares it, the VRAM the video memory in use on the RTX 2080, and the
RTFx the seconds of audio over the seconds they took, so that larger is faster:

| Model | Type | File | CER | Memory, M5 | VRAM, RTX 2080 | RTFx, M5 / RTX 2080 |
|---|---|---|---|---|---|---|
| `haas-ja-v1.0` | F16 | 1.23 GB | 6.12% / 3.85% | 1.29 GiB | 1.32 GiB | 169 / 98 |
| `haas-ja-v1.0` | Q8_0 | 0.66 GB | 6.13% / 3.85% | 0.74 GiB | 0.78 GiB | 205 / 98 |
| `haas-ja-v1.0` | Q6_K | 0.51 GB | 6.12% / 3.85% | 0.61 GiB | 0.65 GiB | 192 / 99 |
| `haas-ja-v1.0` | Q5_K | 0.43 GB | 6.12% / 3.86% | 0.53 GiB | 0.58 GiB | 190 / 96 |
| `haas-ja-v1.0` | Q4_K | 0.35 GB | 6.16% / 3.90% | 0.46 GiB | 0.50 GiB | 205 / 90 |
| `haas-ja-v1.0-dialogue` | F16 | 1.23 GB | 6.70% / 4.53% | 1.29 GiB | - | - |
| `haas-ja-v1.0-dialogue` | Q8_0 | 0.66 GB | 6.71% / 4.54% | 0.74 GiB | - | - |
| `haas-ja-v1.0-dialogue` | Q6_K | 0.51 GB | 6.71% / 4.53% | 0.61 GiB | - | - |
| `haas-ja-v1.0-dialogue` | Q5_K | 0.43 GB | 6.71% / 4.55% | 0.54 GiB | - | - |
| `haas-ja-v1.0-dialogue` | Q4_K | 0.35 GB | 6.69% / 4.50% | 0.47 GiB | - | - |

The dialogue model runs at the speed of the model it was fine-tuned from.

## Speed

speech-bench, on the 650 utterances of FLEURS' Japanese test split, one at a time, with the file the name fetches:

| Model | Device | p50 latency | p90 latency | RTFx |
|---|---|---|---|---|
| `haas-ja-v1.0` | Apple M5 | 0.042 s | 0.063 s | 205 |
| `haas-ja-v1.0` | RTX 2080 | 0.097 s | 0.130 s | 98 |
