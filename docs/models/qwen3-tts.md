# Qwen3-TTS

Qwen's Qwen3-TTS CustomVoice models speak ten languages with nine named speakers and pass their audio as they make it.

| Name | Upstream | Languages | File |
|---|---|---|---|
| `qwen3-tts-0.6b` | [Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice) | 10 languages | `Qwen3-TTS-12Hz-0.6B-CustomVoice-Q8_0.gguf`, 1.21 GB |
| `qwen3-tts-1.7b` | [Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice) | 10 languages | `Qwen3-TTS-12Hz-1.7B-CustomVoice-Q8_0.gguf`, 2.29 GB |

```sh
speech tts qwen3-tts-0.6b --voice ono_anna --language ja -o out.wav "明日の東京は晴れです。"
speech tts qwen3-tts-1.7b --voice ryan --instructions "Speak slowly and softly." -o out.wav "Good night."
speech worker qwen3-tts-0.6b         # behind the worker protocol
speech serve qwen3-tts-0.6b          # behind OpenAI's speech API
```

## What it does

- It speaks with the model's nine speakers ([models.md](../models.md#voices)). The 1.7B model also follows an
  instruction of how to speak.
- Audio starts as soon as the first frame of 0.08 s is made and keeps coming in small chunks, so a player can start on
  the first chunk. The chunks join without artifacts.
- The same request with the same seed gives the same samples.
- A long text costs memory in proportion to its length.
- The model has no control of its rate or length, so `speed`, `duration_scale` and `seconds` are refused.

Not supported: voice cloning and VoiceDesign, which are other Qwen3-TTS models.

## Options

| Option | Default | Notes |
|---|---|---|
| `voice` | required | one of the nine speakers |
| `language` | `auto` | `de` `en` `es` `fr` `it` `ja` `ko` `pt` `ru` `zh`; it steers the model |
| `seed` | drawn | 0 to 2^53 - 1 |
| `max_seconds` | none | stops the speech at this length; the model stops by itself at 655 s, and the result says which limit stopped it |
| `instructions` | `""` | 1.7B only: how to speak, in words (`怒った口調で`, "Speak slowly and softly.") |
| `do_sample` | true | draw each token, or take the most likely one; when false, `top_k`, `top_p` and `temperature` are refused |
| `top_k` | 50 | the most likely tokens a draw keeps; 0 keeps all |
| `top_p` | 1 | the smallest set of tokens whose probability reaches it |
| `temperature` | 0.9 | what the logits are divided by |
| `repetition_penalty` | 1.05 | how much a token already taken is held back |
| `code_predictor_do_sample`, `code_predictor_top_k`, `code_predictor_top_p`, `code_predictor_temperature` | true, 50, 1, 0.9 | the same for the code predictor |

The sampling options take transformers' names, and their defaults are the official ones.

## Accuracy

Every stage is checked against the official implementation's tensors:

| Check | Result |
|---|---|
| Codec decoder, CPU, F32 | 114 dB SNR from the official decoder |
| Codec decoder in a synthesis's chunks against the whole utterance | 132 dB SNR in F32 on the CPU, 64 dB with a Q8_0 file on Metal |
| Talker and code predictor, F32, CPU and Metal | the official choice on every frame; greedy decoding gives the official frames |
| Tokenizer | the official tokens on 27 texts, and the official text of 1191 sequences of ids |

The CER of speech-bench's 20 Japanese sentences (`prompts/speak-ja-JP.json`), spoken by `ono_anna` with seeds 1 and 2
in Q8_0, as `qwen3-asr-1.7b` hears them:

| Model | CER, M5 / RTX 2080 |
|---|---|
| `qwen3-tts-0.6b` | 8.1% / 8.5% |
| `qwen3-tts-1.7b` | 4.5% / 4.9% |

## Weight types

Each model comes in four types, and `NAME:TYPE` fetches one (`speech tts qwen3-tts-0.6b:q6_k`).

speech-bench's 20 Japanese sentences spoken by `ono_anna` with seed 1, on an Apple M5 with Metal and an RTX 2080 with
Vulkan: the CER is of the speech as `qwen3-asr-1.7b` hears it, the memory the process's peak on the M5, whose GPU shares
it, the VRAM the video memory in use on the RTX 2080, and the RTFx the seconds of audio over the seconds they took, so
larger is faster.

| Model | Type | File | CER, M5 / RTX 2080 | Memory, M5 | VRAM, RTX 2080 | RTFx, M5 / RTX 2080 |
|---|---|---|---|---|---|---|
| `qwen3-tts-0.6b` | Q8_0 | 1.21 GB | 7.3% / 12.6% | 1.37 GB | 1.33 GB | 3.9 / 5.0 |
| `qwen3-tts-0.6b` | Q6_K | 0.99 GB | 7.0% / 6.1% | 1.16 GB | 1.11 GB | 4.4 / 5.4 |
| `qwen3-tts-0.6b` | Q5_K | 0.87 GB | 8.3% / 6.3% | 1.03 GB | 0.99 GB | 4.8 / 5.9 |
| `qwen3-tts-0.6b` | Q4_K | 0.76 GB | 11.1% / 14.8% | 0.92 GB | 0.88 GB | 5.4 / 6.1 |
| `qwen3-tts-1.7b` | Q8_0 | 2.29 GB | 5.5% / 6.3% | 2.46 GB | 2.41 GB | 2.7 / 4.1 |
| `qwen3-tts-1.7b` | Q6_K | 1.82 GB | 4.3% / 4.2% | 1.99 GB | 1.94 GB | 3.1 / 4.6 |
| `qwen3-tts-1.7b` | Q5_K | 1.57 GB | 4.5% / 9.3% | 1.74 GB | 1.69 GB | 3.6 / 5.2 |
| `qwen3-tts-1.7b` | Q4_K | 1.33 GB | 6.5% / 6.1% | 1.49 GB | 1.45 GB | 4.0 / 5.6 |

The CER of one type moves by a few points from seed to seed and between the two machines, so only a larger difference,
such as the 0.6B model's Q4_K, tells two types apart.

## Speed

speech-bench's 20 Japanese sentences spoken by `ono_anna` with seeds 1 and 2, one request at a time through the worker,
in Q8_0. The time to first audio is the time to the first chunk.

| Model | Device | Time to first audio, p50 | Time to first audio, p90 | RTFx |
|---|---|---|---|---|
| `qwen3-tts-0.6b` | Apple M5, Metal | 0.029 s | 0.036 s | 3.7 |
| `qwen3-tts-0.6b` | RTX 2080, Vulkan | 0.029 s | 0.064 s | 5.0 |
| `qwen3-tts-1.7b` | Apple M5, Metal | 0.041 s | 0.059 s | 2.6 |
| `qwen3-tts-1.7b` | RTX 2080, Vulkan | 0.041 s | 0.106 s | 4.1 |

- On the RTX 2080 the time to first audio grows with the text: the three long sentences give theirs after 0.07 to
  0.08 s with the 0.6B model and 0.10 to 0.11 s with the 1.7B model, the others after 0.03 s and 0.04 s.
- The 0.6B model often begins its speech with silence, so the voice is heard later: on the M5, half a second after the
  request in the median, from 0.24 s to 0.48 s by speaker and up to 1.9 s. The official implementation does the same,
  0.89 s in the median over 20 takes of `ono_anna`. The 1.7B model begins with 0.10 s.
