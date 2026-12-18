# RE-USE

This page describes speech.cpp's port of NVIDIA NemotronLabs' RE-USE, a SEMamba network that removes noise,
reverberation, clipping, band limits and codec damage from recorded speech and gives back the same recording for people
to listen to: a recorded meeting or call, a voice message, or a reference recording for a cloned voice.

| Name | Upstream | Languages | File |
|---|---|---|---|
| `re-use` | [nvidia/NVIDIA-NemotronLabs-RE-USE](https://huggingface.co/nvidia/NVIDIA-NemotronLabs-RE-USE) | any; it takes none | `NVIDIA-NemotronLabs-RE-USE-10M-F32.gguf`, 38.5 MB |
| `re-use-laughter` | [nvidia/NVIDIA-NemotronLabs-RE-USE-laughter](https://huggingface.co/nvidia/NVIDIA-NemotronLabs-RE-USE-laughter) | any; it takes none | `NVIDIA-NemotronLabs-RE-USE-10M-laughter-F32.gguf`, 38.5 MB |

```sh
speech enhance re-use noisy.wav -o clean.wav                       # the same recording, enhanced
speech enhance re-use --bwe 48000 phone-call.wav -o wide.wav       # resampled to 48 kHz first, so that the model can extend its band
speech enhance re-use-laughter *.wav -o enhanced/                  # each file into a folder, laughter kept
speech asr qwen3-asr-1.7b --enhance re-use crowd.wav               # each file enhanced whole before it is recognized
```

## What it does

- It takes audio at any rate from 8 to 48 kHz as it is and gives back as many samples at the same rate.
- `re-use-laughter` keeps laughter that `re-use` removes with the noise; otherwise the two behave alike.
- It hears the audio in overlapping chunks, the last one ending with the audio, and joins them under a Hann window, as
  the official `inference_chunk.py` does. Audio shorter than a chunk is enhanced whole. The enhanced audio comes out a
  chunk at a time, once no later chunk changes it.
- The STFT and its inverse run on the CPU, and the network on the model's device.
- The model takes no language, and its `language` is `auto` alone.
- `speech enhance`, `speech worker`, `speech serve`'s `POST /v1/audio/enhancements` and the C API's `speech_enhance()`
  take it. `speech asr --enhance` and the server's `noise_reduction` enhance each file or utterance whole before it is
  recognized; no recognition runs it unless asked ([below](#recognition-in-noise)).

## Recognition in noise

RE-USE was trained to give speech back for people to listen to: of speech that overlaps, it keeps the main speaker and
removes the others. In front of a recognizer it lowers a fast recognizer's error a little in loud noise, hardly changes
that of `qwen3-asr-1.7b`, and raises both on broadcast audio.

The error rates of a fast recognizer of each language and of `qwen3-asr-1.7b`, each utterance as recorded and enhanced
whole as `speech asr --enhance` enhances it, here by the official code, with speech-bench's counting: the WER in English
and the CER in Japanese.

| Audio | Fast recognizer | As recorded | Enhanced | `qwen3-asr-1.7b` as recorded | Enhanced |
|---|---|---|---|---|---|
| LibriSpeech test-clean, 2,620 utterances, under pub noise at 10 dB | `parakeet-tdt-0.6b-v3` | 2.82% | 2.51% | 2.28% | 2.30% |
| the same at 5 dB | | 4.11% | 3.82% | 3.07% | 3.28% |
| the same at 0 dB | | 9.13% | 8.18% | 6.36% | 6.79% |
| FLEURS en_us test, the first 300, as recorded | | 5.21% | 4.96% | 3.81% | 4.97% |
| FLEURS ja test, 650 utterances, under a cafeteria, a station or a square of DEMAND at 10 dB | `reazonspeech-v2` | 6.47% | 6.58% | 5.93% | 5.84% |
| the same at 5 dB | | 7.28% | 7.04% | 6.67% | 6.40% |
| the same at 0 dB | | 9.99% | 9.06% | 9.33% | 9.06% |
| FLEURS ja test as recorded | | 6.34% | 6.01% | 5.33% | 5.48% |
| ReazonSpeech test, 5,263 clips of Japanese television | `reazonspeech-v2` | 4.69% | 8.36% | 25.63% | 27.20% |

- In loud noise, enhancement takes about a tenth of the fast recognizers' errors off, and at 10 dB little or none.
- `qwen3-asr-1.7b` makes fewer errors in noise to begin with and gains less: its CER falls by at most 0.27 points under
  Japanese noise, and its WER rises by up to 0.43 points under English pub noise.
- On FLEURS en its rate rises because after enhancement it writes numbers as words in 44 more of the 300
  transcriptions ("six thousand" for "6,000"), which the counting does not take as the same. Over the 244 utterances
  whose reference holds no digit, it falls from 3.55% to 3.18%.
- On television, enhancement nearly doubles the errors of `reazonspeech-v2`. It removes the music and the speech of
  other people that the clips hold, and with them, in some clips, a short reply or the voice itself.

## Options

| Option | Default | Notes |
|---|---|---|
| `chunk_size_in_seconds` | 5 | the seconds a chunk holds, above 0 and up to 3600; memory grows with it |
| `hop_length_portion` | 0.5 | above 0 and up to 1: the share of a chunk from one chunk's start to the next |
| `bwe` | none | a rate from 8000 to 48000 Hz to resample the audio to before it is enhanced, as the official script's `--BWE` does. A rate above the audio's lets the model fill in the band the recording lacked |

## Accuracy

The port is checked against RE-USE's official code on nine inputs: FLEURS speech under babble or white noise at 16 kHz,
the same at 8, 22.05, 44.1 and 48 kHz, a clip of 0.03 s, and chunks a quarter apart. Each chunk's stages are checked
from their own inputs, then each input's audio through the chunks. The SNR against the official's:

| Device | Each TFMamba block | The network, each chunk | The enhanced audio |
|---|---|---|---|
| Apple M5, CPU | 125.8 dB | 64.8 to 113.6 dB | 30.1 to 67.7 dB |
| Apple M5, Metal | 124.7 dB | 78.4 to 113.7 dB | 30.1 to 67.4 dB |
| Apple M5, Vulkan through MoltenVK | 124.6 dB | 78.6 to 115.7 dB | 30.1 to 67.4 dB |
| RTX 2080, Vulkan, four of the inputs | 109.3 dB | 78.5 to 106.4 dB | 53.8 to 62.7 dB |

On every device the clip of 0.03 s, six frames, comes out 15.8 to 15.9 dB from the official's.

The error is the rounding of float. Through 30 blocks of recurrent scans it grows with the length of a chunk, the most
on the 12 s chunk of the input enhanced whole. The audio lies further from the official's than the network's output
does, in bins whose magnitude is small, where a rounding can turn the phase far. Audio given a piece at a time gives
the whole audio's samples bit for bit on every device.

speech.cpp's own enhancement of the first 300 utterances of each language at 5 dB gives the official's error within 0.02 points: 2.67% against 2.67% in English, and 7.08% against 7.10% in Japanese. Chunks of
5 s, as `speech enhance` takes them by default, give the error of whole utterances within 0.05 points: 3.82% at 5 dB in
English, and 6.99% against 7.04% in Japanese.

## Weight types

The files are F32 alone: `speech quantize` writes no other type of them.

## Speed

The RTFx, the seconds of audio over the seconds they took, so that larger is faster, of `speech enhance` on 60 s of
noisy speech, with the process's peak memory on the Apple M5 and the GPU's memory it adds on the RTX 2080:

| Device | RTFx, 16 kHz | RTFx, 48 kHz (`--bwe 48000`) | Memory, 16 kHz / 48 kHz |
|---|---|---|---|
| Apple M5, Metal | 2.86 | 0.96 | 177 MiB / 242 MiB |
| Apple M5, CPU | 0.17 | - | 1,090 MiB / - |
| RTX 2080, Vulkan | 3.29 | 1.15 | 1,011 MiB / 2,200 MiB of VRAM |

With the defaults, each part of the audio is heard twice, since a chunk starts every half chunk. The network's work grows with
the bins of the STFT, of which there are three times as many at 48 kHz as at 16 kHz. Utterances enhanced whole, as
`speech asr --enhance` takes them, are heard once: on the M5, 2,641 s of them took 591 s, an RTFx of 4.5.
