# Nemotron 3 Diarization

This page describes speech.cpp's port of NVIDIA's Nemotron 3 Diarization, a Streaming Sortformer model that finds who
speaks when in a recording or in audio as it arrives.

| Name | Upstream | Languages | File |
|---|---|---|---|
| `nemotron-3-diarization` | [nvidia/Nemotron-3-Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization) | any; it takes none | `Nemotron-3-Diarization-99M-Q8_0.gguf`, 106 MB |

```sh
speech diarize nemotron-3-diarization meeting.wav                 # FILE, START, END and SPEAKER of each segment
speech diarize nemotron-3-diarization --format rttm a.wav b.wav > hyp.rttm   # RTTM, for scoring tools
speech diarize nemotron-3-diarization --streaming-mode low_latency meeting.wav   # as a stream would hear it
```

## What it does

- The model gives, every 10 ms, the probability that each of up to 8 speakers speaks, and the segments follow from
  them by the postprocessing of NeMo's `diarize()`.
- Speakers are numbered from 0 in the order they first speak, and keep their number for the whole recording or stream.
  A number does not name a person.
- Two speakers' segments overlap where they speak at once; one speaker's are apart. Times are seconds from the start of
  the audio, to 10 ms.
- Audio at any rate is resampled to 16 kHz first. The model takes no language, and its `language` is `auto` alone.
- It hears the audio in chunks. With each chunk it hears a speaker cache and a queue of the frames before it, by which
  it tells apart the speakers it has heard. The streaming mode sets how long the chunks are
  ([below](#streaming-modes)).
- Audio that arrives a piece at a time gives the segments of the whole audio through the C API's diarizations
  ([c-api.md](../c-api.md#diarizations)), each once nothing that follows can change it. Each diarization numbers its
  own speakers.
- `speech diarize`, `speech asr --diarize` ([cli.md](../cli.md#speakers)), `speech serve` in `diarized_json` and in
  Realtime sessions ([server.md](../server.md#speakers)), and the C API's `speech_diarize()` and diarizations take it.
  `speech worker` does not.

## Streaming modes

A mode waits for a chunk and the context after it before it diarizes the chunk:

| `streaming_mode` | Waits for | Used by default by |
|---|---|---|
| `offline` | 30.4 s | `speech_diarize()` and `speech diarize` |
| `low_latency` | 1.04 s | a diarization of audio as it arrives |
| `very_low_latency` | 0.64 s | |
| `ultra_low_latency` | 0.32 s | |

The options `chunk_len`, `chunk_right_context`, `fifo_len`, `spkcache_len` and `spkcache_update_period` replace a
mode's own settings ([Options](#options)).

## Options

| Option | Default | Notes |
|---|---|---|
| `streaming_mode` | `offline`, or `low_latency` for audio as it arrives | one of the [streaming modes](#streaming-modes) |
| `chunk_len` | 340 in `offline`; 9, 6 and 3 in the others | the 80 ms frames of a chunk |
| `chunk_right_context` | 40 in `offline`; 4, 2 and 1 in the others | the frames after a chunk that it hears |
| `fifo_len` | 40 in `offline`, 264 in the others | the latest frames kept before they go to the speaker cache |
| `spkcache_len` | 264 | the frames the speaker cache keeps, 16 or more |
| `spkcache_update_period` | 300 in `offline`, 222 in the others | the frames the queue gives the cache at once |
| `onset` | 0.5 | from 0 to 1: the probability above which a speaker begins |
| `offset` | 0.5 | from 0 to 1: the probability below which a speaker stops |
| `pad_onset` | 0 | seconds added before each segment, up to 3600 |
| `pad_offset` | 0 | seconds added after each segment, up to 3600; a speaker's padded segments that meet are joined |
| `min_duration_on` | 0 | seconds, up to 3600, below which a segment is dropped |
| `min_duration_off` | 0 | seconds, up to 3600, below which a pause between a speaker's segments is filled |

With the defaults a stream gives a segment as soon as the chunk that ends it has been diarized. Padding and the two
durations make it wait as long as they reach.

## Accuracy

The port is checked against NeMo on three inputs of 109 s in all (FLEURS clips of five voices with pauses and overlaps,
silence and noise), in each streaming mode: each step's speaker cache and queue, the probabilities and the segments from
the audio, and the segments of six sets of postprocessing options.

| Device | Probabilities, largest difference from the official | Frames of a speaker that differ |
|---|---|---|
| Apple M5, CPU, F32 | 3.2e-5 | none |
| Apple M5, Metal, F32 | 0.12 | 0.41% in `low_latency`, none in the other modes |
| RTX 2080, Vulkan, F32 | 1.2e-5 | none |

On Metal the speaker cache once kept another frame, which then changed what the steps after it heard. Audio given in
pieces of 10 ms or of 150 ms gives the probabilities of the whole audio bit for bit.

The diarization error rate (DER) is measured on the test set of AMI (16 meetings, 9.1 h, the headset mix) as NVIDIA's
model card scores it: against NTT's forced-alignment references, with a collar of 0 s and overlapped speech included,
with pyannote.metrics 3.2.1. The model card gives 9.25% in `offline` and 9.48% in `low_latency`, and NeMo gives 9.21%
in `offline` on the same files on the CPU. The model card lists no Japanese among the data the model was trained or
evaluated on, and no Japanese recording of a meeting with its speakers' times is free to measure with.

The DER of the file the name fetches, on the M5's GPU:

| Model | DER, `offline` | DER, `low_latency` |
|---|---|---|
| `nemotron-3-diarization` | 9.23% | 9.52% |

Each meeting's rate in `offline` is within 0.15 points of NeMo's.

## Weight types

`speech pull nemotron-3-diarization:f16` or `:f32` fetches another type; `speech quantize` writes the others. The DER is
on AMI as in [Accuracy](#accuracy), in `offline` and after the slash in `low_latency`; the memory is the process's peak
on the M5 with Metal, the VRAM the GPU's memory that the model adds on the RTX 2080, and the RTFx, the seconds of audio
over the seconds they took, so that larger is faster, that of `speech diarize` in `offline` on a meeting of 98 s:

| Model | Type | File | DER | Memory, M5 | VRAM, RTX 2080 | RTFx, M5 / RTX 2080 |
|---|---|---|---|---|---|---|
| `nemotron-3-diarization` | F32 | 397 MB | 9.22% / 9.46% | 519 MiB | 430 MiB | 420 / 390 |
| `nemotron-3-diarization` | F16 | 199 MB | 9.22% / 9.48% | 329 MiB | 240 MiB | 460 / 425 |
| `nemotron-3-diarization` | Q8_0 | 106 MB | 9.23% / 9.52% | 240 MiB | - | 455 / - |
| `nemotron-3-diarization` | Q4_K | - | 9.47% / - | - | - | - |

## Speed

The RTFx of `speech diarize` on the same meeting in `low_latency`, the mode of a stream:

| Model | Device | Type | RTFx, `low_latency` |
|---|---|---|---|
| `nemotron-3-diarization` | Apple M5, Metal | F32 | 23 |
| `nemotron-3-diarization` | Apple M5, Metal | F16 | 25 |
| `nemotron-3-diarization` | Apple M5, Metal | Q8_0 | 24 |
| `nemotron-3-diarization` | RTX 2080, Vulkan | F32 | 33 |
| `nemotron-3-diarization` | RTX 2080, Vulkan | F16 | 35 |

On the M5's CPU, F32, F16 and Q8_0 run at RTFx 24, 38 and 51 in `offline` and 1.2, 1.9 and 2.4 in `low_latency`, with
a peak memory of 525 MiB, 337 MiB and 250 MiB.

Each step hears the speaker cache and the queue again with its chunk: about 540 frames of 80 ms for 0.72 s of audio in
`low_latency`, where `offline` hears about 680 for 27 s. So a stream takes about twenty times as long as `offline`. On
the M5's GPU a chunk of `low_latency` takes about 30 ms, where audio brings one every 0.72 s. On its CPU in F32 it takes
0.62 s, which leaves little for a recognizer on the same CPU.
