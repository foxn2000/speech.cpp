# Haru

Haru, higurashi-ai's model, holds a spoken conversation in nine languages, listening and speaking at the same time, with
4B parameters or, in Haru-122B-A10B-Preview, a mixture of experts of 122B with 10B active.

| Name | Upstream | Languages | File |
|---|---|---|---|
| `haru-4b` | [higurashi-ai/Haru-4B](https://huggingface.co/higurashi-ai/Haru-4B) | 9 languages | `Haru-4B-F16.gguf`, 10.56 GB |
| `haru-122b-preview` | [higurashi-ai/Haru-122B-A10B-Preview-GGUF](https://huggingface.co/higurashi-ai/Haru-122B-A10B-Preview-GGUF) | 9 languages | `Haru-122B-A10B-Preview-NVFP4.gguf`, 80.08 GB |

`haru-4b` is a pretrained base model, and `haru-122b-preview` a preview fine-tuned for steadier conversations whose
experts were trained in their quantized types. Both are released for research under the Apache License 2.0.

```sh
speech talk haru-4b --live                                   # through the microphone and the speakers; use headphones
speech talk haru-4b --live --language ja --name ハル --persona "落ち着いた話し方をする大学生。"
speech talk haru-4b --add-voice me=me.wav --voice me -o reply.wav question.wav
speech serve haru-4b --open                                  # the page's Talk tab, and /v1/dialogue
speech talk haru-122b-preview --live --language ja           # the 122B model, on a GPU with Vulkan and the CPU's memory
```

## What it does

- Every 0.133 s, 3,200 samples at 24 kHz, the model hears a frame and gives a frame of its own audio with the text it
  began to say in it, one frame ahead of what it hears. The start runs the prompt (the card and the voice) and gives
  the first frame.
- `speech talk --live` and the page's Talk tab play the frames as they come. Use headphones: with speakers the model
  hears itself.
- A live conversation that falls a second behind stops with `device`: the device computes the frames slower than they
  last, and a smaller type or a faster device keeps up ([Devices and memory](#devices-and-memory)).
- On a WAVE file, `speech talk` writes the model's frames end to end, one frame for the start and one for each whole
  frame of the file, so that the reply lines up with the file in time.
- It holds a natural conversation, but it is not a reliable source of facts, does not follow instructions as an
  assistant does, and breaks easily: it may answer in another language, say the same thing again or fall silent.

## The character card

The card tells the model who it is and whom it talks with. Its fields are the options `name`, `persona`, `gender`,
`backchannel`, `other_name`, `relationship` and `situation` ([Options](#options)), written into the card in the
conversation's `language`, which a card needs: a field set with `language` left `auto` is refused. A conversation with no
field set has no card, and the model speaks as it will, often in a language of its own choosing.

## Voices

The model speaks in the voice of a recording of one speaker: at least 3 seconds of sound, its silence at both ends cut,
and its last 3 minutes kept. Without a voice the model speaks in one of its own. Only use voices you have the right to
use.

```sh
speech talk haru-4b --add-voice me=me.wav --voice me --live           # the recording encoded when it is added
speech voice haru-4b me.wav me.voice.gguf                             # or made into a voice file once
speech talk haru-4b --add-voice me=me.voice.gguf --voice me --live
```

- A voice file holds the recording's codec latents and works with every type of the model; another model's voice file
  is refused.
- Each conversation draws its own latents from them, so the same voice and seed give the same conversation and another
  seed a slightly different voice.
- The page of `speech serve` makes a voice from a recording dropped on it or recorded in the browser.

## Devices and memory

- **A conversation holds the memory of its keys and values** for `max_seconds` from its start, beside the weights:
  about 1.7 GB for 60 minutes and 0.3 GB for 10 with `haru-4b`, and 1.3 GB for 60 minutes with `haru-122b-preview`.
- **On a GPU of 8 GB** with nothing else on it, Q8_0 needs `--max-seconds 600` or less and Q4_K holds the full hour.
- **On a GPU whose memory other programs share**, as a desktop with a browser and chat apps open does on Windows, keep
  the model and its keys and values well within what they leave free. On an RTX 2080 (8 GB) whose other programs held
  3.2 GB, Q8_0 with 600 s (6.8 GB) was late on 68 of the 143 steps of the first conversation after its load, by up to
  0.8 s, as the system moved memory out of the GPU, and on none of the next two; Q4_K with 120 s (4.3 GB) was late on
  one. On such a GPU, Q4_K and a shorter `max_seconds` keep a live conversation going.
- **On a Mac whose screen is busy drawing**, F16's steps take most of a frame where Q8_0's keep well within it
  ([Speed](#speed)).
- **On the CPU, use Q8_0.** F16 runs at RTFx 0.6 on an Apple M5's CPU and 0.21 on an i9-9900K, too slow to keep up. The
  CPU also rounds Q8_0's inputs to 8 bits, which takes it further from the official model than on a GPU (20.3 dB of the
  hidden state; see [Weight types](#weight-types)).
- **`haru-122b-preview` needs its whole file in memory**, the GPU's and, for the experts the GPU cannot hold, the
  CPU's: 80.08 GB in NVFP4 and 54.56 GB in IQ2_S. A GPU that does not hold it keeps the experts of as many layers as its
  free memory holds beside the rest of the model, and the CPU computes the others with the load's threads
  (`--threads`). The load says so:

  ```
  Haru computes the experts of 43 of its 48 layers of experts on the CPU, since Vulkan0 holds those of 5 beside the rest of the model; a GPU with more memory free runs it faster
  ```

  With 24 GiB free, the GPU holds the experts of 5 layers in NVFP4 and 13 in IQ2_S; with 32 GiB, 11 and 22. The more
  layers the CPU computes, the slower a step ([Speed](#speed)).
- **`haru-122b-preview` runs on a GPU with Vulkan and on the CPU.** Metal computes the IQ2_S file but not NVFP4's
  experts, and refuses the NVFP4 file with `device` before it reads the weights. A conversation on a Mac with the memory
  for it has not been measured.

## Options

| Option | Default | Notes |
|---|---|---|
| `voice` | none | a voice added from a recording or a voice file |
| `language` | `auto` | one of the nine languages, the card's language; a card needs one |
| `seed` | drawn | 0 to 2^53 - 1 |
| `max_seconds` | 3600 | the longest the conversation lasts, above 0 to 3600; one that reaches it stops with `out_of_range` naming `max_seconds` |
| `temperature`, `top_k`, `top_p` | 0.7, 25, 1 | the draw of the text |
| `experts_on_cpu` | true | `haru-122b-preview` alone: false refuses a conversation on a GPU that leaves some of its experts to the CPU, for a caller that wants the GPU's speed or nothing ([Devices and memory](#devices-and-memory)) |
| `guidance_scale` | 1.5 | how strongly the audio follows the model's hidden state, 1 to 2 |
| `eop_bias` | 0 | added to the logit with which the model starts to speak: above 0 it starts sooner, below 0 later |
| `speak_first` | false | the model opens the conversation instead of waiting to be spoken to |
| `name` | none | the card: the model's name |
| `persona` | none | the card: who the model is and how it speaks |
| `gender` | none | the card: `female` or `male` |
| `backchannel` | none | the card: how often the model gives backchannels, `low`, `mid` or `high` |
| `other_name` | none | the card: the name of the person it talks with |
| `relationship` | none | the card: how the two stand to each other |
| `situation` | none | the card: where and why the two talk |

The defaults are those of the official session. The official session's DRY penalty on repeated text is always applied
and is not an option.

## Accuracy

Every stage is checked against the official implementation on two conversations dumped from it, one in which the model
listens to a question in Japanese and one in which it speaks first, on the CPU in F32, on Metal (Apple M5) and on Vulkan
(RTX 2080):

| Check | Result |
|---|---|
| Codec, each stage | 90.9 to 136.5 dB on the CPU, 47.6 to 90.8 dB on Metal, 47.3 to 75.0 dB on Vulkan |
| Language model, each layer from its own input | 109.6 dB on the CPU, 63.5 dB on Metal and on Vulkan |
| A whole conversation replayed | the official text on every frame on the CPU and on Metal; not run on Vulkan, where the F32 file needs more than 8 GB |

On a GPU a conversation's audio departs from the official one's after a few frames from rounding alone, since the model
draws each frame from what it said before.

`haru-122b-preview`'s experts were trained in their types, so its files keep the official bytes, and each build is
checked against the official layers computed in float32 with that build's weights, on the same two conversations, on an
EPYC 9535's CPU and on an RTX PRO 6000 with Vulkan, and IQ2_S on Metal. The codec is `haru-4b`'s.

| Check | Result |
|---|---|
| The NVFP4 file against the official NVFP4 checkpoint | every tensor the same, bit for bit, the experts times their scales included |
| Language model, each layer from its own input | NVFP4: 36.0 dB on the CPU, 36.5 dB on Vulkan; IQ2_S: 15.8 dB on the CPU, 49.3 dB on Vulkan, 52.9 dB on Metal (Apple M5) |
| Logits and head | 60.4 dB and 56.7 dB or more, both types on both devices, with every frame's largest logit and choice to speak the official one's |

The CPU multiplies IQ2_S's attention and Gated DeltaNet matrices by inputs rounded to 8 bits, which loses most in the
last layers, whose inputs hold large values; the experts the CPU computes are rounded the same way.

## Weight types

`haru-4b` fetches F16, and `NAME:TYPE` another (`speech talk haru-4b:q8_0`). `haru-122b-preview` fetches NVFP4, and
`haru-122b-preview:iq2_s` the smaller build, whose experts' gate and up matrices are in IQ2_S and the rest of its
matrices in IQ4_XS. Neither is quantized again by `speech quantize`.

The first frame of a dumped conversation on an Apple M5 with Metal, against the official implementation in float32: the
SNR of the language model's last hidden state, of the logits that decide whether the model speaks, and of the audio
latent; the memory is the peak of `speech talk` with keys and values for 60 minutes, and the RTFx, from
[Speed](#speed), the seconds of audio over the seconds they took, so larger is faster. The official MLX implementation of
the same frame is given for comparison.

| Model | Type | File | SNR: hidden state / speak or not / latent | Memory, M5 | VRAM, RTX 2080 | RTFx, M5 / RTX 2080 |
|---|---|---|---|---|---|---|
| `haru-4b` | F16 | 10.56 GB | 66.5 / 74.8 / 57.4 dB | 10.84 GB | - | 1.50 / - |
| `haru-4b` | Q8_0 | 6.62 GB | 40.1 / 40.7 / 28.0 dB | 6.90 GB | - | 2.20 / 3.94 |
| `haru-4b` | Q6_K | 5.61 GB | 26.7 / 17.3 / 17.7 dB | 5.89 GB | - | 2.49 / - |
| `haru-4b` | Q5_K | 5.05 GB | 9.0 / -4.0 / 9.0 dB | 5.33 GB | - | 2.71 / - |
| `haru-4b` | Q4_K | 4.52 GB | 7.4 / -3.6 / 2.7 dB | 4.80 GB | - | 2.91 / 5.07 |
| official MLX | float32 | - | 65.9 / 77.7 / 54.8 dB | - | - | - |
| official MLX | bfloat16 | - | 41.4 / 53.4 / 29.9 dB | - | - | - |
| official MLX | 8-bit | - | 33.2 / 22.5 / 23.2 dB | - | - | - |

F16 lies as close to the official float32 as the official MLX code in float32 does, and Q8_0 between the official
8-bit and bfloat16 models. Q6_K and below lie further than the official 8-bit model, and Q4_K's text breaks: with
`speak_first` and no card it writes runs of punctuation and stray characters where F16 and Q8_0 speak sentences.

`haru-122b-preview` on an RTX PRO 6000 (96 GB) with Vulkan, every expert on the GPU: the VRAM is the peak of a
conversation with keys and values for 60 minutes, and the RTFx from [Speed](#speed).

| Model | Type | File | VRAM, RTX PRO 6000 | RTFx, RTX PRO 6000 |
|---|---|---|---|---|
| `haru-122b-preview` | NVFP4 | 80.08 GB | 76.5 GiB | 5.36 |
| `haru-122b-preview` | IQ2_S | 54.56 GB | 52.7 GiB | 6.55 |

higurashi-ai recommends NVFP4, whose held-out loss lies close to the bfloat16 model's; IQ2_S is for a machine that
cannot hold it.

## Speed

The 19.1 s recording of a question with a voice of 16 s, steps computed one after another, keys and values for 60
minutes (600 s for Q8_0 on the RTX 2080), with the M5's screen locked so that nothing else drew on its GPU. With
`haru-122b-preview`, the GPU holds every expert unless the row says how much of its memory was free, and the CPU, 15
threads of an EPYC 9535 shared with other machines, computes the rest. A step is the user's
frame encoded, the language model's row with the head, and the model's frame decoded; a conversation keeps up while its
steps take less than a frame, 0.133 s.

| Model | Device | Step p50 | Step p99 | RTFx |
|---|---|---|---|---|
| `haru-4b` | Apple M5, Metal | 0.089 s | 0.092 s | 1.50 |
| `haru-4b:q8_0` | Apple M5, Metal | 0.060 s | 0.064 s | 2.20 |
| `haru-4b:q6_k` | Apple M5, Metal | 0.054 s | 0.057 s | 2.49 |
| `haru-4b:q5_k` | Apple M5, Metal | 0.049 s | 0.051 s | 2.71 |
| `haru-4b:q4_k` | Apple M5, Metal | 0.046 s | 0.047 s | 2.91 |
| `haru-4b:q8_0` | Apple M5, CPU | 0.118 s | 0.122 s | 1.12 |
| `haru-4b:q8_0` | RTX 2080, Vulkan | 0.034 s | 0.035 s | 3.94 |
| `haru-4b:q4_k` | RTX 2080, Vulkan | 0.026 s | 0.028 s | 5.07 |
| `haru-122b-preview` | RTX PRO 6000, Vulkan | 0.025 s | 0.027 s | 5.36 |
| `haru-122b-preview` | RTX PRO 6000, Vulkan, 32 GiB free | 0.050 s | 0.056 s | 2.67 |
| `haru-122b-preview` | RTX PRO 6000, Vulkan, 24 GiB free | 0.058 s | 0.068 s | 2.32 |
| `haru-122b-preview:iq2_s` | RTX PRO 6000, Vulkan | 0.020 s | 0.023 s | 6.55 |
| `haru-122b-preview:iq2_s` | RTX PRO 6000, Vulkan, 32 GiB free | 0.036 s | 0.048 s | 3.57 |
| `haru-122b-preview:iq2_s` | RTX PRO 6000, Vulkan, 24 GiB free | 0.042 s | 0.050 s | 3.19 |

A screen that draws shares the GPU: on the same M5 with its screen on and the desktop drawing, a step took 0.092 to
0.108 s in F16 and 0.065 to 0.081 s in Q8_0, and in the official MLX session 0.089 to 0.109 s in bfloat16 and 0.058 to
0.083 s in 8-bit. With the screen locked, the official MLX session takes 0.086 s a step in bfloat16 and 0.056 s in 8-bit.
