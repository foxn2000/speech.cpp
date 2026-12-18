# A name fetches Q8_0 where it measures as F16 does, a 4-bit type for a model too large for Q8_0, and the K-quants are extra files

## Context

The catalog gives the type a model's name alone fetches
([the catalog](a-model-is-named-from-a-pinned-catalog-and-no-command-chooses-one-for-the-user.md)). speech.cpp runs on
laptops with 8 GB, and a request's peak memory is about the file's size (the file and 0.1 to 0.17 GB more on an Apple
M5 with Metal). Quantization costs accuracy unevenly. Measured by speech-bench on that M5 on 2026-10-12: Q8_0 against
F16 moved the CER of parakeet-tdt_ctc-0.6b-ja by +0.05 points and of reazonspeech-nemo-v2 by +0.03 on Common Voice
8.0's Japanese test set, and parakeet-tdt-0.6b-v3's WER by +0.30 on 300 English utterances of FLEURS; on 20 Japanese
sentences with seeds 1, 2 and 3, as Qwen3-ASR 1.7B hears them, it moved Irodori-TTS v4.1-Small-MF's CER from 5.92% to
8.35% and v4.1-Small's from 3.43% to 4.09%, both past the range of F16's seeds. Q4_K took Qwen3-TTS 0.6B's CER from
6.14% to 13.60%.

Two models do not fit a GPU of 32 GB in Q8_0, and a GPU that holds part of a model computes the experts of the other
layers on the CPU, at a fraction of the speed. Drama 3 is 38.5 GB in Q8_0 and 20.8 GB in Q4_K, which an Apple M5 with
32 GB (Metal takes at most 26.8 GB) and an RTX 5090 hold whole; on an H100 with Vulkan on 2026-10-16, Q4_K's CER on the
same sentences lay within the range of Q8_0's seeds, at the same speed. Nemotron 3.5 Transcribe, whose rows no K-quant
holds, is 35.8 GB in Q8_0 and 19.0 GB in IQ4_NL; on Common Voice 8.0's Japanese test set on an H100 on 2026-10-29,
IQ4_NL's CER was 9.16% against Q8_0's 9.01%.

A conversation with Haru-4B has no text to score, and two conversations part after a few frames from rounding alone, so
its types are compared at the first frame of a conversation dumped from the official code in float32: on an Apple M5
on 2026-11-14, the last hidden state, the logits that decide whether the model speaks and the audio latent lie 66.5,
74.8 and 57.4 dB from it in F16, and 40.1, 40.7 and 28.0 dB in Q8_0.

## Decision

- **A name fetches Q8_0 where Q8_0 measures as F16 does, and F16 where it does not.** For a recognizer, Q8_0 is within
  0.2 points of F16's error rates on the set its accuracy is reported on; for a synthesis model, Q8_0's CER over three
  seeds lies within the range of F16's seeds; for a dialogue model, Q8_0 lies as close to the official float32 as F16
  does at each stage of a conversation's first frame. Qwen3-TTS and Qwen3-ASR fetch Q8_0, and their repositories hold
  no F16 file to measure it against. A family whose files are F32 alone fetches F32.
- **A model whose Q8_0 file a GPU of 32 GB cannot hold fetches its 4-bit type**, Q4_K or, where the family has no
  K-quant, IQ4_NL, where it measures as Q8_0 does by the same tests.
- **The K-quants, where a model has them, are extra files**, published with their size, memory and measured accuracy, and never what a name alone
  fetches, but for the 4-bit type of a model too large for Q8_0. `NAME:TYPE` asks for one.
- **Every type is published, the ones that measure worse included**, with their numbers, so that a user who needs the
  memory chooses knowing the cost.

The alternatives were turned down:

- F16 for every model that has one. reazonspeech-v2 and parakeet-tdt_ctc-0.6b-ja would take 1.37 GB of memory where
  0.78 GB gives the same error rate.
- Q8_0 for every model whatever it measures. Irodori-TTS's speech would be heard worse by default.
- A K-quant as what a name fetches where it measures as well. A type that departs on another set or another device
  would reach every user who did not choose it. For a model too large for Q8_0 the choice is between that risk and a
  file most machines run only in part on the GPU, and the 4-bit type's measured accuracy decides it.
- Q5_K or Q6_K for Drama 3. At 25.2 and 29.9 GB neither fits an M5's Metal beside the model's caches, so they would
  split the model as Q8_0 does.
- Withholding a type that measures much worse, such as Qwen3-TTS 0.6B's Q4_K. A user short of memory would have no file
  of that model at all.

## Consequences

A model whose fetched type changes names another file in the next release's catalog; the earlier file stays in the
repository for the releases that pin it. A model added to the catalog is measured in F16 and Q8_0 before its type is
chosen.
