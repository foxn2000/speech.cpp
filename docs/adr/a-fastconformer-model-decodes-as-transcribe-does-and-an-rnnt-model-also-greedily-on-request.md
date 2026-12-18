# A FastConformer model decodes as transcribe() does, and an RNN-T model also greedily on request

## Context

NeMo's `transcribe()` decodes each FastConformer model with the decoding its checkpoint configures, and the model
cards' results are that decoding's: greedy TDT for the parakeet models and Haas, and for reazonspeech-nemo-v2
NeMo's alignment-length synchronous beam search with a beam of 4. parakeet-tdt_ctc-0.6b-ja also has a CTC head, which
does not always agree with its TDT decoder (ブラックスタフ where TDT writes ブラックスタッフ on one FLEURS utterance) and
which the other models lack. TUT-SLP-lab's KLab-ASR v1.0 has a CTC head alone, which its checkpoint decodes greedily
(`greedy_batch`).

Each step of the beam search is one graph on the device, and the steps number about the frames and the labels
together: 4,864 graphs for a 311 s input, 3.3 s of the 4.9 s it took on an Apple M5 with F16 weights on Metal
(2026-10-06). reazonspeech-nemo-v2's checkpoint also configures greedy decoding, whose text lacks some of the beam
search's commas and full stops. On Common Voice 8.0's Japanese test set in F16 on an Apple M5 (2026-10-08), the beam
search gave a CER of 12.03% at a median of 0.110 s per utterance, and greedy decoding 12.50% at 0.077 s.

## Decision

- **A model decodes by default with the decoding `transcribe()` runs for it**, ported from NeMo and checked step by
  step against it. A hybrid's CTC head is not converted.
- **An RNN-T model with a beam search also decodes greedily when a request asks**, through the option `decoding`, whose
  choices the model declares: reazonspeech-nemo-v2 takes `beam`, the default, and `greedy`. The choices name
  decodings, not NeMo's strategies, two of which (`greedy_batch` and `greedy`) are one decoding. Only a model with a
  choice declares the option, so the TDT models and Nemotron 3.5 ASR Streaming, which decodes greedily as NeMo's
  streaming does, do not take it.
- **Greedy decoding takes one graph per token**: the prediction network's output changes only when a token is emitted,
  so one graph evaluates the joint at a run of frames, and the host takes the first frame whose label is a token, the
  first of equal values as torch's argmax takes it.
- **The most tokens greedy decoding emits on one frame is a key of the file**, the checkpoint's setting.
- **A checkpoint with a CTC head alone decodes as `transcribe()` decodes it**: the head's logits come out of the
  encoder's graph, the host takes each frame's argmax, the first of equal values, and each run of a token is emitted
  once. Its times are `compute_ctc_timestamps()`'s, which end a token on the frame its run starts on and start it on
  the frame of the token before it.

The alternatives were turned down:

- CTC as an option beside TDT. Two decoders double the checks, the file and the surface a caller has to understand, for
  a head NeMo itself does not use by default and that the other FastConformer models lack. A checkpoint whose one head
  is CTC decodes with it because `transcribe()` does.
- CTC as the default for its speed. TDT costs a few hundredths of a second more, and its text is the one NeMo and the
  model card give.
- The beam search alone. Greedy decoding takes a fifth of the graphs and 70% of the median time per utterance, which a
  caller that waits for the text can prefer to the commas.
- Greedy decoding as the default. Its text has fewer commas and full stops and a higher error rate, and a caller that
  compares speech.cpp with NeMo or the model card compares it with the beam search.
- Greedy decoding frame by frame, one graph per evaluation of the joint, as `GreedyRNNTInfer` runs it: about as many
  graphs as the beam search's steps.
- The argmax on the device with `ggml_argmax`. ggml's CPU backend keeps the last of equal values where torch keeps the
  first, so the blank, the last output, would win a tie that NeMo gives to a token.
- A beam size as the option, greedy being a beam of 1. NeMo's beam search with a beam of 1 runs a greedy search of its
  own, not the decoding of `greedy_batch`, and other beams have no dump to check them against.
- A boolean `greedy`. It leaves no room for another decoding, and its false would misdescribe the TDT models.
- The TDT models declaring `decoding` with `greedy` its one choice. It steers nothing, and no client sends a decoding as
  a hint, as OpenAI's clients send a language.
- The limit of tokens on one frame in the C++. It is the checkpoint's setting, which another checkpoint can set
  otherwise.

## Consequences

A request that leaves `decoding` unset gives the text NeMo's `transcribe()` returns.
