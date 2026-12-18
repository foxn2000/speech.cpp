# Kanaria v1.0 runs from its ONNX export on audio with Parapper's 320 ms of silence around it, checked against its card's example and Parapper's beam search

## Context

Parakeet Inc. publishes Kanaria v1.0 (262M, Japanese) as ONNX alone: an FP32 encoder and a dynamically quantized INT8
one, a stateless decoder and a joiner, with a Python example on the model card that decodes greedily, one token at
most a frame, from 0.09 to 60 s of audio. No PyTorch code or checkpoint is published. The encoder is the company's
own: a frontend of convolutions and a ConvNeXt block, six stacks derived from Zipformer's at rates of 50 to 6.25 Hz
with layer norms, rotary attention, GeGLU and GLU convolutions, and a ModernBERT-Ja-70M branch at 12.5 Hz added back
to its output. Its transducer is the stateless one of ReazonSpeech k2-v2, which it was fine-tuned from.

Parakeet's app Parapper (MIT) decodes Kanaria greedily in its Fast mode and in its Accurate mode by a modified beam
search of width 4, with which the card measured its beam-search results (CER 6.14% against 6.19% greedily). Parapper
offers offline transcription of up to 30 s, and gives Kanaria and ReazonSpeech k2 v2 an utterance with 320 ms of
silence on either side and its first and last 10 ms faded. Parakeet says the model needs the silence, which the card's
example of v1.0 leaves out.

## Decision

- **Kanaria is a family of its own**, `src/families/kanaria/`, whose file reference/kanaria/convert.py reads from the
  FP32 ONNX graphs: each unnamed matrix by the bias the graph adds to its product, or by its place in the bias-free
  ModernBERT layers, every other constant of the graph either written or checked against what the C++ computes. The
  branch runs on ModernBERT's layers of `src/common/`.
- **The model hears an utterance as Parapper gives it**, with 320 ms of silence on either side and its first and last
  10 ms faded, two keys of the file; a chunk of longer audio is heard so too, and a token's time is taken back to the
  audio's and held within its chunk.
- **The reference is the card's example through ONNX Runtime on the FP32 graphs, on the audio with that silence**, each
  stage a value of the graph that dump.py adds to its outputs, and the beam search Parapper's own, at a pinned commit,
  over the official decoder and joiner (reference/kanaria/beam/).
- **A request takes `decoding`**: `greedy`, the card's example, by default, and `beam`, Parapper's Accurate mode with
  its beam of 4, a key of the file. It takes `timestamps`, each token spanning the encoder frame of 40 ms it was emitted
  on and each segment ending at a mark that ends a sentence, `language`, checked alone, and `decode_on_cpu`, the
  decoder and the joiner on the CPU by default where their matrices are quantized, as a FastConformer transducer.
- **Audio over 30 s is cut into chunks of at most 30 s**, each ending at the quietest 0.1 s of its last 5 s as Cohere
  Transcribe's processor cuts its audio (`src/common/energy-split.h`), and the chunks' texts are joined without a space.
  The lengths are keys of the file. On eight
  joined TEDxJP-10K talks of 3 minutes each with the Q8_0 file on an Apple M5 (2026-12-11), chunks of 30 s gave a CER
  of 6.82% greedily and 6.77% by beam search, chunks of 60 s 7.02% and 6.79%, of 20 s 7.47% and 7.42%, and Silero
  VAD's regions 6.89% and 6.70%.
- **Its stacks attend with flash attention on Metal**, the values padded to the keys' width, and with two products on
  any other device, as the record on attention decides for each stack.
- **A file of Q6_K, Q5_K or Q4_K holds the decoder's and the joiner's matrices in Q8_0**, 3.2 MB of it. In Q4_K
  they dropped the end of the texts of the reference recordings of 6, 10 and 25 s; in Q8_0 every word stays.

The alternatives were turned down:

- The INT8 encoder as the reference, which Parapper and the card's example run by default. Its weights are rounded,
  and the FP32 graph is the model the INT8 one was made from.
- A PyTorch rewrite of the graph as the reference. It would check the port against a second port.
- Refusing audio over the example's 60 s. A recording of minutes would need `--vad` for a model that recognizes it
  as well in chunks.
- Chunks of 60 s, the example's limit, or Silero VAD's regions inside the library. 60 s was no better and attends over
  four times the frames, and the library runs one model per request.
- The audio as the card's example of v1.0 hears it, without the silence. Parakeet runs the model with the silence and
  says it needs it; the example left it out. On asr-ja-bench (2026-12-12), the silence takes the CER of the Q8_0 file
  from 6.43% to 6.28% greedily and from 6.35% to 6.21% by beam search, and that of the example's INT8 encoder from
  6.40% to 6.21%.
- The beam search as the default. The card's example and its main results are greedy, and greedy decoding takes a
  third of the beam's time.
- Parapper's hotwords. They are the app's, and no request asked for them yet.

## Consequences

A request that leaves `decoding` unset gives the text of the card's example on the audio with Parapper's silence, for
audio of up to 30 s. Longer audio gives a text of speech.cpp's own cut, which no official code makes. A file of layout
1, which holds no silence, is read with Parapper's values.
