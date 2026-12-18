# Haas runs through the FastConformer port with its KDA prediction network, checked against fla on a CUDA GPU

## Context

Third Intelligence's Haas-ja-v1.0 is a Japanese recognizer built as NVIDIA's parakeet-tdt is: a FastConformer encoder,
greedy TDT and a NeMo checkpoint. Its prediction network is not NeMo's LSTM but Haas-ASR's `KDATransducerDecoder`:
two blocks of flash-linear-attention's `KimiDeltaAttention` and a final layer norm. Its SentencePiece vocabulary has
byte fallback, so a character outside it is written as the byte pieces of its UTF-8.

fla's layer decodes with Triton kernels alone, which need a CUDA GPU: the model card supports Linux with an NVIDIA GPU
alone. Haas-ASR pins NeMo below 2.8 and fla at 0.5.2, which it refuses to run without, where speech.cpp's other
FastConformer checkpoints are dumped with NeMo 3.0.0.

## Decision

- **A model of the family `fastconformer`**, whose file names its prediction network, LSTM or KDA, and the piece of
  each byte. A KDA layer's step is ggml's own operations, its recurrence `ggml_gated_delta_net()` with a gate per key
  channel, as fla computes it in float32.
- **The reference is NeMo 2.7.3 with Haas-ASR at its pinned commit, in an environment of its own, on the CPU in
  float32, but for the prediction network, which runs fla's kernels on a CUDA GPU in float32 without TF32.** Its
  inputs move to the GPU and its outputs and state back, so that the encoder, the joint and the decoding are computed
  and recorded as for every other FastConformer checkpoint.
- **Byte pieces decode as SentencePiece decodes them**, and the text is NeMo's. NeMo's timestamps decode each byte
  piece alone, so a character of byte pieces stands in NeMo's words and segments as one U+FFFD per byte; speech.cpp's
  segments hold the character, so that the segments joined are the text.

The alternatives were turned down:

- A family of its own. Its frontend, encoder, joint, TDT decoding, times and detokenizer are the FastConformer port's;
  only the prediction network's step differs, behind the step the decodings already take.
- The whole reference on the GPU. NeMo's joint returns its log-softmax on the CPU alone, CUDA graphs would run the
  label-looping decoding where nothing records its steps, and the encoder's dumps would no longer come from the CPU's
  float32 as the other checkpoints' do.
- fla's naive PyTorch functions on the CPU in place of its kernels. They are not the code the model runs, and fla's
  layer calls the kernels directly.
- bfloat16 dumps, the model card's precision. The checks compare float32 stages, and the F32 file holds the checkpoint's
  bfloat16 weights exactly.

## Consequences

The reference of Haas runs on Linux with a CUDA GPU alone, and its dumps' prediction outputs come from the GPU's float32
arithmetic.
