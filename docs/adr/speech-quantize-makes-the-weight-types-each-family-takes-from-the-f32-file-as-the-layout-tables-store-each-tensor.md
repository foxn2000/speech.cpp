# speech quantize makes the weight types each family takes from the F32 file, as the layout tables store each tensor

## Context

gguf-py quantizes Q8_0, Q4_0, Q5_0 and a few others, and none of the K-quants (Q6_K, Q5_K, Q4_K), which ggml quantizes.
Quantizing in a converter takes the Python environment and the checkpoint. ASIST and others pin the released files by
SHA-256.

A K-quant's block holds 256 values of a row, and the rows of some matrices are not whole blocks of it (Qwen3-ASR 0.6B's
encoder, 896 wide; FastConformer's prediction network and joint, 640), or not even of Q8_0's 32 (Irodori-TTS's speaker
encoder's feed-forward output, 1996 wide). Some weights reach operations that ggml runs from F16 or F32 alone, such as convolution kernels through
`ggml_im2col()`. Nemotron 3.5 Transcribe's experts have rows of 2688 and 1856 values: in a K-quant file most of its
bytes would stay in Q8_0, whose file of 36 GB an Apple M5 with 32 GB cannot hold on its GPU. IQ4_NL keeps blocks of 32
values at 4.5 bits a weight, and ggml runs the model's matrix operations from it on the CPU, Metal and Vulkan.

## Decision

- **The library quantizes, from F32 weights alone.** `speech_quantize()` and `speech quantize` write F16, Q8_0, Q6_K,
  Q5_K, Q4_K or IQ4_NL with ggml's own quantizers. A quantized or F16 file is refused, since a type made from it would
  hold other bytes than the same type made from the F32 weights, under the same name.
- **The converters write F32 alone.** A converter that wrote another type would be a second place deciding the types;
  `speech quantize` writes the released F16 and Q8_0 files byte for byte (`checks/compare/quantize_compare.py`, on the
  nine models released by 2026-10-08). The one exception is a model whose released weights were trained in their
  quantized types, which keeps them
  ([Haru-122B-A10B-Preview](haru-122b-a10b-preview-is-converted-from-its-official-gguf-files-keeping-the-types-and-bytes-its-quantization-aware-training-gave.md)).
- **The layout tables decide each tensor's type.** Each tensor's storage lists, for a file of each weight type, the
  types it takes in order, and the file holds it in the first whose blocks its rows are whole blocks of: a matrix a
  K-quant cannot hold takes Q8_0, and F16 where Q8_0 cannot hold it either; a weight whose operation reads F16 or F32
  alone has no quantized type at all. Nothing else chooses a type.
- **A family takes the weight types its layout lists.** Nemotron 3.5 Transcribe takes F16, Q8_0 and IQ4_NL, and the
  families with quantized matrices F16, Q8_0 and the K-quants. A type the family does not take, or one that would leave
  most of a file's bytes in another type, is refused.
- **A reader takes a tensor in any type its storage lists**, so that the order can change without refusing the files
  made before.
- **A file names the release that reads it.** `speech.requires` is the latest of the input's own, the first release that
  reads the weight type, and the first release whose reader of the family takes each tensor in its type, which differs
  between families and which each family's layout table gives.

The alternatives were turned down:

- Quantizing in the converters, with gguf-py. It does not quantize the K-quants, and the converters and the tables would
  both decide the types.
- Q5_0, Q5_1 or IQ4_NL for a matrix a K-quant cannot hold, within a K-quant file, as llama.cpp substitutes them. The
  file would hold a type its name does not give, and Q8_0 already runs everywhere and is checked.
- IQ4_NL for every family. Each family's files in it would need their own checks and measurements, where the K-quants
  already give the other families files of 4 to 6 bits a weight.
- Q5_0 for Nemotron 3.5 Transcribe beside IQ4_NL. It is a second new type for every backend and every check, where
  IQ4_NL alone brings the model within the GPU of a machine with 32 GB.
- One first release per weight type for every family. A FastConformer file in Q8_0 would name a release that refuses it.
- A reader that takes a tensor only in the type the order gives for the file's weight type. The order could then never
  change without refusing the files made under the one before.
- A `speech.layout` raised for the K-quant files, so that older readers would name the release. A layout says which
  keys and tensors a file holds, which a Q4_K file holds as an F16 one does.

## Consequences

Converting a model is two steps, and the F32 file, 134.8 GB for Nemotron 3.5 Transcribe, is written first.
IQ4_NL's search for each block's scale rounds by the machine: from the same F32 file, the IQ4_NL file written on an
Apple M5 differs from the one written on Modal's x86 CPU in about 0.1% of its blocks (2026-10-29). Such files are alike
in use but not byte for byte, so a program pins the published file by its SHA-256 rather than making its own.
