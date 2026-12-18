# Haru-122B-A10B-Preview is converted from its official GGUF files, keeping the types and bytes its quantization-aware training gave

## Context

Haru-122B-A10B-Preview is Haru-4B's frame layout on a mixture of experts of 122 billion parameters. Its official
releases are a bfloat16 checkpoint of about 250 GB, from before its last training step, and two builds of that step,
quantization-aware training with the experts in their final types: NVFP4 (77 GB, the rest in bfloat16), and IQ2_S gate
and up projections with IQ4_XS down projections (52 GB, the attention's and the Gated DeltaNet's projections in IQ4_XS
and their output in Q8_0). The official runtime for a single GPU, haru_llama, runs llama.cpp on the GGUF files of these
two builds; their weights are the model as its authors run and measure it. No quantization of other weights gives
these bytes again, and the bfloat16 checkpoint is not the model the builds are.

llama.cpp's files store a few tensors in an order of their own: the Gated DeltaNet's value heads tiled rather than
grouped by the key head they share, A as -exp(A_log), and the attention's query and gate in one matrix.

## Decision

- **The file of each build holds the language model's tensors in the types and bytes of the official GGUF file.**
  `reference/haru/convert.py` copies them, and writes the build's MeanFlow head and audio projections and the codec,
  held in bfloat16, in the types every Haru file stores them in. The two builds are two files, one weight type each:
  `general.file_type` names NVFP4 or IQ2_S, the type that holds most of the bytes.
- **The conversion restores the checkpoint's order and form**, so that one reader and one graph serve Haru-4B and both
  builds: a row or column of value heads moves whole blocks of any type, A is stored as A_log, and the query and gate
  are split. The experts' input scales, which llama.cpp does not read either, are left out.
- **These weight types are the converter's alone.** `speech quantize` neither writes them nor takes such a file, and a
  reader takes a file of them only for a family whose layout lists them.

The alternatives were turned down:

- An F32 file from the bfloat16 checkpoint, quantized by `speech quantize` as the other families are
  ([speech quantize](speech-quantize-makes-the-weight-types-each-family-takes-from-the-f32-file-as-the-layout-tables-store-each-tensor.md)).
  It would be about 490 GB, and its quantized files would be a model before the training that made the released ones.
- An F32 file of the builds' dequantized weights, quantized again. Any type `speech quantize` writes would round the
  trained values once more, and the NVFP4 and IQ2_S files would not be the official ones.
- llama.cpp's order kept in the file, with the graph reordering the heads for this model alone. Haru's reader and its
  checks would carry two orders of one tensor.

## Consequences

The files of Haru-122B-A10B-Preview are as large as the official builds and are not made smaller by `speech quantize`.
Metal does not compute NVFP4 experts, so a load of the NVFP4 file on Metal is refused as a device error that names the
CPU, and the file runs on the CPU or a Vulkan GPU. The reference for the checks dequantizes the file's weights in float32, so the checks measure the
port's arithmetic, not the quantization.
