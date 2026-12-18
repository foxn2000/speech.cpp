# ggml comes from a fork that carries tested fixes for the defects of its upstream tag and measured speed-ups

## Context

speech.cpp builds ggml from a git submodule. ggml-org/ggml v0.27.0 gives speech.cpp's models wrong results on supported
platforms, each shown by `test-backend-ops` cases, or a test of its own, that fail on the tag on an Apple M5, an RTX
2080 or MoltenVK: Metal's tensor-API `kernel_mul_mm` computes under relaxed precision, Vulkan's q8_1 activations carry
block sums in half precision, Vulkan's ROPE reads positions in a view from the wrong offset, argmax does not take the
first of equal values, Metal divides 4-bit scales in half precision, the allocator reuses a plan for a graph wired
otherwise, a depthwise convolution of one position per channel ignores the kernel's layout, products and convolutions
stage F32 activations in half precision whatever `ggml_prec_set_src()` asks, and Vulkan's row-wise operations write
past a tensor's last row. Each fix's commit message on the fork says what fails, where and by how much. On an RTX 5090
with NVIDIA's Windows drivers 616.92 and 617.42, Irodori-TTS also faults the GPU in Vulkan's coopmat2 products, which
ggml creates without robust buffer access; only a synthesis in a loop shows it, no case (2026-10-19).

ggml's kernels also leave some of speech.cpp's graphs slower than they need be: Snake fuses only with the channels along
`ne[1]`, where the codecs keep them along `ne[0]`; argmax reads a row with one subgroup on Vulkan; Metal takes a product
to `kernel_mul_mm` only from K of 64; Mamba-1 is five operations that pass every step's activations through memory, and
Vulkan cannot compute it at all; Metal's CONV_2D loops over the inputs in one thread per output.

ggml offers no setting through its API that avoids the first two defects, only environment variables:
`GGML_METAL_TENSOR_DISABLE`, read while ggml lists its devices, so that a library sets it in its host's process,
unsafely while another thread reads the environment; and `GGML_VK_DISABLE_MMVQ`, which also moves Q8_0's batched
products off their kernels.

## Decision

- **The submodule is the branch `speech.cpp` of github.com/nyosegawa/ggml**, pinned by commit: an upstream release tag,
  one commit of `test-backend-ops` cases that show the tag's defects, one commit for each fix, then one for each
  speed-up, and nothing else. A fix or a speed-up found between tags is one commit on top, with its own cases. A defect
  of ggml is fixed there rather than avoided in speech.cpp, and a commit goes when the upstream tag does the same (the
  table below).
- **A speed-up goes in only with cases that show it correct and its effect measured on one of speech.cpp's models**, on
  Metal and on the Windows machine's Vulkan GPU, the numbers and their conditions in its commit message.
- **Metal runs matrix products on the matrix units of the M5, M6, A19 and A20** through the tensor API, with a
  `kernel_mul_mm` of the fork's that stages both operands in half precision as the simdgroup kernel does (in float for
  an F32 product that asks for it) and multiplies them without relaxed precision. Its products are the simdgroup
  kernel's up to the order of the float sums: the RMS of their difference is at most 1.6e-6 of the output's on
  speech.cpp's shapes (Apple M5, 2026-10-15). The earlier chips keep the simdgroup kernel.
- **Vulkan keeps robust buffer access, of both storage and uniform buffers, on its coopmat2 matrix product
  pipelines.** It costs nothing measurable: on an RTX 2080 with the driver 591.86 (2026-10-20) the audio of Irodori-TTS
  and Qwen3-TTS is the same bit for bit and the times lie within their rounds' spread, and on the RTX 5090 a run of
  twenty sentences takes about 24 s either way.
- **A product whose activations ask with `ggml_prec_set_src(t, GGML_PREC_F32, 1)` keeps their range on every
  backend**; every other product is computed as in ggml. An F32 matrix is multiplied in float. Metal scales the
  activations of an F16 or quantized matrix by the power of two that brings them within 32768, as ggml's MUL_MAT_ID
  does, and the products back, which is exact and leaves activations within 32768 as they were. Vulkan keeps them on
  q8_1 where its kernel does not read the blocks' sums, and otherwise multiplies them in the scalar shaders that stage
  both operands in float. The CPU multiplies an F16 matrix by them in float. Which products ask is
  [the-ffn-down-projections-of-language-models-and-audio-token-decoders-keep-their-activations-in-float32s-range-on-every-device.md](the-ffn-down-projections-of-language-models-and-audio-token-decoders-keep-their-activations-in-float32s-range-on-every-device.md).
- **Vulkan convolves with an F32 kernel in float**, in the scalar shader on every device: a convolution has no way to
  ask, and speech.cpp's one F32 kernel, SEMamba's, needs float. Its convolutions take 1.6 to 2.7 times as long on an RTX
  2080 (2026-11-01).
- **Mamba-1 is one operation of the fork's, `GGML_OP_MAMBA1`**, on the CPU, Metal and Vulkan, from the input
  projection's output to the gated output, as mamba-ssm computes it. With it and Metal's F32 CONV_2D as an implicit
  matrix product, RE-USE in F32 enhances 10.44 s of speech in 3.70 s on an Apple M5, against 32.0 s with ggml's
  operations (2026-11-01).

The alternatives were turned down:

- The environment variables, set by the library. They change the environment of a host's process, and Vulkan's also
  moves Q8_0 off its kernels.
- Waiting for ggml-org/ggml to fix a defect or add a speed-up. The models give wrong results, or run more slowly, on
  supported platforms until then.
- Avoiding the shapes and the activations in speech.cpp, such as changing the codecs' windows, keeping Qwen3-TTS from
  K-quants on Vulkan or scaling RE-USE's activations down. Every graph can meet the shapes and every model with large
  activations the sums, and the defect stays for every other graph.
- A fork that carries fixes alone, with speed-ups only in speech.cpp's graphs. ggml's custom operations run on the CPU
  alone, and laying out the codecs' activations for upstream's Snake kernel would transpose them around each Snake or
  change every convolution of both codecs.
- Keeping Metal's tensor API off on every chip. It is as precise, and leaves the matrix units idle: on an Apple M5 with
  Q8_0 files (2026-10-15) the fork's kernel against the simdgroup kernel gives Irodori-TTS v4.1-Small RTFx 3.67 against
  2.37, Qwen3-ASR 0.6B's prefill 18 ms against 41 and Qwen3-TTS 1.7B's first audio 39 ms against 56.
- ggml's tensor `kernel_mul_mm` under relaxed precision. Its products lie 2e-7 to 3e-7 in NMSE from the exact product
  of the operands rounded to half, against 1e-14 to 2e-12 for the simdgroup kernel; Irodori-TTS v4.1-Small's synthesis
  lay 2.3 to 48.3 dB from the official's against 8.7 to 62.5 dB, and reazonspeech-nemo-v2's beam search changed the
  text of a 311 s input (2026-10-15).
- ggml's tensor `kernel_mul_mm` without relaxed precision. The units multiply its float activations in float, slower
  than the simdgroup kernel: Qwen3-TTS 0.6B's median first audio came after 0.072 s against 0.039 s (M5, 2026-10-12).
- Converting the activations to half precision once per product, into memory beside the output. It is slower than the
  simdgroup kernel on the codecs' largest products, at 0.6 to 0.8 of its speed where staging both operands gives 1.1
  to 1.4 times it (M5, 2026-10-15), and takes memory beside every product.
- Turning coopmat2 off on an affected GPU (`GGML_VK_DISABLE_COOPMAT2`). A run of the twenty sentences takes 1.2 to 1.5
  times as long on the RTX 5090. Keeping the robustness of the storage or of the uniform buffers alone still faults, and
  waiting for NVIDIA leaves Irodori-TTS failing on the drivers users hold.
- Every F32 by F32 product in float, whatever it asks for. Irodori-TTS's codec keeps F32 weights whose activations half
  precision holds, and took 0.481 s against 0.214 s for 4.9 s of speech on an RTX 2080 and 0.571 s against 0.454 s on
  an M5 (v4.1-Small-MF, 2026-11-01).
- Float only for products that ask for F32 accumulation (`ggml_prec_set_acc()`). speech.cpp asks it of every product,
  for Vulkan's accumulation.
- F32 products staged in half precision everywhere, for the speed of the matrix units. Half precision loses values past
  65504, which RE-USE's activations reach.
- Metal staging the operands of an F16 or quantized matrix in float where the activations ask. It took 1.5 to 2 times
  as long on the tensor API, and the scale loses nothing the CPU keeps, whose quantized products quantize the
  activations to eight bits.
- Vulkan scaling the activations as Metal does, which would keep the cooperative matrices. Its matrix shaders read the
  activations in a dozen variants, against one switch to the scalar shaders that already stage float for an F32 matrix.
- Mamba-1 written with ggml's operations, with an SSM_SCAN of Mamba-1 added on Vulkan and a faster one on Metal. The
  operations would still pass every step's activations through memory, and the backward direction would need its
  sequences flipped before and after.

## Consequences

The library does not touch the environment. On the M5, Metal computes as the simdgroup kernel computes but for the order
of the float sums, which moves the stage checks' errors as any change of that order does. A speed-up changes the results
of the graphs it covers on Metal and Vulkan by rounding alone, and the CPU's not at all, but for an operation of the
fork's, whose CPU kernel is its reference. A move to a newer tag runs the cases on the M5 and on the Windows machine's
Vulkan GPU before the submodule moves.

Each commit comes with what shows it, and goes when its upstream has the same:

| Commit | Shown by | Dropped when |
|---|---|---|
| Vulkan's q8_1 block sums | `test-backend-ops -o MUL_MAT -p large_b`: Q4_0, Q5_0, Q4_K and Q5_K products of activations from 2048 to 4096, and of activations from 512 to 1024 with weights from 0.5 to 1, on Vulkan | the tag passes those cases |
| Vulkan's ROPE offsets | `test-backend-ops -o ROPE` and `-o ROPE_BACK`: the cases with `v=4`, whose positions and frequency factors are views one element into a longer tensor, on Vulkan | the tag passes those cases |
| Snake fused with the channels along `ne[0]` (speed-up) | `test-backend-ops -o SNAKE_FUSE`: the cases with `channels_first=1`, on Metal and Vulkan | the tag fuses Snake in that layout |
| argmax takes the first of equal values | `test-backend-ops -o ARGMAX`: the cases with `ties=1`, whose rows repeat their largest value in every thread, on Metal and Vulkan | the tag's argmax takes the first of equal values on every backend |
| argmax reads a row with a threadgroup's threads (speed-up) | `test-backend-ops -o ARGMAX`: rows of 151,936 values, one to eight of them, on Metal and Vulkan | the tag reads a row of argmax with more than one subgroup on Vulkan and more than 256 threads among all rows on Metal |
| Metal's matrix units without relaxed precision (fix and speed-up) | `test-backend-ops -o MUL_MAT` on an M5, M6, A19 or A20: the F16 products of 64 and 192 columns, and the products of F32, F16, BF16, Q8_0, Q4_K, Q5_K and Q6_K weights whose outputs end inside a tile, whose K does not fill a step, with broadcast batches, permuted or strided activations and activations in half precision; and the stage checks of speech.cpp on Metal | the tag's tensor-API `kernel_mul_mm` passes those cases, gives the simdgroup kernel's products up to the order of the float sums, and is no slower |
| Metal's 4-bit scales in float | `test-backend-ops -o GET_ROWS`: the Q4_0, Q4_1 and Q4_K cases with `range` 0.04 and 0.004, on Metal | the tag passes those cases |
| the allocator plans a graph wired otherwise again | `test-gallocr-topology`: two graphs of as many nodes and leafs and the same sizes, wired otherwise, allocated one after the other with one allocator, on the CPU and Metal | the tag's `ggml_gallocr_alloc_graph()` plans such a graph again |
| a depthwise convolution of one position per channel takes the kernel's layout | `test-backend-ops -o CONV_2D_DW`: inputs [1, 1, 64] by 3x3 and [1, 1, 1024] by 9x9 with a channel-fastest kernel, in F32 and F16, on Metal and Vulkan | the tag passes those cases |
| F32 products in float where the activations ask for it, on Metal and Vulkan | `test-backend-ops -o MUL_MAT`: F32 by F32 whose src1 asks for `GGML_PREC_F32`, with values of 6.6e4 to 7.2e4 in the activations (128 to 64 at 151*81 and 251*161 positions, 129x77x1000, 1024x192x288) and in the matrix (129x77x1000), on Metal with and without the tensor API and on Vulkan | the tag passes those cases |
| activations that ask for F32 keep their range in products of F16 and quantized matrices, on Metal, Vulkan and the CPU | `test-backend-ops -o MUL_MAT -p src1_prec=f32` and `-o MUL_MAT_ID -p amax=100000`: F16, Q8_0, Q6_K, Q5_K, Q4_K, IQ4_NL and IQ3_XXS matrices of 2048x512 by activations of 6.6e4 to 1e5 at 1 to 363 rows, and 8 of 32 experts of them over 64 tokens, on Metal with and without the tensor API and on Vulkan | the tag passes those cases on Metal, Vulkan and the CPU |
| Vulkan's convolutions of an F32 kernel in float | `test-backend-ops -o CONV_2D`: an F32 kernel with values of 6.6e4 to 7.2e4 in the input (64 to 64 channels over 323 by 403, 8 to 17 over 19 by 17) and in the kernel (the latter), on Vulkan on a device with cooperative matrices, such as the RTX 2080 | the tag passes those cases |
| Vulkan's row-wise operations bounded | `test-backend-ops` NORM, RMS_NORM_BACK, L2_NORM, SUM_ROWS, MEAN and CUMSUM of rows of 64 with 513 rows, 513 over three dimensions and 40411, on Vulkan under a driver that writes outside a descriptor's range, such as MoltenVK | the tag passes those cases |
| Mamba-1 as one operation (speed-up) | `test-backend-ops -o MAMBA1`: d_inner 256 at 251 tokens of 161 and 481 sequences and 161 and 481 tokens of 251, each way, sequences of 1 and 5 steps, and d_inner 128 and 512 on Metal, on Metal and Vulkan | the tag has an operation of Mamba-1 that SEMamba's graph can take, as fast on Metal and Vulkan |
| Metal's kernel_mul_mm from K of 32 (speed-up) | `test-backend-ops -o MUL_MAT`: F32, F16, BF16 and Q8_0 weights with K of 32 to 63 over 9 to 3200 columns, broadcast and permuted, and the BF16 by BF16 products of K 32 to 48, on Metal with and without the tensor API | the tag sends products of K from 32 over more than 8 columns to kernel_mul_mm |
| Metal's F32 CONV_2D as an implicit matrix product (speed-up) | `test-backend-ops -o CONV_2D`: every case of an F32 kernel, among them SEMamba's convolutions on 2 s of 16 kHz audio, on Metal with and without the tensor API | the tag's Metal CONV_2D of an F32 kernel is as fast |
| Vulkan's coopmat2 products keep robust buffer access | no `test-backend-ops` case; Irodori-TTS v4 Large Q8_0 speaking the twenty sentences of speech-bench's `prompts/speak-ja-JP.json` in a loop on an RTX 5090 with NVIDIA's Windows driver 616.92 or 617.42 and the pipelines without robustness, which faults within thirty runs | NVIDIA's Windows driver runs that loop thirty times without a fault with the pipelines without robustness, or the tag keeps robustness on them |

Between tags, a fix or a speed-up found later is a commit of its own on top, with its cases. Moving ggml to a newer tag
starts the branch again from that tag: the commit of cases first, on which they run on the devices above, then each fix
the table still calls for, then each speed-up the tag still lacks.
