# A FastConformer model on a GPU decodes on the CPU where its decoding weights are quantized, and a request can choose either device

## Context

A FastConformer recognition runs the encoder as one graph and then decodes, each step of the decoding one small graph
of the prediction network and the joint: products of matrices of up to 8,198 by 640 with a vector or four. The beam
search computes 638 such graphs for 25.5 s of audio, greedy decoding about one per token. On a GPU each graph is a
round trip of about 0.3 ms on Metal and 0.6 to 0.7 ms on Vulkan.

On the CPU a step's time follows the bytes of weights it reads. With 4 threads on an Intel i9-9900K, a step of
parakeet-tdt-0.6b-v3 took 228 µs in Q8_0 and 562 µs in F16; on an Apple M5, 116 µs and 209 µs (2026-10-13). The
weights the decoding reads are 2 to 3% of a file: 11.5 MB of reazonspeech-nemo-v2's Q8_0 file and 35.0 MB of
parakeet-tdt-0.6b-v3's F16 file.

## Decision

- **The request option `decode_on_cpu` chooses where the decoding computes, and its default follows the file's
  decoding weights**: true where every matrix the decoding multiplies by is quantized, false where they are F16 or F32.
  Every FastConformer transducer declares it, so that a request does not depend on the device the model was loaded on;
  on a model on the CPU both values decode there. A CTC model (KLab-ASR) does not: its head is one product in the
  encoder's graph, and its decoding takes each frame's argmax on the host, with no graph to place.
- **A model on a GPU copies the tensors its decodings read into the CPU's memory when a request first decodes on the
  CPU**, once, in the file's type, from its tensors on the GPU. A warm-up decodes on the CPU where the file's default
  does, so that a server's first request finds the copy made.
- **The CPU decodes with the load's threads, in a pool that waits between graphs.**

Whole recognitions measured (2026-10-13): on an Apple M5 with Metal, decoding on the CPU took 1 to 21% less time for
every file measured, F16 and Q8_0; on Windows with an RTX 2080 on Vulkan and an i9-9900K, it took 15 to 17% less time
for reazonspeech-nemo-v2 and parakeet-tdt_ctc-0.6b-ja in Q8_0, and 18% more for parakeet-tdt-0.6b-v3 in F16.

The alternatives were turned down:

- Decoding on the CPU whatever the weights. parakeet-tdt-0.6b-v3 in F16 took 18% longer on the i9-9900K than decoding
  on the RTX 2080, where the M5 gained 5%, and an F16 step on the i9-9900K takes about as long as Vulkan's round trip or
  longer.
- Decoding on the GPU alone. With quantized weights every step pays a round trip that costs more than the step's
  arithmetic.
- A copy converted to F32, whose arithmetic would be nearer the GPU's. Each step reads twice the bytes of F16 and four
  times those of Q8_0: it was 7 to 30% slower than decoding on Metal for every model on the M5.
- A copy of F16 weights converted to Q8_0, which the CPU computes fastest. It changes the precision of the weights the
  file holds, which a user chose with the file.
- The copy loaded with the model. A file whose requests decode on the GPU by default would hold up to 35 MB that no
  request reads unless it asks; making the copy when a request first asks took 1 to 8 ms on the M5.
- The copy read from the file when a request first asks. The file can have been replaced or removed since the model
  loaded, and the request would fail or decode with other weights than the GPU's.
- A second copy of the whole model on the CPU. It doubles the memory of the weights, where the decoding reads 2 to 3%
  of them.
- The CPU reading the GPU's own buffers. It works only where the GPU's memory is the host's, as Metal's is on Apple
  silicon; a discrete GPU on Vulkan has no buffer the CPU can read in place.
- ggml's threads started for each graph, as its CPU backend without OpenMP does. On the M5, reazonspeech-nemo-v2's beam
  search took 950 ms with 4 threads started for each graph and 856 ms with a pool of 4.

## Consequences

The decoding on the CPU computes in the CPU's arithmetic, which differs from the GPU's: the CPU multiplies Q8_0 weights
by inputs it rounds to 8 bits and, on ARM, sums products of F16 weights in half precision. Where two choices score
almost the same, the text or a token's frame can differ from the GPU's: with reazonspeech-nemo-v2's Q8_0 file, the
311 s input of the checks comes out one word different.

A recognition that decodes on the CPU occupies the CPU's threads while it decodes. A caller that wants the CPU free or
the GPU's arithmetic sets `decode_on_cpu` to false; one whose CPU decodes F16 weights faster than its GPU's round trip,
as the M5 does, can set it to true.
