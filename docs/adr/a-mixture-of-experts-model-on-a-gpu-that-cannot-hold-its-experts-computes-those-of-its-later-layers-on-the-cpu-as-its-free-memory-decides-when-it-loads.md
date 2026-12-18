# A mixture-of-experts model on a GPU that cannot hold its experts computes those of its later layers on the CPU, as its free memory decides when it loads

## Context

Three families are mixtures of experts: Drama 3, which speaks, Nemotron 3.5 Transcribe, which recognizes, and Haru,
whose Haru-122B-A10B-Preview converses. Their routed experts hold most of their weights: 18.1 GB of Drama 3's 20.8 GB
in Q4_K, about 29.4 of Nemotron 3.5 Transcribe's 34 billion parameters, and 65 GB of Haru-122B-A10B-Preview's 77 GB
in NVFP4. An Apple M5 holds either whole; a GPU of 8 GB, such as an RTX 2080, does not. A
request also needs memory beside the weights for its caches and the buffers of its graphs, up to about 2 GB for Drama 3.

ggml's scheduler runs a graph over several backends and puts each node on the backend that holds the weights it reads;
neither Metal nor Vulkan computes from the CPU's buffers, so a layer whose experts the CPU holds becomes a split on the
CPU between two on the GPU. With Drama 3 Q4_K on an RTX 2080 with Vulkan and an i9-9900K (2026-10-15), a row of the text
model took 9.8 ms with every expert on the GPU; a layer whose experts the CPU computes adds about 1.15 ms, 0.55 ms of
reading its 8 experts and two round trips of about 0.3 ms that wait for a submission to end.

## Decision

- **A model loaded on a GPU keeps there the experts of as many layers, from the first, as the GPU's free memory holds
  when it loads**, beside the rest of the model's weights, the caches of its largest request and a reserve for the
  graphs. The model allocates those caches and its largest graphs' buffers as it loads, so that a model loaded after it,
  as `speech serve` loads one of each task, cannot take their memory. The CPU holds the experts of the later layers and
  computes them, the prompt's included, with the load's threads in a pool that waits between graphs. A GPU that cannot
  hold the rest of the model beside the reserve refuses the load as out of memory, naming what it has free and what
  the model needs.
- **The placement is said, not hidden**: the load logs a warning naming the layers computed on the CPU, the model's
  information reports the CPU's threads, and the request option `experts_on_cpu`, true by default, lets a caller that
  wants the GPU's speed or nothing refuse such a model, as a value out of the range it takes.
- **A family says what its requests need beside the weights and which tensors it loads**, so that the placement counts
  only what the model reads: Nemotron 3.5 Transcribe bounds the scores of a block of its prompt and does not load its
  multi-token prediction layers.

The alternatives were turned down:

- Every layer's experts on the CPU wherever the model does not fit. A layer whose experts the GPU keeps costs nothing of
  the 1.15 ms, so the GPU's free memory is worth filling: a row took 46 ms with 10 layers kept against 56 ms with none.
- Whole layers on the CPU, as llama.cpp's layer split runs a model. It crosses between the devices twice a row instead
  of twice a layer, but the CPU then reads each such layer's 25 MB outside the experts as well as its experts' 14 MB, at
  about 30 GB/s against the GPU's 448 GB/s.
- Choosing the layers by trying to allocate them and keeping what fits. The weights take the memory that a request's
  caches and graphs need later: with the experts of 12 layers kept, a request of 1,070 rows ran out of memory.
- The scheduler's offload of the prompt's experts to the GPU, which copies each layer's experts over for every block of
  the prompt: a prompt of 46 rows took 2.5 s against 1.0 s on the CPU.
- A load parameter instead of a request option. The load parameters are the same for every family, and a request option
  reaches the worker's and the server's flags as every option does.

## Consequences

On an RTX 2080 a Drama 3 model keeps the experts of 5 layers on the GPU and speaks at 0.5 to 0.6 times real time, its
first audio after 1.1 to 1.3 s, and a prompt of 8,000 rows of references takes about a minute before the first audio. A
GPU of 12 or 16 GB keeps about 18 or 27 layers' experts and comes nearer real time. Every such model holds the memory of
its largest request from its load on, whatever requests it serves. The CPU computes its experts in its own arithmetic,
which differs from the GPU's by rounding.
