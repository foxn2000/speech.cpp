# Nemotron 3.5 Transcribe runs in speech.cpp, checked against NeMo Speech's modules with the Transformers language model on the CPU, and its file keeps the MTP layers and CTC head

## Context

Nemotron 3.5 Transcribe (nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B) is a speech LLM of 34B parameters, 4.3B active:
a parallel expert encoder of NeMo's Transformer ASR encoder and Nemotron 3 Diarization, a projection to a hybrid
Mamba-2, attention and MoE language model with two layers of multi-token prediction (MTP), and a CTC head that aligns
the text to the audio for word times. NVIDIA serves it with vLLM and its NeMo Speech plugin on one 80 GB GPU;
NVIDIA's NeMo-Speech.cpp runs its language model through llama.cpp.

The official entry point, NeMo Speech's SALMAutomodel, builds the language model through NeMo Automodel, whose Mamba
layers run only mamba_ssm's Triton kernels: it cannot run on a CPU, and on a GPU in float32 it needs about 140 GB.

## Decision

- speech.cpp runs the model as a family of its own, one GGUF file per model in this repository's layout.
- The reference is NeMo Speech's own modules on the CPU in float32 (tokenizer, prompt format, perception module and
  generation) with Transformers' NemotronH as the language model, loaded from the checkpoint's tensors and set to the
  checkpoint's Mamba step-size limit where Transformers' differs.
- The file keeps every part of the checkpoint an inference reads, the MTP layers and the CTC head among them, so that
  speculative decoding and timestamps need no new file.

The alternatives were turned down:

- The official entry point on a GPU in float32. It needs a GPU of more than 140 GB, and its Mamba kernels compute in
  TF32, which would bound the checks far below what the port's float32 computes.
- Running the language model through llama.cpp, as NeMo-Speech.cpp does. A program that speaks and recognizes would run
  two runtimes with two file layouts.
- Leaving the MTP layers and the CTC head out. Each would cost a new layout and a new download once it is used.

## Consequences

The reference's language model is Transformers', not the Automodel or vLLM implementation NVIDIA trains and serves, so
the transcripts of NVIDIA's vLLM serving are compared with the dumps' in speech-bench. The F32 file is about 136 GB,
larger than any GPU speech.cpp runs on, so the language model's checks load one layer at a time.
