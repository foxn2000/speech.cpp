---
name: add-model
description: Port a speech model to speech.cpp, or update or extend one it has. Covers trying a candidate in speech-bench before taking it up, pinning the official implementation, dumping its tensors, converting to one GGUF file, the family's C++ port, stage-by-stage checks against the official code, request options, the entry points, the Hugging Face files and catalog, and measuring in speech-bench. Use when asked to add, port, support, convert or update a model or model family, or to expose an official option or feature of one (新しいモデルを追加、移植、対応、モデルの更新、公式のオプションに対応、変換し直し). Not for a defect in one existing stage, a documentation change (docs), or cutting a release (release).
---

# Adding or updating a model

A model in speech.cpp is trusted for two reasons: every stage is compared with the official implementation, and a
request that asks nothing new gives what the previous release gave. Everything below protects those two promises.
AGENTS.md holds the rules for the layout, the checks and the entry points; this skill adds the order of work and the
checks that are easy to forget.

## 1. Before writing code

- **Try the model in speech-bench first** (github.com/nyosegawa/speech-bench): in its official implementation, through
  an adapter (section 7), and in the runtimes that already run it. Take it up only if its accuracy on the bench's sets,
  its speed and its memory justify a port. The measurement stays in speech-bench, where later ports compare with it.
- **List every field of the official request** (the runtime's request object, the arguments of `transcribe()` or
  `generate()`, the server's form). Decide each one: a request option, a property of a voice file, or not offered, with
  the reason.
- Before naming an option, look for a field of OpenAI's audio API (speech, transcriptions and the Realtime session)
  that takes the same input. Where there is one, use its name: OpenAI's clients send it, and `speech serve` takes every
  option by its name.
- Write these decisions in a record (adr skill) before porting. A field found later changes the C API.
- **List what the checkpoint holds.** Dropping weights at conversion (a second head, a null speaker, a caption encoder)
  means a new layout later, an upgrade of every file users have, and a new upload. Drop nothing without a record that
  says why.

## 2. Reference, dumps and conversion

Read [references/reference.md](references/reference.md) for the reference folder, what a dump must contain, and how
the conversion names keys, files and layouts.

- Dump every stage, with the noise fixed, for each new option and each setting a request can take.
- `convert.py` writes F32, which the checks run on. `speech quantize` makes every other type, each tensor as the
  family's `layout.cpp` table stores it. Decide in that table which tensors a type may change.

## 3. The port

- `src/families/<family>/` reads one GGUF file through its `layout.cpp`, which says every key, every tensor and the
  types each tensor may take. A layout change follows AGENTS.md's [GGUF layout](../../AGENTS.md#the-gguf-layout)
  rules, so that no user downloads a file again.
- The engine (`src/engines/<family>-engine.cpp`) declares the options the model takes, with defaults and ranges read
  from the file. An option without effect, or a value the model cannot compute, is refused with the option named, never
  ignored.
- The FFN down projections of a transformer pretrained as a language model, or of one that predicts audio tokens one at
  a time, multiply through `mul_mat_f32_activations()` (`mul_mat_id_f32_activations()` for experts). Their inputs pass
  half precision's 65504 at some tokens, in the official weights or in a fine-tune of them, and otherwise the GPUs'
  matrix kernels stage activations in half precision. Any other product whose inputs reach that range does the same.

## 4. Checks

Read [references/checks.md](references/checks.md) before setting or loosening any bound. Each check prints its usage
when run without arguments, and each `dump.py` and `convert.py` says its own at the top.

- Check each stage from the dump's own inputs: on the CPU in F32 to a tight bound, on Metal, and on Vulkan
  (windows-check). Tokens and text compare exactly; tensors compare by SNR.
- **Unchanged behaviour:** a request that sets none of the new options gives the previous release's float samples bit
  for bit, and a window or chunk size may follow the machine's speed only where every size gives the same samples
  ([references/checks.md](references/checks.md#bit-for-bit-claims) says how to show both).
- Write a check that fails without your change, wherever one can be written.

## 5. Entry points

- C API: new options go at the end of the vocabulary, marked with the minor version that adds them. The minor version
  rises once per release. Options a family does not take are refused by the table, not by code.
- The worker, the server and the command line take the option by its name. Run every smoke script the change touches,
  with a model of each family ([AGENTS.md's table](../../AGENTS.md#build-and-check)).

## 6. Synthesis or recognition

- [references/synthesis.md](references/synthesis.md): voices, length, sampling, streaming, interruption, and what the
  official output adds that speech.cpp does not.
- [references/recognition.md](references/recognition.md): decoding, prompts, languages, long audio, results and
  streaming.

## 7. Files, catalog and measurement

Read [references/distribution.md](references/distribution.md). In short:

1. One `sakasegawa/<Upstream>-GGUF` repository per upstream model, with a card and the `speech info --json` of each
   file beside it, uploaded only when the maintainer approves.
2. `python3 tools/catalog/update_catalog.py`.
3. speech-bench's catalog, and a measurement against the official implementation and the other runtimes, with peak
   memory and VRAM beside the speed.

## 8. Finishing

- A record for every choice the code cannot show (adr skill), and the docs pages that describe the model (docs skill).
- One pull request per coherent unit (pull-request skill).

## 9. Working in parallel

- Several families can move at once, each in a worktree of its own.
- Commit as each part works, so that a stopped session loses nothing.
- Share the machine as AGENTS.md's [Build and check](../../AGENTS.md#build-and-check) says: one family's long CPU F32
  checks at a time, GPU work under a lock, a bounded `-j`, and no `pgrep -f` loop.
