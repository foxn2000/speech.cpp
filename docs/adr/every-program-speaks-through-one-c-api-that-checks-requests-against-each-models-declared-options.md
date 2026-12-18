# Every program speaks through one C API that checks requests against each model's declared options

## Context

speech.cpp serves its own command line, worker and server, ASIST, other tools and bindings in other languages. A C++
interface has no stable ABI across compilers and standard libraries, and a binding needs a C layer anyway. The families
differ in what a request may ask, and a caller has to learn what a model takes before loading it, or keep tables of its
own that drift from the model's. A struct that gains a field changes the ABI, and a binding through ctypes with an older
layout reads the wrong memory instead of failing.

## Decision

- **One C API for every program.** The worker, the server and the command line speak through `speech.h` as other
  programs do, so the API they run every day is the one others get.
- **The same handles serve every task.** A model is loaded, described and freed alike whatever its task, and a request
  is made, set, cancelled and freed alike; the call of another task than the model's is `unsupported`.
- **One vocabulary of options, declared per family.** Every request option is a value of `speech_option` with a fixed
  snake_case name, which the worker, the server and the command line use as it is. A misspelled option is a compile
  error in C or an unknown name, never an answer of "not supported".
- **Neutral values pass, anything else a model does not take is an error.** A speed of 1, the language `auto`, no
  timestamps, an empty prompt and the like are accepted by every model, so a caller that knows nothing of a model can
  still send a request; any other value of an option the model does not take is `unsupported`, naming the option.
- **A request is an object whose setters check each value** as it is set, and the request checks what only the whole
  request shows before any work. An added option never changes the ABI, a binding mirrors no struct, and a mistake
  fails at the call that made it.
- **A model's information is read without loading it**, from the file's metadata.
- **Loading takes the same parameters for every family.** The warm-up is off in the library and on in the worker and
  the server, because a one-shot run gains nothing from computing twice.
- **The process is left as it was found.** Logs go to a callback the host sets, and until it sets one only warnings and
  errors go to stderr; the library sets nothing in the environment.

The alternatives were turned down:

- A C++ interface as the only one. It has no stable ABI, and every other language would need a C layer.
- A C API beside a worker that calls the families directly. The worker would not exercise the API, and the two ways in
  would drift apart.
- An HTTP mode in the worker as the way in for other programs. It would tie every caller to a process and a protocol.
- A handle per task (`speech_synthesizer`, `speech_recognizer`) with its own load, free, getters and cancel. Loading,
  devices, cancellation, the one-request rule and most getters are the same for every task, and a handle per task would
  multiply the API for a difference one getter states.
- Load parameters that one family ignores, such as voices given to a recognizer. The caller would not learn that what it
  passed means nothing.
- Structs with a leading size, read by offset, as Piper and the Linux kernel do. A binding still mirrors each version's
  layout, and a wrong value is still found only when the request runs.
- Ignoring an option a model cannot follow. The caller gets audio other than what it asked for and no sign of it.
- A status for "not supported" that a caller may take for success, as CrispASR's -2 is taken by its own Python binding.
- Options and capability questions as free strings, as audio.cpp has them. A misspelled question is answered "no".
- A request type per family, as whisper.cpp's `parakeet.h` and sherpa-onnx's sub-structs per model have it. Most
  options mean the same in every family, and the API would grow with each one.
- One API version that additions do not raise. A binding that binds its imports up front cannot tell an older library
  that lacks a function.

## Consequences

ASIST and other callers read voices, languages, ranges and limits from a model's information instead of tables of their
own. A family is added with its line in the table of families, its engine and its table of options; the setters, the
information and every entry point take its options without a change of their own.
