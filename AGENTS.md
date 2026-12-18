# AGENTS.md

## Project

- speech.cpp runs speech models in C++ on [ggml](https://github.com/ggml-org/ggml).
- It runs on macOS arm64 with Metal, Windows x64 with Vulkan or the CPU alone, Linux x64 with Vulkan or the CPU alone, and in browsers
  as WebAssembly.
- It is a library with one C API, `include/speech.h`, for any program that speaks text, recognizes speech or detects
  it: ASIST's worker, other tools, bindings and other people's applications.
- Each model's official implementation is the reference: every stage of a port is checked against tensors dumped from
  it.
- README.md and `docs/` are the documentation for users. What a developer needs is in the code, this file and
  `skills/`. `docs/adr/` keeps the decisions.
- Read the relevant implementation and its check before changing behavior.

## Architecture

Keep these boundaries explicit: code does not reach past its module for an operation that belongs to another one.

### `include/speech.h`: the C API

- The way into the library for every program and binding.
- Plain C, opaque handles and UTF-8 strings. No C++ exception or type crosses it.
- Errors are statuses whose category says what failed. `speech_last_error()` gives the message and
  `speech_last_error_option()` the input at fault.
- The API has two versions. A change an existing caller notices raises `SPEECH_API_VERSION_MAJOR`, which is the shared
  library's SOVERSION. An added function, option or enum value raises `SPEECH_API_VERSION_MINOR`, once a
  release: the first change of a release that adds one raises it.

### `src/api/` and `src/engines/`

- `src/api/` implements the C API over `src/engines/engine.h`, the interface of one family.
- There is one engine per family, `src/engines/<family>-engine.cpp`.
- An engine declares in one table the request options its family takes, with their defaults and ranges read from the
  model file. It turns a request checked against that table into the family's request.
- The setters, the model information and its JSON read that table and nothing else.
- The table of families in `src/api/speech.cpp` gives each family's task (synthesis, recognition, detection,
  diarization, enhancement or dialogue), the layout its reader takes (which names the `general.architecture` of its
  files), its engine and, for a family that takes voice files, how it makes one.
- `speech_model_load()` and `speech_model_info_open()` choose the family from that table. Adding a family is adding
  its line.

### `src/families/<family>/`

- The code of one architecture, whichever weights it is given: `qwen3-tts/` runs Qwen3-TTS 0.6B and 1.7B.
- A family reads its model's one GGUF file, its codec included. It turns text into audio, or audio into text, into the
  regions where someone speaks, into who speaks where, into the same audio enhanced or, for audio heard a frame at a
  time, into a conversation's frames.
- A family knows nothing of the C API, the worker protocol or the command line.
- Its `layout.cpp` says what its reader takes: the architecture, the layout version, every key with its type, and the
  tensors the keys call for.

### `src/common/`

- What two families use in the same role.
- Code moves there when a second family needs it, not before, and never as a framework for families that do not exist
  yet.

### `tools/`: the `speech` executable

- `speech` is the one executable for users, with a subcommand per program.
- Every subcommand reaches the models only through the C API.
- `tools/cli/` holds the subcommands `tts`, `asr`, `vad`, `diarize`, `enhance`, `talk`, `voice`, `info`, `devices`,
  `models`, `pull`, `rm`, `quantize` and `update`, and `main.cpp`, which dispatches them and prints the notice of a
  newer release on a terminal.
- `tools/worker/` holds `speech worker`, and `tools/server/` holds `speech serve`.
- `tools/common/` holds what the subcommands share:
  - the one parser of every command line, which makes a flag of each option of the C API's vocabulary;
  - the JSON reader, and the request options read from text or JSON and set through the library's setters;
  - transcription by regions, for `asr --vad` and `serve`;
  - the speakers within a region or an utterance, for `asr --diarize` and `serve`;
  - the enhancement of a recording, passed as it settles or gathered whole for a recognition, for `enhance`,
    `asr --enhance`, the worker and `serve`;
  - the synthesis of a text a sentence at a time, for a model whose request speaks a short time, for `tts` and `serve`;
  - the assembly of utterances from audio that arrives while someone speaks, each enhanced whole before its last
    reading where asked, for `asr -`, `asr --live` and the server's Realtime sessions;
  - OpenAI's Realtime server events, which `asr -`, `asr --live` and the Realtime sessions all write;
  - the Realtime session and OpenAI's error object, for the server.
- `tools/catalog/` names models:
  - `catalog.json` is the catalog of the release. `update_catalog.py` writes it from Hugging Face, and the build
    compiles it in.
  - It holds the cache folder and fetches a named model with the system's curl. `models`, `pull`, `rm` and every
    subcommand that takes a model share this.
  - It asks github.com for the latest release with the same curl, for `update` and the notice.
- The library never reaches the network.

#### The worker

- The worker's protocol is JSON Lines: one JSON object per line on stdin and stdout.
- It is the contract of every program that starts the worker, ASIST among them.
- stdout carries the protocol and nothing else. Every log goes to stderr.
- Every request gets exactly one terminal message.
- The `ready` message carries the protocol's version, the release and the model's information.

#### The server

- `speech serve` serves a synthesis, a recognition, a detection, a diarization, an enhancement and a dialogue model to
  programs that speak HTTP.
- It speaks OpenAI's audio API (`POST /v1/audio/speech`, `POST /v1/audio/transcriptions`, `GET /v1/models`,
  `GET /health`), speech.cpp's own `POST /v1/audio/enhancements`, OpenAI's Realtime transcription over a WebSocket at
  `/v1/realtime`, and conversations with a dialogue model over speech.cpp's own WebSocket at `/v1/dialogue`.
- Like the worker, it reaches the models only through the C API.
- OpenAI's error object is mapped from the library's error categories alone.
- The server runs one request at a time, in arrival order, and cancels the request of a client that goes away.
- It holds one model of each task, and replaces one only once its requests have ended.
- A Realtime session (with commits or `server_vad`) lives in `tools/common/`. The server carries its messages over the
  WebSocket and gives it the recognition, detection, diarization and enhancement models it holds.
- `tools/server/page/` is the page of `speech serve --open`: plain HTML, CSS and JavaScript modules compiled into
  `speech`. The server serves it with the endpoints that fetch and load models, and guards them with the Host and the
  Origin.

### `checks/`

- One check per ported stage (`*-check.cpp`) compares the stage with the reference dumps.
- A family's checks are in `checks/<family>/` and those of `src/common/` in `checks/common/`. The headers they share
  are at the top of `checks/`.
- Checks reach into `src/` for the stage they check. They are built but not released.
- `checks/run.py` runs the stage checks of the families and devices it is given, with the model files and dumps it
  finds, in the order data flows, one line per check.
- `checks/api/` holds `speech-api-check`, which runs the C API through the shared library. With no task argument it
  takes a synthesis model; `transcribe`, `detect`, `diarize`, `enhance` and `dialogue` take a model of that task. Each
  task has a C file of its own, and a family with rules of its own (Irodori-TTS, Drama 3) has one too.
- `checks/smoke/` holds the smoke scripts. Each drives an entry point as its caller does and fails on a defect: the
  worker, the server's endpoints, the page in a headless Chrome, the server through the official openai-python client,
  the command line against the worker, the naming, fetching and removing of models against a temporary model folder,
  and the WebAssembly build. The table in [Build and check](#build-and-check) says which to run.
  - `worker_client.py` checks every line and one terminal message per request.
  - `server_client.py` stops the server however the script ends.
  - `wasm_browser_smoke.mjs` runs the WebAssembly page against `speech vad`, or, with `--started`, checks without a
    model that its modules start, as CI checks the archive.
- A script that needs packages outside the standard library is a uv script, with its dependencies pinned in the script
  and in a lock file beside it.
- `checks/compare/` holds the scripts that compare two builds or releases:
  - `same_audio.py`: the audio of the same requests, bit for bit;
  - `quantize_compare.py`: the files `speech quantize` makes against the converters' files;
  - `quantize_releases.py`: the first release that reads each file.

### `measure/`

- What measures and passes or fails nothing.
- The times of stages (`<family>-timing.cpp`, built with the checks) of Qwen3-ASR, FastConformer, Qwen3-TTS,
  Irodori-TTS and SEMamba, and of Haru's conversation.
- The times of llama.cpp's llama-server on Qwen3-ASR's dumps, and of Irodori-TTS with and without a caption.
- The accuracy of each longest region of transcription by regions.
- How late live transcription over `/v1/realtime` is, for one build or two on the same recordings.

What goes here and what goes to speech-bench:

- speech.cpp keeps what passes or fails (the checks, the smoke scripts and `checks/compare/`), and what measures from
  inside the library or its entry points: the time of each stage and the delay of live transcription.
- speech-bench (github.com/nyosegawa/speech-bench) measures what a user sees of a whole request (speed, latency, memory
  and accuracy) across speech.cpp's builds and other runtimes.
- speech-bench also tries a model in its official implementation and in the runtimes that already run it, before
  speech.cpp takes it up.
- Any other comparison of builds or of runtimes goes to speech-bench, not into `measure/`.

### `wasm/`

- What goes beside the library built for WebAssembly, which `emcmake cmake` configures.
- The build compiles the C API whole into `libspeech.js` and `libspeech.wasm`, or, with `SPEECH_WASM_THREADS`, into
  `libspeech-threads.js` and `libspeech-threads.wasm`.
- It holds the families `SPEECH_WASM_FAMILIES` names, each a line of the table of families that the build keeps.
- `speech.mjs` is the thin module that calls the library from a Worker and reads a model from its Blob through
  WORKERFS. `wav.mjs` reads a WAVE file as `src/common/wav.cpp` does.
- `index.html`, `page.mjs` and `worker.mjs` are a page that detects speech in a file with them.
- `serve.py` serves the folder cross-origin isolated, as the module with threads needs.
- The WebAssembly build makes neither the executables nor the checks.

### `reference/<model>/`

- A uv environment that pins the official code, PyTorch and the rest.
- `pins.py`, which pins the checkpoints by revision.
- `convert.py`, which converts the official weights to one GGUF file per model.
- The scripts that run the official implementation to dump reference tensors. Dumps go to `reference/<model>/out/`.
- `reference/resample/` does the same for the resampler of `src/common/`, against torchaudio.
- `reference/npy_to_wav.py` writes the audio of a dump as a WAVE file.

## Code

### Dependencies and the build

- C++17, with ggml as a git submodule and no other dependency, except two single headers vendored by commit and
  compiled into `speech` alone:
  - cpp-httplib's, in `vendor/cpp-httplib/`, for `speech serve`;
  - miniaudio's, in `vendor/miniaudio/`, for the microphone of `speech asr --live` and the microphone and audio output
    of `speech talk --live`. It loads the system's audio library only when a device opens.
- The library and `libspeech` never include either header.
- `speech` has the library linked in statically. A release is one executable beside the shared library `libspeech`,
  which exports the C API and nothing else, for bindings and other programs. On macOS and Linux, ggml is linked in
  statically; on Windows, `ggml.dll`, `ggml-base.dll`, `ggml-vulkan.dll` and the `ggml-cpu-*.dll` backends sit beside
  `speech.exe` and `speech.dll`.

### The ggml fork

- The submodule is the branch `speech.cpp` of github.com/nyosegawa/ggml. It holds, in order:
  - an upstream tag of ggml-org/ggml;
  - a commit of `test-backend-ops` cases;
  - one commit for each defect of the tag that speech.cpp's models meet, which its cases show;
  - one commit for each speed-up of speech.cpp's models that the tag lacks, with cases that show it correct and its
    effect measured on Metal and on Vulkan.
- A defect of ggml is fixed there, with its cases, rather than avoided in speech.cpp.

### The C API

- Anything the C API returns is owned by the library, and the header says for how long.
- A model serves one request at a time, and the header says which functions any thread may call.

### The GGUF layout

- The layout is this repository's own: one file per model, its codec included.
- `reference/<model>/convert.py` writes it, the family's `layout.cpp` reads it, and `speech.layout` names its version.
- The model's identity and languages are in the GGUF specification's own `general.` keys (ggml's `docs/gguf.md`),
  under the names it gives them. The converter names the file from them by the specification's naming convention.
- No key of speech.cpp's own holds a fact the specification has a key for.
- Every key is required, except `general.finetune` and `general.version` where a model has none and
  `general.quantization_version` where it is not quantized. Every key has one type.
- The tensors are exactly the ones the keys call for.
- A change of layout changes the converter and the reader in the same commit.
- A change that a reader of the previous layout cannot read raises `speech.layout`, adds the release that reads it to
  the converter's table, and brings the previous layout up in the family's one upgrade function.
- Every model constant lives in the file, from the checkpoint or, where it has none, from the official code. The
  converter says where.

### Errors

- Do not add fallback behavior. Fail loudly rather than degrade silently.
- Each of these throws an `Error` of its kind with a message (`src/common/error.h`), naming the input at fault where
  there is one: a GGUF without a key or tensor, a key of another type, a tensor the keys do not call for, a layout the
  reader does not know, a text longer than the model takes, a WAVE format that is not understood, and a device that
  does not start.
- The C API returns each error with its category, and every subcommand passes it on: the worker as `error` or `fatal`,
  the server as OpenAI's error by the category alone, and the command line as `speech: <code> (<option>)`.
- Nothing is truncated or moved to another device behind the caller's back. A part of a model's work that runs on
  another device by design is on the model's page, with a request option that keeps it on the model's device.
- The library checks what it is given before ggml sees it, so that no input makes ggml abort the process.

### Design

- Fix a defect where its cause is, in a form in which it cannot happen, rather than with a guard for the one case that
  showed it. The code after the fix reads better than before.
- When a fix is much larger than the defect, or needs a choice only the user can make, stop and ask instead of
  patching.
- Persist each fact in one authoritative place and derive the rest from it.
- Extract code only when it creates a coherent responsibility, a reusable boundary or an independently checkable unit.
- Introduce a shared abstraction only after two current implementations show the same responsibility with meaningful
  variation.
- A file approaching 500 lines calls for a review of its responsibilities. Split it when a coherent one can be
  extracted, not to meet a line count.
- Every download is pinned: a Hugging Face repository by revision, a git dependency by commit, Python packages by
  `uv.lock`, and the Vulkan SDK in CI by version.

### Platforms and paths

- On Windows, `speech` reads its command line as UTF-8, sets stdin and stdout to binary, and defines `NOMINMAX` before
  `windows.h`.
- A path is a UTF-8 string from the command line to the file. A C stream opens it with `open_file()` (`src/common/utf8.h`), and a C++ stream
  through `std::filesystem::u8path()`. On Windows, `fopen()` and a stream opened on a `std::string` read the path in
  the ANSI code page, so a path with any character outside ASCII is not found, and `ggml_fopen()` opens in ggml's own
  C runtime when ggml is a shared library.
- A Linux release runs on glibc 2.34 and needs no shared library but glibc's and, in the Vulkan build,
  `libvulkan.so.1`. CI fails a build that needs more. It is built on the oldest Ubuntu GitHub hosts, with libstdc++
  linked in and ggml's OpenMP off.
- A Windows release needs no DLL outside its archive and Windows' own, except `vulkan-1.dll` on `ggml-vulkan.dll`
  alone, so `speech.exe` starts without a Vulkan driver. CI fails a build that needs more. It is built with the C
  runtime linked in and ggml's OpenMP off.
- Model weights, reference dumps and audio are never committed. `.gitignore` covers `models/`, `reference/*/out/`,
  `*.gguf` and `*.wav`.

## Comments

- Write comments in English, in full sentences and the present tense. Other languages appear only as data, quoted
  verbatim.
- Say only what the code cannot: the layout of a tensor, a quirk of ggml or of the official implementation and the
  failure it causes, a measured value with its condition and date, a constraint, or why the simpler approach was
  rejected.
- Do not restate names, narrate steps, or mention history, TODOs, docs, tickets or conversations.
- Put doc comments (`/** */`) on the declarations in headers and on non-obvious declarations in a file, without
  parameter or return tags.
- A tool starts with a comment that says what it does and its usage.
- Inside a function, a comment goes on its own line above the code. No trailing comments and no banner comments.

## Tests

- The checks are the tests. A check runs one stage on the reference dump's inputs, compares its output with the dump,
  prints the error (SNR, largest difference, argmax agreement), and exits with a failure when the error is beyond what
  the stage's arithmetic explains.
- A failing check points to a defect. A check does not fail on a deliberate change of wording, a name or a configured
  value, and does not only assert that something exists.
- Add or update the check of a stage whose behavior changes. Run it on the CPU in F32 and on the GPU before committing.
- A change to code that runs on the GPU is also run on Vulkan, on the Windows machine.
- A port of a model checks each stage in the order data flows, with the stage's own inputs from the dump, so that the
  first stage that departs is the one reported.
- Checks need weights and dumps that are not in the repository, so CI builds them but does not run them.

## Text

- The output of the tools, README.md, `docs/` and AGENTS.md are English. Japanese and other languages appear only as
  data: texts to speak and model output.
- The one exception is README.ja.md, README.md in Japanese, which says what README.md says. A pull request that changes
  README.md changes README.ja.md the same way.
- An error message names what failed and what to do.
- Speed is RTFx, the seconds of audio over the seconds they took, so that larger is faster, as Hugging Face's Open ASR
  Leaderboard gives it.
- The other figures take their common names: the time to first audio of a synthesis, the load time, the peak memory,
  and latencies as p50, p90 and p99. The tools' output and the documentation say them alike.

## Decisions

- `docs/adr/` keeps the decisions the code cannot show, one file each, named by what it decides and without a number.
  The file names are the index.
- Before changing a behavior, list the folder and read the records whose names cover it. If the change contradicts one,
  say so to the user first.
- Before committing, ask whether the work settled a choice or turned an approach down for good. If so, the record goes
  into the same commit (`adr` skill).
- A record states the decision as it stands.
- Nothing else names a record: not the docs, this file, a skill or a comment.

## Workflow

### Build and check

- Build with `cmake -B build && cmake --build build -j`.
- Before committing code, run the checks the change touches. A family's stage checks run with
  `python3 checks/run.py <family> --devices cpu,gpu`.

A change to one of these also runs the checks beside it. The smoke scripts are in `checks/smoke/`.

| A change to | Also runs | With |
|---|---|---|
| the C API or the worker | `speech-api-check` and `worker_smoke.py` | each synthesis family |
| | `speech-api-check transcribe` and `worker_recognition_smoke.py` | each recognition family |
| | `speech-api-check detect` | Silero VAD |
| | `speech-api-check dialogue` and `worker_dialogue_smoke.py` | Haru |
| | `speech-api-check enhance` and `worker_enhancement_smoke.py` | RE-USE |
| | `speech-api-check diarize` | Nemotron 3 Diarization |
| the server | `server_smoke.py`, `server_realtime_smoke.py`, `server_diarization_smoke.py`, `server_enhancement_smoke.py`, `server_dialogue_smoke.py` and `server_page_smoke.py` | |
| | `server_openai_smoke.py` | a recognition model, Silero VAD and Nemotron 3 Diarization |
| the page | `server_page_browser_smoke.mjs` | `--dialogue` and Haru for the talk panel |
| the command line or the parser | `speech_cli_smoke.py` | a model of each family |
| `tools/catalog/` | `models_smoke.py` | |
| `wasm/`, the library's code that a WebAssembly build compiles differently, or the table of families | `wasm_browser_smoke.mjs` | Silero VAD, on the module without threads, and with `--threads 4` on the module with them |

- Agents sharing a machine serialize their GPU work with a lock held for one run, not for a whole loop
  (`/usr/bin/lockf -k <lock file> <command>`, or `checks/run.py --gpu-lock <lock file>`), and build with a bounded
  `-j`. Run the long CPU F32 checks one family at a time, and speed measurements only when nothing else runs.
- Wait for a background job by its notification or by a file it writes. Never wait with a `pgrep -f` loop: the waiting
  shell's own command line holds the pattern, so it matches itself and never ends.

### Pull requests

- Never commit on main. Every change reaches main through a pull request, one coherent unit each: a model's stage, a
  fix, a refactor or a documentation change.
- Commit messages and pull request titles are one English sentence in the imperative, without a prefix such as
  `feat:`. The body says what changed, why, and how it was checked.
- The user merges pull requests, with a squash, once CI passes. An agent merges only when told to.
- A defect or a small fix found during other work is fixed in the next pull request that touches its place, or in a
  small one of its own. It is not left for later.

### Versions, releases and docs

- The worker's protocol has a version of its own, in `ready`, raised when a caller must change to keep working.
- Releasing, the version, the tags, the archives and the files on Hugging Face follow the `release` skill.
- Converted files go to Hugging Face only with the user's approval.
- Releases and tags are never deleted or moved: callers such as ASIST pin them by SHA-256.
- When a change alters what a user does or sees (the C API, the command line's arguments, the worker protocol, the
  HTTP server, the GGUF layout, the models), the same pull request updates the pages that describe it (`docs` skill).
  No test checks the documentation against the code.

## Skills

Skills live in `skills/`; `.claude/skills` and `.agents/skills` link to it. Whenever a task matches one, use it. Each
holds steps these rules do not repeat.

- `add-model`: porting a model or a family, updating one, or exposing an official option of one.
- `adr`: a decision settled or an approach turned down for good, a change that contradicts a record, or tidying
  `docs/adr/`.
- `docs`: a change that alters what a user does or sees, or writing a page of README.md or `docs/`.
- `ggml-fork`: a fix or a speed-up in the ggml fork, its `test-backend-ops` cases, and moving the submodule.
- `pull-request`: starting a change, committing, opening a pull request, its review and CI, stacked pull requests,
  merging, cleaning up, and taking back a subagent's branch.
- `release`: model files and cards on Hugging Face, the catalog, the numbers measured again, raising `VERSION`, the
  README's screenshots of the page, the tag and checking the release.
- `speed-up`: making a model faster or smaller in memory, measuring the gain and checking the output.
- `windows-check`: checking a change on a Windows machine with a Vulkan GPU.
