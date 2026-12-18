# speech fetches models with the system's curl into the system's cache folder, and the library never reaches the network

## Context

A model named from the catalog is fetched over HTTPS from Hugging Face, through whatever proxy and certificates the
user's system has: a corporate proxy, a certificate a company installs, or `https_proxy` set for the shell. speech.cpp
has no dependency but ggml and cpp-httplib's header, which speaks HTTPS only when linked with OpenSSL. macOS, Windows 10
1803 and later, and nearly every Linux distribution ship curl.

A model file can be many gigabytes, several programs may fetch the same one at once, and each release's catalog pins its own
revisions, so after an upgrade the folder can hold files that an older release still installed uses.

## Decision

- **`speech` runs the system's curl**, which reads the system's proxies, certificates and its own configuration. curl
  writes the bytes to a pipe, and `speech` appends them to a part file, hashing them as they come; a file is renamed
  into place once its size and SHA-256 are the catalog's, and a stopped fetch resumes from the part. Without curl, a
  fetch fails saying to install it or to give a model file's path.
- **The folder is the system's cache folder** (`~/Library/Caches`, `$XDG_CACHE_HOME` or `~/.cache`, `%LOCALAPPDATA%`),
  or `SPEECH_MODEL_DIR`, an absolute path.
- **A file is kept by its content**, at `<owner>--<name>/<sha256>/<file>`, so that a path once filled always holds the
  same bytes, and a release whose catalog pins the repository at a later commit holding the same file finds it in
  place. The commit only makes the URL to fetch from, as Hugging Face's own cache, llama.cpp and Ollama tell files by
  their content.
- **Nothing is removed automatically.** `speech models` lists as old the files no entry of this release's catalog names,
  and `speech rm --old` removes them.
- **Only the command line and the server fetch.** The library and the C API load files and never reach the network; a
  binding or a program on `libspeech` fetches as it chooses, and can read the pins from `speech models --json`.

The alternatives were turned down:

- cpp-httplib with OpenSSL. OpenSSL would be a second dependency in every release, with a certificate store of its own
  that a company's certificate and the system's settings do not reach.
- Each system's own library (NSURLSession, WinHTTP, libcurl on Linux). Three implementations of the same thing, and
  linking libcurl would add a shared library the Linux releases do not carry.
- curl writing the part itself with `--output`. A path outside ASCII on Windows depends on how the installed curl reads
  its command line, and `speech` could not hash the bytes as they arrive.
- Fetching inside the library. Programs that pin and fetch their files themselves would carry network code they never
  call, and a library that may start downloads is harder to trust.
- Removing a release's old files when a newer release first runs. Another release still installed, or a program that
  pinned that release, may be using them, and a download of gigabytes is not to be thrown away without being asked.
- A folder of its own beside the executable or under `~/.speech.cpp`. A cache folder is where each system keeps files
  that can be fetched again, and where its users and their cleaning tools look for them; beside the executable, an
  update of speech.cpp would have to carry the models along.
- Hugging Face's own cache (`~/.cache/huggingface/hub`). Its layout is the hub library's to change, and its blobs and
  symbolic links work differently on Windows without Developer Mode.
- A flat folder of file names. Two contents of a file of the same name would overwrite each other.
- A folder for each commit a catalog pins. A commit that changes only the model card, or adds a file of another type,
  moves the pin, and every file of the repository would be fetched again though its bytes did not change.
- A folder for the newest commit that changed one of a model's files. A file of another type added to the repository
  would still move the pin of the files beside it.

## Consequences

A fetch behaves as the user's curl does, proxies and certificates included. A machine without curl, such as a minimal
container, fetches nothing and takes paths. A file fetched once serves every program that names the same bytes, at
whatever commit, and an upgrade leaves the previous release's files until the user removes them.
