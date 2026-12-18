# speech serve speaks OpenAI's audio API on cpp-httplib

## Context

A web app, a script in Python or a shell with curl can use the C API only through a binding, and the worker only by
starting a process and feeding it JSON Lines, while every one of them speaks HTTP. OpenAI's `POST /v1/audio/speech` and
`POST /v1/audio/transcriptions` are the requests most clients of speech already send. Some of what OpenAI's API asks
for speech.cpp does not do: MP3 and the other compressed formats, in either direction, and usage counted in tokens. The
C++ standard library has no sockets, and ggml is the one dependency of the library.

## Decision

`speech serve` serves the models over HTTP with OpenAI's audio API, through the C API alone. Its HTTP comes from
cpp-httplib, one MIT-licensed header vendored by commit and compiled into `speech` alone: it needs nothing but the
system's sockets, builds with MSVC, Clang and GCC, and streams a response from a thread pool, as llama.cpp's server
uses it.

Where OpenAI's API leaves room or asks for what speech.cpp cannot do, the server refuses rather than guesses:

- `model` names the model held for the endpoint's task or is left out; any other name is a 404 `model_not_found`, so
  that a client asking for `tts-1` learns that it is not talking to it.
- A request takes the C API's options under their own names. A member speech.cpp does not take is a 400, not ignored.
- Speech is `wav` or `pcm`, `wav` by default, and a transcription takes a WAV file alone; `mp3` and the other
  compressed formats are refused both ways.
- The server draws the seed of a speech request that sets none and returns it in `X-Speech-Seed`, since a `pcm`
  stream's headers leave before the result that names it. The stop reason reaches the client in `X-Speech-Stop` and in
  the SSE stream's done event, which carries it and the seed instead of the usage in tokens.
- The status and the error come from the library's category alone, the same for the same mistake whenever it happens:
  `invalid_argument`, `unsupported` and `out_of_range` are a 400, every other category a 500.

The server listens on 127.0.0.1 unless told otherwise, and has no authentication and no TLS.

The alternatives were turned down:

- Writing HTTP by hand on the system's sockets. Request parsing, chunked transfer, keep-alive, timeouts and Winsock's
  differences are a protocol implementation of their own to get right and keep right, for nothing the project is about.
- An HTTP mode of the worker. The worker's protocol is the contract of every program that starts it, and a second
  protocol in the same mode would tie its callers to the needs of every HTTP client.
- A server in Python on a binding. It would need a Python environment where `speech` needs none.
- A larger library (Boost.Beast and Asio, Drogon, Crow on Asio). Each brings a dependency tree or a build system for
  features the server does not use.
- Decoding MP3, FLAC and the other formats OpenAI takes. It would need a decoder as a second dependency, or a guess at
  the format.
- 422 for a value out of range. OpenAI answers 400, and its clients handle 400.

## Consequences

An OpenAI client that asks for `mp3` or for another model gets an error rather than audio it did not ask for. A server
reachable from other machines goes behind a proxy that adds TLS and authentication.
