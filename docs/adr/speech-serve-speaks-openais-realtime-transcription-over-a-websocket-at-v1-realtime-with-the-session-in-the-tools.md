# speech serve speaks OpenAI's Realtime transcription over a WebSocket at /v1/realtime, with the session in the tools

## Context

A program that transcribes speech as it is said, such as the page's live panel or a voice assistant, sends audio while
it records and wants each utterance's text soon after it ends. OpenAI's Realtime API does this over a WebSocket with a
transcription session: the client appends audio and commits it, or with `turn_detection` `server_vad` the server finds
the utterances and commits them itself, and the server answers with OpenAI's events for each utterance. The GA form of
these events (github.com/openai/openai-openapi at commit 234829e, 2026-10-07) takes 16-bit PCM at 24000 Hz alone, and
openai-python 3.26.0 opens the WebSocket at its base URL followed by `/realtime`, with `model` in the query.

## Decision

- **`/v1/realtime` is the address**, the one openai-python opens from a base URL of `http://HOST:PORT/v1`, so that an
  OpenAI client works by changing the address alone. Its query takes `model` and nothing else.
- **The session lives in `tools/common`**, not in the server: it reads and checks each client event, gives the audio to
  the assembly of utterances
  ([its record](live-transcription-cuts-utterances-by-the-detections-regions-and-sends-as-deltas-the-text-two-readings-agree-on.md))
  and writes the server's events, which `speech asr` writes too. The server only carries its messages over the WebSocket
  and gives it the models held.
- **A session starts with `turn_detection` null**, in which the client commits each utterance. `server_vad` cuts the
  utterances by the regions of transcription by regions on the server's detection model, with its members mapped to the
  detection's options
  ([that record](transcription-by-regions-recognizes-each-region-where-someone-speaks-alone-in-the-tools-and-joins-the-texts.md)),
  and a server without a detection model refuses it.
- **Each committed utterance takes its turn among the requests on the recognition model when it is committed**, so that
  a request that arrives after it runs after it, and a turn the session can no longer use is given up.
- **A session holds at most 25 MB of audio not yet transcribed**, the limit of a file sent over HTTP, so that one
  connection cannot take the server's memory; an append past it is an `error` event. With `server_vad` the buffer keeps
  only what a region may still need, so a session that listens through hours of silence stays within it.
- **Whatever the session does not do is an `error` event that names it, never ignored**: a conversation session,
  `semantic_vad`, the members of `server_vad` that steer a response, other audio formats and rates, `include`, `delay`
  and more than one language. A connection with another model or another query member is refused before the upgrade.
- **The completed event carries `stop`**, speech.cpp's own, since a text cut at the model's limit reads like one that
  ended.
- **The WebSocket keeps the server's guards**: the Origin rule of every endpoint, which is what keeps other web pages out
  of a WebSocket, since a browser applies no CORS to it, and on a loopback address the Host rule of the page
  ([the page's record](speech-serve-has-a-page-guarded-by-a-loopback-host-and-the-origin.md)).
- **A replacement by the page reaches a session as it reaches a request**
  ([the record of a model of each task](speech-serve-holds-a-model-of-each-task-and-replaces-one-only-after-its-requests-end.md)):
  an utterance keeps the model it was committed on, a session that named no model goes on with the new one, and one
  that named the old fails with `model_not_found`. A session lets the detection model go once the page replaces it, so
  that the replacement does not wait for every session with `server_vad` to end.

The alternatives were turned down:

- An address and events of speech.cpp's own, as NeMo-Speech.cpp's `/v1/audio/transcriptions/realtime`. A program written
  for OpenAI's client would need code of its own.
- OpenAI's beta form, `intent=transcription` and `transcription_session.update`. openai-python 3.26.0 sends the GA events.
- Ignoring what speech.cpp does not do. A client that asked for `semantic_vad` would wait for commits that never come,
  and one that asked for another format would get the text of noise.
- A buffer of everything appended since the last commit while `server_vad` runs. A session open through minutes of
  silence would reach the bound and refuse audio.
- A detection that keeps its model for the session's life. The page's replacement of the detection model would wait for
  every session with `server_vad` to end.
- The session in `tools/server`. The command line and any other carrier would need a second implementation of the same
  events.

## Consequences

A client that relies on OpenAI's default turn detection finds `turn_detection` null in `session.created` and commits
itself, or asks for `server_vad`.
