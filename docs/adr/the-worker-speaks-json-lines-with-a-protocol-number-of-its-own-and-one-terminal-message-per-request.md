# The worker speaks JSON Lines with a protocol number of its own and one terminal message per request

## Context

`speech worker` serves one model to a program that starts it and talks to it over its stdin and stdout, as ASIST does.
Programs that are not a release of speech.cpp speak the same protocol: speech-bench's adapters run the official
Irodori-TTS and mlx-audio behind it, and their callers pin no release of speech.cpp.

A caller must not wait for an answer that will not come, and must tell a hung worker from a busy one: ASIST takes 30 s
of silence as a hung worker, while between Irodori-TTS's sampler steps and through a recognition no audio flows, and the
encoder of a long recording runs as one step (3.7 s for 311 s of audio with reazonspeech-nemo-v2 in F16 on an Apple M5).

## Decision

- **JSON Lines**: one JSON object per line on stdin and on stdout. stdout carries the protocol and nothing else, since
  `speech` points descriptor 1 at stderr, and every log goes to stderr; a caller treats a line on stdout that is not a
  JSON object as a defect of the worker.
- **The protocol has a number of its own** in `ready`, beside the release and the model's information. It rises when a
  caller must change to keep working; an added member or message does not raise it, since a caller ignores what it
  does not know.
- **The worker refuses a member that the message's type does not have**, a misspelled option included.
- **Every request gets exactly one terminal message**, `end`, `error` or `cancelled`, and nothing for its id after it,
  whatever the caller sends or when stdin closes. A cancel has no answer of its own. A usage error of `speech worker` is
  answered with `fatal` on stdout as well as on stderr, so that a caller reading the protocol learns why the worker
  exits.
- **Progress comes from the library's own progress** while a request passes no audio, at most once a second, so that
  it says that the work moves, not only that the process lives.
- **Audio is base64 of 16-bit PCM** in both directions, sent in `chunk` lines. A recognition or an enhancement is its
  chunks followed by the line that names it. A conversation is the other way round: its `dialogue` line starts it, and
  its chunks are passed to it as they arrive up to its `hang_up`, which ends it with `end`; each frame of the model's is
  one `chunk` that carries the frame's audio and the text the model began in it together.
- **The worker keeps no time in a conversation**: it computes a frame once its audio has arrived, and the caller, which
  knows whether it plays the frames live, judges whether they keep up.
- **`info` and `count_tokens` are answered as they arrive rather than in turn**, since they only read the model's
  information, which any thread may read while a request runs: a caller counts the tokens of its next text while the
  current one speaks.

The alternatives were turned down:

- A prefix on every line of the protocol, to tell it from what other code prints. Nothing else reaches stdout, and
  every caller would have to learn the prefix.
- The release's number alone, without a number of the protocol's own. A program that speaks the protocol without being
  a release has no release for its callers to pin.
- Ignoring a member the worker does not know. A misspelled option would be dropped without a word.
- A heartbeat on a timer. It says the process lives, not that its work moves.
- A `peek` that recognizes the audio a request has collected so far and answers with interim text, the request staying
  open for more chunks. ASIST shows interim text by transcribing the growing utterance with requests of its own; a peek's
  cost grows with the audio, since a model speech.cpp runs reads the whole audio again, and transcribing speech as it is
  said takes knowing where each utterance ends, which re-reading a buffer does not give.
- One line with the whole audio of a request. Chunks keep lines small, let a caller send the microphone's audio while
  it records, and mirror what a synthesis worker sends.
- Float samples on the protocol. One form of audio in both directions is simpler for every caller.
- The model's text as a message of its own beside each frame's chunk. A caller would match two lines to each frame,
  where one line keeps the frame's audio and text together.
- A conversation ended by `cancel` alone. A cancel answers `cancelled`, which tells a caller that the work stopped
  short, where a conversation that the caller ends has done all it was asked.

## Consequences

A caller allows for the longest single step of its model as silence.
