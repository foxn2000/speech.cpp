# speech serve gives speakers in diarized_json by regions and in each Realtime completed, which waits for them

## Context

A program that transcribes a meeting, such as a minutes app, runs one `speech serve`, opens a Realtime session for each
source of audio (the microphone, the system's audio), and wants to know who spoke within each utterance soon after it
ends; after the meeting it sends the whole recording again for a more accurate pass. OpenAI's API
(github.com/openai/openai-openapi at commit 234829e, 2026-10-07) gives speakers only in `response_format`
`diarized_json` of a transcription, as segments with a `speaker` labeled `A`, `B` and on, and requires
`chunking_strategy` for audio over 30 s. Its Realtime transcription has no diarization.

The library's diarization of audio as it arrives gives each segment once nothing that follows can change it
([the record of the settings](a-diarization-takes-nemos-streaming-and-postprocessing-settings-offline-for-a-whole-recording-and-low-latency-for-a-stream.md)).
Each diarization numbers its own speakers from 0, and cannot tell whether someone it hears is someone another
diarization heard. The recognizers give no times within a region but FastConformer's segments.

## Decision

- **A Realtime session diarizes only when asked**, by speech.cpp's own `session.audio.input.diarization`, null by
  default or the diarization model's request options, so that a session of the microphone and one of the system's audio
  choose apart.
- **The completed event waits for the speakers and carries them**, as speech.cpp's own `speakers`. The wait holds only
  the completions: the utterances after it are recognized meanwhile, each in the turn it took on the model when it was
  committed.
- **Speakers in OpenAI's shapes are labels, `A`, `B` and on, in the order they first speak**, with times in each shape's
  units: milliseconds of the session's audio in the Realtime events, seconds in `diarized_json`. speech.cpp's own outputs
  keep the model's numbers from 0.
- **A session labels its own speakers, and a diarization that takes another's place goes on after every label the ones
  before it gave**, rather than from `A` again: the same person may get a second label, which says what the model knows,
  where a label given again could name two people.
- **`diarized_json` needs `chunking_strategy` and gives a segment for each of its regions**, with the speaker who speaks
  the most in it and, in `speakers`, every speaker's parts of it.
- **A recognition model that tells who speaks answers `diarized_json` by itself**, from one recognition of the whole
  file, and refuses `chunking_strategy`, whose regions would each number their speakers from 0.

The alternatives were turned down:

- A separate event of speech.cpp's own after the completed, with the speakers. A client would hold each text until its
  speakers come, or show it twice, for an event that comes only a little sooner.
- The session's recognition waiting for the speakers before it goes on. An utterance committed after one that waits
  holds a turn on the model, so every request of the server behind it would wait for audio that may never come.
- Diarization for every session of a server that holds a model. A session of one person's microphone would pay the wait
  for nothing, and would have no way to say so.
- Speakers as numbers, or times in seconds, in the Realtime events. One server would write the same speaker two ways,
  and the events' other times are milliseconds.
- Each new diarization labeling from `A`. A client could not tell the `A` before a change from the `A` after it.
- Segments of `diarized_json` cut at each change of speaker. Their text would have to be cut by times the recognizers
  do not give; a region is what the recognizer hears alone.
- `diarized_json` without `chunking_strategy` as one segment of the whole file. A segment of a whole meeting with one
  speaker says nothing, and OpenAI's own model requires `chunking_strategy` past 30 s.

## Consequences

A session with diarization gets each completed later than one without, by the time the diarization still needs after
the recognition: 0.28 to 0.35 s at p50 on an Apple M5 with Qwen3-ASR 1.7B in Q8_0 and the diarization model in F16, on
FLEURS sessions in Japanese and English through `measure/live_latency.py` (2026-10-27). A client that commits and then
sends no audio gets the completed only once more audio comes or once it turns the diarization off, since the
diarization settles an utterance only with the audio after it.
