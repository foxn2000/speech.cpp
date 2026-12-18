# A recognition tells who speaks by the option speakers, whose segments carry the model's speakers and whose text drops its tags

## Context

Nemotron 3.5 Transcribe writes `<spk:N>` before each turn when its user turn asks for speaker tags, numbering speakers
from 0 in the order they first speak; the model card's prompt for "Who said what, and when" asks for them, a prompt with
no room for context terms. A tag says who speaks from that word on, and its times come only from the CTC alignment.
The C API gives segments with times, and a diarization's segments their speakers, numbered by the model in arrival
order and never renumbered.

## Decision

- **A boolean request option `speakers`**, false being neutral, which a model that tells speakers by what it writes
  takes. Nemotron asks with the card's prompt for speaker tags, so `speakers` with a prompt is refused before any work.
- **The tags leave the text and become segment speakers.** A segment ends where a tag starts a turn, besides where a
  sentence ends, and carries the tag's number as a diarization's segment carries its speaker, -1 for words the model
  wrote before its first tag. Segments keep the order of the text, so two speakers' times may interleave.
- **`speakers` gives segments, and `timestamps` adds the tokens.** Where the alignment cannot place the text, the
  result has neither, and says why in `speech_result_untimed()`, with its text all the same.
- **The tools carry speakers as they carry a diarization's.** `speech asr --speakers` refuses `--vad`, whose regions
  would each number their speakers from 0.

The alternatives were turned down:

- The tags left in the text, as the card's request leaves them. Every caller would parse them, and their times would
  have no place.
- Speakers as a value of `prompt` or of an instruction. The tags would need a place in the result all the same, and an
  instruction of the caller's own makes a recognition whatever it asks for.
- Segments with speakers and no times where the alignment fails. Every reader of segments, the server's `diarized_json`
  and the command line's columns among them, would meet times that are not numbers.
- A category of failure for each reason the alignment fails. The reasons are what the alignment could not do, which a
  caller reports and does not branch on.

## Consequences

A caller that wants speakers across recordings longer than the model takes, or from a model that writes none, uses a
diarization model.
