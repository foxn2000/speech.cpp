# Diarization is a task of its own, run by speech_diarize(), whose segments carry the model's arrival-ordered speakers

## Context

A program that transcribes a meeting, live or after it, wants to know who spoke when. Nemotron 3 Diarization gives,
every 10 ms, the probability that each of eight speakers speaks, its channels ordered by the speakers' first arrival,
and NeMo's diarize() turns them into segments of each speaker with its postprocessing. Its inference always streams: each
step hears a chunk after a speaker cache and a FIFO queue that the steps before it filled, so that a speaker keeps its
channel for as long as the audio lasts. A diarization's segments overlap where two speakers speak at once, where a
detection's regions are apart and in order.

## Decision

- **Diarization is a task of its own**, `SPEECH_TASK_DIARIZATION`, run by `speech_diarize()` on a request's audio. Its
  segments are the result's segments, each with a start, an end, an empty text and a speaker
  (`speech_result_segment_speaker()`), ordered by their starts and then by their speakers.
- **A speaker is the model's channel**, numbered from 0 in order of first arrival and kept for the whole request. The
  library does not renumber the channels, and the number does not name a person.
- **A diarization of audio given a piece at a time** (`speech_diarization`) keeps its own speaker cache and FIFO queue,
  so that two diarizations on one model number their speakers each on its own. Its probabilities, steps and segments
  are those of the whole audio however it is cut into pieces, and once the audio has ended its segments are
  `speech_diarize()`'s with the same options. A push holds the model as a request does.
- **A segment is given once it is final**, and the diarization says up to when everything is final
  (`speech_diarization_settled()`) and which speakers speak across that time, from when
  (`speech_diarization_speaking()`).
- **A diarization model takes no language.** The worker refuses it, as it refuses a detection model.
- **`speech diarize` is the command line's way in**, writing text, JSON or RTTM.

The alternatives were turned down:

- Diarization as a detection whose regions carry a speaker. A detection's regions are apart and in order and its options
  are Silero VAD's, and a caller choosing a model by its task would take one for the other.
- A diarization model's speakers as an option of recognition. A request runs on one model and a family reads one file,
  and no recognizer takes a diarization model's speaker activity. A recognizer that writes speakers itself gives them
  through its own option
  ([its record](a-recognition-tells-who-speaks-by-the-option-speakers-whose-segments-carry-the-models-speakers-and-whose-text-drops-its-tags.md)).
- Accessors of the result's own for a diarization's segments. A diarization's segment is a segment without text, and
  only its speaker is new.
- Speakers renumbered by their first segment. The channels are already in order of arrival, and the numbers would differ
  from NeMo's `speaker_<k>` for the same audio.
- A stream that gives a segment only once it has ended. A speaker who speaks through several utterances of a live
  transcription would have no segment for any of them until they stopped.
- The probabilities every 10 ms through the C API, as diarize()'s `include_tensor_outputs`. The segments are what
  diarize() returns and what a caller acts on; the checks read the probabilities from the family.

## Consequences

A caller that wants who said what joins a diarization's segments with a recognition's utterances in the tools, as
transcription by regions joins a detection's regions with recognitions.
