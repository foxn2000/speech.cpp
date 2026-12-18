# The page transcribes by the regions of a detection model, and without one only a file of up to a minute whole

## Context

A FastConformer model drops sentences of audio that holds several (522 of 600 Common Voice sentences kept when they are
joined into minutes), and parakeet's memory grows with the square of the audio's length: 4.14 GB for 311 s on the CPU,
about 12 GB at ten minutes. A piece of audio cut by length rather than where someone stops speaking still holds several
sentences, and a piece without speech is still recognized. `speech serve` transcribes by the regions a detection model
finds, a file with `chunking_strategy`
([the record of transcription by regions](transcription-by-regions-recognizes-each-region-where-someone-speaks-alone-in-the-tools-and-joins-the-texts.md))
and live audio with the Realtime session's `server_vad`
([the record of live transcription](live-transcription-cuts-utterances-by-the-detections-regions-and-sends-as-deltas-the-text-two-readings-agree-on.md)).
A request carries at most 25 MB, OpenAI's limit: about 13 minutes of 16-bit audio at 16 kHz.

## Decision

- **The page cuts speech only where a detection model finds it**, never into pieces of a fixed length. The transcribe
  panel and the live panel each have a picker for the detection model, which the page loads as it loads the others.
- **With a detection model, the transcribe panel sends a file whole with `chunking_strategy` "auto"**, and audio larger
  than one request carries in pieces of about 12 minutes, cut at the quietest point.
- **Without one, it sends a file of up to a minute whole, and refuses longer audio** before anything is sent, pointing to
  a detection model such as silero-vad. A minute holds a few sentences at most, which FastConformer keeps, and parakeet's
  memory for it is under 1.5 GB.
- **The live panel opens a Realtime transcription session with `server_vad` and needs a detection model**; without one
  it does not start, and says to choose one. Its options set the pause that ends an utterance (`silence_duration_ms`),
  OpenAI's 500 ms unless changed.

The alternatives were turned down:

- Pieces of a fixed length, read again while they grow in the live panel. They hold several sentences each, and are cut
  by length rather than where someone stops speaking.
- Those pieces kept for a panel without a detection model. The same speech would be cut two ways and give two texts,
  and the page would keep a second way to find pauses for one case.
- A detection model required for every file. A short recording, and Qwen3-ASR, which reads long audio well, would need a
  second model for nothing.
- Audio of any length whole without a detection model. parakeet given ten minutes runs out of memory on a 16 GB Mac,
  and FastConformer drops whole sentences of long audio.
