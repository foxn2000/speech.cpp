# Live transcription cuts utterances by the detection's regions and sends as deltas the text two readings agree on

## Context

`speech asr -`, `speech asr --live` and `speech serve`'s Realtime sessions transcribe speech as it is said. OpenAI's
form for this is a run of events per utterance: `input_audio_buffer.speech_started` and `.speech_stopped` where turn
detection finds them, `.committed`, then `conversation.item.input_audio_transcription.delta` events that only add to the
end of the text, and `.completed`, whose transcript is the whole text. The library recognizes a request's audio whole;
no family decodes audio as it arrives. The detection of audio given a piece at a time gives `speech_detect()`'s regions,
each once it is certain, and `speech_detection_speaking()` reports the region under way and whether it is kept.

## Decision

- **One assembly of utterances in `tools/common`**, for the command line and the server. With a detection, the
  utterances are the regions of transcription by regions
  ([its record](transcription-by-regions-recognizes-each-region-where-someone-speaks-alone-in-the-tools-and-joins-the-texts.md)),
  padded and cut as a file's, so that a stream gets the regions and the texts that `speech asr --vad` gets for the same
  audio. Without one, the caller commits.
- **A delta carries the beginning that two readings in a row agree on**, beyond what the deltas sent: while an utterance
  goes on, its audio from its start is recognized again, and two readings agree on the code points both begin with,
  back to the end of a word both have whole where the script puts spaces between words, and, where that is all of the
  later reading, back to the last mark or space before its end, since the end of the audio closes whatever was said
  last. The completed event carries the recognition of the whole utterance, which may differ from the deltas.
- **Readings run as often as the machine allows, with no setting**: once the previous reading has ended and at least
  0.2 s of new audio has come, the next starts. A reading under way when its utterance ends is cancelled.
- **While the silence that would end an utterance goes on, one reading reads it to the end its region takes, and the
  commit of a region of the same samples completes with that reading's text** in place of a recognition of its own,
  since the samples, the request and the draft are those the commit's recognition would have.
- **Speech started is given once the detection says the region under way is kept**, with the defaults 0.26 s after the
  speech begins, so that every speech started is followed by its speech stopped and its commit.
- **No audio is ever dropped to bound memory.** A host bounds the audio the assembly holds, at 25 MiB of 16-bit PCM:
  `speech serve` refuses an append past it, `speech asr -` stops reading stdin until the recognitions catch up, and
  `speech asr --live`, whose microphone cannot wait, ends with `out_of_memory`.
- **A detection model runs on the CPU with one thread** wherever it is loaded beside another model, whatever `--device`
  and `--threads` say, so that a file and the same audio streamed are cut on one device into the same regions.

The alternatives were turned down:

- Speech started when `speech_detection_speaking()` first reports the region, 0.2 s sooner. A noise shorter than
  `min_speech_duration_ms` would start an item that is never committed, which a client that waits for each item's
  completion waits for forever, or else be committed and recognized as words.
- Readings at a fixed interval. It wastes time on a fast machine and falls behind on a slow one.
- The commit's recognition run only once the utterance is committed. The region's audio is all there once the silence
  after its speech has lasted its padding, 200 ms before the commit with the defaults, which the recognition would wait
  out.
- The last reading's text as the completed transcript. Its audio runs into the silence beyond the region's end, so its
  text could differ from a file's.
- Each reading's whole text as it comes, or the difference from the reading before. A delta cannot take back text, and
  each reading rewrites the end of the one before, which the end of its audio cut.
- One delta of the whole text once the utterance is recognized. No text comes while someone speaks.
- A delta for each segment or token of a recognition. The library gives them all when the recognition ends, so they
  would add events without arriving sooner.
- The detection on the recognizer's device. Metal took four times as long for pieces of 20 ms, and a file and a stream
  detected on different devices could be cut into different regions.

## Consequences

`measure/live_latency.py` on an Apple M5 (2026-11-22), FLEURS ja_jp and en_us test clips over `/v1/realtime` with
`server_vad`'s defaults, Qwen3-ASR Q8_0 on Metal and Silero VAD on the CPU: the commit comes 0.58 to 0.60 s after the
end of speech, and the completed transcript 0.58 to 0.59 s after it with the 0.6B model and 0.62 to 0.66 s with the
1.7B (medians). Every completed transcript was the recognition of the same samples sent as a file.

A beginning that two readings agree on and a later reading changes stays in the deltas until the completed event
replaces it; where the final text goes on from what they gave, one more delta gives the rest before the completed event,
so that the deltas join into the text.
