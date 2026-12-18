# A detection of audio given a piece at a time gives speech_detect()'s regions, each once it is certain

## Context

`speech asr -`, `speech asr --live` and the Realtime sessions of `speech serve` need to know, while the audio still
arrives, where an utterance starts and where it has ended, to cut it and give it to a recognizer. `speech_detect()`
takes a request's whole audio
([its record](detecting-speech-is-a-task-of-its-own-run-by-speech-detect-with-silero-vads-options-and-f32-files.md)).

Silero VAD's `get_speech_timestamps()` walks the chunks' probabilities once, left to right, with a small state; only
its padding looks ahead, to whether the next region starts within twice `speech_pad_ms`. The package's `VADIterator`,
which streams, has a rule of its own, without `min_speech_duration_ms` or `max_speech_duration_s` and with other
padding, so its regions are not `get_speech_timestamps()`'s. The audio comes at the caller's rate: OpenAI's Realtime API
sends 24 kHz PCM and a browser records at 48 kHz.

## Decision

- **A detection is an object of its own**, `speech_detection`, started from a request's options and the rate of the
  audio to come, given samples in any amounts, and ended.
- **Its regions are `speech_detect()`'s**, sample for sample, at any rate and however the audio was cut into pieces.
  Each stage gives the same numbers in pieces as whole: the library resamples the pieces with the filter of the whole
  audio, every product of the network multiplies one column, which every backend computes alike in a graph of any size,
  and the rule walks the chunks as the official does.
- **A region is given once it is certain** and never changes after; with the defaults that is the chunk where silence
  ends it.
- **The region begun and not given yet is reported with whether it is kept**, certain not to be dropped as shorter than
  `min_speech_duration_ms`, so that a caller can say someone speaks long before it can give the utterance, and never for
  a noise it then drops. What has begun is reported oldest first, so that a caller announces starts and ends in order.
- **The end a region would take is reported once its speech has stopped** (`speech_detection_ending()`), so that a
  caller can start on the region's audio while the silence that ends it goes on.
- **A push holds the model as a request does**, so that several detections and the model's requests share one model.

The alternatives were turned down:

- A request that takes its audio in pieces and runs once at the end. A request runs once and holds one result; a
  detection gives regions while it runs, keeps the state of its resampler, its chunks and its rule from piece to piece,
  and outlives any one call, and every call of a request would have to ask whether it streams.
- `VADIterator`'s rule. Its regions are neither `speech_detect()`'s nor `get_speech_timestamps()`'s.
- Giving a region as soon as silence ends it, padded as if no region followed. Where speech resumes within twice
  `speech_pad_ms`, its end would differ from `speech_detect()`'s.
- Audio at the model's rate alone. Every Realtime client and browser would resample with a filter of its own, and the
  regions would not be those `speech_detect()` gives for the audio the caller has.
- A shorter resampling filter for pieces, with less delay. The regions would not be `speech_detect()`'s, to save 4.3 ms,
  an eighth of a chunk.
- Products of many columns, with the regions allowed to differ near a threshold. Metal rounds the inputs of such
  products to half precision, so a region would move by a chunk or more wherever a probability lies near a threshold,
  and the contract would hold on the CPU alone.
- The region under way reported without whether it is kept, for a caller to guess from the time it has lasted. Its
  probability may stay between the two thresholds for any time without lengthening its speech, so a guess announces
  regions that are then dropped, and waiting out `min_speech_duration_ms` and `min_silence_duration_ms` instead costs
  0.6 s.
- Whether it is kept as a function of its own, or as a third return value of `speech_detection_speaking()`. A second
  call would have to name the same region again, and a value of 2 reads less plainly than an output named for what it
  says.
- The ending as another output of `speech_detection_speaking()`. It would change the call for every caller, where a
  function of its own raises only the API's minor version.
