# Transcription by regions recognizes each region where someone speaks alone, in the tools, and joins the texts

## Context

A FastConformer model (reazonspeech-nemo-v2, parakeet), NeMo's own implementation included, drops whole sentences of a
stretch of 15 to 20 s that holds several, and writes words for audio in which no one speaks ("うん。", "ピッチャー。").
`speech_detect()` gives the regions where someone speaks, by the rule and with the options of Silero VAD's
`get_speech_timestamps()`. With Silero VAD's defaults (`min_silence_duration_ms` 100, `speech_pad_ms` 30) a region ends
at a breath or a comma: three read sentences in 20 s gave 8 regions, and one of 13.3 s with `min_silence_duration_ms`
500. OpenAI's transcription API takes `chunking_strategy`, `"auto"` or a `server_vad` object of `threshold`,
`prefix_padding_ms` and `silence_duration_ms`; its Realtime API's `server_vad` takes the same three, defaulting to 0.5,
300 ms and 500 ms. A library request runs on one model.

## Decision

- **Transcription by regions lives in `tools/common`, beside the library**, for the command line and the server alike:
  one detection request finds the regions of the whole audio, each region's samples become a recognition request of
  their own, and the texts are joined.
- **The detection options default to OpenAI's Realtime `server_vad`, for every way in**: `threshold` 0.5,
  `speech_pad_ms` 300 for `prefix_padding_ms` and `min_silence_duration_ms` 500 for `silence_duration_ms`;
  `min_speech_duration_ms` keeps Silero VAD's 250, and `max_speech_duration_s`, which OpenAI's forms have no member for,
  is 10 s, so that a long run of speech without a pause of half a second is cut at its longest silence. `"auto"` takes
  them all, and a `server_vad` object those of the members it leaves out.
- **The detection finds the speech alone, and the tools pad it as OpenAI describes a `server_vad` turn**, which ends once
  `silence_duration_ms` of silence has followed its speech and keeps `prefix_padding_ms` before it: the detection runs
  with `speech_pad_ms` 0, and a region keeps `speech_pad_ms` before its speech and as much after it, but no more than
  `min_silence_duration_ms`, so that its audio is all there once the silence that ends it has passed.
- **The texts are joined with a space, unless either side is written without spaces or already has one.**
- **The longest region is 10 s, as measured**: on 105.6 minutes of FLEURS ja and Common Voice 8.0 ja test clips joined
  into recordings (`measure/region_cap_compare.py`, Apple M5, Metal, 2026-10-08), the CER averaged over reazonspeech-v2,
  parakeet-tdt_ctc-0.6b-ja and Qwen3-ASR 0.6B on both sets was 11.79% without a limit, 11.51% at 15 s, 11.46% at 10 s
  and 11.57% at 8 s, and reazonspeech-v2 dropped 12 FLEURS sentences without a limit and 4 at 10 s.
- **Audio in which no one speaks gives "" and recognizes nothing**, while the recognition options are still checked
  against the model, so that a request is refused the same way whatever its audio holds.
- **`speech vad` gives Silero VAD's own regions**, with its options and its padding, and `--split DIR` writes each as a
  16-bit WAVE file, so that the regions can be heard and given to other programs.

The alternatives were turned down:

- Transcription by regions in the library, as an option of recognition or as a call that takes two models. A request
  runs on one model and a family reads one file, and a caller that wants the regions alone would need a recognizer.
- Joining without a separator, as the library joins Qwen3-ASR's parts of 1200 s. A region ends at every pause of half
  a second, so the words of every language written with spaces would run together at every pause.
- Silero VAD's own defaults. They cut a sentence at every breath, and an OpenAI client that asks for `"auto"` or leaves a
  member of `server_vad` out expects OpenAI's values.
- Silero VAD's padding, with `prefix_padding_ms` as its `speech_pad_ms`, which pads both ends of a region and gives two
  regions closer than twice it half the silence between them. A stream knows a region's end only once that much silence
  has passed: 600 ms with OpenAI's defaults, where `silence_duration_ms` says 500.
- 200 ms of silence for `chunking_strategy`, as OpenAI's `VadConfig` gives it, beside 500 ms for the Realtime API. A file
  sent whole would be cut into other regions than the same audio streamed, or given to the command line.
- No longest region, or 15 to 30 s. Regions of up to 27.7 s let reazonspeech-v2 drop three times as many FLEURS
  sentences, and the CERs were higher on average. 8 s dropped fewer sentences still, but raised Qwen3-ASR's and
  parakeet's CER on FLEURS.
- Pieces of a fixed length cut at the quietest point. A piece still holds several sentences, and one without speech is
  still recognized.

## Consequences

A program that wants the text of a long recording runs a detection model beside the recognizer: `speech asr --vad`, or
`speech serve` given one, which answers `chunking_strategy` without it with an error rather than a transcription of the
whole audio.
