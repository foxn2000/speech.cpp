# Detecting speech is a task of its own, run by speech_detect() with Silero VAD's options, in F32 files

## Context

The recognizers work best on one utterance at a time. Given a stretch of 13 to 20 s that holds several sentences,
ReazonSpeech and parakeet drop whole sentences, as NeMo's own implementation does on the same audio, and given silence
ReazonSpeech writes words. Long files and the page of `speech serve` need to be cut into utterances first.

Silero VAD gives a speech probability for each chunk of 512 samples at 16 kHz, and the package's
`get_speech_timestamps()` turns the probabilities into regions by `threshold`, `min_speech_duration_ms`,
`min_silence_duration_ms`, `speech_pad_ms` and `max_speech_duration_s`. Its other settings (`neg_threshold`,
`min_silence_at_max_speech`, `use_max_poss_sil_at_max_speech`) only refine where the official cuts. The package's JIT
file holds a 16 kHz model and an 8 kHz one; the 16 kHz model takes 1.2 MB in F32.

## Decision

- **Detection is a task of its own**, `SPEECH_TASK_DETECTION`, run by `speech_detect()` on a request's audio. Its
  regions are the result's segments, each with a start, an end and an empty text.
- **A request sets the options under the official names**, with `get_speech_timestamps()`'s defaults from the file.
  `max_speech_duration_s` has no default, since the official's infinity is no value a request sets. The other three
  settings are no options: the file holds the constants the official computes them with, and the regions are the
  official's for the same probabilities, sample for sample.
- **A detection model takes no language**, and its file names none.
- **The file holds the 16 kHz model alone, in F32 alone.** Every input reaches the model at 16 kHz through the
  library's resampler, so nothing would choose the 8 kHz model, and `speech quantize` writes no other type.
- **`speech vad` is the command line's way in**, and `speech asr --vad` and `speech serve`'s `chunking_strategy`
  transcribe by its regions. The worker refuses a detection model, since its protocol has no messages for regions.

The alternatives were turned down:

- Detection as an option of recognition, a recognizer cutting its audio with a VAD model. A request runs on one model
  and a family reads one file, and a caller that wants the regions alone, as the page does, would load a recognizer.
- A detection model described as a recognizer whose text is empty. A caller choosing a model by its task would send it
  audio and wait for text.
- Accessors of the result's own for regions. A region is a segment without text.
- Names of speech.cpp's own for the options, or whisper.cpp's. The official names are the ones a user of Silero VAD
  knows, as Qwen3-TTS's sampling keeps transformers' names
  ([its record](qwen3-tts-requests-set-sampling-under-transformers-names.md)).
- F16 and Q8_0 files. They would save less than a megabyte, which the probabilities would pay for; in F32 on the CPU
  they lie within 4e-6 of the official's (Apple M5, 2026-10-08).

## Consequences

A caller that wants utterances runs a detection model and gives each region to a recognizer. The worker's protocol
changes before it carries detection.
