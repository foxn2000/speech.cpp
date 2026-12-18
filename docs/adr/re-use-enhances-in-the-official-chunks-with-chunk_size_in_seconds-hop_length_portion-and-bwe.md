# RE-USE enhances in the official chunks, with chunk_size_in_seconds, hop_length_portion and bwe

## Context

RE-USE is a SEMamba network whose STFT scales with the sample rate, so that it has 200 frames a second at any rate; its
model card lists inputs from 8 to 48 kHz. The official code enhances a file at once (`inference.py`) or in chunks of
`chunk_size_in_seconds` (5 s in its script) that start every `hop_length_portion` of a chunk (0.5), joined under a Hann
window (`inference_chunk.py`); a file shorter than a chunk gives what `inference.py` gives. `--BWE` resamples the input
with librosa's `kaiser_best` before enhancing it. A chunk's activations grow with its length and with the rate: at
48 kHz a chunk of 5 s has 1003 frames of 963 bins in 64 channels at the encoder's input.

## Decision

- **Every request runs as `inference_chunk.py` does**, with the options `chunk_size_in_seconds` and
  `hop_length_portion` under the official names and with the defaults of its script, which the file holds. A caller
  that wants a whole file at once sets a chunk at least as long.
- **`bwe` is the rate to resample to**, under the official flag's name, from 8000 to 48000 Hz: the audio is resampled to
  it with the library's resampler, enhanced at that rate and passed at it. Without it the audio is enhanced at its own
  rate, which must lie in the same range.
- **The STFT, the phase's angle and the inverse STFT run on the host** in float32, around each chunk's network, which
  runs whole on the model's device: they are the official code's preprocessing and postprocessing, and ggml has no
  atan2.
- **Both checkpoints are models of the family**, `re-use` and `re-use-laughter`, which keeps laughter.

The alternatives were turned down:

- The whole audio at once by default, as `inference.py` runs. The activations grow with the audio's length, past what a
  GPU holds for a recording of minutes at 48 kHz, and the first audio would wait for the last.
- Names of speech.cpp's own for the options, such as `chunk_seconds` or `sample_rate`. The official names are the ones
  a user of RE-USE knows, and `sample_rate` is already the member of the worker's requests that gives the rate of the
  audio sent.
- librosa's `kaiser_best` for `bwe`. The library has one resampler for every input, checked against torchaudio
  ([its record](the-library-resamples-input-audio-with-torchaudios-kaiser-best-filter-and-drama3-references-as-fish-speech-does.md)),
  and a second filter would serve one option of one model.

## Consequences

A request at 48 kHz computes about three times what one at 16 kHz does, and its chunk's activations are three times
larger. A caller that streams the audio out gets its first audio one chunk after the request starts.
