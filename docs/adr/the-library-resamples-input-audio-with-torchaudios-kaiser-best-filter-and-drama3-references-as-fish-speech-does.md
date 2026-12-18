# The library resamples input audio with torchaudio's kaiser_best filter, and Drama 3's references as fish-speech does

## Context

Audio comes in at whatever rate it was recorded: OpenAI's clients send files of 44.1 or 48 kHz, a microphone gives its
own rate, and a voice's reference recording may be at any rate. The recognizers take 16 kHz, Irodori-TTS's codec 48 kHz
and Drama 3's 44.1 kHz. The official implementations resample each their own way: Irodori-TTS's runtime and
fish-speech, which runs Drama 3, with `torchaudio.functional.resample()` at its defaults, NeMo's `transcribe()` with
librosa's soxr. Measured with torchaudio 2.10.0 from 48 to 16 kHz on 2026-10-06, torchaudio's defaults lose 2.4 dB at
0.9 of the lower Nyquist frequency and fold a tone at 1.1 of it back into the band at −14 dB.

## Decision

- **The library resamples what it is given**, the audio of a request and a voice's references, to the rate the model
  takes, and never what it makes; audio given a piece at a time gets the samples of the whole
  ([detections of audio given a piece at a time](a-detection-of-audio-given-a-piece-at-a-time-gives-speech-detects-regions-each-once-it-is-certain.md)).
  Audio at the model's rate passes unchanged.
- **The method is torchaudio's rational polyphase windowed sinc with the parameters torchaudio documents as librosa's
  `kaiser_best`.** Measured as above, it passes the band to 0.9 of the lower Nyquist frequency within 0.022 dB and keeps
  everything from 1.05 of it at −146 dB or below, and anyone with torchaudio can reproduce its output.
- **Drama 3's references are resampled with torchaudio's defaults**, as fish-speech resamples them. A Drama 3 voice
  holds the codec's codes, which a small difference in the samples changes one by one: on a reference of 12.8 s at
  48 kHz on 2026-10-15, the defaults give every code of the official encoder on the CPU, where kaiser_best gives 73 to
  98% of each codebook's codes. A reference goes up to 44.1 kHz or down from a rate near it, where what the defaults
  fold back lies above 21.8 kHz, outside hearing.

The alternatives were turned down:

- Refusing audio at any rate but the model's. Every caller and every OpenAI client would resample with a tool of its
  own.
- torchaudio's defaults for all audio, at the aliasing measured above, which recognition would hear as well.
- torchaudio's defaults for Irodori-TTS's references, which would give the official runtime's latent exactly.
  kaiser_best gives another latent for a reference at another rate than 48 kHz, but a voice at least as like its
  speaker: from 100 JVS recordings at 24 kHz on 2026-10-19, v4.1-Small-MF speaking in each voice came 0.0080 ± 0.0012
  more like the speaker's other recordings in ERes2NetV2's cosine similarity, and named 92.6% of the speakers among the
  100 against 92.2%. A Drama 3 voice holds codes instead, each of which either is the official's or is not.
- kaiser_best for Drama 3's references too. A quarter of some codebook's codes would differ from the official encoder's,
  and the codec's check could not compare the reading of a recording with fish-speech's.
- A port of soxr, which NeMo's files go through: more code to port and check for a quality the Kaiser filter reaches.

## Consequences

Audio at another rate gives a text slightly different from the official implementation's, whose resampler is not this
one, and an Irodori-TTS reference at another rate gives a latent that is not the runtime's. Two rates whose ratio in
lowest terms has a term above 4096 are refused, which no two common rates of recorded audio have.
