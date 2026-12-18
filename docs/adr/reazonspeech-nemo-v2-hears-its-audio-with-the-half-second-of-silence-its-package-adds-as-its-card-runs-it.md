# reazonspeech-nemo-v2 hears its audio with the half second of silence its package adds, as its card runs it

## Context

The card of reazonspeech-nemo-v2 runs the model through Reazon Research's `reazonspeech` package, whose
`transcribe()` pads the audio with 0.5 s of zeros on either side (`pad_audio()`, `PAD_SECONDS`) before NeMo's
`transcribe()` hears it, and takes the half second back from the times it gives. NeMo's own `transcribe()` hears the
audio as it is, and so do the cards of the other FastConformer models speech.cpp runs. On asr-ja-bench v1.1 with the
Q8_0 file on an NVIDIA L40S (2026-12-12), greedy decoding gave a CER of 13.26% without the silence and 9.83% with it,
TEDxJP-10K's talks 19.47% and 10.37%, and beam search 12.78% and 9.85%.

## Decision

- **A FastConformer file holds the silence its model hears on either side of its audio**, half a second for
  reazonspeech-nemo-v2 and none for every other model. A file of an earlier layout is read with those values by its
  model's name.
- **The reference is NeMo's `transcribe()` on the audio with that silence**, as the package calls it; each check
  computes the features from the dump's audio with the silence.
- **A time is NeMo's on the audio the model heard, less the silence before it, held within the audio.**
- **A streaming model hears no silence before its audio**, which its stream hears as it comes.

The alternatives were turned down:

- The audio as NeMo's `transcribe()` hears it, which the port ran before. The card runs the model through the package,
  and without the silence the model writes far less of what is said at the edges of an utterance.
- The silence in the tools, before the request. Every caller of the C API would have to know it, and the model's
  times would be of audio the caller did not give.

## Consequences

A request to reazonspeech-v2 gives the text of the card's code, the `reazonspeech` package, not that of NeMo's
`transcribe()` on the bare audio.
