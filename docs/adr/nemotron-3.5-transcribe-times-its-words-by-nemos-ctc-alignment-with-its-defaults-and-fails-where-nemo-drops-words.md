# Nemotron 3.5 Transcribe times its words by NeMo's CTC alignment with its defaults, and fails where NeMo drops words

## Context

Nemotron 3.5 Transcribe writes text and no times. NVIDIA's vLLM plugin and NeMo Speech's
`generate(generate_timestamps=True)` align a finished transcript with the audio by `MultiSpeakerSOTWordTimestampAligner`
over the checkpoint's CTC head and the speaker branch's labels. The checkpoint also holds an `alignment_config` of
tuned values (`speaker_logprob_weight` 0.6057, `max_word_frames` 19 and others), but neither path reads it: both run
the aligner's defaults.

The aligner raises, and the plugin returns no words, for a character the head's vocabulary cannot spell (鬱, 叱,
full-width digits and letters), a stream with more tokens than frames, and a word its path skips. A speaker stream it
finds no frames for gets no path, and the plugin drops that stream's words in silence and returns the rest. Thai's
units are pythainlp's dictionary segmentation, which speech.cpp does not run.

## Decision

- speech.cpp computes NeMo's alignment, every stage as it computes it, with the aligner's default settings. A
  transcript is the text the request returns, after the card's guardrail.
- A request that cannot be timed returns its text and no times, with a message that says why: NeMo's failures, a stream
  without a path, and Thai. The text is the recognition's all the same, so it is not an error.
- Times are those of the plugin's public result, rounded to the millisecond, and tokens keep the order of the text,
  where the plugin sorts its words by time.

The alternatives were turned down:

- The tuned `alignment_config` values. No official path uses them, so the times would match neither vLLM nor NeMo.
- Dropping a stream's words as NeMo does. A result with some words timed and others missing reads as complete.
- Times for the rest of a transcript beside a failed part. The tokens' texts would no longer join into the text.
- Spelling an unknown character by a neighbour, or Thai by spaces. Each would give times the official alignment never
  gives.

## Consequences

A transcript with a character outside the head's vocabulary, which the model writes rarely in Japanese, has no times.
