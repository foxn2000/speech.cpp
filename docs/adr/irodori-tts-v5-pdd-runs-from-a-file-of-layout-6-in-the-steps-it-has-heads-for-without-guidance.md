# Irodori-TTS v5 PDD runs from a file of layout 6 in the steps it has heads for, without guidance

## Context

DeNA distilled the DiT of Irodori-TTS v5-Small with Parallel Decoding Distillation (PDD) into a 4-step and a 2-step
model (`dena-ai/Irodori-TTS-v5-Small-PDD-4step` and `-2step`). Their encoders, duration predictor and codec are
v5-Small's, bit for bit, and they take its inputs, the voice caption included. Their configuration is v5-Small's. The
one change is the DiT's output layer, which holds a velocity head for each step, one after another. The model card's
`sample_pdd()` replaces the runtime's sampler: Euler steps from 1 to 0 over equal blocks of a cosine grid of 128
intervals, each step one pass of the DiT without guidance, taking its own head. The card's code is the only
implementation of this sampler; the runtime at the commit the card pins has none.

DeNA's evaluation on the 13,536 sentences of the Joyo Kanji Yomi Benchmark, with a reference voice, gives these
target CERs, speaker similarities and UTMOS: v5-Small in 40 steps 4.53%, 0.680 and 3.579; v5-Small-MF in 4 steps 4.97%,
0.670 and 3.517; PDD in 4 steps 4.57%, 0.668 and 3.642; PDD in 2 steps 4.70%, 0.660 and 3.526. v5-Small-MF takes no
voice caption. DeNA's v4.1-Small PDD models read worse than v5's on every one of these figures.

## Decision

- **v5's PDD models are models of the irodori-tts family**, read by the same reader, engine and sampler, under the
  catalog names `irodori-tts-v5-pdd4` and `irodori-tts-v5-pdd2`, converted and dumped by `reference/irodori-tts-v5/`.
  The dumps run the card's code, taken from the pinned card and run as it is.
- **Layout 6 adds the flow `pdd`** with the intervals of its grid, `irodori-tts.sampler.pdd_intervals`, and its steps
  as `sampler.default_steps`. The output layer stays one tensor of the heads one after another, as the checkpoint holds
  it, and a step multiplies by its own head's rows.
- **A PDD file declares no steps and none of RF's guidance**: each step has a head of its own, so another number of
  steps is a model it does not have, and the guidance was distilled into the weights. A request that sets one is
  `unsupported`. The voice caption and the style caption are taken as for v5-Small.
- **v4.1-Small's PDD models are not taken up.**

The alternatives were turned down:

- `steps` declared with its range held to the file's steps. A caller would see an option that takes one value and does
  nothing.
- Accepting the guidance's options and ignoring them, as the card's sampler does. A caller would get audio other than it
  asked for without a word.
- A tensor for each head, split at conversion. The file would no longer hold the checkpoint's tensor as it is, and the
  step reads the same rows.
- v4.1-Small's PDD models. v5's read better on every figure DeNA measured, and v4.1's would be two more files to keep
  for users who can take v5.

## Consequences

The PDD files need 0.19.0. v5-Small-MF stays in the catalog for the programs that name it.
