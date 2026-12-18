# Irodori-TTS v5-Small-MF runs from a file of layout 5 without the voice caption it was not trained with

## Context

v5-Small-MF is the MeanFlow distillation of v5-Small: it speaks in 4 steps without guidance, where v5-Small takes 40
Euler steps with guidance, as v4.1-Small-MF is to v4.1-Small. Its condition encoders and duration predictor are
v5-Small's, frozen. It was distilled without voice captions, and the official runtime refuses a voice caption on it
(`meanflow_supports_voice_caption()` at 2cb61fb). Its checkpoint still holds the voice caption's projector and norm,
v5-Small's to the bit, and the DiT's keys and values of the voice caption, which are v5-Small's times 0.9778 (to
0.1%): weight decay alone moved them, so they were never trained. They are 17.4 M weights, 70 MB in F32.

In layout 4 the style caption needs `caption_condition`, the voice caption's, since the two share the caption's
backbone, whose key `caption.backbone` the voice caption's keys hold.

## Decision

- **v5-Small-MF is a model of the irodori-tts family**, read by the same reader, engine and sampler, under the catalog
  name `irodori-tts-v5-mf`, converted by `reference/irodori-tts-v5/convert.py`, which asks the official runtime whether
  a checkpoint takes a voice caption.
- **Its file leaves out the voice caption**: `caption_condition` is false, and the projector, the norm and the DiT's
  keys and values of the voice caption are not in it. The duration predictor's voice modulation stays, as every layout
  holds it; without a caption it adds nothing.
- **Layout 5 lets the style caption stand without the voice caption**: `caption.backbone` is read where either caption
  is held. A layout 4 file holds the voice caption whenever it holds the style, so it is read as it is.
- **The options follow the file**: `voice_caption` is refused with `unsupported`, naming what the file lacks and that
  the model was not trained with it; `instructions` is the style caption; the guidance's options are not declared,
  as for every MeanFlow file. `steps` defaults to 4, from the file.

The alternatives were turned down:

- Keeping the voice caption's weights and a key that refuses the caption. The file would hold weights no request
  computes, and a reader of layout 4 would read the file and take a voice caption the model cannot follow.
- Refusing the caption in the engine for a MeanFlow v5 file. The fact belongs to the checkpoint, which the official
  runtime reads from its training settings, and a later distillation with voice captions would need the code changed.
- Layout 4 with the style caption made independent in place. A release that reads layout 4 would refuse the file with
  a message about its keys rather than naming the release that reads it.

## Consequences

Files of layout 4, v5-Small's on Hugging Face among them, keep working without a new download. The v5-Small-MF file
needs 0.16.0.
