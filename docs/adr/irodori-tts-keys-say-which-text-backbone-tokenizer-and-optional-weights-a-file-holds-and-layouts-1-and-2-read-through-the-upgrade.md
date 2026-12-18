# Irodori-TTS's keys say which text backbone, tokenizer and optional weights a file holds, and files of layouts 1 and 2 read through the upgrade

## Context

One reader takes every Irodori-TTS model. v4-Large is v4.1-Small's architecture made wider and deeper, with one part
replaced: the text and the caption are read by T5Gemma 2's text encoder and tokenized by Gemma's SentencePiece BPE
tokenizer, where v4.1-Small reads them with ModernBERT-ja and its Unigram tokenizer. Every other stage and the official
runtime's request are the same, at other widths, which the file's keys already give.

Speaking without a reference and captions need weights that layout 1 files leave out: the duration predictor's null
speaker, the caption's projector and norm, and the DiT's caption keys and values. RF's scaling of the speaker's keys and
values ends at a time the runtime's code fixes at 0.9, which layout 1 holds in no key, and layouts 1 and 2 name neither
the backbone nor the tokenizer. Files of layouts 1 and 2, 1.9 GB each, are on users' machines, ASIST's among them.

## Decision

- **v4-Large is a model of the irodori-tts family**, read by the same reader, engine and sampler, with the same request
  options.
- **Keys say what a file holds, and the tensors follow from the keys alone**: `irodori-tts.text.backbone` and
  `irodori-tts.tokenizer.model` call for their own keys and tensors, `irodori-tts.duration.null_speaker` for the null
  speaker, and `irodori-tts.caption_condition` for the caption's encoder and the DiT's caption keys and values.
- **The family's `Layout::upgrade` sets the keys an older file lacks to what it holds**: a layout 1 file has no null
  speaker and no caption's encoder, its duration predictor's caption is as wide as the text condition, and its RF model
  ends the scaling at 0.9; a layout 1 or 2 file holds ModernBERT-ja and the Unigram tokenizer. The rest of the reader
  knows only the current layout, and the model information's `layout` stays the file's own.
- **A request for what a file lacks is refused naming the file's layout and its lack**, not as an option the model does
  not take, so that its owner knows that converting again, or downloading the file again, gives it.

The alternatives were turned down:

- A family of its own for v4-Large. Every stage but the text backbone and the tokenizer would be copied, and the request
  options, voice files and checks would be kept twice.
- Telling a file's backbone or optional weights apart by the tensors it holds. A file missing one tensor would be read as
  the other backbone, and an upgraded file could not say that it lacks the null speaker or the caption's encoder.
- Refusing files of earlier layouts. Every user of one would download 1.9 GB again, also for requests they never make.
- A second file beside the model for the added weights. A model is one file.
- Converting Gemma's tokenizer to a Unigram model. The two models cut a text differently, so the tokens would not be the
  ones the model was trained on.

## Consequences

A request without a caption leaves the caption's weights, 35 MB in F16, in memory without computing with them.
