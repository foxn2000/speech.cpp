# Irodori-TTS speaks without a reference as its built-in voice none

## Context

The official runtime's request may set `no_ref` instead of a reference: the DiT attends to no speaker, the speaker's
guidance is off, and the duration predictor's learned null speaker predicts the length. With a caption this is
VoiceDesign, a voice described in words; without one the model chooses a voice. A request that sets neither a reference
nor `no_ref` is an error there. speech.cpp's `voice` is required for every synthesis model that takes it, and OpenAI's
speech API, which `speech serve` speaks, requires `voice` in every request.

## Decision

A file that holds the null speaker has one voice of its own, `none`, which the model information lists before the
voices added, and a request that names it speaks without a reference. `voice` stays required, so a request that forgets
its voice is still refused, as the runtime refuses one without a reference, and `speech_voice_add()` refuses the name
`none` as it refuses any name the model has. With `none`, the settings of the speaker's guidance and scaling are refused,
since they would have no effect, where the runtime ignores them with a message.

The alternatives were turned down:

- `voice` made optional, a request without one speaking without a reference. A caller that forgets the voice would get a
  voice it did not choose and no error, and an OpenAI client cannot leave `voice` out.
- A boolean option `no_reference` beside `voice`. The model information could not say that one of the two is required,
  and an OpenAI client would send both and be refused.
- The name `auto`, as `language` names the model's choice. `none` says that no reference is given; `auto` reads as a
  voice chosen from the voices.

## Consequences

A caller, an OpenAI client included, reaches VoiceDesign with `"voice": "none"` and the caption in `instructions`. A
program that takes the first voice in the model information as a default gets `none`, and should take an added voice by
its name.
