# A Nemotron 3.5 Transcribe request transcribes verbatim with the model card's prompts, greedily until the end of its turn

## Context

Nemotron 3.5 Transcribe is a speech LLM that does what its user turn asks of the audio: transcription in a chosen style,
contextual or speaker-attributed transcription, translation, language identification and answers to questions. Its
model card transcribes with an empty system turn, reasoning off, temperature 0 and `max_tokens` 16,384, which it says to
raise for long recordings, since a dense hour needs about 20,000 tokens. The model takes 65,536 tokens and recordings
up to an hour.

The card reports its transcriptions after a guardrail that collapses a character repeated 21 times or more and a block
of up to 4096 characters repeated 20 times or more. Greedy decoding does fall into such loops: the IQ4_NL file, given
the 98 s meeting of the reference dumps as 16-bit samples, repeats one sentence from about its hundredth token, and
would fill the context in about 30 minutes on an Apple M5 (2026-10-30).

## Decision

- The user turn is the card's recommended verbatim prompt ("Audio transcription. Language: as spoken. Wording:
  verbatim, ..."), with no system turn and reasoning off.
- The option `prompt` gives the context terms of the card's contextual transcription prompt in place of the verbatim
  one, and `speakers` the card's prompt for speaker tags
  ([its record](a-recognition-tells-who-speaks-by-the-option-speakers-whose-segments-carry-the-models-speakers-and-whose-text-drops-its-tags.md)).
- `language` is checked and steers nothing: the card asks for the language as spoken in every result it reports.
- Decoding is greedy, with no sampling option and no limit of new tokens below the context. It stops at the end of the
  turn, where the text ends in a run the guardrail keeps once, or where the context is full; the last two report
  `model_limit`. Recordings longer than an hour are refused.
- The text keeps the special tokens the model writes, as the card's request does, and passes through the guardrail.
- Translation, language identification, answers, reasoning and a caller's own instruction are not offered: they are
  other tasks than recognition.

The alternatives were turned down:

- Steering the language by writing it into the prompt ("Language: Japanese."). The card evaluates no such prompt.
- 16,384 new tokens, the card's example. It cuts a dense recording of more than about 45 minutes.
- Decoding on through a loop to the end of the context, as vLLM decodes on to its `max_tokens`. The guardrail keeps one
  copy of the loop, so the rest only takes time: half an hour of an Apple M5 for one recording.
- A limit of new tokens set by the audio's length. A loop still runs on to it, and it must leave room for the densest
  speech.
- The caller's own instruction through the option `instructions`. It would make a recognition's result whatever the
  instruction asks for, translations and answers included.

## Consequences

A request writes what vLLM writes for the card's prompt at temperature 0, but where the model falls into a loop: vLLM
writes on, and speech.cpp stops. A recording in which the same words are really said twenty times in a row ends there
too. Translation needs a decision of its own before a request can ask for it.
