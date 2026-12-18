# A Drama 3 voice file holds the codes and transcripts of the references of each of its speakers

## Context

Fish Audio Drama 3 speaks in the voices of references: each is a recording the codec encodes to codes, with the
transcript of what it says, and belongs to one of the model's speakers. The prompt lists the references, and a text
chooses its speakers with `<|speaker:N|>` tags, so that one text can be a scene of several people. A speaker the text
names without a reference gets a voice the model chooses. fish-speech's server takes the references in each request and
refuses one without a transcript; SGLang-Omni takes references for speaker 0 alone.

A request, the worker's protocol and OpenAI's speech API each name one voice, and speech.cpp keeps what a voice needs
from its references in a voice file made once
([the record of Irodori-TTS's voice files](an-irodori-tts-voice-file-holds-codec-latents-bound-to-the-codec-or-an-embedding-bound-to-its-model.md)).

## Decision

- **A voice file holds one or more speakers, each with one or more references**: the codes of each and its transcript.
  It is made from WAVE files with their transcripts, or from other Drama 3 voice files, whose references are copied under
  the speaker numbers given without being encoded again, so that a cast is put together from voices made before.
- **A request names one voice, and its text's tags choose among the voice's speakers.** A tag for a speaker the voice
  has no reference for lets the model choose that speaker's voice, as fish-speech does.
- **The model speaks without a reference as its built-in voice `none`**, as Irodori-TTS does
  ([the record of the voice none](irodori-tts-speaks-without-a-reference-as-its-built-in-voice-none.md)).
- **A voice binds to the codec by the SHA-256 of the official codec's tensors**, as Irodori-TTS's voices do.
- **A transcript is required**, as fish-speech requires it.

The alternatives were turned down:

- Assigning voices to speakers in the request. The request's voice would become a list, which the worker's protocol and
  OpenAI's speech API cannot carry.
- One speaker per voice, as SGLang-Omni has it. A scene's other speakers would only ever have voices of the model's
  choosing, which change from text to text.
- Transcribing the references inside the library. The library would run a recognition model for a synthesis model; a
  caller transcribes with `speech asr` and hands the text over.

## Consequences

Making a voice takes the transcript of each recording, and its speaker number where it is not 0. Another combination of
speakers is another voice file, made from the voices of its speakers.
