# A Nemotron 3.5 ASR Streaming request names its locale by a BCP 47 tag, and the language tag it writes leaves the text for the result

## Context

nemotron-3.5-asr-streaming-0.6b is told its language by a prompt that names one locale of its checkpoint (`ja-JP`,
`en-US`, `en-GB`) or `auto`, and it writes the locale it was given or heard as a tag (`<ja-JP>`) after the text. Both
model cards run NeMo's script with `strip_lang_tags=true`, which removes the tags. NVIDIA's card calls 19 locales
transcription-ready and 13 broad-coverage, which transcribe out of the box, and 8 adaptation-ready, which need
fine-tuning; some languages have several locales. DeNA's fine-tune, nemotron-3.5-asr-streaming-0.6b-ja-dialogue, was
trained on Japanese, and its card runs it with `ja-JP`.

OpenAI's clients send `language` as an ISO 639-1 code, and a request's `language` in speech.cpp is a BCP 47 tag of the
model's languages or `auto` ([the record of languages](languages-are-shortest-iso-639-codes-in-the-file-and-bcp-47-tags-in-requests.md)).

## Decision

- The file's languages are those the card says the model transcribes: the 28 languages of the 32 transcription-ready
  and broad-coverage locales for NVIDIA's model, and `ja` alone for DeNA's. The language steers the model.
- A request's tag picks the locale: a tag whose region the model has a prompt for takes that locale (`en-GB`); a bare
  language, or a region the model has no prompt for, takes the first locale the card lists for the language (`en` and
  `en-AU` take `en-US`).
- A request without a language takes the file's default prompt: `auto` for NVIDIA's model, and `ja-JP` for DeNA's,
  whose card gives it.
- The text drops every language tag, as `strip_lang_tags` does, and the result carries the language of the last tag
  as one of the file's languages (`ja`), as a Qwen3-ASR result carries the language it heard
  ([the record of results](a-recognition-result-carries-its-stop-reason-times-segments-and-languages.md)).

The alternatives were turned down:

- NeMo's locales in requests. OpenAI's clients send bare codes, and a caller would have to know which locales of a
  language the model has.
- The 8 adaptation-ready locales among the languages. The card says the model does not transcribe them without
  fine-tuning.
- Every language of NVIDIA's model for DeNA's. DeNA's was trained on Japanese alone, and its card evaluates nothing else.
- Keeping the tags in the text. Both cards remove them, and a caller would have to know the model's tag syntax.
- The locale (`en-GB`) in the result. A result's languages are tags of the file's languages for every model.
