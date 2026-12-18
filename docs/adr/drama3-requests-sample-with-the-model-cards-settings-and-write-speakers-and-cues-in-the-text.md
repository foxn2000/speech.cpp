# Drama 3 requests sample with the model card's settings and write speakers and cues in the text

## Context

Drama 3 has two official implementations, which take different requests. fish-speech's server takes `temperature` and
`top_p`, by default 0.7 and 0.7, the Fish Audio SDK's defaults for its older model too, samples with a top-k of 30 a
request cannot change, and takes several fields nothing of Drama 3 reads. SGLang-Omni takes `temperature`, `top_p` and
`top_k`, by default 1.0, 0.9 and 30, and refuses a seed, a language and instructions. The model card measured the model
with 1.0, 0.9 and 30, and the checkpoint has no generation configuration. The text carries the speakers as
`<|speaker:N|>` tags and the cues the model acts on, such as `[laughs]`, as words in brackets; neither implementation
takes a language.

## Decision

- **`temperature`, `top_p` and `top_k`, by default the model card's 1.0, 0.9 and 30**, under the names Qwen3-TTS's
  requests use ([the record of Qwen3-TTS's sampling](qwen3-tts-requests-set-sampling-under-transformers-names.md)).
  The file holds the defaults, and the redraw of a repeated main token keeps the training recipe's settings, which no
  option changes.
- **`seed`**, as fish-speech takes it.
- **`max_seconds` bounds each chunk's speech**, as `max_new_tokens` bounds a chunk in fish-speech, by default and at
  most the frames fish-speech gives a chunk and a single pass.
- **Speakers and cues are written in the text**, as both implementations take them, and a request that sets
  `instructions` is refused.
- **A request's `language` is only checked** against the model's languages
  ([the record of languages](languages-are-shortest-iso-639-codes-in-the-file-and-bcp-47-tags-in-requests.md)): the
  model reads the language from the text, and an OpenAI client sends one as a hint.
- **Not offered:** `repetition_penalty`, which neither implementation applies; the fields nothing of Drama 3 reads; the
  stream and format fields, since the library always passes the audio on as it is made and the tools and the server
  choose the format; and `single_chunk`, since a long text is spoken in chunks
  ([the record of long texts](a-drama3-request-speaks-a-long-text-in-chunks-each-prompted-with-the-first-and-latest-chunks-before-it-as-fish-speechs-server-does.md)).

The alternatives were turned down:

- fish-speech's defaults, temperature 0.7 and top-p 0.7. They are the SDK's for both of Fish Audio's models, while the
  model card measured Drama 3 with 1.0 and 0.9, which SGLang-Omni takes by default.
- A fixed top-k of 30, as fish-speech has it. SGLang-Omni takes it, and the sampler takes it at no cost.
- `instructions` carrying the cues. The model takes them in the text, at the place they act, which one instruction for
  the whole text cannot say.
