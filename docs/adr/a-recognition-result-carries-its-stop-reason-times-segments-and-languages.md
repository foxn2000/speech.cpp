# A recognition result carries its stop reason, times, segments and languages

## Context

Qwen3-ASR writes its text token by token up to a limit of its file, and a text cut at the limit reads like one that
ended. FastConformer's decoders know on which encoder frame they emitted each token. NeMo's
`transcribe(timestamps=True)` groups the tokens into words at spaces and ends a segment at a word ending in `.`, `!` or
`?`, so a Japanese recording, which has no spaces, is one segment however long.

Qwen3-ASR, when the language is left to it, writes the language it hears before the text, and qwen-asr's
`transcribe()` returns it as a name (`Japanese`), joining the names of the parts of audio over 1200 s with commas. Of
the FastConformer models, only Nemotron 3.5 ASR Streaming writes a language
([its record](a-nemotron-3.5-asr-streaming-request-names-its-locale-by-a-bcp-47-tag-and-the-language-tag-it-writes-leaves-the-text-for-the-result.md)).
parakeet-tdt-0.6b-v3 tells its 25 languages apart without writing any: NeMo gives a transducer's languages only with an
`AggregateTokenizer`, and its checkpoint has one SentencePiece tokenizer.

OpenAI's `verbose_json` transcription requires `language`, a string, and takes a request's `language` as an ISO 639-1
code. Its `json` answer of `gpt-transcribe` carries `languages`, a list of codes, empty where none was detected.

## Decision

- **A recognition reports why it stopped**: complete, at the model's limit, or cancelled. A Qwen3-ASR recognition that
  reaches the most tokens its file allows returns what it wrote and says so, as a synthesis does at its limit.
- **A request that sets `timestamps` gets tokens and segments with times.** A token's time is the encoder frame its
  decoder emitted it on, and for TDT the frames its predicted duration covers, as NeMo computes them. For the beam
  search speech.cpp gives the frame where NeMo records its search step, which runs past the end of the audio. Segments
  end at NeMo's separators where a word ends, as NeMo cuts them, and also after any token ending in one of the breaks
  the file lists for a language written without spaces (`。`, `？`, `！`, `?`, `!` for the Japanese models). Qwen3-ASR
  gives no times and does not take `timestamps`.
- **A result carries a list of languages as BCP 47 tags** of the model's languages, merged over the parts of long audio
  as qwen-asr merges their names, so that one part gives one language at most. The list is empty where qwen-asr gives
  no language (audio without speech, an empty forced output, a cancelled request) and for a model that writes none. A
  name outside the model's languages gives no language and a warning in the log.
- **The worker's `end` and `speech asr --format json` carry `languages`**, left out where the list is empty. The
  server's `verbose_json` carries `language`, the tags joined with commas, and is left out where the list is empty;
  `json` and `text` carry the text alone. `verbose_json` asks for times only from a model that gives them, or when the
  request names a granularity, which a model without times refuses. Its `word` granularity makes words of the tokens:
  a word starts with a token that begins with whitespace, and each character of a script written without spaces is a
  word.

The alternatives were turned down:

- NeMo's segments as they are. A Japanese recording of minutes would be one segment.
- One list of marks that end a segment after any token. It cuts Japanese, but also European text inside numbers and
  abbreviations ("1.000", "z.B.") where NeMo does not.
- One language per result, the first part's or the most frequent. Either drops what qwen-asr keeps for audio whose parts
  differ, and the most frequent needs a rule for ties that qwen-asr does not have.
- A language per segment. Qwen3-ASR gives no segments.
- Refusing a name outside the model's languages with an error. The text the model wrote would be lost for the label in
  front of it, which qwen-asr passes on as it is.
- The name itself where the model has no tag for it. No caller could compare it with the model's languages or send it
  back as a request's language.
- An empty `languages` in every answer of a model that writes none. It says nothing.
- A key of the file for `language none`, the parse's mark of audio without speech. It is the text of the parse's code,
  which the converter finds in that code, and a key would need a new layout.
- The name in `verbose_json` as Whisper writes it (`japanese`), as OpenAI's example does. No request takes that form,
  and Qwen3-ASR's names are not Whisper's for every language (`Filipino`, where Whisper writes `tagalog`).
- The tokens themselves as `verbose_json`'s words. A transducer's tokens are pieces of words.
- `""` in `verbose_json` for no language. It names no language, and a client cannot tell it from one.
- `languages` in the `json` answer, as `gpt-transcribe`'s carries it. From every model, a FastConformer answer's empty
  list would say that no language was detected where none was looked for; from only the models that write languages,
  the model information would need a fact saying which do. A client that wants the language asks for `verbose_json`,
  which OpenAI's SDK reads.

## Consequences

A caller that leaves the language to Qwen3-ASR can answer in the language it heard, or force it on the next request.
