# Haas takes Haas-ASR's custom vocabulary through the request options keywords, keywords_alpha and keywords_guard

## Context

Haas-ASR, the inference package of Haas-ja-v1.0's model card, transcribes with a custom vocabulary,
`Vocabulary(words, alpha=2.0)`, which maps each word's written form ("Haas") to its readings, the spellings Haas
writes for it ("ハース"), and `transcribe(..., vocabulary, guard=True)`. With a vocabulary it boosts the spellings'
tokens while greedy TDT decodes, through NeMo's phrase boosting tree; decodes the same encoder output twice, without
the words and with them, and keeps the plain text where the audio has no speech by volume; with `guard`, keeps a
boosted change only where it holds a whole listed word; and writes each word found in the text in its written form.
To encode a spelling as NeMo does, the C++ needs SentencePiece's normalization and piece scores.

OpenAI's transcription takes the same input as `keywords`, an array of strings, in `POST /v1/audio/transcriptions` and
in a Realtime session, and refuses a keyword with a line break. Its `verbose_json` answers with `words`, the timed
words that the granularity `word` asks for.

## Decision

- **Three request options under OpenAI's name, taken by a model whose file says it offers Haas-ASR's vocabulary**:
  `keywords`, a string of one keyword a line, each its written form followed, where it has readings, by "=" and the
  readings separated by commas, as `Vocabulary.parse()` takes each entry, "" boosting nothing; `keywords_alpha`,
  `Vocabulary`'s alpha, its default from the file; and `keywords_guard`, `transcribe()`'s guard, true by default.
  `keywords_alpha` and `keywords_guard` without keywords are refused, since they would change nothing, and so is a
  value of blank lines alone, so that a request has keywords exactly where the value is not "".
- **OpenAI's surfaces take OpenAI's array, the others the option's string.** `speech serve` takes `keywords[]` and a
  Realtime session's `keywords`, each keyword a line of the option, and refuses a keyword with a line break, as OpenAI
  does. The C API, the worker and the command line take the string, as they take every option.
- **A recognition with keywords gives the text Haas-ASR gives**, decoding twice with the request's decoding device. Its
  text is not a decoding's tokens, so `timestamps` with keywords is refused before any work, and `verbose_json` with
  keywords answers without segments, as it answers for a model that gives no times.
- **The file holds what the vocabulary needs**: the tree's settings, the default alpha and the threshold of speech, each
  from Haas-ASR's code and NeMo's defaults, and the tokenizer's piece scores and normalization.
- **The text is compared as Python compares it**, by the tables of Python 3.10's `unicodedata` (Unicode 13.0) that the
  library's other normalizations use. Haas-ASR runs on Python 3.11 (Unicode 14.0): a character assigned in 14.0 is
  handled as unassigned.

The alternatives were turned down:

- `words`, `words_alpha` and `words_guard`, after the flag of Haas-ASR's examples. An OpenAI client sends `keywords`
  and would have it refused while the same input went under another name, and in `/v1/audio/transcriptions` the
  request's `words` would be the vocabulary where the answer's `words` are the timed words.
- The text alone, with the reason it has no times, for a request that sets timestamps with keywords. The request never
  gets the times it asks for, which speech.cpp refuses, as it refuses `speakers` with a prompt;
  `speech_result_untimed()` is for times the audio keeps a model from giving.
- The keywords through `prompt` or `instructions`, or a replacement of the text alone. Neither boosts the tokens while
  decoding, takes back an unfinished word or guards the change, so neither gives Haas-ASR's text.
- An option of a list of keywords. The C API's options are strings, numbers and booleans; a line a keyword is the form
  a command line and a JSON message carry, and OpenAI's arrays become it.
- The vocabulary for parakeet and ReazonSpeech. Haas-ASR's spellings, guard and formatting are its package's, for
  Haas; NeMo's own boosting of those checkpoints takes other settings (a depth scaling of 2, no readings, no guard).
- The boosted decoding's tokens and times with the guarded text. The guard keeps parts of either text, and the
  formatting rewrites them, so neither decoding's tokens make the text.
- The boosted decoding of audio without speech. Its text is not used.

## Consequences

A recognition with keywords takes the time of a second decoding and of the guard's comparison besides the encoder's one
pass, and has no times. A keyword that holds "=" is read as a written form with readings, which OpenAI's keywords do
not have. A word Haas writes in characters outside Unicode 13.0 can be found otherwise than Haas-ASR finds it.
