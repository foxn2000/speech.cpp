# A Drama 3 request speaks a long text in chunks, each prompted with the first and latest chunks before it, as fish-speech's server does

## Context

Drama 3 continues from its own earlier speech when the prompt holds it. fish-speech's server cuts a text into chunks of
about 300 bytes with at most three speakers each, and prompts each chunk with the first and the latest chunk before it,
their text and the codes the model spoke, as earlier turns of the conversation, dropping them while the prompt would be
too long. The voices and the way of speaking thus carry from chunk to chunk. Without those turns each chunk starts
afresh: a speaker without a reference gets a new voice of the model's choosing in each chunk, and the way of speaking
breaks at every chunk. The server can instead speak a whole text in one pass of at most 2,048 frames (95 s), as
SGLang-Omni always does.

speech.cpp's tools speak a text whole on a model whose request speaks a minute or more
([the record of long texts](on-a-model-whose-request-speaks-less-than-a-minute-speech-tts-and-speech-serve-speak-a-text-a-sentence-at-a-time-and-the-worker-cuts-a-text-refused-as-too-long.md)),
and the codes of the earlier chunks exist only inside the library.

## Decision

- **A request speaks its text as fish-speech's server does**, in its chunks, each prompted with the first and the latest
  chunk before it, and passes the audio on as it is made. A text that fits one chunk is one pass.
- **The rules are written from what the server does and checked against its chunks** of the same texts, tagged and
  untagged; fish-speech is run to make the reference dumps, not translated into the port.
- **A request does not carry speech across requests.** Continuing from an earlier request's speech is a decision of its
  own when it is designed.

The alternatives were turned down:

- One pass of up to 95 s, and a longer text cut by the tools into requests that know nothing of each other. A voice of
  the model's choosing would change at every cut, and the way of speaking would break there.
- The tools cutting the text and passing each chunk's codes to the next request through the C API. Within one request
  the library holds the codes already.
- Speaking every text in one pass, as SGLang-Omni does. A text longer than 95 s would be refused, and a long pass is not
  how Fish Audio serves the model.

## Consequences

A long text sounds as one speaker or one scene throughout, at the cost of the earlier chunks' rows in every prompt. The
request's text limit, not its speech, bounds how long it speaks.
