# Haas-ja-v1.5 conditions the FastConformer request on a voiceprint and a transcript mode

## Context

Haas-ja-v1.5 uses a separate speaker network for enrollment. Its result is a unit vector that can
serve many utterances. The encoder uses that vector at the first block. The prediction network adds a learned
term to each input for intended text, starting with the blank. The network also supports full attention and
a choice of bounded windows with matching convolution boundaries.

## Decision

The recognition file in FastConformer layout 8 holds the FiLM projection, mode rows and window settings.
Enrollment runs once outside the recognizer. The caller passes the vector in base64 and the mode by name on
each request. Each window normalizes its own audio, sees the specified context and contributes its new encoder
frames to one TDT decoding. Each recognition begins with a fresh decoder state.

The alternatives were turned down:

- Including the enrollment network in every recognition file would duplicate a separate model and require
  another inference backend or a second port for a step performed only when a speaker registers.
- Reusing the encoder cache of a causal FastConformer would retain features computed under the previous
  window's mean and variance. The encoder recomputes those features and limits right-hand convolution taps.

## Consequences

A caller can switch speakers and output styles on one loaded model. Enrollment and storage of the voiceprint
belong to the caller. Streaming bounds the encoder's attention cost per window. The final decoding still takes
the sequence of the request's projected frames.
