# Nemotron 3.5 ASR Streaming recognizes chunk by chunk, as NeMo's streaming script does, and hears the end of the audio

## Context

NVIDIA's nemotron-3.5-asr-streaming-0.6b and DeNA's fine-tune of it are cache-aware FastConformer models. Their model
cards measure them streamed by NeMo's `speech_to_text_cache_aware_streaming_infer.py`, which feeds the audio a chunk at
a time and carries each layer's caches into the next chunk, and name the setting by `att_context_size` `[56, r]`, a
chunk of r + 1 frames of 80 ms: 80 to 1,120 ms. NVIDIA's command runs 1,120 ms and DeNA's 560 ms. NeMo's `transcribe()`
instead runs the whole audio through the encoder at once, with the attention masked to 320 ms chunks.

Measured with NeMo 3.0.0 on the CPU in float32 on 2026-10-08, on four FLEURS utterances at each chunk size:

- The stream and one pass over the whole audio with the same context agree within 6e-6, but at 80 ms: there the
  stream's subsampling sees zeros as features where the whole pass pads after each convolution, and one word of one
  utterance changes.
- The stream stops before a last piece of fewer feature frames than the subsampling factor, 8, so that it never hears
  the last 20 to 60 ms. That lost the last full stop and language tag of two utterances in six of the twenty settings.

## Decision

- A recognition runs the stream: chunk by chunk with the caches, as the streaming script does, so that the text is the
  one the cards measured, and audio given a piece at a time gives the same text as the whole of it.
- The chunk is the request option `chunk_size_ms`, one of the sizes the card lists, with the card command's size as
  its default.
- speech.cpp appends zero samples up to a whole encoder frame, so that the last frames reach the encoder. The model
  writes the last full stop on the frame of zeros NeMo's preprocessor adds after the audio, and speech.cpp keeps it as
  NeMo's stream does.
- The decoding is the script's greedy RNN-T, its state carried from chunk to chunk; the models take no `decoding`.

The alternatives were turned down:

- One pass over the whole audio with the attention masked to the chunks, as `transcribe()` runs it. It gives another
  text at 80 ms, and audio given a piece at a time could not give the text of the same audio given whole.
- `transcribe()`'s 320 ms as the default chunk. Neither card's command runs it.
- The option as NeMo's `att_context_size` pair. The left context is 56 in every setting the cards give, both cards name
  the settings by their chunks in milliseconds, and OpenAI's options are in milliseconds (`silence_duration_ms`).
- Dropping the last frames as NeMo's buffer does. It loses the last full stop and language tag depending only on the
  audio's length.
- Appending more silence, such as the 200 ms DeNA's server waits for. A caller that wants it appends it; speech.cpp adds
  only what the subsampling needs.

## Consequences

A recognition takes one graph per chunk: fewer than one a second of audio at 1,120 ms, and twelve and a half at 80 ms.
A streaming entry point can give the same chunks to the same computation as the audio arrives.
