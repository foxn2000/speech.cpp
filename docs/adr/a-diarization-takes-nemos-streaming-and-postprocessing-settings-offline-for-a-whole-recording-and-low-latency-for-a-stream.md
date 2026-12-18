# A diarization takes NeMo's streaming and postprocessing settings, offline for a whole recording and low latency for a stream

## Context

NeMo configures Streaming Sortformer's streaming with five settings, in 80 ms frames: `spkcache_len`, `fifo_len`,
`chunk_len`, `chunk_right_context` and `spkcache_update_period`. The model card of Nemotron 3 Diarization defines
streaming by these five and gives four configurations: offline (27.2 s chunks, 30.4 s of latency), which its quick
start's diarize() runs, and three that stream, with 1.04, 0.64 and 0.32 s of latency. Its transformers port names these
`low_latency`, `very_low_latency` and `ultra_low_latency` and streams in `low_latency` by default. The checkpoint's own
configuration holds training's settings, none of the card's. The card's offline configuration sets
`spkcache_update_period` (300) below `chunk_len` (340), which NeMo warns of and streaming_update() takes as a chunk.
diarize()'s postprocessing is NeMo's PostProcessingParams (`onset`, `offset`, `pad_onset`, `pad_offset`,
`min_duration_on`, `min_duration_off`).

## Decision

- **The file holds the card's four configurations by name**, with the five settings of each and the mode a stream
  takes by default, `low_latency`, as the transformers processor gives it.
- **`streaming_mode` names one of them** and has no default in the option table: `speech_diarize()` takes `offline`,
  and a diarization of audio given a piece at a time the file's mode for streams.
- **The five settings are options under NeMo's names**, each replacing the mode's value, with SortformerModules'
  minimums and no default. An update period outside a chunk and the queue with a chunk is taken as streaming_update()
  takes it, not refused.
- **The postprocessing takes PostProcessingParams' names and defaults**, from the file.
- **Not offered**: `chunk_left_context`, which no configuration of the card or the checkpoint sets, and DiarizeConfig's
  `max_num_of_spks` and `session_len_sec`, which change nothing a request computes or which a caller does by giving less
  audio.

The alternatives were turned down:

- One default of the five settings for both calls, the low latency's or the offline one's. A whole recording would take
  18 times as long (98 s of a meeting in 3.9 s against 0.22 s, F32 on an Apple M5's GPU, 2026-10-26) at the card's
  higher error (13.18% against 12.73% on DIHARD III), or a stream would wait 30 s for its first segment.
- The streaming settings of the checkpoint's configuration. They are training's, and none of the card's configurations.
- The configurations alone, without the five settings. A caller could not set a latency between the card's, which NeMo
  and the card describe by the five.
- The five settings alone, without the configurations' names. A caller would repeat the card's table to ask for one.
- Refusing an update period that NeMo warns of. The card's own offline configuration has one.

## Consequences

The information of a diarization model shows no default of the streaming settings; a caller that wants a
configuration's values reads the file's metadata (`sortformer.streaming.*`) or sets its name. A model of the family whose
configurations differ writes its own in its file.
