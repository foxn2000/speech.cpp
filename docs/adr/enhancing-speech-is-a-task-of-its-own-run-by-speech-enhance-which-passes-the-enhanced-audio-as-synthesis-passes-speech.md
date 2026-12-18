# Enhancing speech is a task of its own, run by speech_enhance(), which passes the enhanced audio as synthesis passes speech

## Context

RE-USE takes a recording and gives the same recording with its noise, reverberation, clipping, band limits and codec
artifacts removed, at the rate it was given, anywhere from 8 to 48 kHz. Its output for a chunk waits for the chunk's
last sample: its Mamba runs backward as well as forward and its instance norms take the chunk's whole statistics, so
with the official chunks of 5 s a sample that arrives as it is spoken is settled 5 to 7.5 s later.

Enhancement in front of a recognizer does not help on every input. On ReazonSpeech's test set (5,263 utterances of
Japanese television, 2026-10-31), RE-USE's official code raised the CER of Qwen3-ASR 1.7B from 25.63% to 27.20% and of
ReazonSpeech v2 from 4.69% to 8.36%, and removed the voice of a few short replies.

OpenAI's Realtime session names noise reduction of its input `noise_reduction`, applied before its voice activity
detection; OpenAI's audio API has no endpoint for enhancement.

## Decision

- **Enhancement is a task of its own**, `SPEECH_TASK_ENHANCEMENT`, run by `speech_enhance()` on a request's audio. It
  passes the enhanced audio to a `speech_audio_callback` as synthesis does, each piece once no later chunk changes it,
  so that a caller writes or plays it as it comes.
- **The audio comes out at the rate it is enhanced at.** An enhancement model's information has the sample rate 0; the
  range of rates it takes is the range of the option that resamples to one.
- **Audio that arrives a piece at a time is enhanced through `speech_enhancement`**, as a detection and a diarization
  take such audio, and its samples are `speech_enhance()`'s for the whole audio, bit for bit. A caller trades latency
  for context through the model's chunk size; nothing outside the official chunks shortens it.
- **Recognition enhances only when asked, and the tools join the two models**, as they join a detection model's regions
  and a diarization model's speakers to recognitions: `speech asr --enhance`, and `noise_reduction` in `speech serve`'s
  Realtime sessions and, as a field of speech.cpp's own, in its transcription form. Off is the default everywhere.
- **Live transcription enhances each utterance whole** once its region has ended, before the utterance's last reading.
  The voice activity detection and the readings of an utterance under way hear the audio unenhanced, which departs from
  OpenAI's order.
- **`speech enhance`, the worker and `POST /v1/audio/enhancements` of `speech serve` are the ways in.** The worker
  takes an enhancement as recognition's `chunk` lines and answers as for synthesis; the endpoint takes a transcription's
  form and answers with a speech response's audio.

The alternatives were turned down:

- Enhancement as an option of recognition in the C API. A request runs on one model and a family reads one file, and
  the measurement above shows that a recognizer can lose more than it gains; a caller decides per input.
- Enhancement on by default, or chosen by the tools from the audio. A recognizer loses on audio like ReazonSpeech's, and
  nothing in speech.cpp tells such audio from a crowd's.
- Live audio enhanced as it arrives, before the voice activity detection, as OpenAI orders it. The official chunks
  settle a sample 5 to 7.5 s late, and chunks short enough for a conversation hear a second of context, which RE-USE was
  not evaluated with; an utterance whole hears all of its own.
- A stream that keeps a past context and settles each sample after a short look-ahead. It is no inference of the
  official code, and its output would be checked against nothing.
- Enhanced audio in the result, read once the request has ended. A long recording would be held twice in memory, and a
  caller could not write or play the first audio until the last chunk was done.
- A sample rate for the model's information, such as 16 or 48 kHz. Every input would be resampled to it, so audio at
  the other rates the model takes would lose its band or gain a resampling it does not need.
- An accessor of its own for the range of rates. The option that resamples has that range already
  (`speech_model_info_option_range()`), and one fact would have two places.
- An endpoint path of speech.cpp's own outside OpenAI's, such as `/enhance`. The server's other endpoints sit under
  `/v1/audio/` with a plural noun, as `transcriptions` and `translations` do.
