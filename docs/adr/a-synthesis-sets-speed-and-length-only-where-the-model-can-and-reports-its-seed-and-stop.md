# A synthesis sets speed and length only where the model can, and reports its seed and stop

## Context

The models differ in what they let a request say of the speech's rate and length. Irodori-TTS fixes a sentence's
length before it makes it: its official runtime takes a fixed length (`seconds`) or a scale of the predicted one
(`duration_scale`), and Irodori-TTS-Server, by the same author, turns OpenAI's `speed` into those two by dividing both
by it. Where the runtime goes on quietly, it clamps seconds into 0.5 to 30 s, ignores the scale when seconds are given,
and bounds a predicted length to 30 s, into which longer speech is squeezed until it loses words or all of them, while
the request completes. Qwen3-TTS has no control of the rate or the length: the talker decides frame by frame when the
speech ends, and on a short interjection it can go on talking (ASIST measured "あー。" between 0.6 and 6.5 s in eight
generations with `ono_anna`, 2026-09-21) up to its checkpoint's 8192 frames, 655 s. A caller has to tell a sentence the
model finished from one a limit cut, and to repeat a request whose audio it liked.

## Decision

- **A request carries `speed`, `seconds`, `duration_scale` and `max_seconds`, and a model takes each only where its
  official implementation can.** A model that does not take one refuses any value of it as `unsupported`, but for the
  neutral speed and duration scale of 1.
- **Irodori-TTS follows the runtime for `seconds` and `duration_scale` and Irodori-TTS-Server for `speed`**, which
  divides whichever length applies, within the file's bounds (`irodori-tts.length.*`). Where the runtime goes on
  quietly, speech.cpp refuses: seconds outside the bounds, seconds together with a duration scale, a length that the
  speed or the scale takes outside the bounds, and a text whose predicted length passes the longest, before it
  samples, with a message that says to split the text. A speed or scale the caller sets that brings such a length
  within the bounds is followed. A prediction under the shortest length is raised to it, as the runtime does, which
  adds silence and loses nothing. It does not take `max_seconds`, since it fixes the length before it speaks.
- **Qwen3-TTS takes `max_seconds`** and otherwise stops at its file's limit of frames. Drama 3 takes it for each chunk
  of a text ([the record of Drama 3's requests](drama3-requests-sample-with-the-model-cards-settings-and-write-speakers-and-cues-in-the-text.md)).
- **A synthesis reports its seed, its length in samples and why it stopped**: complete, at `max_seconds`, at the
  model's limit, or cancelled. A request without a seed gets one drawn from 0 to 2^53 − 1, the integers a JSON reader
  in JavaScript holds exactly, so that a reported seed repeats the audio on the same device.

The alternatives were turned down:

- Changing Qwen3-TTS's rate after synthesis by resampling or a time stretch. Resampling moves the pitch with the rate,
  and a time stretch adds its own artifacts and is no part of the model; a caller can apply either to the audio.
- Accepting `speed` and ignoring it where a model cannot follow it. The caller cannot tell that its request was not
  followed.
- Clamping seconds, or bounding a predicted length, as the runtime does. The caller gets another length than it asked
  for, or speech that has lost words and reports itself complete.
- Refusing `speed` together with a length. Irodori-TTS-Server combines them by division, and a caller moving from it
  gets the same length here.
- `max_seconds` for Irodori-TTS. A cap would cut a latent made to be longer; `seconds` asks for the length itself.
- A cap kept by the caller, which cancels the request. It cannot tell its stop from the model's, and wastes the frames
  after it.
- A limit of frames in the C++ below the checkpoint's. A long text the model would finish would be cut.

## Consequences

A caller learns from the model information which of these options a model takes and their ranges; the upper bound of
`seconds` or `max_seconds` is the longest a request speaks. A text of a few sentences can pass Irodori-TTS's 30 s, so the
tools speak such a text a sentence at a time
([the record of long texts](on-a-model-whose-request-speaks-less-than-a-minute-speech-tts-and-speech-serve-speak-a-text-a-sentence-at-a-time-and-the-worker-cuts-a-text-refused-as-too-long.md)).
