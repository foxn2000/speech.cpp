# No synthesis passes audio that is not finite

## Context

Each value of a request is checked against its range, and ranges such as Irodori-TTS's stop at what a float32 holds.
Values within their ranges can still be more than a model computes: v4.1-Small multiplies the difference of two
branches by `cfg_scale_text`, and at 1e38 on Metal, or at 3.4e38 on the CPU too, the velocity overflows, and unchecked
the request passes 24,000 samples of infinities and NaN, which a player clips to full scale, and returns SPEECH_OK.
Qwen3-TTS divides logits by its temperature and can overflow the same way. A range per option cannot rule this out,
since it comes of the values together and of the model's activations.

## Decision

- **The audio of every synthesis passes one check in the C API on its way to the caller**, which refuses a sample that
  is not finite before the callback sees it, so that no family, a family added later included, returns such audio as
  speech.
- **The request fails with SPEECH_ERROR_OUT_OF_RANGE, naming no option.** The model takes each value but not the values
  together, which is the category's meaning; no option is named, since the check sees samples and not which value
  caused them. The message says that the request's scales or settings are too large.
- **The request is spent or kept by the rule of every failure**: spent once it has passed progress or audio to the
  caller, so that the caller makes a new one with smaller values. Audio passed before the failure was finite.
- **A conversation's frames pass the same check and fail with SPEECH_ERROR_DEVICE**, since no option's value reaches a
  dialogue model's audio unbounded: Haru's `guidance_scale` stays within the range its file gives, and `temperature`
  only draws its text tokens. Audio that is not finite there comes of the device's arithmetic, and the message says to
  run the model on another device.

The alternatives were turned down:

- A check in each family, such as of Irodori-TTS's latent before the codec. Each family would need its own, and a family
  added later would have none.
- Bounds on each scale small enough that no product overflows. They would depend on the model's activations, which no
  file gives, and would refuse values the official runtime runs.

## Consequences

The worker, the server and the command line pass the failure on as any error, with no option.
