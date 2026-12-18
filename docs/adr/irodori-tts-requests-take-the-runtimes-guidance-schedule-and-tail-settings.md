# Irodori-TTS requests take the runtime's guidance, schedule and tail settings

## Context

The official runtime's request (`SamplingRequest` at 89f9d8f) takes many fields. Those that need no other weights change
only the sampler and the cut at the tail: RF's guidance, Sway Sampling, the truncation of the noise, the temporal score
rescaling, the scaling of the speaker's keys and values, and the cut's window and thresholds. The runtime drops every RF
setting for a MeanFlow checkpoint, some without a word, and ignores a setting that another one leaves without effect.
The other fields return several takes of one batch, decide how the runtime computes without changing the audio, repeat
another field, are bounds of the model, read Python's pickle, or need weights or references of another kind.

## Decision

- **The fields that need no other weights are request options under the runtime's names**, but for two:
  `t_schedule_mode` and `sway_coeff` are one option, since Sway Sampling at 0 is the linear schedule bit for bit, and
  `trim_tail`, true by default, is `keep_tail`, false by default, since a boolean flag on the command line is true alone.
- **An RF file alone declares the guidance, the schedule and the speaker's scaling**, so a request that sets one on a
  MeanFlow file is `unsupported`. Defaults come from the file where the checkpoint has its own.
- **The ranges stop at what a float32 holds**, since the family computes with these numbers as float32, so that a value
  that would turn into infinity or 0 is `out_of_range`.
- **What the runtime would ignore or cannot run is refused before any work**, naming the option: a setting another
  setting leaves without effect, one of the rescaling's two settings alone, an empty guidance range, a joint guidance
  with scales that differ, and a schedule that stops. A caller that asks for something gets it or an error.
- **The other fields are not offered.** A caller wanting several takes makes several requests with seeds of its own.
- **A request that sets none of these options runs the runtime's default path** on every device, with the graph and the
  order of float32 operations of a request without them, so that measurements of the default path hold.

The alternatives were turned down:

- Accepting RF's options on a MeanFlow file, or a setting without effect, and ignoring them, as the runtime does. The
  caller gets audio other than it asked for and no sign of it.
- `t_schedule_mode` as an option beside `sway_coeff`. Linear and Sway at 0 are the same schedule, and the mode without a
  coefficient would be one more combination to refuse.
- `trim_tail`, true by default. The command line could not turn it off.
- A check of each float32 option when the request runs. The declared range would stay wider than what the model takes.
- `num_candidates` as several streams of one request. Every entry point gives one stream of audio a request.

## Consequences

The default thresholds of the cut never cut v4.1's latent, whose silence has a standard deviation near 0.7, so the cut
acts only with thresholds a request raises.
