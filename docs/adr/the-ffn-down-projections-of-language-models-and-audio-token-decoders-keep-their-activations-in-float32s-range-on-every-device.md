# The FFN down projections of language models and audio-token decoders keep their activations in float32's range on every device

## Context

Metal's matrix kernel for many rows, `kernel_mul_mm`, stages the activations of every matrix type but BF16 in half
precision; Vulkan's matrix shaders do the same on every GPU with fp16 outside its q8_1 kernels, which a GPU with
NVIDIA's cooperative matrix 2 does not take; and the CPU converts the activations of an F16 matrix to F16. A value past
65504 becomes inf there, and the logits are no longer finite. ggml keeps a product's activations in their range only
where `ggml_prec_set_src(t, GGML_PREC_F32, 1)` asks for it, which the ggml fork honors on every backend.

The inputs of an FFN's down projection take values that no normalization bounds, and in a transformer pretrained as a
language model, or one that predicts audio tokens one at a time, they reach that range at some tokens. Over the
families' own requests on the CPU (2026-11-29), the largest reached 188,823 in Qwen3-TTS 0.6B's code predictor, 86,682
in Drama-3-Japanese's experts (StudioYebisu's fine-tune of fishaudio/drama-3), 19,103 in Drama-3's experts and 14,904
in Qwen3-ASR 1.7B's decoder, while the audio encoders, codecs, DiTs and flow heads of every family stayed below 240 and
every other product below 1,000, but for RE-USE's Mamba projections at 7.07e4. Drama-3-Japanese's prompts gave logits
that were not finite on Metal exactly where an input passed 65504, while the official weights of the same model stay at
19,103: a fine-tune of a model that passes today can pass that range tomorrow.

## Decision

- **The FFN down projections of every transformer pretrained as a language model, or that predicts audio tokens one at
  a time, ask for their activations in float32's range**, dense and mixture-of-experts alike. The rule goes by what a
  transformer is, not by what its weights measure, and a new family's port follows it.
- **The audio encoders, codecs, DiTs and flow heads do not ask**, nor does any other product of the language models,
  whose inputs a normalization or an attention bounds.
- **Any other product whose inputs reach that range asks too**, as RE-USE's Mamba projections do.

The alternatives were turned down:

- Asking only on the products a failure showed. Every other language model's down projections would stay one fine-tune
  away from the same failure.
- Asking on every product of every graph. No other product reaches a hundredth of the range, and each request costs
  Metal two small kernels before the product and Vulkan its cooperative matrices outside q8_1.
- Choosing the products by measuring each model's weights. A fine-tune of measured weights passes the range unmeasured.
- Scaling a family's activations down before a product and back after it, in speech.cpp. The defect stays for every
  product the scale does not cover, and the CPU's result changes with it.
- Turning fp16 off on Vulkan with environment variables (`GGML_VK_DISABLE_F16` and the cooperative matrix variables),
  as Drama-3-Japanese's distributor advises. It changes the environment of the host's process and every product of every
  model.

## Consequences

On Metal the products that ask keep their results bit for bit while their activations stay within 32768, which covers
every official model: the audio of Drama-3 Q4_K, Qwen3-TTS 0.6B Q8_0 and Irodori-TTS v4.1 stayed the same (Apple M5,
2026-11-29). On Vulkan, where no q8_1 kernel takes their matrix, which on a GPU with NVIDIA's cooperative matrix 2 is
every quantized type, they move to the scalar shaders and long prompts slow: on an RTX 2080 in speech-bench
(2026-11-30), Qwen3-ASR's RTFx in Q8_0 fell from 49 to 40 with the 0.6B model and from 25 to 21 with the 1.7B, and
Qwen3-TTS 1.7B's first audio of a long sentence came after 0.10 to 0.11 s against 0.05 s. On the CPU an F16 model's down
projections are computed in float, which changes their results by rounding.
