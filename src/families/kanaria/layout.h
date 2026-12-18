#pragma once

#include "model-file.h"

namespace kanaria {

/**
 * The frontend's three convolutions of 3 by 3 and each one's strides along the mel axis and the time axis. The first
 * pads the mel axis by 1 on either side; none pads the time axis.
 */
constexpr int kConvWidth = 3;
constexpr int kConvStrides[3][2] = {{1, 1}, {2, 2}, {2, 1}};

/** The frames the frontend's convolutions leave of `frames` feature frames, 0 where they leave none. */
constexpr int64_t frontend_frames(int64_t frames) {
    for (const auto & strides : kConvStrides) {
        if (frames < kConvWidth) return 0;
        frames = (frames - kConvWidth) / strides[1] + 1;
    }
    return frames;
}

/**
 * Layout 2 of a Kanaria model file, which reference/kanaria/convert.py writes from the ONNX models: the Kaldi
 * filterbank's window and mel filters, the silence around an utterance, the encoder's frontend, stacks, output
 * downsampling, ModernBERT branch and projection, the stateless decoder and the joiner, the vocabulary, every key of
 * kanaria.* and speech.* that the family reads, and the tensors the keys call for.
 */
extern const Layout layout;

}  // namespace kanaria
