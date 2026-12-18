#pragma once

#include "model-file.h"

namespace fastconformer {

/**
 * Layout 7 of a FastConformer model file, which reference/fastconformer/convert.py writes: the frontend's window and
 * filterbank, the silence heard around the audio, the subsampling, the conformer layers, the prediction network and
 * the joint of a NeMo checkpoint with the settings of the decoding transcribe() runs, for RNN-T also the limit of
 * greedy decoding, and the SentencePiece pieces, every key of fastconformer.* and speech.* that the family reads, and
 * the tensors the keys call for. A file of an earlier layout is brought up to layout 7 as it is read.
 */
extern const Layout layout;

}  // namespace fastconformer
