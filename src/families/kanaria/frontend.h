#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "fft.h"
#include "model-file.h"

namespace kanaria {

/**
 * The Kaldi filterbank of the model card's example, kaldi-native-fbank's OnlineFbank with the file's settings and
 * snip_edges false: a frame of frame_samples every hop_samples, the first centered on the hop's middle and both edges
 * of the audio reflected, its DC offset removed, pre-emphasized, windowed by fe.window and padded to n_fft, its power
 * spectrum through fe.filterbank, and the log of each filter's energy floored at kanaria.frontend.energy_floor.
 * kaldi-native-fbank computes in float32 with an FFT of its own; this computes the frame in float32 and its transform
 * in double precision.
 */
class Frontend {
public:
    explicit Frontend(const ModelFile & m);

    /**
     * `samples` as the encoder hears them, as Parapper's offline transcription prepares an utterance for Kanaria:
     * edge_samples() of silence on either side, the first and last kanaria.frontend.edge_fade_samples of `samples`
     * faded linearly in and out in float32, and nothing added to no audio. Parakeet runs the model so; the model
     * card's example of v1.0 leaves it out.
     */
    std::vector<float> with_edges(const std::vector<float> & samples) const;

    /** The silence with_edges() adds on each side: kanaria.frontend.edge_silence_samples. */
    size_t edge_samples() const { return edge_; }

    /** The frames of `samples` samples: their number over the hop, rounded to the nearest. */
    int64_t frames(size_t samples) const;

    /** The features of `samples`, mono at sample_rate(), [frames(samples.size()), mels] row-major. */
    std::vector<float> features(const std::vector<float> & samples) const;

    int sample_rate() const { return sample_rate_; }
    int mels() const { return mels_; }
    int hop() const { return hop_; }

private:
    int sample_rate_, frame_, hop_, n_fft_, mels_;
    size_t edge_, fade_;
    float preemphasis_, floor_;
    std::vector<float> window_, filterbank_;
    /** The first and past the last bin of each filter's nonzero weights. */
    std::vector<std::pair<int64_t, int64_t>> spans_;
    RealFft fft_;
};

}  // namespace kanaria
