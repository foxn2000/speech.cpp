#include "frontend.h"

#include <algorithm>
#include <cmath>
#include <complex>

#include "error.h"

namespace kanaria {

namespace {

std::vector<float> read_tensor(const ModelFile & m, const std::string & name) {
    ggml_tensor * t = m.tensor(name);
    std::vector<float> f(ggml_nelements(t));
    ggml_backend_tensor_get(t, f.data(), 0, ggml_nbytes(t));
    return f;
}

}  // namespace

Frontend::Frontend(const ModelFile & m)
    : sample_rate_((int) m.u32("speech.sample_rate")),
      frame_((int) m.u32("kanaria.frontend.frame_samples")),
      hop_((int) m.u32("kanaria.frontend.hop_samples")),
      n_fft_((int) m.u32("kanaria.frontend.n_fft")),
      mels_((int) m.u32("kanaria.frontend.n_mels")),
      edge_(m.u32("kanaria.frontend.edge_silence_samples")),
      fade_(m.u32("kanaria.frontend.edge_fade_samples")),
      preemphasis_(m.f32("kanaria.frontend.preemphasis")),
      floor_(m.f32("kanaria.frontend.energy_floor")),
      window_(read_tensor(m, "fe.window")),
      filterbank_(read_tensor(m, "fe.filterbank")),
      fft_(n_fft_) {
    const int64_t bins = n_fft_ / 2 + 1;
    for (int b = 0; b < mels_; b++) {
        const float * w = &filterbank_[(size_t) b * (size_t) bins];
        int64_t first = 0, last = bins;
        while (first < bins && w[first] == 0) first++;
        while (last > first && w[last - 1] == 0) last--;
        spans_.push_back({first, last});
    }
}

std::vector<float> Frontend::with_edges(const std::vector<float> & samples) const {
    if (samples.empty()) return {};
    std::vector<float> out(edge_ + samples.size() + edge_, 0.0f);
    float * audio = out.data() + edge_;
    std::copy(samples.begin(), samples.end(), audio);
    // apply_fade_in() and apply_fade_out() of crates/parapper-stt-engine/src/transcription/preprocess.rs, one after
    // the other on audio shorter than both fades.
    const size_t n = samples.size(), fade = std::min(fade_, n);
    for (size_t i = 0; i < fade; i++) audio[i] *= (float) i / (float) fade;
    for (size_t i = 0; i < fade; i++) audio[n - fade + i] *= (float) (fade - i) / (float) fade;
    return out;
}

int64_t Frontend::frames(size_t samples) const {
    return ((int64_t) samples + hop_ / 2) / hop_;
}

std::vector<float> Frontend::features(const std::vector<float> & samples) const {
    const int64_t n = (int64_t) samples.size(), count = frames(samples.size()), bins = n_fft_ / 2 + 1;
    if (n == 0) return {};
    std::vector<float> out((size_t) (count * mels_)), frame((size_t) frame_), power((size_t) bins);
    std::vector<double> padded((size_t) n_fft_, 0.0);
    std::vector<std::complex<double>> spectrum((size_t) bins);
    for (int64_t f = 0; f < count; f++) {
        // FirstSampleOfFrame() without snip_edges: the frame centered on the middle of its hop, the samples before
        // the audio and after it reflected into it (ExtractWindow()).
        const int64_t start = f * hop_ + hop_ / 2 - frame_ / 2;
        for (int s = 0; s < frame_; s++) {
            int64_t at = start + s;
            while (at < 0 || at >= n) at = at < 0 ? -at - 1 : 2 * n - 1 - at;
            frame[(size_t) s] = samples[(size_t) at];
        }
        // ProcessWindow(): the mean removed, pre-emphasis from the last sample back, the first by itself, and the window.
        float sum = 0;
        for (float v : frame) sum += v;
        const float mean = sum / (float) frame_;
        for (float & v : frame) v -= mean;
        for (int s = frame_ - 1; s > 0; s--) frame[(size_t) s] -= preemphasis_ * frame[(size_t) (s - 1)];
        frame[0] -= preemphasis_ * frame[0];
        for (int s = 0; s < frame_; s++) padded[(size_t) s] = (double) (frame[(size_t) s] * window_[(size_t) s]);
        fft_.transform(padded.data(), spectrum.data());
        for (int64_t k = 0; k < bins; k++) power[(size_t) k] = (float) std::norm(spectrum[(size_t) k]);
        for (int b = 0; b < mels_; b++) {
            const float * weights = &filterbank_[(size_t) b * (size_t) bins];
            // MelBanks::Compute() sums each filter's products from its first nonzero weight to its last.
            float energy = 0;
            for (int64_t k = spans_[(size_t) b].first; k < spans_[(size_t) b].second; k++) energy += weights[k] * power[(size_t) k];
            out[(size_t) (f * mels_ + b)] = std::log(std::max(energy, floor_));
        }
    }
    return out;
}

}  // namespace kanaria
