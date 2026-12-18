// Checks the codec of Irodori-TTS against the official implementation on a dump of
// reference/irodori-tts/dump.py, each stage from the dump's own input.
//
// Encoder: reading the reference WAVE file, bringing its loudness to the dump's (the model's, another target, or kept
// as recorded), encoding it, encoding in windows against at once, and the whole path from the file, the loudness and the
// whole path only for a recording at the codec's rate, which the library and the runtime resample differently; for a dump of
// several references, the latent of each file joined in order, as a voice file of them holds it.
// Decoder: each stage on the dump's latent, decoding in windows of several patterns against at once, bit for bit, and,
// when the device is not the CPU, the same decoding on the CPU: how far below the voice the device's error lies, and
// how loud the quietest parts are on each, where a device that mishandles the decoder shows its error first. The same
// for each distilled decoder the file holds, against reference/irodori-tts-v5/dump_decoders.py's decoder-<name>/ in the
// dump, where it is there.
//
// usage: irodori-codec-check <model.gguf> <dump dir> <reference.wav>... [gpu|cpu|device name]

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>

#include "args.h"
#include "backend.h"
#include "compare.h"
#include "irodori-dumps.h"
#include "irodori-tts/codec.h"
#include "irodori-tts/layout.h"
#include "irodori-tts/loudness.h"
#include "irodori-tts/reference.h"
#include "npy.h"
#include "wav.h"

using namespace irodori;

namespace {

double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

int meta_int(const std::string & dir, const std::string & key) {
    std::ifstream f(std::filesystem::u8path(dir + "/meta.json"));
    const std::string json((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    const size_t at = json.find("\"" + key + "\"");
    if (at == std::string::npos) throw std::runtime_error(key + " is missing from " + dir + "/meta.json");
    return std::stoi(json.substr(json.find(':', at) + 1));
}

/** A [rows, cols] row-major array as [cols, rows]: the dump's [channels, time] in ggml's channel-first order. */
std::vector<float> transpose(const Npy & a) {
    const size_t rows = (size_t) a.shape[0], cols = (size_t) a.shape[1];
    std::vector<float> out(a.f32.size());
    for (size_t r = 0; r < rows; r++)
        for (size_t c = 0; c < cols; c++) out[c * rows + r] = a.f32[r * cols + c];
    return out;
}

double dbfs(double power) { return 10 * std::log10(std::max(power, 1e-20)); }

/** The mean power, in dBFS, of the 20 ms frames of `signal` at `frames`. */
double level(const std::vector<float> & signal, const std::vector<size_t> & frames, size_t width) {
    double sum = 0;
    for (size_t f : frames)
        for (size_t i = f * width; i < (f + 1) * width; i++) sum += (double) signal[i] * signal[i];
    return dbfs(sum / (double) (frames.size() * width));
}

bool check_encoder(Codec & codec, const ReferenceRules & rules, const std::string & dir, const std::string & wav_path) {
    const Npy ref_wav = read_npy(dir + "/ref_wav.npy");
    const Npy ref_normalized = read_npy(dir + "/ref_wav_normalized.npy");
    const Npy ref_latent = read_npy(dir + "/ref_latent.npy");
    bool ok = true;

    const Wav wav = read_wav(wav_path);
    const std::vector<float> read = wav.mono();
    const Diff dr = compare(read, ref_wav.f32);
    print_diff("reading the WAVE file", dr);
    ok = ok && read.size() == ref_wav.f32.size() && dr.max_abs == 0;

    // A recording at another rate reaches the encoder through kaiser_best here and torchaudio's defaults in the
    // runtime, so its loudness and its latent from the file are not the runtime's; the encoder is checked on the
    // dump's own input at any rate.
    const bool at_codec_rate = wav.sample_rate == codec.sample_rate();
    if (at_codec_rate) {
        const std::vector<float> normalized =
            rules.lufs ? normalize_loudness(ref_wav.f32, codec.sample_rate(), *rules.lufs) : bound_peak(ref_wav.f32);
        const Diff dn = compare(normalized, ref_normalized.f32);
        print_diff(rules.lufs ? "loudness normalization to " + std::to_string(*rules.lufs) + " LUFS" : std::string("loudness kept"), dn);
        ok = ok && dn.snr_db > 80;
    }

    auto t0 = std::chrono::steady_clock::now();
    const std::vector<float> windowed = codec.encode(ref_normalized.f32);
    const double windowed_s = seconds_since(t0);
    const Diff de = compare(windowed, ref_latent.f32);
    print_diff("encoder, in windows of 100 frames", de);
    const int64_t frames = (int64_t) ref_latent.shape[0];
    t0 = std::chrono::steady_clock::now();
    const std::vector<float> whole = codec.encode(ref_normalized.f32, (int) frames);
    const double whole_s = seconds_since(t0);
    print_diff("encoder, at once", compare(whole, ref_latent.f32));
    const Diff dw = compare(windowed, whole);
    print_diff("encoder in windows against at once", dw);
    std::printf("encoding %.2f s of audio: %.3f s in windows, %.3f s at once\n",
                (double) ref_normalized.f32.size() / codec.sample_rate(), windowed_s, whole_s);
    // Measured on 2026-10-19: on mf-weather 99 dB on the CPU in F32, 40 dB on an Apple M5's Metal and 39 dB on an
    // RTX 2080's Vulkan, whose matrix products round their activations to half precision; on mf-weather-24k, whose
    // recording at 24 kHz leaves the band above 12 kHz empty, 98, 37 and 38 dB. With the waveform's convolution as a
    // matrix product Vulkan gave 33 dB on mf-weather and a voice of the 24 kHz recording 20 dB from the CPU's. In windows
    // and at once agree to the bit on the CPU and Metal. A frame that a window's edge reaches would differ by far more.
    ok = ok && windowed.size() == ref_latent.f32.size() && de.snr_db > 36 && dw.snr_db > 60;

    if (!at_codec_rate) {
        std::printf("the recording is at %d Hz: its loudness and its latent from the file are not compared\n", wav.sample_rate);
        return ok;
    }
    t0 = std::chrono::steady_clock::now();
    const std::vector<float> from_file = encode_reference(codec, wav_path, rules).latent;
    std::printf("reference file to latent: %.3f s\n", seconds_since(t0));
    const Diff df = compare(from_file, ref_latent.f32);
    print_diff("reference file to latent", df);
    return ok && df.snr_db > 36;
}

/** The latent of several references, each encoded from its file and joined, against the dump's. */
bool check_references(Codec & codec, const ReferenceRules & rules, const std::string & dir, const std::vector<std::string> & paths) {
    std::vector<EncodedReference> references;
    for (const std::string & path : paths) references.push_back(encode_reference(codec, path, rules));
    const std::vector<float> latent = join_references(references, codec, rules, "references");
    const Npy ref_latent = read_npy(dir + "/ref_latent.npy");
    const Diff d = compare(latent, ref_latent.f32);
    print_diff(std::to_string(paths.size()) + " references, each encoded and joined", d);
    // The same bound as one reference's latent from its file.
    return latent.size() == ref_latent.f32.size() && d.snr_db > 36;
}

/** The output of the decoder `decoder` for the whole latent at once. */
std::vector<float> decode_whole(Codec & codec, ggml_backend_t backend, const std::vector<float> & latent, int decoder,
                                std::vector<std::vector<float>> * stages = nullptr) {
    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    Graph g;
    std::vector<ggml_tensor *> outputs;
    ggml_tensor * out = codec.build_decoder(g, latent, stages ? &outputs : nullptr, decoder);
    g.output(out);
    for (ggml_tensor * t : outputs) g.output(t);
    g.compute(backend, allocr);
    if (stages)
        for (ggml_tensor * t : outputs) stages->push_back(Graph::read(t));
    std::vector<float> audio = Graph::read(out);
    ggml_gallocr_free(allocr);
    return audio;
}

/**
 * Checks the decoder `decoder` on the latent the dump in `dir` decodes against the official stages and audio in
 * `official`: the dump itself for the codec's own, its decoder-<name>/ for a distilled one.
 */
bool check_decoder(Codec & codec, ggml_backend_t backend, const std::string & model_path, const std::string & dir, int decoder,
                   const std::string & official_dir) {
    if (decoder > 0) std::printf("decoder %s\n", codec.decoders()[(size_t) decoder].c_str());
    // v5's dumps save what the codec decodes, a continuation's last second of history before the new frames; v4's
    // decode the last step's latent alone.
    std::vector<float> latent;
    if (std::filesystem::exists(std::filesystem::u8path(dir + "/decode_latent.npy"))) {
        latent = read_npy(dir + "/decode_latent.npy").f32;
    } else {
        const Npy xs = read_npy(dir + "/dit_x.npy");
        const size_t n = (size_t) meta_int(dir, "latent_frames") * codec.latent_dim();
        latent.assign(xs.f32.end() - (ptrdiff_t) (xs.shape[1] * xs.shape[2]), xs.f32.end() - (ptrdiff_t) (xs.shape[1] * xs.shape[2]) + (ptrdiff_t) n);
    }
    const Npy official = read_npy(official_dir + "/wav.npy");
    bool ok = true;

    std::vector<std::vector<float>> stages;
    auto t0 = std::chrono::steady_clock::now();
    const std::vector<float> whole = decode_whole(codec, backend, latent, decoder, &stages);
    const double whole_s = seconds_since(t0);
    const char * names[] = {"codec_in", "codec_conv_in", "codec_block0", "codec_block1", "codec_block2", "codec_block3"};
    for (size_t i = 0; i < stages.size(); i++) {
        print_diff(std::string("decoder ") + names[i], compare(stages[i], transpose(read_npy(official_dir + "/" + names[i] + ".npy"))));
    }
    const Diff dw = compare(whole, official.f32);
    print_diff("decoded audio against the official", dw);
    // Measured on an Apple M5: 119 dB on the CPU in F32 and 47 dB on Metal; DeNA's distilled decoders lie as close.
    ok = ok && whole.size() == official.f32.size() && dw.snr_db > 30;

    // The windows of 0.7.1 and windows of other sizes, which a decoder that measures its speed may choose: each must give
    // the samples of decoding at once, bit for bit, so that a seed repeats its samples whatever the clock says.
    const std::vector<std::vector<int>> patterns = {{12, 48}, {12, 24}, {12, 32}, {24, 24}, {12, 24, 48, 32}, {12, 30, 25, 48, 17, 36}, {5, 3, 48, 2, 24}};
    const double audio_s = (double) whole.size() / codec.sample_rate();
    for (const std::vector<int> & p : patterns) {
        std::vector<float> windowed;
        size_t k = 0;
        double first_s = -1;
        std::string name;
        for (int w : p) name += (name.empty() ? "" : ", ") + std::to_string(w);
        t0 = std::chrono::steady_clock::now();
        codec.decode(
            latent, (int64_t) whole.size(),
            [&](const DecodeProgress & progress) {
                // The pattern's first size, then its others in turn.
                k = progress.frames_done == 0 ? 0 : k + 1 < p.size() ? k + 1 : 1;
                return (int) std::min<int64_t>(p[k], progress.frames_left);
            },
            [&](const float * s, size_t count) {
                if (first_s < 0) first_s = seconds_since(t0);
                windowed.insert(windowed.end(), s, s + count);
                return true;
            },
            decoder);
        const bool same = windowed.size() == whole.size() && std::memcmp(windowed.data(), whole.data(), whole.size() * sizeof(float)) == 0;
        std::printf("decoder in windows of %s against at once: %s; %.2f s of audio, the first window in %.3f s, all in %.3f s, at once %.3f s\n",
                    name.c_str(), same ? "the same samples" : "OTHER SAMPLES", audio_s, first_s, seconds_since(t0), whole_s);
        ok = ok && same;
    }

    if (std::string(ggml_backend_name(backend)) != "CPU") {
        ggml_backend_t cpu = init_backend("cpu");
        const ModelFile cpu_model(model_path, cpu, model_layout);
        Codec cpu_codec(cpu_model, cpu);
        const std::vector<float> reference = decode_whole(cpu_codec, cpu, latent, decoder);
        const Diff dc = compare(whole, reference);
        std::printf("%s against the CPU: error %.1f dB below the voice, max |diff| %.2e\n", ggml_backend_name(backend), dc.snr_db,
                    dc.max_abs);
        // The quietest tenth of the 20 ms frames, as the CPU decodes them.
        const size_t width = (size_t) codec.sample_rate() / 50, count = reference.size() / width;
        std::vector<std::pair<double, size_t>> levels;
        for (size_t f = 0; f < count; f++) levels.push_back({level(reference, {f}, width), f});
        std::sort(levels.begin(), levels.end());
        std::vector<size_t> quiet;
        for (size_t i = 0; i < std::max<size_t>(1, count / 10); i++) quiet.push_back(levels[i].second);
        std::vector<float> difference(whole.size());
        for (size_t i = 0; i < whole.size(); i++) difference[i] = whole[i] - reference[i];
        std::printf("quietest tenth of the 20 ms frames: CPU %.1f dBFS, %s %.1f dBFS, official %.1f dBFS, their difference %.1f dBFS\n",
                    level(reference, quiet, width), ggml_backend_name(backend), level(whole, quiet, width),
                    level(official.f32, quiet, width), level(difference, quiet, width));
        ggml_backend_free(cpu);
        // Measured on an Apple M5: Metal's error lies 47 dB below the voice and its quietest frames are as
        // quiet as the CPU's (-76 to -78 dBFS). A decoder that adds a distorted copy of the voice, as audio.cpp
        // v0.8.2's Irodori-TTS does on Metal (14 dB below the voice, quiet parts raised from -76 to -60 dBFS),
        // fails both bounds.
        const double raised = level(whole, quiet, width) - level(reference, quiet, width);
        ok = ok && dc.snr_db > 30 && raised < 6;
    }
    return ok;
}

}  // namespace

int main(int argc, char ** argv) {
    const std::vector<std::string> args = utf8_args(argc, argv);
    std::vector<std::string> references;
    for (size_t i = 3; i < args.size() && std::filesystem::u8path(args[i]).extension() == ".wav"; i++) references.push_back(args[i]);
    if (references.empty()) {
        std::fprintf(stderr, "usage: %s <model.gguf> <dump dir> <reference.wav>... [gpu|cpu|device name]\n", args[0].c_str());
        return 2;
    }
    try {
        const size_t device_at = 3 + references.size();
        ggml_backend_t backend = init_backend(args.size() > device_at ? args[device_at] : "");
        std::printf("backend: %s\n", ggml_backend_name(backend));
        bool ok;
        {
            const ModelFile model(args[1], backend, model_layout);
            Codec codec(model, backend);
            // The dump's loudness: the model's where its meta.json says none, a target, or null for kept.
            ReferenceRules rules(model);
            const IrodoriDump dump(std::filesystem::u8path(args[2]));
            if (dump.has_loudness()) rules.lufs = dump.loudness();
            ok = references.size() == 1 ? check_encoder(codec, rules, args[2], references[0]) : check_references(codec, rules, args[2], references);
            ok = check_decoder(codec, backend, args[1], args[2], 0, args[2]) && ok;
            for (int i = 1; i < (int) codec.decoders().size(); i++) {
                const std::string official = args[2] + "/decoder-" + codec.decoders()[(size_t) i];
                if (!std::filesystem::exists(std::filesystem::u8path(official + "/wav.npy"))) {
                    std::printf("decoder %s: skipped, the dump has no %s\n", codec.decoders()[(size_t) i].c_str(), official.c_str());
                    continue;
                }
                ok = check_decoder(codec, backend, args[1], args[2], i, official) && ok;
            }
        }
        ggml_backend_free(backend);
        return ok ? 0 : 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
