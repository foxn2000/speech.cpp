#include "recognizer.h"

#include <algorithm>
#include <cctype>
#include <stdexcept>

#include "backend.h"
#include "error.h"
#include "language.h"
#include "layout.h"
#include "log.h"

namespace fastconformer {

Recognizer::Transducer::Transducer(const ModelFile & m, const std::vector<std::string> & names) : prediction(m), joint(m), names(names) {
    for (const std::string & name : names) decoders.push_back(make_decoder(m, prediction, joint, name));
}

const Decoder & Recognizer::Transducer::decoder(const std::string & name) const {
    for (size_t i = 0; i < names.size(); i++) {
        if (names[i] == name) return *decoders[i];
    }
    throw std::logic_error("a FastConformer model has no decoding named " + name);
}

Recognizer::OnCpu::OnCpu(const ModelFile & device, int threads, const std::vector<std::string> & names)
    : backend(start_device(find_device("cpu"), threads), ggml_backend_free),
      model(device, backend.get(), decoding_tensor),
      transducer(model, names) {
    pool = CpuThreadpool(backend.get(), threads, "the decoding");
}

Recognizer::Recognizer(const std::string & path, ggml_backend_t backend, int threads)
    : backend_(backend),
      on_cpu_(ggml_backend_dev_type(ggml_backend_get_device(backend)) == GGML_BACKEND_DEVICE_TYPE_CPU),
      threads_(threads),
      model_(path, backend, layout),
      frontend_(model_, "fastconformer.", model_.str("fastconformer.frontend.normalize") == "per_feature"),
      edge_(model_.u32("fastconformer.audio.edge_silence_samples")),
      encoder_(model_, backend),
      decoding_names_(fastconformer::decodings(model_)),
      detokenizer_(model_),
      separators_(model_.str_array("fastconformer.segment.separators")),
      breaks_(model_.str_array("fastconformer.segment.breaks")),
      tags_(model_.i32_array("fastconformer.tokenizer.language_tags")),
      allocr_(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend))) {
    if (!allocr_) throw Error(Fault::OutOfMemory, "cannot create a graph allocator");
    if (fastconformer::transducer(model_)) {
        device_ = std::make_unique<Transducer>(model_, decoding_names_);
    } else {
        ctc_ = std::make_unique<CtcHead>(model_);
        ctc_greedy_ = std::make_unique<CtcGreedyDecoder>(model_);
    }
    if (WordsModel::offers(model_)) words_ = std::make_unique<WordsModel>(model_);
}

Recognizer::~Recognizer() {
    ggml_gallocr_free(allocr_);
}

const PredictionNetwork & Recognizer::prediction() const {
    if (!device_) throw std::logic_error("a CTC model has no prediction network");
    return device_->prediction;
}

const Joint & Recognizer::joint() const {
    if (!device_) throw std::logic_error("a CTC model has no joint");
    return device_->joint;
}

const CtcHead & Recognizer::ctc() const {
    if (!ctc_) throw std::logic_error("a transducer has no CTC head");
    return *ctc_;
}

const Decoder & Recognizer::decoder(const std::string & name) const {
    if (device_) return device_->decoder(name);
    if (name != decoding_names_.front()) throw std::logic_error("a CTC model has no decoding named " + name);
    return *ctc_greedy_;
}

ggml_tensor * Recognizer::project(ggml_context * ctx, ggml_tensor * encoded) const {
    return device_ ? device_->joint.project_encoder(ctx, encoded) : ctc_->build(ctx, encoded);
}

std::vector<float> Recognizer::encode(const std::vector<float> & features, int64_t frames, const std::vector<float> & voiceprint,
                                      const HaasWindow * window) {
    Graph g;
    ggml_tensor * out = project(g.ctx(), encoder_.build(g, features, frames, nullptr, voiceprint, window));
    g.output(out);
    g.compute(backend_, allocr_);
    return Graph::read(out);
}

std::vector<float> Recognizer::encode_windows(const std::vector<float> & samples, HaasWindow window, const std::vector<float> & voiceprint,
                                              const DecodingProgress & progress) {
    if (window.chunk <= 0 || window.left < 0 || window.right < 0) throw std::logic_error("invalid Haas streaming window");
    const size_t hop = (size_t) frontend_.hop_length();
    const size_t frame = hop * encoder_.subsampling_factor();
    const size_t width = (size_t) joint().hidden();
    const size_t left = frame * window.left, step = frame * window.chunk, ahead = frame * window.right;
    std::vector<float> out;
    out.reserve((samples.size() / frame + 1) * width);
    for (size_t decoded = 0; decoded < samples.size(); decoded += step) {
        if (progress && !progress((double) decoded / samples.size())) return {};
        const size_t start = decoded > left ? decoded - left : 0;
        const size_t end = std::min(samples.size(), decoded + step + ahead);
        // Mel normalization includes both contexts and changes for every window, even on overlapping samples.
        const std::vector<float> audio(samples.begin() + start, samples.begin() + end);
        window.offset = (int) ((decoded - start) / frame);
        const auto rows = encode(frontend_.features(audio), frontend_.frames(audio.size()), voiceprint, &window);
        const size_t first = (size_t) window.offset * width;
        // The last step flushes its lookahead too. A tail shorter than one mel hop may add no encoder frame.
        const bool last = end == samples.size();
        const size_t stop = last ? rows.size() : std::min(rows.size(), first + window.chunk * width);
        if (first < stop) out.insert(out.end(), rows.begin() + first, rows.begin() + stop);
        if (last) break;
    }
    return out;
}

std::vector<float> Recognizer::encode(const std::vector<float> & features, int64_t frames, const Streaming & streaming) {
    if (!caches_) caches_ = encoder_.caches();
    caches_->reset();
    std::vector<float> out, rows;
    for (const ChunkInput & chunk : encoder_.chunks(frames, streaming.chunk_frames)) {
        Graph g;
        ggml_tensor * encoded = encoder_.build_chunk(g, features, chunk, *caches_);
        ggml_tensor * projected = project(g.ctx(), encoder_.prompt(g.ctx(), encoded, streaming.prompt));
        g.output(projected);
        g.compute(backend_, allocr_);
        Graph::read(projected, rows);
        out.insert(out.end(), rows.begin(), rows.end());
    }
    return out;
}

std::vector<float> with_edge_silence(const std::vector<float> & samples, size_t edge) {
    if (samples.empty() || edge == 0) return samples;
    std::vector<float> out(edge + samples.size() + edge, 0.0f);
    std::copy(samples.begin(), samples.end(), out.begin() + (ptrdiff_t) edge);
    return out;
}

std::vector<float> Recognizer::heard(const std::vector<float> & samples) const {
    if (!streaming()) return with_edge_silence(samples, edge_);
    const size_t frame = (size_t) frontend_.hop_length() * (size_t) encoder_.subsampling_factor();
    std::vector<float> out = samples;
    out.resize((samples.size() + frame - 1) / frame * frame, 0.0f);
    return out;
}

std::vector<float> Recognizer::features(const std::vector<float> & samples, int64_t & frames) const {
    const std::vector<float> heard = this->heard(samples);
    std::vector<float> out = frontend_.features(heard);
    frames = frontend_.frames(heard.size());
    if (streaming()) {
        out.resize(out.size() + (size_t) frontend_.mels(), 0.0f);
        frames++;
    }
    return out;
}

Streaming Recognizer::default_streaming() const {
    return {(int) model_.u32("fastconformer.streaming.default_chunk_frames"), prompt("auto")};
}

int Recognizer::frame_ms() const {
    return frontend_.hop_length() * encoder_.subsampling_factor() * 1000 / frontend_.sample_rate();
}

int Recognizer::prompt(const std::string & language) const {
    const std::vector<std::string> locales = model_.str_array("fastconformer.prompt.locales");
    const std::vector<int32_t> ids = model_.i32_array("fastconformer.prompt.ids");
    std::string tag = language;
    if (language_is_auto(language)) {
        tag = model_.str("fastconformer.prompt.default");
        if (tag == "auto") return (int) model_.u32("fastconformer.prompt.auto_id");
    }
    const auto same = [](const std::string & a, const std::string & b) {
        return a.size() == b.size() &&
               std::equal(a.begin(), a.end(), b.begin(), [](char x, char y) { return std::tolower((unsigned char) x) == std::tolower((unsigned char) y); });
    };
    // The tag's language and region subtags, as a locale writes them: the region is the subtag of two letters or three
    // digits after the language and any script (four letters), before a singleton opens an extension (en-Latn-GB and
    // en-GB-u-ca-gregory are en-GB).
    std::vector<std::string> subtags;
    for (size_t at = 0; at <= tag.size();) {
        const size_t dash = std::min(tag.find('-', at), tag.size());
        subtags.push_back(tag.substr(at, dash - at));
        at = dash + 1;
    }
    std::string region;
    for (size_t k = 1; k < subtags.size() && subtags[k].size() > 1; k++) {
        if (subtags[k].size() == 2 || (subtags[k].size() == 3 && std::isdigit((unsigned char) subtags[k][0]))) {
            region = subtags[k];
            break;
        }
    }
    for (size_t i = 0; i < locales.size() && !region.empty(); i++) {
        if (same(subtags[0] + "-" + region, locales[i])) return ids[i];
    }
    for (size_t i = 0; i < locales.size(); i++) {
        if (bcp47_matches(tag, locales[i].substr(0, locales[i].find('-')))) return ids[i];
    }
    throw Error(Fault::OutOfRange, model_.path() + " has no prompt for the language " + language + "; give one of its languages or auto",
                "language");
}

std::string Recognizer::text(const Decoding & decoding) const {
    std::string text = detokenizer_.text(decoding.ids);
    if (tags_.empty()) return text;
    // strip_lang_tags: re.sub(r"\s*<[a-z]{2}-[A-Z]{2}>", "", text).strip(), whose whitespace is the spaces a text of
    // these pieces holds.
    const auto space = [](char c) { return c == ' ' || (c >= '\t' && c <= '\r'); };
    const auto tag_at = [&](size_t i) {
        return i + 7 <= text.size() && text[i] == '<' && std::islower((unsigned char) text[i + 1]) && std::islower((unsigned char) text[i + 2]) &&
               text[i + 3] == '-' && std::isupper((unsigned char) text[i + 4]) && std::isupper((unsigned char) text[i + 5]) && text[i + 6] == '>' &&
               (unsigned char) text[i + 1] < 0x80 && (unsigned char) text[i + 2] < 0x80 && (unsigned char) text[i + 4] < 0x80 &&
               (unsigned char) text[i + 5] < 0x80;
    };
    std::string out;
    for (size_t i = 0; i < text.size();) {
        if (tag_at(i)) {
            while (!out.empty() && space(out.back())) out.pop_back();
            i += 7;
            continue;
        }
        out += text[i++];
    }
    const size_t first = out.find_first_not_of(" \t\n\v\f\r"), last = out.find_last_not_of(" \t\n\v\f\r");
    return first == std::string::npos ? std::string() : out.substr(first, last - first + 1);
}

Decoding Recognizer::without_tags(const Decoding & decoding) const {
    if (tags_.empty()) return decoding;
    Decoding out;
    out.graphs = decoding.graphs;
    out.ctc = decoding.ctc;
    for (size_t i = 0; i < decoding.ids.size(); i++) {
        if (std::find(tags_.begin(), tags_.end(), decoding.ids[i]) != tags_.end()) continue;
        out.ids.push_back(decoding.ids[i]);
        out.frames.push_back(decoding.frames[i]);
        if (!decoding.durations.empty()) out.durations.push_back(decoding.durations[i]);
    }
    return out;
}

std::vector<std::string> Recognizer::token_texts(const Decoding & decoding) const {
    const std::vector<std::string> texts = detokenizer_.token_texts(decoding.ids);
    if (tags_.empty()) return texts;
    const char * const whitespace = " \t\n\v\f\r";
    std::vector<std::string> out;
    for (size_t i = 0; i < texts.size(); i++) {
        if (std::find(tags_.begin(), tags_.end(), decoding.ids[i]) == tags_.end()) {
            out.push_back(texts[i]);
            continue;
        }
        // The whitespace before the tag, which may end the tokens before it.
        for (size_t k = out.size(); k-- > 0;) {
            out[k].erase(out[k].find_last_not_of(whitespace) + 1);
            if (!out[k].empty()) break;
        }
    }
    for (std::string & t : out) {
        const size_t first = t.find_first_not_of(whitespace);
        t.erase(0, first == std::string::npos ? t.size() : first);
        if (!t.empty()) break;
    }
    for (size_t k = out.size(); k-- > 0;) {
        out[k].erase(out[k].find_last_not_of(whitespace) + 1);
        if (!out[k].empty()) break;
    }
    return out;
}

std::vector<std::string> Recognizer::languages(const Decoding & decoding) const {
    for (size_t i = decoding.ids.size(); i-- > 0;) {
        if (std::find(tags_.begin(), tags_.end(), decoding.ids[i]) == tags_.end()) continue;
        // A tag piece is "<ll-RR>", whose language is ll.
        const std::string piece = detokenizer_.decoded_alone(decoding.ids[i]);
        const std::string language = piece.substr(1, 2);
        for (const std::string & known : model_.str_array("general.languages")) {
            if (known == language) return {language};
        }
        log_message(LogLevel::Warn, model_.path() + ": the model wrote the language tag " + piece + ", whose language is not one of the model's");
        return {};
    }
    return {};
}

Transcript Recognizer::recognize(const std::vector<float> & samples, const std::string & name, DecodeOn on) {
    int64_t frames = 0;
    const std::vector<float> features = this->features(samples, frames);
    Transcript t;
    t.decoding = decoding(streaming() ? encode(features, frames, default_streaming()) : encode(features, frames), name, on);
    t.text = text(t.decoding);
    return t;
}

Recognizer::OnCpu & Recognizer::cpu() {
    if (!cpu_) cpu_ = std::make_unique<OnCpu>(model_, threads_, decoding_names_);
    return *cpu_;
}

Decoding Recognizer::decoding(const std::vector<float> & projected, const std::string & name, DecodeOn on,
                              const DecodingProgress & progress, int mode) {
    if (on == DecodeOn::Device || on_cpu_ || !device_) return decoder(name).decode(projected, backend_, progress, mode);
    OnCpu & copy = cpu();
    return copy.transducer.decoder(name).decode(projected, copy.backend.get(), progress, mode);
}

Decoding Recognizer::decoding(const std::vector<float> & projected, const std::string & name, DecodeOn on,
                              const DecodingProgress & progress, const Boost & boost, int mode) {
    if (on == DecodeOn::Device || on_cpu_ || !device_) return decoder(name).decode(projected, backend_, progress, mode, &boost);
    OnCpu & copy = cpu();
    return copy.transducer.decoder(name).decode(projected, copy.backend.get(), progress, mode, &boost);
}

std::vector<Segment> Recognizer::segments(const Decoding & decoding) const {
    const Decoding tokens = without_tags(decoding);
    return fastconformer::segments(token_texts(decoding), detokenizer_.word_starts(tokens.ids), token_spans(tokens, detokenizer_), separators_,
                                   breaks_);
}

double Recognizer::seconds(int64_t frame) const {
    const double window_stride = (double) frontend_.hop_length() / (double) frontend_.sample_rate();
    return (double) frame * window_stride * (double) encoder_.subsampling_factor();
}

double Recognizer::audio_seconds(int64_t frame, size_t samples) const {
    const double rate = (double) frontend_.sample_rate();
    return std::clamp(seconds(frame) - (double) edge_ / rate, 0.0, (double) samples / rate);
}

}  // namespace fastconformer
