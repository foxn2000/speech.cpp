#include "recognizer.h"

#include <algorithm>
#include <optional>

#include "backend.h"
#include "error.h"
#include "layout.h"
#include "sentence-segments.h"
#include "utf8.h"

namespace kanaria {

namespace {

const std::string kSpaceSymbol = "\xe2\x96\x81";

std::string replace_all(std::string s, const std::string & from, const std::string & to) {
    for (size_t at = s.find(from); at != std::string::npos; at = s.find(from, at + to.size())) s.replace(at, from.size(), to);
    return s;
}

/** Whether Python's str.isspace() takes the code point. */
bool whitespace(uint32_t c) {
    return (c >= 0x09 && c <= 0x0D) || (c >= 0x1C && c <= 0x20) || c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) ||
           c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}

}  // namespace

Recognizer::OnCpu::OnCpu(const ModelFile & device, int threads)
    : backend(start_device(find_device("cpu"), threads), ggml_backend_free),
      model(device, backend.get(), [](const std::string & name) { return name.rfind("dec.", 0) == 0 || name.rfind("joint.", 0) == 0; }),
      transducer(model),
      decoder(transducer, backend.get()) {
    pool = CpuThreadpool(backend.get(), threads, "the decoding");
}

Recognizer::Recognizer(const std::string & path, ggml_backend_t backend, int threads, std::optional<Attention> attention)
    : backend_(backend),
      on_cpu_(ggml_backend_dev_type(ggml_backend_get_device(backend)) == GGML_BACKEND_DEVICE_TYPE_CPU),
      threads_(threads),
      model_(path, backend, layout),
      frontend_(model_),
      encoder_(model_, backend, attention),
      transducer_(model_),
      decoder_(std::make_unique<Decoder>(transducer_, backend)),
      splitter_(model_, "kanaria."),
      pieces_(model_.str_array("kanaria.tokenizer.tokens")),
      frame_ms_((int) model_.u32("kanaria.decoder.frame_ms")),
      allocr_(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend))) {
    if (!allocr_) throw Error(Fault::OutOfMemory, "cannot create a graph allocator");
}

Recognizer::~Recognizer() {
    ggml_gallocr_free(allocr_);
}

std::vector<float> Recognizer::encode(const std::vector<float> & samples) {
    const std::vector<float> heard = frontend_.with_edges(samples);
    const std::vector<float> features = frontend_.features(heard);
    const int64_t frames = frontend_.frames(heard.size());
    Graph g;
    ggml_tensor * out = encoder_.build(g, features, frames);
    g.output(out);
    g.compute(backend_, allocr_);
    return Graph::read(out);
}

Decoding Recognizer::decode(const std::vector<float> & encoded, DecodingKind kind, DecodeOn on, const DecodingProgress & progress) {
    Decoder * d = decoder_.get();
    if (on == DecodeOn::Cpu && !on_cpu_) {
        if (!cpu_) cpu_ = std::make_unique<OnCpu>(model_, threads_);
        d = &cpu_->decoder;
    }
    return kind == DecodingKind::Beam ? d->beam(encoded, progress) : d->greedy(encoded, progress);
}

Transcript Recognizer::recognize(const std::vector<float> & samples, DecodingKind kind) {
    Transcript t;
    t.decoding = decode(encode(samples), kind);
    t.text = text(t.decoding.ids);
    return t;
}

Recognition Recognizer::transcribe(const std::vector<float> & samples, DecodingKind kind, DecodeOn on, const DecodingProgress & progress) {
    const std::vector<int64_t> bounds = splitter_.bounds(samples);
    Recognition out;
    out.pieces = bounds.size() - 1;
    const double total = (double) samples.size();
    for (size_t p = 0; p + 1 < bounds.size(); p++) {
        const std::vector<float> piece(samples.begin() + (ptrdiff_t) bounds[p], samples.begin() + (ptrdiff_t) bounds[p + 1]);
        const double first = (double) bounds[p] / total, share = (double) piece.size() / total;
        // The encoder takes half of a piece's share of the progress, its decoding the other half.
        if (progress && !progress(first)) break;
        const std::vector<float> encoded = encode(piece);
        if (progress && !progress(first + share / 2)) break;
        bool stopped = false;
        const Decoding d = decode(encoded, kind, on, [&](double done) { return !progress || (stopped = !progress(first + share * (0.5 + done / 2)), !stopped); });
        if (stopped) break;
        const std::vector<std::string> texts = token_texts(d.ids);
        // A frame's time in the audio is its time in what the encoder heard less the silence before the piece; a
        // token emitted on that silence is held to the piece's edge.
        const double first_second = (double) bounds[p] / sample_rate(), last_second = (double) bounds[p + 1] / sample_rate();
        const double silence = (double) frontend_.edge_samples() / sample_rate();
        for (size_t i = 0; i < d.ids.size(); i++) {
            out.ids.push_back(d.ids[i]);
            out.token_texts.push_back(texts[i]);
            out.starts.push_back(std::clamp(first_second + seconds(d.frames[i]) - silence, first_second, last_second));
        }
        out.text += text(d.ids);
    }
    return out;
}

std::vector<std::string> Recognizer::pieces(const std::vector<int32_t> & ids) const {
    std::vector<std::string> out;
    for (int32_t id : ids) out.push_back(replace_all(pieces_.at((size_t) id), kSpaceSymbol, " "));
    return out;
}

std::string Recognizer::text(const std::vector<int32_t> & ids) const {
    std::string joined;
    for (const std::string & p : pieces(ids)) joined += p;
    const std::optional<std::vector<uint32_t>> points = decode_utf8(joined);
    if (!points) return joined;
    size_t first = 0, last = points->size();
    while (first < last && whitespace((*points)[first])) first++;
    while (last > first && whitespace((*points)[last - 1])) last--;
    return encode_utf8(std::vector<uint32_t>(points->begin() + (ptrdiff_t) first, points->begin() + (ptrdiff_t) last));
}

std::vector<std::string> Recognizer::token_texts(const std::vector<int32_t> & ids) const {
    std::vector<std::string> out = pieces(ids);
    // The whitespace text() strips, taken from the tokens that hold it.
    const auto strip = [](std::string & t, bool front) {
        std::optional<std::vector<uint32_t>> points = decode_utf8(t);
        if (!points) return false;
        if (front) {
            size_t k = 0;
            while (k < points->size() && whitespace((*points)[k])) k++;
            points->erase(points->begin(), points->begin() + (ptrdiff_t) k);
        } else {
            while (!points->empty() && whitespace(points->back())) points->pop_back();
        }
        t = encode_utf8(*points);
        return !t.empty();
    };
    for (std::string & t : out) {
        if (strip(t, true)) break;
    }
    for (size_t k = out.size(); k-- > 0;) {
        if (strip(out[k], false)) break;
    }
    return out;
}

std::vector<size_t> Recognizer::segment_ends(const std::vector<int32_t> & ids, const std::vector<std::string> & texts) const {
    std::vector<bool> starts;
    for (size_t i = 0; i < ids.size(); i++) starts.push_back(i == 0 || pieces_.at((size_t) ids[i]).rfind(kSpaceSymbol, 0) == 0);
    return ::segment_ends(texts, starts, {}, model_.str_array("kanaria.segment.breaks"));
}

double Recognizer::seconds(int64_t frame) const {
    return (double) frame * (double) frame_ms_ / 1000.0;
}

}  // namespace kanaria
