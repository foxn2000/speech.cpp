// Checks Kanaria's frontend against each dump of reference/kanaria/dump.py, in the order data flows: the silence and
// fades around the dump's audio against Parapper's, which the dump heard, and the filterbank features of what it heard
// against kaldi-native-fbank as the model card's example runs it. The dumps are those of the model, in
// <reference out dir>/<its general.name>/.
//
// usage: kanaria-frontend-check <model.gguf> <reference out dir>

#include <cstdio>

#include "args.h"
#include "backend.h"
#include "compare.h"
#include "kanaria/frontend.h"
#include "kanaria/layout.h"
#include "npy.h"
#include "reference-dumps.h"

using namespace kanaria;

int main(int argc, char ** argv) {
    const std::vector<std::string> args = utf8_args(argc, argv);
    if (args.size() < 3) {
        std::fprintf(stderr, "usage: %s <model.gguf> <reference out dir>\n", args[0].c_str());
        return 2;
    }
    try {
        start_ggml();
        // The frontend runs on the host; the backend only holds its window and filterbank.
        ggml_backend_t backend = init_backend("cpu");
        bool ok = true;
        {
            const ModelFile model(args[1], backend, layout);
            const Frontend frontend(model);
            for (const auto & d : reference_dumps(args[2], model)) {
                const Npy audio = read_npy((d / "audio.npy").u8string());
                const Npy heard = read_npy((d / "heard.npy").u8string());
                const Npy want = read_npy((d / "features.npy").u8string());
                std::printf("%s (%lld frames)\n", d.filename().u8string().c_str(), (long long) want.shape[0]);
                // The same float32 products as Parapper's, so the same samples.
                const bool same_edges = frontend.with_edges(audio.f32) == heard.f32;
                std::printf("  silence and fades: %s\n", same_edges ? "equal" : "DIFFER");
                const std::vector<float> got = frontend.features(heard.f32);
                const Diff diff = compare(got, want.f32);
                print_diff("  features", diff);
                // Measured on an Apple M5 on 2026-12-11: 123 to 134 dB, the gap between kaldi-native-fbank's float32 FFT
                // and this double precision one. A wrong window, edge, pre-emphasis or filter falls far below.
                ok = ok && same_edges && got.size() == want.f32.size() && want.shape[1] == frontend.mels() && diff.snr_db > 90;
            }
        }
        ggml_backend_free(backend);
        return ok ? 0 : 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
