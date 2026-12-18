# Files, catalog and measurement

## Hugging Face

The release skill's [Model files](../../release/SKILL.md#2-model-files-only-when-a-file-changes) section says how to
make the files, write their information and card, and upload them. For a new model:

- One repository per upstream model, `sakasegawa/<Upstream name>-GGUF`, holds the file a name fetches and the other
  types, each with `<file>.json`, the output of `speech info --json <file>`.
- The card (README.md) follows the release skill's [model card](../../release/references/model-card.md).
- A file of a new layout replaces the old one in the same repository. The old one stays in the history, and programs
  that pin the old revision keep working.
- **Upload only when the maintainer approves.**

## The catalog

`tools/catalog/catalog.json` lists, for each model, its name, repository, the type its name fetches and the languages
it is the one to start with. `python3 tools/catalog/update_catalog.py` fills in the revision, files, sizes, SHA-256
values, task and languages from Hugging Face and the `.json` beside each file. Run it after every upload, and review its
diff like code: a release ships the files it was checked with.

## speech-bench

speech-bench (github.com/nyosegawa/speech-bench) measures accuracy and speed across runtimes.

- Add the model to its catalog, pinned by revision and SHA-256, with the other runtimes that run it.
- When its `adapters/` has none for the model's official implementation, add one: a uv project that pins the official
  code by commit and PyTorch and the rest by `uv.lock`, as `reference/<family>/` does, and runs on MPS on macOS and on
  CUDA on Windows.
- Recognition: asr-ja-bench for Japanese (jacer's CER strict and flex) and FLEURS for other languages.
- Synthesis: 20 sentences with a fixed voice and seed; time to first audio (p50, p90 and p99), RTFx, CER of a
  transcription, voice similarity, gaps and load time.
- Both: peak memory, and VRAM on Windows, as the release skill's [numbers](../../release/SKILL.md#4-the-numbers)
  section measures them.
- Compare with the official implementation and the other runtimes on the same day, under the same conditions, with
  nothing else running. Compare builds made the same way, as that section says.
- Never publish measurements of private recordings.
