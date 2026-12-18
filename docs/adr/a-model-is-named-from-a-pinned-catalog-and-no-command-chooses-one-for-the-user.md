# A model is named from a pinned catalog, and no command chooses one for the user

## Context

A user should not have to find a converted file on Hugging Face and download it by hand. NVIDIA's NeMo-Speech.cpp,
audio.cpp and CrispASR fetch a model the first time it is named, and llama.cpp takes `-hf user/repo:Q4_K_M`. Every
download of speech.cpp is pinned, and a release reads only the GGUF layouts it knows, so a file replaced on Hugging Face
must not change what an earlier release loads.

Which model is right depends on the language: ReazonSpeech for Japanese, Qwen3-ASR for most of its 30 languages,
parakeet-tdt-0.6b-v3 for nine European languages Qwen3-ASR does not recognize, and for synthesis Qwen3-TTS's ten
languages or Irodori-TTS's Japanese.

## Decision

- **A model argument is a path or a name, told apart by the argument alone.** A path ends in `.gguf`, in any case.
  Anything else is `NAME[:TYPE]`: NAME is a model's short name or the Hugging Face repository of its converted files,
  and TYPE the file's weight type in lower case, as llama.cpp's `-hf` takes a quantization. Without a type, a name means
  the file of the type the catalog gives the model.
- **A name is the upstream model's own name in lower case, shortened by what tells nothing apart in the catalog**
  (`qwen3-tts-0.6b` for Qwen3-TTS-12Hz-0.6B-CustomVoice, `reazonspeech-v2` for reazonspeech-nemo-v2), and whole where
  the upstream names already tell the models apart (`parakeet-tdt-0.6b-v3`). A name holds no `:` or `/`.
- **A released name keeps naming its model.** A later version of a model line gets a name of its own rather than taking
  over an old one, since a name that moved would change what a script gets.
- **The catalog is one file built into `speech`**, `tools/catalog/catalog.json`. A person writes each model's name,
  repository, the type its name alone means and the languages it is the model to start with; `update_catalog.py` writes
  the rest from Hugging Face, the repository's commit and each file's size and SHA-256 among it. A pull request that
  changes files on Hugging Face runs the script, and the diff shows what moved.
- **No command chooses a model.** Every subcommand that takes a model requires it, but `speech serve --open`, whose page
  picks the models. A command line without one stops with exit 2 and lists the models of its task to start with for
  each language, from the catalog.
- **One model to start with per language and task**: `qwen3-tts-0.6b` for the ten languages of Qwen3-TTS, Japanese
  among them, which it speaks with its own named speakers; for recognition `reazonspeech-v2` for Japanese, which writes
  punctuation and takes recordings of many minutes whole, `qwen3-asr-0.6b` for Qwen3-ASR's other languages, and
  `parakeet-tdt-0.6b-v3` for the nine European languages Qwen3-ASR does not recognize.

The alternatives were turned down:

- Fetching a repository's newest files at run time, or a catalog downloaded at run time. Neither is pinned, and a
  release could fetch a layout it does not read.
- The upstream names whole (`qwen3-tts-12hz-0.6b-customvoice`). Their extra parts tell nothing apart among the models a
  release holds, and they are long to type.
- The repository alone, as llama.cpp's `-hf` has it. It is kept as the second form of NAME; a short name is what README
  and the messages can show.
- Telling a name from a path by whether a file of that name exists. The same argument would mean different things in
  different folders.
- A default model. It would be wrong for every user of another language, it would fetch a gigabyte the user did not ask
  for, and it could never change: a script that relied on it would get another model's text or voice from one release
  to the next.
- A default chosen by the system's language. The audio's language is not the system's, and the result would differ from
  one machine to another for the same command line.

## Consequences

A release fetches only the files its catalog lists, and a file replaced on Hugging Face reaches users with the next
release. The catalog is in the executable, not in the library: the C API loads files.
