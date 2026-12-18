# A WebAssembly module for any model holds every family in one file

## Context

A WebAssembly module holds the families it was built with, and a page of known models gains from downloading their code
alone. A module that pages take without building it cannot know the model a page will load. Built with Emscripten 7.0.0
(2026-11-21), a module of one family is 360 to 522 KB gzipped and one of every family 936 KB, while the files of the
models but Silero VAD's 1.2 MB are 40 MB to 2.2 GB.

## Decision

- **The families a module holds are chosen when it is built**, each a line of the table of families that the build
  keeps or leaves out.
- **A module for any model holds every family**, one without threads and one with them, so that it refuses a model only
  where the library does: for its memory, and a page for its speed.
- **The release's archive holds the families checked in a browser**; a family joins it once the browser's smoke checks
  it there.

The alternatives were turned down:

- A module per family, which a page chooses by the file's `general.architecture` before it loads the model. It saves
  0.4 to 0.6 MB of a download that a model's file outweighs seventy times or more, for a module per family to build,
  check and publish, and a second reader of a GGUF file's header, in JavaScript, besides the library's.

## Consequences

A page that runs one model with a module for any model downloads the code of every family once, which the browser keeps
for the next visit. A model of a family the module was not built with is refused as a file of an architecture the build
does not run.
