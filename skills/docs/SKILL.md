---
name: docs
description: Keep speech.cpp's README.md, its Japanese README.ja.md and docs/ current, short and plain, for the people who use speech.cpp. Covers which page describes what, when a change must update a page, the shape every page and table takes, how names and numbers are written, and what to check before committing. Use when a change alters what a user does or sees (a command, an option, an endpoint, a model, a number), when writing or rewriting a page, or when asked to update, fix, shorten or check the documentation (ドキュメントを更新、README を直す、docs に書く、説明を短く). Not for decision records (docs/adr/), code comments, or what only a developer needs, which goes into the code, AGENTS.md or a skill.
---

# The documentation

The documentation is for the people who use speech.cpp: from the command line, over HTTP, as a worker or through the
C API. A reader comes with one question, finds the page from the README, and finds the answer on it in the place every
page keeps it. Keep it that way: every page of a kind has the same sections in the same order, every table of a kind the
same columns, and every model the same name.

What a developer needs lives elsewhere, where it changes with the work: in the code (each check, converter and dump
script prints its usage), AGENTS.md, and the skills. The reasons for a choice are in docs/adr/, which no page links.

## The pages

| Page | Holds |
|---|---|
| README.md | what speech.cpp is, install, a quick start, the models in one table, the headline numbers, and the index of the pages; about 200 lines |
| README.ja.md | README.md in Japanese, section for section, with the same links, tables, commands and numbers |
| docs/install.md | installers, updating, uninstalling, requirements, release archives, building from source |
| docs/cli.md | every subcommand and its flags |
| docs/models.md | the catalog, names and types, fetching, where files are kept, voices, languages, licenses of the weights |
| docs/models/<model>.md | one model as its users call it (Parakeet, Haas, RE-USE), with its sizes and the fine-tunes of it: what it does, options, accuracy, weight types, speed |
| docs/server.md | `speech serve`, its endpoints and its page |
| docs/worker.md | the worker protocol |
| docs/c-api.md | `speech.h` |
| docs/browser.md | the WebAssembly build |

A page that the README does not link does not exist for a reader. A fact may appear in the README and in a page; on one
page it appears once, in the section that owns it, and other sections link there.

## Which page a change updates

| A change to | Updates |
|---|---|
| a subcommand or its flags | docs/cli.md; README's table if the subcommand is new |
| a request option, a voice, a model's limits | the model's page; docs/models.md for voices and languages |
| the catalog (a model, a name, a type) | docs/models.md, the model's page and README's model table |
| `speech serve`, its page or the HTTP API | docs/server.md; README's screenshots when the page looks different, taken with the release skill's script |
| the worker protocol | docs/worker.md |
| `speech.h` | docs/c-api.md |
| the installers, the release archives, building | docs/install.md and README's Install |
| a headline accuracy or speed | the model's page; README's table if it lists the model |

The pull request that changes the behaviour updates its pages. Nothing checks the docs against the code by test, and
none may be added: a test of wording fails on a deliberate rewording and points to no defect.

## A model's page

A page is named after a model as the people who use it call it, not after its architecture: Parakeet, Haas,
Nemotron 3 Diarization, RE-USE, not FastConformer, Sortformer or SEMamba. It holds the model's sizes and the fine-tunes
of it (DeNA's dialogue fine-tunes are on the pages of the models they were tuned from), and says the architecture in one
sentence where a reader needs it. What models of one architecture share is said on each of their pages, briefly.

Every page in docs/models/ has these sections, in this order, under these headings; a section with nothing to say is
left out, and sections of the model's own (`## Voices`, `## Streaming`, `## Long audio`) go between "What it does" and
"Options".

1. `# <Model>` and one sentence: whose model it is and what it does.
2. The models: `| Name | Upstream | Languages | File |`, a row per catalog name in catalog order, the file the name
   fetches with its size.
3. A block of commands a reader can copy, one line each with a short comment.
4. `## What it does`: short bullets of behaviour a user meets, then `Not supported:` and what the official model does
   that the port does not.
5. Sections of the model's own.
6. `## Options`: `| Option | Default | Notes |`, every option the model takes, each explained here and nowhere else on
   the page.
7. `## Accuracy`: first how the port is checked against the official implementation, as `| Check | Result |`; then the
   benchmark, one table, `| Model | <metric> |`.
8. `## Weight types`: one table for every model and type on the page,
   `| Model | Type | File | <metric> | Memory, M5 | VRAM, RTX 2080 | RTFx, M5 / RTX 2080 |`, with `-` where a value
   was not measured; the types in the order `F32 F16 Q8_0 Q6_K Q5_K Q4_K IQ4_NL`. The memory is the process's peak on
   the M5, whose GPU shares it, and the VRAM the video memory in use on the RTX 2080; a model measured on other devices
   names them in the headers instead.
9. `## Speed`: one table, `| Model | Device | <p50> | <p90> | RTFx |`, a row per model and device, where the p50 and p90
   are of the latency for recognition and of the time to first audio for synthesis (p99 where that is what was
   measured).

## Names

- A model is its catalog name in backticks, in tables, commands and prose alike: `reazonspeech-v2`, `haas-ja-v1.0`.
  Not the upstream repository's name and not a short form (no "parakeet-ja", "parakeet-v3", "ReazonSpeech" for a model).
  On a model's own page, prose may say "the 1.7B model" where the page has two sizes and the sentence is clear.
- A page's model is its proper name in plain text: Qwen3-TTS, Parakeet, Haas, RE-USE. Use it when a sentence is about
  every model on its page.
- An upstream model is named only in the models table's Upstream column and the license list, with its link.
- Models are listed in catalog order, the order of `speech models`, in every table and list.
- An option, a flag, a field, a file and a value are in backticks: `chunk_size_ms`, `--vad`, `server_vad`.

## Numbers

- A table of measurements has one sentence before it that says what was measured: the set, the type, the device, and
  what each column means if a header cannot. No dates, release numbers, round counts or machine details: speech-bench
  keeps those with each run.
- One set per metric across the docs: Japanese recognition on asr-ja-bench (the CER, and in parentheses the CER that
  accepts other spellings of the same words), English recognition on FLEURS (the WER), synthesis as Qwen3-ASR 1.7B hears
  it (the CER). Latency and speed are measured on the M5 and the RTX 2080, which the table names.
- Units: a file's size in GB as `speech models` prints it; memory in GiB (MiB for a small model), or in GB where a
  table was measured in GB, until it is measured again; times in seconds (`0.042 s`); speed as RTFx, the seconds of audio over the seconds they
  took, explained once per page. Percentages with the decimals they were measured with, at most two in a page and one
  in the README. Never convert or round a measured value to fit a rule.
- A number is the current release's. When a change moves it, measure it again (release skill) and replace it; a page
  never shows a previous value or says what changed.

## What a page holds

- What a user does and needs to know: what a command or model does, how to run it, its options and what they change,
  the limits a user meets, the errors they see, and the headline accuracy and speed.
- The current release alone. No page says what earlier releases did, or that something is new; a page reads as if
  speech.cpp had always been as it is. The one exception is a file that needs a later release, said where the reader
  meets it.
- Not how it is implemented, which names of the official code it follows, the rule behind each refusal, how a guard
  works inside, how it was checked step by step, or why it was chosen.
- No links to docs/adr/: a decision record is rewritten as decisions change, and a page must not depend on it.
- A value the program already prints (`speech info` for options and ranges, `speech models` for the catalog, `--help`
  for flags) is written only where the reader needs it before running anything.

## Writing

- English, plain and concrete: short sentences, common words, commands a reader can copy and run.
- Each page opens with one sentence saying what it is for.
- A small table or a code block beats a paragraph. A paragraph that only introduces the next one is cut, and a bullet
  holds one fact.
- No marketing words ("blazing", "seamless", "robust", "powerful") and no filler ("Let's dive in", "In this page we
  will").
- README.ja.md is written in plain Japanese, in full sentences: commands, code, option names and model names stay as in
  README.md, and a term Japanese readers already use in English (GGUF, prompt, Realtime) is left in English. A paragraph
  is one line, because GitHub shows a line break inside a paragraph as a space between Japanese words.

## Before committing

1. Every relative link resolves, anchors included. Check them with a short script you run and do not commit.
2. Tables render: every row has as many cells as its header (`gh api /markdown` renders GitHub's way).
3. README.md stays near 200 lines; if a change pushes it past, move detail to a page.
4. Commands in the README's quick start run as written against the current catalog.
5. README.ja.md has the same sections, links, tables, commands and numbers as README.md.
