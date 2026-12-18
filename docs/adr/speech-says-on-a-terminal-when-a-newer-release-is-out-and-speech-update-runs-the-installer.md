# speech says on a terminal when a newer release is out, and speech update runs the installer

## Context

Releases come every few days, and a user who installed once keeps running the version they installed. Other programs
start `speech` too: ASIST starts the worker and pins each release by SHA-256, and scripts and CI run it with pipes.
GitHub redirects `https://github.com/nyosegawa/speech.cpp/releases/latest` to the latest release's tag, and that
redirect counts against no rate limit.

## Decision

- **`speech update` runs the installer when this `speech` is the one the installer put in place**, and shows its
  messages and its status. A `speech` built from source or copied elsewhere is left alone, with a failure that says how
  to update it.
- **The subcommands for people say in one line on stderr that a newer release is out, when stderr is a terminal**, once
  they end, so that the line never falls among progress lines, or as `serve` starts. The worker never does.
  `SPEECH_NO_UPDATE_CHECK` turns it off.
- **The check never costs a subcommand time and never reaches the network where nobody reads the line**: it runs only on
  a terminal, at most once a day, beside the subcommand, which stops it when it ends first. A check that fails says
  nothing and changes no exit status.

The alternatives were turned down:

- Downloading the release and replacing the executable from inside `speech`. The installer already checks the archive,
  picks the Linux build and handles a `speech.exe` that is running; two implementations of the same steps would drift
  apart.
- Printing the notice on stdout. stdout carries audio, transcripts and JSON, which a line would corrupt.
- Checking from the library or the worker. The library never reaches the network, and programs such as ASIST choose when
  to update; a request from every worker they start would be theirs to explain.
- Asking GitHub's REST API for the latest release. Without a token it allows 60 requests an hour from an address, which
  a shared address or CI exhausts.
- Checking on every run. It is a request for every command, and once a day is enough to learn of a release.
- The notice off by default. Most users would never turn it on and never learn of a release.

## Consequences

`speech` reaches github.com only on a terminal, once a day, and when asked by `speech update`. A release's tag keeps the
form `vX.Y.Z`, and the installers keep their place in the main branch and their option that leaves PATH alone, which
`speech update` passes.
