# A one-line installer puts speech under the user's home and updates it when run again

## Context

A release has several archives, and on Linux the right one depends on the machine's GPU stack. The Linux Vulkan build
links `libvulkan.so.1`, and the dynamic linker refuses it before `main` where the loader is missing; with the loader and
no GPU driver it runs on the CPU. A script piped from the network into a shell is how rustup and uv install.

## Decision

- **`install.sh` for macOS and Linux and `install.ps1` for Windows**, fetched from the main branch and run with one
  line. They install no model.
- **They pick the archive for the system**: on Linux the Vulkan build where the dynamic linker finds `libvulkan.so.1`
  and the CPU build elsewhere, saying how to get the GPU build. A system no release runs on is refused with a pointer to
  building from source.
- **They check the archive against the release's `SHA256SUMS` and run `speech --version` from it before anything under
  the home folder changes.** Each version goes into a folder of its own under the user's home, and a link (a junction on
  Windows) points at it, replaced at once so that `speech` is never missing. A `speech` there that the installer did not
  make is not replaced.
- **Running one again updates**, to the latest release or to the version given. A version already installed from the
  archive this system takes now is kept, so that a Linux CPU build is replaced by the Vulkan build once the loader is
  installed, and the other way round. The other versions are removed once the new one is linked.
- **PATH is changed only where it lacks the folder, and the installer says what it changed**, in the startup file of the
  user's shell or the user's PATH in the registry; `--no-modify-path` (`-NoModifyPath`), as rustup has it, changes
  nothing and says what to add.

The alternatives were turned down:

- Choosing the Linux archive by running the Vulkan build's `speech`. It downloads 32 MB that may be thrown away, and the
  dynamic linker's own search says the same.
- Installing into `/usr/local` with `sudo`. A script piped from the network should not ask for an administrator, and an
  update would ask again.
- Package managers (Homebrew, winget, apt). Each is a separate release process; the installer serves every system.
- A symbolic link on Windows. It needs an administrator, and a junction does not.
- Copying `speech.exe` into a folder on PATH on Windows. A running `speech.exe` cannot be overwritten, so an update would
  fail while a server or worker runs; a new version's folder and a junction need no file that is in use.

## Consequences

A release's archives keep their names, since the installers build them from the version and the platform, and a change
to the archives' names or contents changes the installers in the same pull request.
