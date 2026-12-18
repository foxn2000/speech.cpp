# Releases run on macOS arm64 with Metal, Windows x64 with Vulkan or the CPU, Linux x64 on glibc 2.34 with Vulkan or the CPU, and browsers in WebAssembly

## Context

A release is one archive per platform, which CI builds and checks, and callers such as ASIST pin an archive by its
SHA-256. On Windows, consumer PCs include older x64 processors without AVX2 and older GPUs or virtual machines whose
drivers do not install the Vulkan loader (`vulkan-1.dll`), while desktop applications that bundle `speech.exe` expect
one archive to start on every x64 Windows machine. A Linux binary runs only where glibc is at least as new as the one
it was linked against, and the GPU stack differs from machine to machine: servers and containers often have no GPU and
no Vulkan loader at all. The Linux Vulkan SDK's `glslc` and loader need glibc 2.34 and GCC 11's libstdc++, and
`ubuntu-22.04` is the oldest image GitHub hosts.

## Decision

- **One build each for macOS arm64 with Metal and Windows x64 (`windows-x64-vulkan`), and two for Linux x64, with
  Vulkan and for the CPU alone.** The Linux x86-64 builds target AVX2, FMA and F16C.
- **The Windows archive builds ggml with dynamically loaded backends (`GGML_BACKEND_DL`) and all x86-64 CPU variants
  (`GGML_CPU_ALL_VARIANTS`)**, shipping `ggml.dll`, `ggml-base.dll`, `ggml-vulkan.dll` and `ggml-cpu-*.dll` beside
  `speech.exe` and `speech.dll`, under the existing `windows-x64-vulkan` archive name so callers that pin or fetch it
  keep working. Only `ggml-vulkan.dll` imports `vulkan-1.dll`, so `speech.exe` and `speech.dll` start on any x64 CPU
  and without a Vulkan driver, using Vulkan when available and picking the best CPU backend at run time.
- **The Linux jobs run on `ubuntu-22.04`**, so that the binaries run on glibc 2.34 or later.
- **ggml's OpenMP is off on every release build.**
- **No CUDA build is released.**
- **Browsers have one archive** of the C API in WebAssembly with SIMD128, on one thread and with threads, which runs on
  the CPU and holds the families checked in a browser.

The alternatives were turned down:

- Linking ggml statically with AVX2 and `vulkan-1.dll` on Windows. The Windows loader refuses to start `speech.exe`
  before `main` when `vulkan-1.dll` is absent, and processors without AVX2 crash with an illegal instruction even when
  a Vulkan GPU is present.
- Publishing a second Windows archive for older CPUs or without Vulkan. Bundling applications and the installer would
  have to carry or choose between multiple Windows archives, and users who pick the wrong one still fail at startup.
- Lowering a static Windows build's CPU baseline to SSE2 or SSE4.2. It slows CPU inference on AVX2 processors several
  times over.
- Keeping ggml's OpenMP on Windows and shipping `vcomp140.dll` beside `speech.exe`. OpenMP made a model on the CPU 3 to
  16% faster on an i9-9900K (reazonspeech-nemo-v2, parakeet-tdt-0.6b-v3 and Qwen3-TTS 0.6B, 2026-10-14) and changed
  nothing beyond noise on the GPU; it would put a file of Microsoft's in every archive and thread the CPU backend on
  Windows unlike on every other platform.
- Building Linux in a container with an older glibc, such as manylinux_2_28. The Vulkan SDK's `glslc` does not run
  there, so ggml's shaders would need a shader compiler built from source and a pinned toolchain of the container's
  own, for the one supported system it adds, RHEL 8, which can build from source.
- Building on `ubuntu-latest`. The glibc floor would follow the image and leave out Ubuntu 22.04 and Debian 12.
- Linking glibc statically. A static executable cannot load the Vulkan loader and the drivers it loads, and
  `libspeech.so` cannot be static.
- One Vulkan build alone on Linux. The dynamic linker refuses it before `main` where `libvulkan.so.1` is missing,
  `--device cpu` included.
- A CUDA build. It would carry cuBLAS, several hundred megabytes, or require the user's CUDA toolkit to match, would tie
  the binary to a range of NVIDIA drivers, and would put the CUDA toolkit and its kernel compilation into CI. It stays a
  build from source (`-DGGML_CUDA=ON`).
- Leaving the WebAssembly build to be built from source. Every page would build a module of its own, and none would be
  the module CI checks and a caller pins by its SHA-256.

## Consequences

On Windows, `speech.exe` and `speech.dll` require the archive's `ggml*.dll` files beside them rather than being
standalone files, and the archive keeps the `windows-x64-vulkan` name. A Linux CPU without AVX2, a Mac with an Intel
CPU, another architecture, a Linux system with musl and a CUDA build need a build from source. When GitHub retires
`ubuntu-22.04`, the Linux jobs move to the next image, and CI's glibc check shows at once whether the floor moves; the
installer, the documentation and AGENTS.md then change with it.
