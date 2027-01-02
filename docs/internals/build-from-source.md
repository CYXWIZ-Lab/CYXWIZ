---
title: Build CyxWiz from source
description: Set up the toolchain, configure with a preset, build the Engine or the server node, and keep incremental builds fast.
type: how-to
area: internals
audience: contributor
status: stable
since: 1.0.7
owner: internals
last_reviewed: 2027-01-02
related:
  - code-layout.md
  - testing.md
  - architecture/compute-back-ends.md
---

Use this when you want to change CyxWiz and run your own build. The full
reference, with every package name and error message, is
[INSTALL.md](../../INSTALL.md) at the repository root; this page is the
short path through it.

## Before you start

- Git and CMake 3.20 or newer (3.27 or newer to build the NVIDIA provider
  module, 4.2 or newer with Visual Studio 2026).
- A C++20 compiler: Visual Studio 2022 or 2026 with **Desktop development with
  C++** on Windows, GCC or Clang on Linux, the Xcode Command Line Tools on
  macOS. Linux and macOS also need Ninja.
- **ArrayFire 3.10.0**, installed separately (not 3.10.1 on Windows). Every build that includes the
  backend needs it; configure fails without it. Only the standalone
  installer build (`CYXWIZ_BUILD_INSTALLER_ONLY=ON`) works without it.
- Optional: Python 3.12 or 3.13 for scripting (3.12 preferred), the CUDA
  Toolkit for the NVIDIA provider, the Intel oneAPI DPC++ compiler for the
  oneAPI provider, LibTorch for the parity oracle.
- Disk space and time for the first dependency build: vcpkg compiles gRPC,
  Arrow, ImGui and the rest once, then reuses its binary cache.

## Steps

1. Clone the project and run its setup script. It checks the toolchain, then
   clones and bootstraps vcpkg at the commit `vcpkg.json` names as
   `builtin-baseline`:

   ```powershell
   git clone https://github.com/CYXWIZ-Lab/CYXWIZ.git
   cd CYXWIZ
   .\setup.bat
   ```

   That vcpkg brings CMake 3.31, and the build makes vcpkg use it when the
   CMake you installed is 4.5 or newer: `boost-locale` 1.89 does not configure
   with CMake 4.5.

   On Linux and macOS run `chmod +x setup.sh build.sh && ./setup.sh`. On
   Windows, work in your Visual Studio's **Developer Command Prompt** so the
   presets find the compiler.

2. Build with the wrapper script. It configures a preset and builds:

   ```powershell
   .\build.bat --debug --engine -j 4
   ```

   `./build.sh --debug --engine -j 4` on Linux and macOS. `--server-node`
   builds `cyxwiz-server-gui` and `cyxwiz-server-daemon` instead; no flag
   builds both in Release. The build tree is `build/<platform>-<config>`,
   for example `build/windows-debug`.

3. Run it. Windows multi-configuration builds put the programs in
   `bin/Debug` or `bin/Release` inside the build tree; Linux and macOS in
   `bin/`. Start `cyxwiz-engine` from there.

4. Optional: if CMake cannot find ArrayFire, pass the folder that holds
   `ArrayFireConfig.cmake`, for example
   `-DArrayFire_DIR="C:\Program Files\ArrayFire\v3\cmake"`, or on Linux
   `<prefix>/share/ArrayFire/cmake`. At run time ArrayFire's libraries must be
   on the library search path.

## How the build is laid out

The settings are in the committed build files, so every branch builds the same
way:

- The Engine's code compiles once, into `cyxwiz-engine-objects`. The Engine
  links all of it; the tests and tools link `cyxwiz-engine-lib`, an archive of
  the same objects, and take only what they use. A test lists only its own
  sources.
- Precompiled headers: `cyxwiz_enable_pch(<target>)` in
  `cmake/CyxWizTrainingCore.cmake` gives a library the shared header list.
- One build runs at most `CYXWIZ_COMPILE_JOBS` compiler processes: the
  logical processors minus 4 on a machine with more than 8, every processor on
  a smaller one. The rest of the machine stays usable while it builds. Visual
  Studio builds share that pool across the whole solution, however many
  projects MSBuild builds at once; two builds at the same time each have their
  own pool, so a stopped build never holds up another. Ninja builds also run at most
  `CYXWIZ_LINK_JOBS` (2) links at once. Configure with
  `-DCYXWIZ_COMPILE_JOBS=<n>` to give the build more or fewer processors.

## Build with the Ninja presets

The Ninja presets give the shortest full builds and rebuilds on Windows. Run
them from a **Developer PowerShell for VS**: they call `cl.exe` and `ninja`
from the Visual Studio command-line environment.

1. Configure from the repository root:

   ```powershell
   cmake --preset windows-dev-ninja
   ```

   `windows-dev-ninja` builds the Engine, its plugins and the tests into
   `build-dev`. `windows-release-ninja` builds every product, the server node
   too, into `build-ninja`. Add `-D` options after the preset name, for
   example `-DCYXWIZ_ORACLE_DEVICES="cpu;cuda"`.
2. Build:

   ```powershell
   cmake --build --preset windows-dev-ninja
   ```

3. Optional: build one target and what it needs, for example
   `cmake --build --preset windows-dev-ninja --target test_oracle_data`.
4. Run the tests from the build folder:

   ```powershell
   ctest --test-dir build-dev -C Release -L oracle -L cpu
   ```

From the command line, build a Visual Studio tree with MSBuild's `-m`
(several projects at once): the compiler cap holds across them.

```powershell
msbuild build\CyxWiz.slnx -m -p:Configuration=Release
```

Optional: start a long build at a lower priority so the desktop stays
responsive, for example
`start /BELOWNORMAL /WAIT cmake --build --preset windows-dev-ninja` from a
Command Prompt.

## Configure for fast edit-build cycles

Configure a focused tree once with the presets (`windows-debug`,
`windows-release`, `linux-debug`, `linux-release`, `macos-debug`,
`macos-release`):

```powershell
cmake --preset windows-debug -DCYXWIZ_BUILD_SERVER_NODE=OFF -DCYXWIZ_BUILD_TESTS=OFF `
  -DCYXWIZ_ENABLE_ONNX=OFF -DCYXWIZ_ENABLE_GGUF=OFF -DCYXWIZ_ENABLE_PYTORCH=OFF `
  -DCYXWIZ_ENABLE_NCCL=OFF -DCYXWIZ_BUILD_ASSISTANT_PLUGIN=OFF -DCYXWIZ_BUILD_MUJOCO_PLUGIN=OFF
```

Then rebuild only the target you changed:

```powershell
cmake --build --preset windows-debug --config Debug --target cyxwiz-engine --parallel 8
```

- Configure from the repository root only. A component folder such as
  `cyxwiz-engine/` uses targets the root build defines and cannot be
  configured alone.
- Reconfigure only when you change a `-D` option, the toolchain or the
  dependencies; CMake notices ordinary `CMakeLists.txt` edits itself.
- Keep one build tree per worktree or branch. Two checkouts sharing a tree
  leads to a build that reports success while running old code.
- After you change a widely included header, watch for crashes from stale
  objects; a clean rebuild of the affected target settles it.
- A change to a library source (the Engine's, the training core's) compiles
  one file and then relinks every test that links the library, about 300.
  On a machine with memory to spare, `-DCYXWIZ_LINK_JOBS=4` runs four links
  at once and cuts such a rebuild by about a quarter.
- Add a new Engine source to `ENGINE_SOURCES` in
  `cyxwiz-engine/CMakeLists.txt`, not to a test: the test links
  `cyxwiz-engine-lib` and gets it from there. A test that needs a source
  compiled with its own definitions lists only that source and defines the
  macro on the test target.
- Do not judge a build by a piped command's exit status
  (`cmake --build ... | tail`): the pipe returns the last command's status,
  not CMake's.

## Build options

| Option | Default | What it does |
| --- | --- | --- |
| `CYXWIZ_BUILD_ENGINE` | ON | The desktop Engine |
| `CYXWIZ_BUILD_SERVER_NODE` | ON | The server node (daemon and GUI/TUI client) |
| `CYXWIZ_BUILD_TESTS` | ON | Every test target |
| `CYXWIZ_BUILD_INSTALLER_ONLY` | OFF | Only the installer and the GPU pack manager |
| `CYXWIZ_ENABLE_PYTHON` | ON | Embedded Python scripting and `pycyxwiz` when Python 3.12/3.13 is found |
| `CYXWIZ_REQUIRE_PYTHON` | OFF | Fail configure unless Python 3.12 scripting is available |
| `CYXWIZ_ENABLE_CUDA`, `CYXWIZ_ENABLE_OPENCL` | ON | ArrayFire CUDA and OpenCL capability paths |
| `CYXWIZ_ENABLE_NVIDIA_DNN_PROVIDER` | OFF | Build the `cyxwiz-nvidia-provider` module (needs the CUDA Toolkit) |
| `CYXWIZ_ENABLE_OPENCL_DNN_PROVIDER`, `CYXWIZ_ENABLE_OPENCL_CLBLAST` | OFF | The OpenCL neural provider, and CLBlast GEMMs for it |
| `CYXWIZ_ENABLE_ONEAPI_DNN_PROVIDER` | OFF | The oneAPI provider; set `CYXWIZ_ONEAPI_COMPILER_ROOT` to the DPC++ compiler |
| `CYXWIZ_ENABLE_NCCL` | ON | NCCL when the CUDA Toolkit and NCCL are found |
| `CYXWIZ_ENABLE_ONNX`, `CYXWIZ_ENABLE_GGUF` | ON | ONNX Runtime and llama.cpp/GGUF integration |
| `CYXWIZ_ENABLE_PYTORCH` | ON | LibTorch for the parity oracle and the node's TorchScript import |
| `CYXWIZ_ENABLE_SENTENCEPIECE`, `CYXWIZ_ENABLE_HTML_PARSER` | OFF | SentencePiece tokenizer, Lexbor HTML parsing in Text Clean |
| `CYXWIZ_ENABLE_TRACY` | OFF | Tracy profiling when Tracy is installed |
| `CYXWIZ_ENABLE_ASAN` | OFF | AddressSanitizer |
| `CYXWIZ_BUILD_MUJOCO_PLUGIN` | OFF | The MuJoCo plugin (downloads a pinned MuJoCo, or set `MUJOCO_DIR`) |
| `CYXWIZ_BUILD_ASSISTANT_PLUGIN` | OFF | The experimental assistant plugin |
| `CYXWIZ_BUILD_TEXT_RUNTIME` | ON | The text runtime module files (`cyxwiz-text-runtime/`), one for each processor level, and their tests. Configuring downloads a pinned ggml archive (35 MB, SHA-256 checked); offline, set `CYXWIZ_GGML_SOURCE_DIR` to a folder that holds that ggml's source. `CYXWIZ_TEXT_RUNTIME_GGML_JOBS` (2) is the number of compile jobs while ggml is built. `CYXWIZ_TEXT_RUNTIME_VULKAN` (`AUTO`) also builds the file for graphics cards when a Vulkan SDK is found (its headers, the loader library, `glslc` and the SPIR-V headers): `ON` stops the configure step when one is missing, `OFF` leaves the file out, and `CYXWIZ_VULKAN_SDK` names an SDK folder for this build only. The first build compiles ggml's shaders, held to as many processors as there are ggml jobs: about 7 minutes and 370 MB of build files on a six-core computer. The file is built and tested by itself; the Engine does not load it |
| `CYXWIZ_ORACLE_DEVICES` | `cpu` | Devices the oracle tests register for (`cpu;cuda;opencl;oneapi`) |
| `CYXWIZ_COMPILE_JOBS` | logical processors - 4 above 8, else all | Compiler processes one build runs at once. Visual Studio builds share one pool of that size across every project MSBuild builds (`-m`); Ninja builds use it as the compile job pool |
| `CYXWIZ_LINK_JOBS` | 2 | Ninja builds: links run at once (links are memory heavy) |

An `ON` request does not prove a dependency or device is used at run time.
Read CMake's configure summary, and check **Preferences > Devices** in the
running Engine. List every cached option with `cmake -LAH -N build`.

## If something goes wrong

- **Configure fails**: read the first CMake error, not the summary. Check
  the vcpkg toolchain path exists (run the setup script again), turn off
  optional integrations you do not have, and check the compiler matches the
  preset.
- **"CMake was unable to find a build program corresponding to "Ninja""**
  right after `Running vcpkg install - failed`: a vcpkg library failed to
  build. Scroll up to `error: building <library>` and read the log it names.
- **`Download failed` or `curl: (22) ... error: 429`** while a library is
  built: its server refused for a while, or the connection dropped. Wait a few
  minutes and run the same command again; the libraries built so far are kept.
- **A library fails to build on a nearly full drive**: vcpkg does not say that
  the space ran out. Free some and run the same command again; the libraries
  built so far are kept.
- **GCC 15 or 16 errors in Abseil or ONNX Runtime**: build through
  `build.sh`, which applies the project's overlay ports and Linux triplet, or
  pass `-DVCPKG_OVERLAY_PORTS=$PWD/vcpkg-ports
  -DVCPKG_OVERLAY_TRIPLETS=$PWD/vcpkg-triplets` as absolute paths.
- **The Debug configuration does not link in `build\windows-release` or
  `build/linux-release`**: `build.bat` and `build.sh` give a new Release tree
  the release libraries only (`vcpkg-triplets/release-only/`). Use their
  `--debug` option, which has its own tree.

- **`'cl' is not recognized` or `No CMAKE_CXX_COMPILER could be found`**
  with a Ninja preset: the shell is not a Developer PowerShell for VS. Open
  one and configure again.
- **A test fails to link with `unresolved external symbol`**: the source
  that defines the symbol is not in the Engine's sources. Add it to
  `ENGINE_SOURCES` (or to the library that owns it), not to the test.

More cases are in [INSTALL.md](../../INSTALL.md#troubleshooting).

## Related

- [Code layout](code-layout.md)
- [Tests and checks](testing.md)
- [Compute back ends and neural providers](architecture/compute-back-ends.md)
