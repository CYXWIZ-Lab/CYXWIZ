# Building CyxWiz from source

CyxWiz is pre-release software. Signed alpha installers are published on the [Releases page](https://github.com/CYXWIZ-Lab/CYXWIZ/releases); see [Install a pre-release](README.md#install-a-pre-release). This guide is the detailed reference for building from source. The [README](README.md#build-from-source) has the short version.

## Requirements

- Git
- CMake 3.20 or newer
- a C++20 compiler: Visual Studio 2022 or 2026 with **Desktop development with C++** on Windows, GCC or Clang on Linux, Xcode Command Line Tools on macOS
- Ninja on Linux and macOS (the presets use it)
- platform OpenGL/GLFW development libraries
- ArrayFire 3.10.0 for the desktop Engine runtime (on Windows [this installer](https://arrayfire.gateway.scarf.sh/windows/3.10.0/ArrayFire.exe), not 3.10.1: see [Troubleshooting](#troubleshooting))
- about 25 GB of free disk space (about 6 GB on Linux), and several hours, for the first build with its vcpkg libraries

Python scripting is optional; CMake accepts Python 3.12 or 3.13 (3.12 is preferred).

ArrayFire is required for every build that includes the backend (Engine, Server Node, backend-only): install it separately and expose its CMake package to the build. Configure fails if it is missing. Only the standalone installer (`CYXWIZ_BUILD_INSTALLER_ONLY`) builds without it.

ONNX Runtime, llama.cpp/GGUF, LibTorch, the assistant plugin, and MuJoCo are optional integrations. Disable the ones you do not have.

### Linux packages

Ubuntu 22.04 package names, as used by CI:

```bash
sudo apt-get install -y autoconf autoconf-archive automake build-essential cmake curl \
  libgl1-mesa-dev libgtk-3-dev libtool libwayland-dev libxext-dev libxi-dev \
  libxinerama-dev libxkbcommon-dev libxcursor-dev libxrandr-dev nasm ninja-build patchelf pkg-config \
  tar unzip zip
curl -LO https://arrayfire.gateway.scarf.sh/linux/3.10.0/ArrayFire.sh
chmod +x ArrayFire.sh && sudo ./ArrayFire.sh --include-subdir --prefix=/opt
```

Arch Linux names. Bring the system fully up to date first: a rolling system that has not been updated for a while cannot install new packages (see [Troubleshooting](#troubleshooting)).

```bash
sudo pacman -Syu
sudo pacman -S --needed base-devel autoconf autoconf-archive automake cmake curl git gtk3 libtool \
  libxcursor libxi libxinerama libxkbcommon libxrandr mesa nasm ninja patchelf pkgconf tar unzip wayland zip
```

### ArrayFire from source (Linux)

The `ArrayFire.sh` installer is 3.9 GB, served from Amazon S3; where S3 is slow (measured at about 10 KB/s on one network that downloads from GitHub at 10 MB/s) it can take days. ArrayFire's GitHub release has the full source (84 MB). The Engine on Linux needs only the CPU backend, which builds in about an hour on four cores:

```bash
# Ubuntu: sudo apt-get install -y libboost-dev libfftw3-dev liblapacke-dev libopenblas-dev
# Arch:   sudo pacman -S --needed boost fftw lapacke openblas
curl -LO https://github.com/arrayfire/arrayfire/releases/download/v3.10.0/arrayfire-full-3.10.0.tar.bz2
tar xjf arrayfire-full-3.10.0.tar.bz2 && cd arrayfire-full-3.10.0
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS="-include cstdint" \
  -DCMAKE_INSTALL_PREFIX="$HOME/opt/ArrayFire-3.10.0" \
  -DAF_BUILD_CPU=ON -DAF_BUILD_CUDA=OFF -DAF_BUILD_OPENCL=OFF -DAF_BUILD_ONEAPI=OFF -DAF_BUILD_UNIFIED=ON \
  -DAF_BUILD_EXAMPLES=OFF -DAF_BUILD_DOCS=OFF -DAF_BUILD_FORGE=OFF -DBUILD_TESTING=OFF \
  -DAF_WITH_IMAGEIO=OFF -DAF_COMPUTE_LIBRARY="FFTW/LAPACK/BLAS"
cmake --build build && cmake --install build
```

`-include cstdint` is for GCC 15 and newer, which no longer include `<cstdint>` through other standard headers; older compilers ignore the difference. This ArrayFire takes its Fourier transforms from FFTW and its matrix products from OpenBLAS: they are ArrayFire's dependencies, not the Engine's. ArrayFire's other choice is Intel oneMKL, `-DAF_COMPUTE_LIBRARY=Intel-MKL` with oneMKL installed, as in the official installer for Windows; we have not tried that build on Linux. Then build with `./build.sh --engine -DArrayFire_DIR=$HOME/opt/ArrayFire-3.10.0/share/ArrayFire/cmake`, and run with `LD_LIBRARY_PATH=$HOME/opt/ArrayFire-3.10.0/lib`.

### Python 3.12 for scripting (Linux)

The Engine embeds Python 3.12. Scripts, the Python console and project environments also need a Python 3.12 on the system with its `venv` module; everything else in the Engine works without it. At start the Engine looks for `python3.12` on `PATH` and in `/usr/bin`, `/usr/local/bin` and `/opt/python3.12/bin`, and lists any other versions it finds as not usable. Install 3.12 next to the system Python (it does not replace `python3`):

```bash
# Ubuntu 24.04 and Debian 13
sudo apt-get install -y python3.12 python3.12-venv
# Ubuntu 22.04: from the deadsnakes PPA
sudo add-apt-repository ppa:deadsnakes/ppa && sudo apt-get install -y python3.12 python3.12-venv
# Arch Linux: the AUR package python312 (installs /usr/bin/python3.12)
sudo pacman -S --needed base-devel git tk
git clone https://aur.archlinux.org/python312.git && cd python312
makepkg -f && sudo pacman -U python312-3.12.*-x86_64.pkg.tar.zst
```

Where no package exists, build it from python.org into `/usr/local` (about 15 minutes; `altinstall` adds `python3.12` without touching `python3`). The build needs the development packages for OpenSSL, libffi, zlib, bzip2, xz, SQLite, readline and gdbm, or the matching Python modules are left out:

```bash
curl -LO https://www.python.org/ftp/python/3.12.16/Python-3.12.16.tar.xz
tar xf Python-3.12.16.tar.xz && cd Python-3.12.16
./configure --prefix=/usr/local --enable-shared --enable-optimizations --with-ensurepip=install \
  LDFLAGS="-Wl,-rpath,/usr/local/lib"
make -j"$(nproc)" && sudo make altinstall
python3.12 -c "import venv, ssl, sqlite3, ctypes"   # no output means the modules the Engine uses are there
```

Then press **Scan again** in the Engine's Python dialog, or restart the Engine.

### macOS packages

```bash
xcode-select --install
brew install arrayfire autoconf autoconf-archive automake bison cmake libtool ninja pkg-config
```

### Windows

Install Git, Visual Studio 2022 or 2026 with the C++ desktop workload, and the ArrayFire 3.10 Windows installer. Visual Studio 2026 needs CMake 4.2 or later. Run the build from the *Developer Command Prompt* of your Visual Studio so the scripts find the toolchain. `build.bat` and the Visual Studio presets take the newest Visual Studio installed; to choose another, configure a new build tree yourself with `-G "Visual Studio 17 2022"`.

Clone to an NTFS drive. On exFAT or FAT32, which many external drives use, Git refuses the repository (see [Troubleshooting](#troubleshooting)).

## Clone and set up

```powershell
git clone https://github.com/CYXWIZ-Lab/CYXWIZ.git
cd CYXWIZ
.\setup.bat          # Linux/macOS: chmod +x setup.sh build.sh && ./setup.sh
```

The setup script checks the toolchain, and clones and bootstraps vcpkg in the repository root when necessary. It takes vcpkg at the `builtin-baseline` commit in [vcpkg.json](vcpkg.json), which brings CMake 3.31 to build the libraries with. When the CMake you installed is 4.5 or newer, the build has vcpkg use its own, because `boost-locale` 1.89 does not configure with 4.5. A `vcpkg` folder you already have is left as it is, with a warning when it is at another commit. The script does not install the dependency manifest into a second global tree. The first CMake configure for a build directory validates the manifest and restores packages into that build tree. A populated vcpkg binary cache avoids rebuilding dependency sources, although restoring large cached packages can still take several minutes.

## Wrapper scripts

The root wrappers are the simplest build interface:

```powershell
# Windows: Debug Engine build with eight parallel jobs
.\build.bat --debug --engine -j 4

# Engine and Server Node in Release
.\build.bat -j 4

# Server Node GUI and daemon only
.\build.bat --server-node -j 4
```

```bash
# Linux or macOS
./build.sh --debug --engine -j 4
./build.sh --server-node -j 4
```

| Option | Effect |
| --- | --- |
| `--debug` | Debug instead of the default Release configuration |
| `--engine` | Configure the Engine and build only `cyxwiz-engine` |
| `--server-node` | Configure the Server Node and build `cyxwiz-server-gui` plus `cyxwiz-server-daemon` |
| `--build-dir PATH` | Reuse a compatible CMake tree or choose a custom build directory |
| `--clean` | Delete the wrapper build tree before configuring; only when a clean rebuild is necessary |
| `-j N` | Up to `N` parallel jobs, for the vcpkg libraries too; without it Windows uses 8 for CyxWiz, Linux/macOS auto-detect, and vcpkg uses every processor. To give the libraries another number, set `VCPKG_MAX_CONCURRENCY` |

Run `build.bat --help` or `./build.sh --help` for the summary. Wrapper builds use `build/<platform>-<configuration>`, such as `build/windows-debug`, `build/linux-release`, or `build/macos-debug`.

A cached verification can reuse the direct-preset `build` tree:

```powershell
.\build.bat --debug --engine --build-dir build -j 4
```

Only reuse a build tree configured with the same source directory, generator, architecture, and a compatible toolchain. Do not add `--clean` when the goal is to keep compiled objects.

## CMake build structure

The supported entry point is the root [CMakeLists.txt](CMakeLists.txt). Configure from the repository root (`-S .`); the root build resolves shared dependencies and options, then delegates through `add_subdirectory`:

```text
CMakeLists.txt                         root options, dependencies, output paths
├── cyxwiz-protocol/CMakeLists.txt     protobuf and gRPC contracts
├── cyxwiz-backend/CMakeLists.txt      computation backend library
├── cyxwiz-engine/CMakeLists.txt       Engine executable and Engine tests
├── cyxwiz-server-node/CMakeLists.txt  Server Node GUI, daemon, and tests
├── tests/CMakeLists.txt               shared backend tests and benchmarks
└── plugins/**/CMakeLists.txt          explicitly enabled or example plugins
```

Supporting files:

- [CMakePresets.json](CMakePresets.json): platform/configuration presets (`windows-debug`, `windows-release`, `linux-debug`, `linux-release`, `macos-debug`, `macos-release`) and the direct-preset build directory `build`;
- `cmake/Find*.cmake`: dependency discovery not covered by standard package configuration;
- [vcpkg.json](vcpkg.json): the normal dependency manifest;
- [vcpkg-ci.json](vcpkg-ci.json): the broader dependency-validation manifest used by CI;
- `vcpkg-ports/`: project-specific vcpkg overlays.

Do not configure a component directory such as `cyxwiz-engine/` by itself; component files consume targets and decisions made by the root build.

## Direct CMake and fast iteration

CMake has two phases: **configure** writes a build tree and stores `-DNAME=VALUE` options; **build** compiles targets from that tree.

Configure a focused Engine development tree once:

```powershell
cmake --preset windows-debug `
  -DCYXWIZ_BUILD_ENGINE=ON `
  -DCYXWIZ_BUILD_SERVER_NODE=OFF `
  -DCYXWIZ_BUILD_TESTS=OFF `
  -DCYXWIZ_ENABLE_ONNX=OFF `
  -DCYXWIZ_ENABLE_GGUF=OFF `
  -DCYXWIZ_ENABLE_PYTORCH=OFF `
  -DCYXWIZ_ENABLE_NCCL=OFF `
  -DCYXWIZ_BUILD_ASSISTANT_PLUGIN=OFF `
  -DCYXWIZ_BUILD_MUJOCO_PLUGIN=OFF
```

Then rebuild incrementally after edits:

```powershell
cmake --build --preset windows-debug --config Debug --target cyxwiz-engine --parallel 8
```

Do not pass `--clean`, and do not build every target when only the Engine changed. Reconfigure when changing `-D` options, the toolchain, or dependencies; CMake detects ordinary `CMakeLists.txt` changes itself.

The vcpkg binary cache and the CMake object tree solve different problems: the cache keeps third-party dependencies from being compiled again, and the configured `build/` tree keeps CyxWiz object files for incremental builds. Preserve both when you only want to re-verify.

`--parallel N` (or `-j N`) sets the number of build jobs. `--parallel 1` or MSBuild `/m:1` builds serially, which helps diagnose errors or limit memory, but is slow. Pick a count that suits your CPU cores and memory.

For a Release Engine, use `windows-release`, `--config Release`, and the `cyxwiz-engine` target. The Linux and macOS presets work the same way with Ninja (no `--config`).

Other useful builds:

```powershell
# Minimal capability build
cmake --preset windows-debug -DCYXWIZ_ENABLE_ONNX=OFF -DCYXWIZ_ENABLE_GGUF=OFF -DCYXWIZ_ENABLE_PYTORCH=OFF -DCYXWIZ_BUILD_ASSISTANT_PLUGIN=OFF -DCYXWIZ_BUILD_MUJOCO_PLUGIN=OFF
cmake --build --preset windows-debug

# Backend-only development without the Engine GUI (still needs ArrayFire)
cmake --preset windows-debug -DCYXWIZ_BUILD_ENGINE=OFF -DCYXWIZ_BUILD_SERVER_NODE=OFF -DCYXWIZ_BUILD_TESTS=ON
cmake --build --preset windows-debug
```

## Build options

Pass options at configure time as `-DOPTION=ON` or `-DOPTION=OFF`.

| Option | Default | Purpose |
| --- | --- | --- |
| `CYXWIZ_BUILD_ENGINE` | `ON` | Include the desktop Engine |
| `CYXWIZ_BUILD_SERVER_NODE` | `ON` | Include the Server Node |
| `CYXWIZ_BUILD_TESTS` | `ON` | Include test targets; disable only for a focused edit loop |
| `CYXWIZ_ENABLE_PYTHON` | `ON` | Embedded Python scripting when Python 3.12/3.13 is found |
| `CYXWIZ_ENABLE_CUDA` | `ON` | ArrayFire CUDA capability paths when dependencies are available |
| `CYXWIZ_ENABLE_OPENCL` | `ON` | ArrayFire OpenCL capability paths |
| `CYXWIZ_ENABLE_NCCL` | `ON` | Optional NCCL distributed GPU backend when its prerequisites are found |
| `CYXWIZ_ENABLE_ONNX` | `ON` | ONNX Runtime discovery and integration |
| `CYXWIZ_ENABLE_GGUF` | `ON` | llama.cpp/GGUF discovery and integration |
| `CYXWIZ_ENABLE_PYTORCH` | `ON` | LibTorch discovery and integration |
| `CYXWIZ_ENABLE_ASAN` | `OFF` | AddressSanitizer on supported toolchains |
| `CYXWIZ_ENABLE_TRACY` | `OFF` | Optional Engine profiling when Tracy is installed |
| `CYXWIZ_BUILD_ASSISTANT_PLUGIN` | `OFF` | Experimental assistant plugin |
| `CYXWIZ_BUILD_TEXT_RUNTIME` | `ON` | The text runtime module files (`cyxwiz-text-runtime/README.md`): a library of their own that computes a language model's scores, one file for each processor level. The configure step downloads a pinned ggml archive (35 MB, SHA-256 checked); offline, set `CYXWIZ_GGML_SOURCE_DIR` to a folder that holds that ggml's source. The processor files need nothing else. A file for graphics cards is built as well when a Vulkan SDK is found (`CYXWIZ_TEXT_RUNTIME_VULKAN`, `AUTO` by default, `OFF` to leave it out; `CYXWIZ_VULKAN_SDK` names the SDK's folder) |
| `CYXWIZ_BUILD_MUJOCO_PLUGIN` | `OFF` | Optional MuJoCo plugin. The configure step downloads MuJoCo 4.0.1 (pinned, SHA-256 checked); offline, or on macOS, set `MUJOCO_DIR` to an extracted 4.0.1 release with `include/mujoco/` and `lib/` (`mujoco.dll`/`.lib`, `libmujoco.so.4.0.1` or `libmujoco.4.0.1.dylib`; on macOS copy them out of `mujoco.framework`), plus the release's `LICENSE` and `THIRD_PARTY_NOTICES` (`.txt` on Windows; on macOS from the dmg's root): both ship with the plugin |

An `ON` capability request does not prove that a dependency, backend, or device is used at run time; check CMake's configure summary and the Engine's verified device routes. List every cached CyxWiz option with:

```powershell
cmake -LAH -N build | Select-String CYXWIZ_      # Linux/macOS: cmake -LAH -N build | grep CYXWIZ_
```

## ArrayFire discovery

If CMake cannot find ArrayFire, pass the directory that contains `ArrayFireConfig.cmake` (the Linux and macOS wrapper takes it too: `./build.sh --engine -DArrayFire_DIR=<dir>`). On Linux that is `share/ArrayFire/cmake` under the install prefix, for example `$HOME/opt/ArrayFire-3.10.0/share/ArrayFire/cmake` for the source build above:

```powershell
cmake --preset windows-debug -DArrayFire_DIR="C:\Program Files\ArrayFire\v3\cmake"
```

At run time, ArrayFire's libraries and the backend libraries you use must be on the platform library search path; on Windows this means `af.dll` and the selected backend DLLs. CPU compute in the Engine means ArrayFire CPU (`AF_BACKEND_CPU`); native C++ CPU fallback is a recorded compatibility/debug path, not the normal runtime. Check the resolved backend and physical device in **Preferences > Devices** and in runtime evidence; a GPU preference alone is not sufficient.

## Executables

A native build can produce:

- `cyxwiz-engine`: the desktop application;
- `cyxwiz-server-gui`: the Server Node graphical application;
- `cyxwiz-server-daemon`: the Server Node daemon;
- `cyxwiz-tests`: the Catch2 test executable (with `CYXWIZ_BUILD_TESTS=ON`).

Windows multi-configuration builds place them under `bin/Debug` or `bin/Release` inside the build tree (for example `build/bin/Debug` for direct presets or `build/windows-debug/bin/Debug` for the wrapper). Linux and macOS builds place them under the build tree's `bin/`.

## Tests

In the build folder of `build.bat` or `build.sh`:

```powershell
# the core tests
cmake --build build/windows-release --config Release --target cyxwiz-tests --parallel 4
ctest --test-dir build/windows-release -C Release -R CyxWizCoreTests --output-on-failure

# every test program
cmake --build build/windows-release --config Release --parallel 4
ctest --test-dir build/windows-release -C Release --output-on-failure
```

On Linux and macOS use `build/linux-release` or `build/macos-release`, without `--config Release` and `-C Release`. A tree you configured yourself needs `-DCYXWIZ_BUILD_TESTS=ON`. Every test program needs far more than the Engine alone: on a two-core Linux laptop another 4 hours and about 16 GB of disk space. Tests prove only the paths and device placements they exercise.

## Troubleshooting

When configuration fails:

1. read the first CMake error rather than the final summary;
2. confirm the vcpkg toolchain path exists (run the setup script again if not);
3. disable unavailable optional integrations;
4. confirm the compiler matches the generator the build tree was configured with;
5. set `ArrayFire_DIR` only when ArrayFire is installed.

On Linux and macOS, `build.sh` installs the vcpkg libraries with the project's overlay ports (`vcpkg-ports/`) and, on Linux, the triplet in `vcpkg-triplets/`, which forces `-include cstdint` for GCC 15 and newer (some pinned libraries, ONNX Runtime among them, use `uint32_t` without including `<cstdint>`) and builds Abseil as C++17 (GCC 16 defaults to C++20, and Abseil records the standard it was built with, which breaks the libraries that use it as C++17). Configuring by hand, pass the same folders as absolute paths, from the repository root `-DVCPKG_OVERLAY_PORTS=$PWD/vcpkg-ports -DVCPKG_OVERLAY_TRIPLETS=$PWD/vcpkg-triplets`: CMake keeps a relative path as given, and when a later build re-runs CMake by itself it does so from the build folder ("Overlay path .../build/linux-release/vcpkg-ports must be an existing directory").

A new Release tree of `build.bat` and `build.sh` gets the release libraries only (the triplets in `vcpkg-triplets/release-only/`): vcpkg builds every library twice otherwise, which took half as long again on the same computer, and 16 GB more disk space for gRPC alone. The `--debug` option builds both forms in its own tree. Configuring by hand, pass `-DVCPKG_OVERLAY_TRIPLETS=<repository>/vcpkg-triplets/release-only` for a tree you only build in Release. A tree that exists keeps the libraries it has.

Specific messages:

- **"The ArrayFire in ... brings its own fmt.dll"**, or a program that stops with "entry point not found" (0xC0000139): ArrayFire 3.10.1 for Windows is installed. Its `fmt.dll` and `spdlog.dll` have the names of the Engine's and other versions, and Windows loads the Engine's for both. Uninstall it, install [ArrayFire 3.10.0](https://arrayfire.gateway.scarf.sh/windows/3.10.0/ArrayFire.exe) and build again; the libraries vcpkg has built are kept. A tree that was built with the other ArrayFire needs its own code compiled again, which a plain build does not see: `cmake --build build/windows-release --config Release --clean-first --target cyxwiz-engine --parallel 4` keeps the libraries.
- **"error: building <library> failed with: BUILD_FAILED"** on a drive that is nearly full: vcpkg does not say that the space ran out, and offers to report a bug. `build.bat` and `build.sh` name the free space when it is low. Free some and run the same command again; the libraries built so far are kept.
- **"Download failed"** or **"curl: (22) The requested URL returned error: 429"** while a library is built: the server that holds its source refused for a while, or the connection dropped. Wait a few minutes and run the same command again; the libraries built so far are kept. `build.bat` and `build.sh` name the library.
- **"detected dubious ownership in repository"** from Git on Windows: the drive is exFAT or FAT32, which record no owner. Clone to an NTFS drive, or run the `git config --global --add safe.directory <path>` line Git prints.
- **"could not find any instance of Visual Studio"** after vcpkg has built its libraries: the build tree asks for a Visual Studio that is not installed. Run `build.bat --clean`; the libraries come back from vcpkg's cache.
- **"building boost-locale:x64-windows failed with: BUILD_FAILED"**, with "source_group ... is not a prefix of file" in its log: vcpkg is newer than the project's libraries and used CMake 4.5. Run `git -C vcpkg checkout 594ad8871e1e8e45f8e626c015fd611163430207`, then `vcpkg\bootstrap-vcpkg.bat` (`./vcpkg/bootstrap-vcpkg.sh` on Linux and macOS), and build again with `--clean`.
- **"CMake was unable to find a build program corresponding to "Ninja""** right after `-- Running vcpkg install - failed`: not a Ninja problem. A vcpkg library failed to build; scroll up to `error: building <library>:x64-linux failed` and read the log it names under `vcpkg/buildtrees/<library>/`.
- **"'partial_ordering' has not been declared in 'std'"** in `absl/types/compare.h` while building ONNX Runtime: Abseil was built as C++20 (GCC 16's default) without the project triplet. Build through `build.sh`, or pass `-DVCPKG_OVERLAY_TRIPLETS=$PWD/vcpkg-triplets`; vcpkg then rebuilds the libraries once.
- **Arch: "invalid or corrupted package (PGP signature)"**: the package keyring is older than the package. Run `sudo pacman -Sy archlinux-keyring`, then `sudo pacman -Syu`.
- **Arch: before a full update that changes the kernel**, run `sudo mkinitcpio -P` once and make sure it ends without `ERROR`. If `/etc/mkinitcpio.conf` is damaged, the update installs the new kernel without the startup image it needs, and the next boot stops with "Kernel panic ... unable to mount root fs". To recover: boot the Arch install medium, `mount` the system and its `/boot`, `arch-chroot` in, move the damaged file aside, `pacman -S mkinitcpio` (which restores the default file and builds the image), then `grub-mkconfig -o /boot/grub/grub.cfg` and reboot.
- **Slow ArrayFire download**: see [ArrayFire from source](#arrayfire-from-source-linux).

For reproducible problems, follow [SUPPORT.md](SUPPORT.md).
