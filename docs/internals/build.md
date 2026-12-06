---
title: Build the Engine quickly from source
description: Configure and build the Engine with the committed presets, and keep full builds and rebuilds short.
type: how-to
area: internals
audience: contributor
status: experimental
since: 1.0.8
owner: internals
last_reviewed: 2026-12-06
related: []
---

Use this when you build the Engine, its tests or the server node from a
clone and want the shortest full build and rebuild.

## Before you start

- Follow `INSTALL.md` for the compiler, vcpkg and ArrayFire.
- On Windows, open a **Developer PowerShell for VS**: the Ninja presets call
  `cl.exe` and `ninja` from the Visual Studio command-line environment.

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
  projects MSBuild builds at once; Ninja builds also run at most
  `CYXWIZ_LINK_JOBS` (2) links at once.

## Steps

1. Configure with a Ninja preset from the repository root:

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

   Ninja runs at most `CYXWIZ_COMPILE_JOBS` compiles and two links at once.
   To give the build more or fewer processors, configure with
   `-DCYXWIZ_COMPILE_JOBS=<n>`.
3. Optional: build one target and what it needs, for example
   `cmake --build --preset windows-dev-ninja --target test_oracle_data`.
4. Run the tests from the build folder:

   ```powershell
   ctest --test-dir build-dev -C Release -L oracle -L cpu
   ```

The Visual Studio presets (`windows-release`, `windows-debug`) stay for the
IDE. From the command line, build a Visual Studio tree with MSBuild's
`-m` (several projects at once): the compiler cap holds across them.

```powershell
msbuild build\CyxWiz.slnx -m -p:Configuration=Release
```

Optional: start a long build at a lower priority so the desktop stays
responsive, for example `start /BELOWNORMAL /WAIT cmake --build --preset windows-dev-ninja`
from a Command Prompt.

## Keep rebuilds short

- Change a header only when you need to: a header that many sources include
  rebuilds all of them.
- A change to a library source (the Engine's, the training core's) compiles
  one file and then relinks every test that links the library, about 300.
  On a machine with memory to spare, `-DCYXWIZ_LINK_JOBS=4` runs four links
  at once and cuts such a rebuild by about a quarter.
- Build only what you test: `--target <test>` builds that test and the
  libraries it needs.
- Add a new Engine source to `ENGINE_SOURCES` in
  `cyxwiz-engine/CMakeLists.txt`, not to a test: the test links
  `cyxwiz-engine-lib` and gets it from there.
- A test that needs a source compiled with its own definitions lists only
  that source and defines the macro on the test target.

## If something goes wrong

**`'cl' is not recognized` or `No CMAKE_CXX_COMPILER could be found`**: the
shell is not a Developer PowerShell for VS. Open one and configure again.

**A test fails to link with `unresolved external symbol`**: the source that
defines the symbol is not in the Engine's sources. Add it to `ENGINE_SOURCES`
(or to the library that owns it), not to the test.
