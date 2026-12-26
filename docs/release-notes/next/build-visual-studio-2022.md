kind: changed
area: internals
page: internals/build-from-source.md

Building from source works with Visual Studio 2022 as well as 2026: `setup.bat`, `build.bat` and the Visual Studio presets take the newest one installed. `setup.bat` names the version it found, sees a Python 3.12 or 3.13 that only the `py` launcher knows, and stops when vcpkg could not be fetched. `setup.sh` sees a Python 3.12 or 3.13 installed next to a newer `python3`. `-j N` limits the vcpkg libraries too, and a library's build files are removed once it is installed, so the first build needs much less disk space.

`setup.bat` and `setup.sh` now take vcpkg at the commit the project's libraries are pinned to. Before, they took the newest vcpkg, whose CMake 4.5 stopped a first build at `boost-locale`. An installed CMake 4.5 or newer no longer stops it there either: vcpkg then builds the libraries with its own CMake. DuckDB builds with the newest Visual Studio 2026 compilers (MSVC 14.52), which refused the version the project uses.

`build.bat` and `build.sh` build the release libraries only for a new Release build folder: before, vcpkg built every library twice, for Debug too, which took half as long again and much more disk space. A build folder that exists keeps its libraries, and `--debug` gets both forms. Both warn when a first build starts with less than 25 GB free, and say how little space is left when configuring fails on a nearly full drive. `build.sh` also shows its help when configuring or building fails; it ended without a word before.

Configuring on Windows no longer stops on a computer without the `openssl` program on its `PATH`: the build finds the one Git for Windows brings, and leaves out the one installer test that needs it when there is none. It also configures with the ArrayFire 3.10.1 Windows installer, whose libraries carry another configuration name than those of 3.10.0 ("IMPORTED_IMPLIB not set for imported target ArrayFire::af").

`build.bat` no longer stops after configuring when it runs before 10 in the morning ("Invalid number. Numeric constants are either decimal ..."), and the times it shows are right: they counted a minute as 100 seconds.
