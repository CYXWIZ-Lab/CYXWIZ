#!/usr/bin/env python3
"""Text is written through one interface, and each side stays on its side
(ctest: text_runtime_boundary_check).

    python check_text_runtime_boundary.py <source root>

The Engine writes text through TextRuntime
(cyxwiz-engine/src/core/text_runtime/text_runtime.h). What computes the scores
behind it can change without the callers changing. The rules that keep it so:

1. text_runtime.h includes standard headers only: a caller that includes it
   learns nothing of the layers, of ArrayFire or of another library.
2. No source of the Engine or of the backend includes a ggml or llama.cpp
   header: a file named ggml*, llama* or gguf, or any file in a folder named
   ggml or llama.cpp. Such a library is used only inside a module of its own
   (cyxwiz-text-runtime/), behind a C interface.
3. No source of that module includes ArrayFire, the backend or the Engine.
   Nothing is checked while the module's folder does not exist.

The check reads #include lines as text: it does not follow #if, and a header
of the Engine's own must not take one of those names. The Server Node has its
own use of llama.cpp and is not part of this check.
"""
import re
import sys
from pathlib import Path

INTERFACE = "cyxwiz-engine/src/core/text_runtime/text_runtime.h"
ENGINE_SIDE = ("cyxwiz-engine", "cyxwiz-backend")
MODULE = "cyxwiz-text-runtime"
SOURCES = {".h", ".hh", ".hpp", ".hxx", ".c", ".cc", ".cpp", ".cxx", ".cu", ".inl", ".ipp", ".mm"}
INCLUDE = re.compile(r'^[ \t]*#[ \t]*include[ \t]*([<"])([^>"]+)[>"]', re.M)
OTHER_LIBRARY = re.compile(r"(^|/)((ggml|llama)[^/]*\.(h|hh|hpp|hxx)|gguf\.(h|hh|hpp|hxx)|(ggml|llama\.cpp)/.+)$", re.I)
ENGINE_HEADER = re.compile(r"^(arrayfire\.h|af/|cyxwiz/|core/|gui/|algorithms/|plugin/)")


def includes(path):
    return INCLUDE.findall(path.read_text(encoding="utf-8", errors="replace"))


def sources(folder):
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.rglob("*") if p.suffix in SOURCES and p.is_file())


def problems(root):
    found = []
    interface = root / INTERFACE
    if not interface.is_file():
        return [f"{INTERFACE} is missing"]
    for mark, name in includes(interface):
        if mark != "<" or "/" in name or "." in name:
            found.append(f"{INTERFACE} includes {name}: only standard headers belong in the interface")
    for side in ENGINE_SIDE:
        for path in sources(root / side):
            for _, name in includes(path):
                if OTHER_LIBRARY.search(name.replace("\\", "/")):
                    found.append(f"{path.relative_to(root).as_posix()} includes {name}: "
                                 f"only {MODULE}/ may use that library")
    for path in sources(root / MODULE):
        for _, name in includes(path):
            if ENGINE_HEADER.search(name):
                found.append(f"{path.relative_to(root).as_posix()} includes {name}: "
                             f"the module must not know the Engine or ArrayFire")
    return found


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    found = problems(Path(sys.argv[1]).resolve())
    for line in found:
        print(line)
    print(f"text runtime boundary: {len(found)} problem(s)")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
