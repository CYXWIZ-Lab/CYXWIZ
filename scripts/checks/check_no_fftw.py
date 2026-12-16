#!/usr/bin/env python3
"""CyxWiz does not link FFTW: its Fourier transforms run on ArrayFire.

FFTW (GNU GPL) was linked by the audio code until it moved onto ArrayFire.
This check reads the given binaries (cyxwiz-backend and the Engine, or any
other CyxWiz program or library) and fails when one of them names FFTW among
the libraries it loads or imports a symbol from it:

  - Windows: `dumpbin /dependents /imports` (run it from a Visual Studio
    developer prompt, or give the tool with --dumpbin),
  - Linux: `objdump -p` (NEEDED) and `nm -D --undefined-only`,
  - macOS: `otool -L` and `nm -u`.

ArrayFire itself is not checked: an ArrayFire built against FFTW (Homebrew's,
or a source build with its FFTW/LAPACK/BLAS option) carries FFTW as its own
dependency, and the third-party notices say so.

It exits 77 (ctest's skip) when the tool it needs is missing.

Usage: check_no_fftw.py <binary>... [--dumpbin PATH]
Example (Windows): check_no_fftw.py build-ninja/bin/Release/cyxwiz-backend.dll
                   build-ninja/bin/Release/cyxwiz-engine.exe
Example (Linux):   check_no_fftw.py build/lib/libcyxwiz-backend.so build/bin/cyxwiz-engine
"""

from __future__ import annotations

import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

# A library name (fftw3.dll, libfftw3f.so.3, libfftw3.3.dylib) or an FFTW
# function (fftw_plan_dft_r2c_1d, fftwf_execute). Not FftWindow and the like:
# FFTW's names are lower case with an underscore after the prefix.
LIBRARY = re.compile(r"(^|[\\/\s])(lib)?fftw3[a-z_]*[.\d]*\.(dll|so|dylib)", re.IGNORECASE)
SYMBOL = re.compile(r"\bfftw[fl]?_[a-z0-9_]+")


class ToolMissing(RuntimeError):
    pass


def run(command: list[str]) -> str:
    if not shutil.which(command[0]) and not Path(command[0]).is_file():
        raise ToolMissing(f"{command[0]} not found")
    result = subprocess.run(command, capture_output=True, text=True, errors="replace")
    if result.returncode != 0:
        raise RuntimeError(f"{' '.join(command)} failed ({result.returncode}): {result.stderr.strip()[:400]}")
    return result.stdout


def listings(binary: Path, dumpbin: str | None) -> str:
    system = platform.system()
    if system == "Windows":
        tool = dumpbin or shutil.which("dumpbin")
        if not tool:
            raise ToolMissing("dumpbin not found: run from a Visual Studio developer prompt or pass --dumpbin")
        return run([tool, "/nologo", "/dependents", "/imports", str(binary)])
    if system == "Darwin":
        return run(["otool", "-L", str(binary)]) + run(["nm", "-u", str(binary)])
    return run(["objdump", "-p", str(binary)]) + run(["nm", "-D", "--undefined-only", str(binary)])


def main(argv: list[str]) -> int:
    dumpbin = None
    if "--dumpbin" in argv:
        at = argv.index("--dumpbin")
        dumpbin = argv[at + 1]
        del argv[at : at + 2]
    binaries = [Path(a) for a in argv]
    if not binaries:
        print(__doc__)
        return 2
    problems = 0
    for binary in binaries:
        if not binary.is_file():
            print(f"FAIL {binary}: no such file")
            problems += 1
            continue
        try:
            text = listings(binary, dumpbin)
        except ToolMissing as missing:
            print(f"skipped: {missing}")
            return 77
        libraries = sorted({m.group(0).strip(" \\/") for m in LIBRARY.finditer(text)})
        symbols = sorted(set(SYMBOL.findall(text)))
        if libraries or symbols:
            problems += 1
            shown = ", ".join(libraries + symbols[:8]) + (" ..." if len(symbols) > 8 else "")
            print(f"FAIL {binary}: links FFTW ({shown})")
        else:
            print(f"ok   {binary}: no FFTW library or symbol")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
