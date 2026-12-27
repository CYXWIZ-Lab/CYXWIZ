# SPDX-License-Identifier: Apache-2.0
"""Scores each case of test_table_package with the package's own program, and
compares the result with the Engine's answers.

    python -I check_table_package.py <build>/oracle/table_package

A case is a folder with a package, files of new rows and case.json, which holds
the inputs, the file to write, what the program must say, and either the
Engine's table (expected.parquet) or the reason the program must refuse with.
Each package runs in a copy outside the build folder, as a process of its own
that cannot use the network and finds nothing of the Engine. Numbers may differ
by 1e-6 and the largest difference is printed; types, text, whole numbers and
missing values must be the same.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import duckdb  # noqa: F401  (a missing package fails here, by name)
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

TOLERANCE = 1e-6
REPOSITORY = Path(__file__).resolve().parents[3]

# Runs the program named by its first argument, and stops it at its first use
# of the network.
WITHOUT_NETWORK = """
import runpy, sys

def refuse(event, arguments):
    if event in ("socket.bind", "socket.connect", "socket.getaddrinfo", "socket.gethostbyname", "socket.sendto"):
        raise SystemExit("the package used the network: " + event)

sys.addaudithook(refuse)
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""


class Failure(Exception):
    pass


def require(condition: bool, what: str) -> None:
    if not condition:
        raise Failure(what)


def environment(build: Path) -> dict[str, str]:
    """This process's, with no Python setting and no folder of the repository or the build."""
    kept = {name: value for name, value in os.environ.items() if not name.upper().startswith(("PYTHON", "CYXWIZ"))}
    folders = []
    for folder in filter(None, kept.get("PATH", "").split(os.pathsep)):
        place = Path(folder).resolve()
        if not {REPOSITORY, build} & {place, *place.parents}:
            folders.append(folder)
    kept["PATH"] = os.pathsep.join(folders)
    return kept


def files_in(folder: Path) -> dict[str, bytes]:
    return {str(file.relative_to(folder)): file.read_bytes() for file in sorted(folder.rglob("*")) if file.is_file()}


def read_output(path: Path, expected: pa.Table) -> pa.Table:
    if path.suffix == ".parquet":
        return pq.read_table(path)
    return pacsv.read_csv(path, convert_options=pacsv.ConvertOptions(
        column_types={field.name: field.type for field in expected.schema}, null_values=[""], strings_can_be_null=True))


def numbers(values: pa.ChunkedArray) -> np.ndarray:
    return values.cast(pa.float64()).fill_null(np.nan).to_numpy()


def difference(name: str, expected: pa.ChunkedArray, found: pa.ChunkedArray, text_file: bool) -> float:
    """The largest difference of two columns; a Failure when more than their numbers differ."""
    require(found.type == expected.type, f"column '{name}' is {found.type}, and {expected.type} in the Engine")
    if not pa.types.is_floating(expected.type):
        ours, theirs = found.to_pylist(), expected.to_pylist()
        for row, (one, other) in enumerate(zip(ours, theirs)):
            require(one == other, f"column '{name}', row {row}: {one!r}, and {other!r} in the Engine")
        return 0.0
    if not text_file:  # a CSV file has one empty cell for both a missing value and NaN
        require(pc.is_null(found).to_pylist() == pc.is_null(expected).to_pylist(),
                f"column '{name}': other cells are missing than in the Engine")
    ours, theirs = numbers(found), numbers(expected)
    require(bool(np.array_equal(np.isnan(ours), np.isnan(theirs))), f"column '{name}': other cells are empty than in the Engine")
    held = ~np.isnan(theirs)
    ours, theirs = ours[held], theirs[held]
    apart = np.abs(np.subtract(ours, theirs, out=np.zeros_like(ours), where=ours != theirs))  # an infinity equals itself
    largest = float(apart.max(initial=0.0))
    require(largest <= TOLERANCE, f"column '{name}' differs by {largest:.3g}")
    return largest


def check(case: Path, work: Path) -> str:
    """Runs one case in `work`, and says how close it came."""
    shutil.copytree(case, work)
    asked = json.loads((work / "case.json").read_text(encoding="utf-8"))
    package = files_in(work / "package")
    arguments = [part for text in asked["inputs"] for part in ("--input", text)] + ["--output", asked["output"]]
    if asked["columns"]:
        arguments += ["--columns", asked["columns"]]
    ran = subprocess.run(
        [sys.executable, "-I", "-c", WITHOUT_NETWORK, str(Path("package") / "predict.py"), *arguments],
        cwd=work, env=environment(case.resolve().parents[2]), capture_output=True, text=True, encoding="utf-8",
        errors="replace", timeout=300, check=False)
    said = ran.stdout + ran.stderr
    require("Traceback" not in said, f"the program broke off:\n{said}")
    require(files_in(work / "package") == package, "the program changed its own folder")
    output = work / asked["output"]
    if "refused" in asked:
        require(ran.returncode == 1 and asked["refused"] in ran.stderr and len(ran.stderr.strip().splitlines()) == 1,
                f"it should refuse with \"{asked['refused']}\", and ended with {ran.returncode}:\n{said}")
        require(not output.exists(), "it refused, and wrote a file")
        return "refused as it should be"
    require(ran.returncode == 0, f"the program ended with {ran.returncode}:\n{said}")
    for part in asked["says"]:
        require(part in ran.stdout, f"the program does not say \"{part}\":\n{said}")

    expected = pq.read_table(work / asked["expected"])
    found = read_output(output, expected)
    require(found.column_names == expected.column_names,
            f"the columns are {found.column_names}, and {expected.column_names} in the Engine")
    require(found.num_rows == expected.num_rows, f"{found.num_rows} rows, and {expected.num_rows} in the Engine")
    prediction = json.loads(package["plan.json"])["output"]["prediction"]
    without = pc.sum(pc.is_null(expected.column(prediction), nan_is_null=True)).as_py() or 0  # an answer may be text
    require(f", {expected.num_rows - without} scored, {without} without a prediction" in ran.stdout,
            f"the program counts its answers another way:\n{said}")
    text_file = output.suffix != ".parquet"
    apart = {name: difference(name, expected.column(name), found.column(name), text_file) for name in expected.column_names}
    largest = max(apart, key=apart.get)
    return (f"{found.num_rows} rows, {found.num_columns} columns, largest difference {apart[largest]:.3g}"
            + (f" (column '{largest}')" if apart[largest] > 0 else ""))


def main() -> int:
    if len(sys.argv) != 2:
        sys.exit("usage: check_table_package.py <folder of cases>")
    cases = sorted(path.parent for path in Path(sys.argv[1]).glob("*/case.json"))
    if not cases:
        sys.exit(f"{sys.argv[1]} holds no case: run test_table_package first")
    sys.stdout.reconfigure(errors="backslashreplace")  # what a program said may hold any letter
    failures = 0
    with tempfile.TemporaryDirectory(prefix="table_package_") as scratch:
        for case in cases:
            try:
                print(f"  ok   {case.name}: {check(case, Path(scratch) / case.name)}")
            except Failure as failure:
                failures += 1
                print(f"  FAIL {case.name}: {failure}")
    print(f"table package, its own programs: {len(cases)} cases, {failures} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
