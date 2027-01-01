# SPDX-License-Identifier: Apache-2.0
"""Scores each case of test_table_package with the package's own program, and
compares the result with the Engine's answers.

    python -I check_table_package.py <build>/oracle/table_package
    python -I check_table_package.py <build>/oracle/table_package <case> <package>

The second form scores one case with another package of its graph, the one the
Engine's --export-package command wrote.

A case is a folder with a package, files of new rows and case.json, which holds
the inputs, the file to write, what the program must say, and either the
Engine's table (expected.parquet) or the reason the program must refuse with.
Each package runs in a copy outside the build folder, as a process of its own
that cannot use the network and finds nothing of the Engine. Numbers may differ
by 1e-6 and the largest difference is printed; types, text, whole numbers and
missing values must be the same.

What no answer shows is checked on the programs' own functions, as they stand in
the repository: how often a file is read, what stays in memory, what a failure
leaves on the disk.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import tracemalloc
import weakref
from pathlib import Path
from unittest import mock

import duckdb  # noqa: F401  (a missing package fails here, by name)
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

TOLERANCE = 1e-6
REPOSITORY = Path(__file__).resolve().parents[3]

sys.dont_write_bytecode = True  # nothing is left beside the programs
sys.path.insert(0, str(REPOSITORY / "cyxwiz-engine" / "python_tools" / "table_package"))
import predict  # noqa: E402
import prepare  # noqa: E402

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


def check(case: Path, work: Path, other_package: Path | None = None) -> str:
    """Runs one case in `work`, with `other_package` in place of its own when there is one, and says how close it came."""
    shutil.copytree(case, work)
    if other_package:
        shutil.rmtree(work / "package")
        shutil.copytree(other_package, work / "package")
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
    require(not list(work.glob("*.partial*")), "the program left a file it had not finished")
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


# ---- The programs' own functions --------------------------------------------------


def source_of(columns: dict[str, str]) -> dict:
    """A plan's Data Input with these columns, by name and type."""
    csv = {"delimiter": ",", "quote": '"', "header": True, "decimal": ".", "skip_rows": 0, "missing": ["", "NA"]}
    return {"id": "n1", "name": "Rows", "marks": False, "csv": csv, "columns": [list(one) for one in columns.items()], "answer": []}


def refusal_of(source: dict, file: Path) -> str:
    try:
        prepare.read_source(source, str(file))
    except prepare.PackageError as error:
        return str(error)
    raise Failure(f"{file.name} was read, and it should be refused")


def check_reads(work: Path) -> str:
    """However many columns a CSV file has and whichever do not fit their types, it is read three times at most."""
    names = [f"c{i}" for i in range(64)]
    source = source_of(dict.fromkeys(names, "int16"))
    fits, wide = work / "fits.csv", work / "wide.csv"
    cells = dict.fromkeys(names, "1") | {"c5": "70000", "c40": "2.5", "c41": "5.0", "c42": "", "c43": str(2 ** 63), "c44": " 7"}
    fits.write_text("\n".join([",".join(names), ",".join("2" for _ in names)]) + "\n", encoding="utf-8")
    wide.write_text("\n".join([",".join(names), ",".join(cells.values()), ",".join("2" for _ in names)]) + "\n", encoding="utf-8")
    with mock.patch.object(pacsv, "read_csv", wraps=pacsv.read_csv) as read:
        prepare.read_source(source, str(fits))
        require(read.call_count == 1, f"a file that fits is read {read.call_count} times")
        read.reset_mock()
        (rows, _), _, decimals = prepare.read_source(source, str(wide))
        reads = read.call_count
    require(reads <= 3, f"the file is read {reads} times")
    found = {name: (str(rows.column(name).type), rows.column(name).to_pylist()) for name in ("c0", *list(cells)[40:45], "c5")}
    expected = {"c0": ("int16", [1, 2]), "c40": ("double", [2.5, 2.0]), "c41": ("int16", [5, 2]), "c42": ("int16", [None, 2]),
                "c43": ("uint64", [2 ** 63, 2]), "c44": ("int16", [7, 2]), "c5": ("int64", [70000, 2])}
    require(found == expected, f"the columns are {found}")
    require(len(decimals) == 1 and "'c40' of 'Rows'" in decimals[0], f"it says {decimals}")
    return f"64 columns, four of them no 16-bit whole number as they stand, in {reads} reads"


def check_texts_as_written(work: Path) -> str:
    """A column whose type was chosen to read texts keeps the word "nan", and another column's is a missing value."""
    source = source_of({"said": "string", "also": "string", "code": "string", "n": "int64"})
    source["csv"].update(missing=["", "nan", "?"], as_written=["said", "code"], missing_as_written=["?", ""])
    (work / "rows.csv").write_text("said,also,code,n\nmu naf,x,007,1\nnan,nan,010,nan\n,?,3,3\n?,,4,4\n", encoding="utf-8")
    (table, _), _, _ = prepare.read_source(source, str(work / "rows.csv"))
    found = {name: table.column(name).to_pylist() for name in ("said", "also", "code", "n")}
    require(found == {"said": ["mu naf", "nan", None, None], "also": ["x", None, None, None], "code": ["007", "010", "3", "4"],
                      "n": [1, None, 3, 4]}, f"the texts are read as {found}")
    return "the word nan in a column of texts, and the missing cells beside it"


def check_whole_numbers(work: Path) -> str:
    """Whole numbers that a Parquet file holds as doubles are whole again, unless a double may have changed them."""
    file = work / "rows.parquet"
    pq.write_table(pa.table({
        "fits": pa.array([1.0, float("nan"), None]), "wider": pa.array([70000.0, 1.0, 2.0]), "none": pa.array([float("nan")] * 3),
        "halves": pa.array([0.5, 1.0, 2.0]), "huge": pa.array([2.0 ** 53, 1.0, 2.0]),
        "unsigned": pa.array([2 ** 63, 1, 2], pa.uint64())}), file)
    recorded = {"fits": "int8", "wider": "int16", "none": "int8", "halves": "int32", "huge": "int64", "unsigned": "int64"}
    (rows, _), _, decimals = prepare.read_source(source_of(recorded), str(file))
    found = {name: (str(rows.column(name).type), rows.column(name).to_pylist()) for name in recorded}
    expected = {"fits": ("int8", [1, None, None]), "wider": ("int64", [70000, 1, 2]), "none": ("int8", [None] * 3),
                "halves": ("double", [0.5, 1.0, 2.0]), "huge": ("double", [2.0 ** 53, 1.0, 2.0]),
                "unsigned": ("uint64", [2 ** 63, 1, 2])}
    require(found == expected, f"the columns are {found}")
    require([line.split(" ", 1)[0] for line in decimals] == ["'halves'", "'huge'"], f"it says {decimals}")
    return "whole again, or decimals with a sentence for each"


def check_misfits(work: Path) -> str:
    """A cell that cannot be read is told with its own column, and a time with the unit the training data had."""
    file = work / "rows.csv"
    names = [f"c{i}" for i in range(9)]
    file.write_text(",".join(names) + "\n" + ",".join("many" if name == "c6" else "2.5" for name in names) + "\n", encoding="utf-8")
    said = refusal_of(source_of(dict.fromkeys(names, "int64")), file)
    require("column 'c6' holds 'many', and the training data held numbers there" in said, said)
    file.write_text("seen\n2024-01-01 10:00:00\n2024-01-01 10:00:00.5\n", encoding="utf-8")
    said = refusal_of(source_of({"seen": "timestamp[s]"}), file)
    require("'2024-01-01 10:00:00.5', and the training data held dates and times in whole seconds there" in said, said)
    return "the column, the value and what the training data held"


def check_header_alone(work: Path) -> str:
    """A CSV file with column names and no row is a table without rows."""
    file = work / "rows.csv"
    file.write_text("a,b\n", encoding="utf-8")
    (rows, _), _, decimals = prepare.read_source(source_of({"a": "int64", "b": "string"}), str(file))
    require(rows.num_rows == 0 and rows.schema.types == [pa.int64(), pa.string()] and not decimals, f"it is read as {rows.schema}")
    return "no row, and the columns in their types"


def check_forest_memory(work: Path) -> str:
    """A tree of a forest is given its features by their places, not a copy of the table."""
    rows, held, given = 20_000, 10, 100
    table = pa.table({f"x{i}": np.linspace(-1.0, 1.0, rows) * (1 if i == 3 else -1) for i in range(held)})
    leaf = {"is_leaf": True, "feature_index": -1, "threshold": 0.0, "left_child": -1, "right_child": -1}
    nodes = [{"is_leaf": False, "feature_index": 13, "threshold": 0.0, "left_child": 1, "right_child": 2, "predicted_class": 0},
             {**leaf, "predicted_class": 0}, {**leaf, "predicted_class": 1}]
    tree = {"feature_indices": [i % held for i in range(given)], "model": {"nodes": nodes}}
    fitted = {"model_type": "RandomForestClassifier",
              "model": {"class_labels": ["low", "high"], "numeric_labels": False, "feature_names": table.column_names,
                        "trees": [tree] * 3}}
    tracemalloc.start()
    try:
        told = prepare._tree_answers({"node": "Forest", "column": "told"}, fitted, table).column("told").to_numpy()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    require(set(told[:rows // 2]) == {"low"} and set(told[rows // 2:]) == {"high"}, "the forest's answers are other ones")
    copy = rows * given * 8
    require(peak < copy / 2, f"it takes {peak / 2 ** 20:.1f} MB, and a tree's own copy of the table is {copy / 2 ** 20:.1f} MB")
    return f"{peak / 2 ** 20:.1f} MB, where a tree's own copy of the table is {copy / 2 ** 20:.1f} MB"


def check_output_kept(work: Path) -> str:
    """A write that fails leaves the file that was there, and nothing beside it."""
    target = work / "predictions.csv"
    target.write_text("old", encoding="utf-8")
    table = pa.table({"risk": [0.5]})

    def full_disk(_, path):
        Path(path).write_text("half", encoding="utf-8")
        raise OSError("no space left")

    with mock.patch.object(pacsv, "write_csv", full_disk):
        try:
            predict._write(table, str(target))
        except OSError:
            pass
        else:
            raise Failure("a write that failed is no failure")
    require(target.read_text(encoding="utf-8") == "old", "the old file is gone")
    predict._write(table, str(target))
    require(pacsv.read_csv(target).column("risk").to_pylist() == [0.5], "the new file is not written")
    require([file.name for file in work.iterdir()] == [target.name], "another file is left beside it")
    return "the old file, then the new one"


def check_tables_released(work: Path) -> str:
    """A table is let go after the last step that reads it."""
    file = work / "rows.csv"
    file.write_text("a\n1\n2\n", encoding="utf-8")
    steps = [{"id": f"n{i}", "node": f"Step {i}", "kind": "rename", "input": f"n{i - 1}", "names": {}} for i in range(2, 6)]
    plan = {"sources": [source_of({"a": "int64"})], "steps": steps, "output": {"step": "n5", "prediction": "a", "answer": []}}
    read, kept = [], []
    renamed = prepare._renamed

    def watched(step, table):
        kept.extend(f"{step['node']}, table {i}" for i, seen in enumerate(read) if seen() is not None)
        read.append(weakref.ref(table))
        return renamed(step, table)

    with mock.patch.object(prepare, "_renamed", watched):
        result = prepare.run_steps(plan, str(work), {"Rows": str(file)})
    require(result.table.column("a").to_pylist() == [1, 2] and len(read) == 4, "the steps did not run")
    require(not kept, f"tables that no step reads again are still held at {kept}")
    return "one table held at a time in a chain of four steps"


def check_faulty_library(work: Path) -> str:
    """A PyArrow that fills another row than the missing one is refused before a row is read."""
    folder = work / "package"
    folder.mkdir()
    (folder / "plan.json").write_text(
        json.dumps({"format": "cyxwiz_table_package", "version": 1, "duckdb": prepare.duckdb.__version__}), encoding="utf-8")
    require(prepare.fills_the_missing_cell(), f"PyArrow {pa.__version__} here fills another row than the missing one")
    prepare.load_plan(str(folder))
    right = prepare.pc.fill_null

    def wrong_for(faulty):
        """fill_null as 21.0.0 has it on Windows, for the types `faulty` takes.

        It makes [1, -1, 3, 0, 5, 6] of [1, 2, 3, None, 5, 6]: the second row is
        filled, and the missing one is left at zero.
        """
        def fill_null(values, fill):
            if not faulty(values.type):
                return right(values, fill)
            cells = values.to_pylist()
            return pa.array([fill if place == 1 else 0 if cell is None else cell for place, cell in enumerate(cells)], values.type)

        return fill_null

    # Whole numbers alone show the fault in 21.0.0's short columns; one that is
    # in the decimals alone must be seen as well.
    for held, faulty in (("whole numbers", pa.types.is_integer), ("decimals", pa.types.is_floating)):
        with mock.patch.object(prepare.pc, "fill_null", wrong_for(faulty)):
            try:
                prepare.load_plan(str(folder))
            except prepare.PackageError as error:
                require("another row than the missing one" in str(error), f"it says: {error}")
            else:
                raise Failure(f"a library that fills the wrong row of {held} is taken")
    with mock.patch.object(prepare.pc, "fill_null", wrong_for(lambda _: True)):
        found = prepare._feature(pa.chunked_array([pa.array([1, 2, 3, None], pa.int64())]))
    require(np.array_equal(found, [1.0, 2.0, 3.0, np.nan], equal_nan=True), f"a feature is held as {found.tolist()} with such a library")
    return "refused, and the installed one fills the right row"


def check_times_as_utc(work: Path) -> str:
    """A time with a zone is read as UTC, as the Engine reads it, on a computer set to another zone."""
    connect = prepare.duckdb.connect

    def elsewhere(*arguments, **named):  # DuckDB takes the computer's zone when it opens
        db = connect(*arguments, **named)
        db.execute("SET TimeZone='Asia/Kolkata'")
        return db

    # 19:00 on the first of January, and half past midnight on the second there.
    # The last column leaves the query with its zone, and becomes text by a
    # database of its own.
    seen = "to_timestamp(seconds)"
    step = {"node": "Times", "inputs": {"input": "n1"},
            "sql": f"SELECT hour({seen}) AS hour, CAST(CAST({seen} AS DATE) AS VARCHAR) AS day, {seen} AS seen FROM input",
            "columns": [["hour", "int64"], ["day", "string"], ["seen", "string"]]}
    rows = pa.table({"seconds": pa.array([1704135600], pa.int64())})
    with mock.patch.object(prepare.duckdb, "connect", elsewhere):
        found = prepare._run_query(step, {"n1": prepare.StepTable(rows, rows.column_names)}).to_pylist()
    require(found == [{"hour": 19, "day": "2024-01-01", "seen": "2024-01-01 19:00:00+00"}], f"the time is read as {found}")
    return "the hour, the day and the text of a time, by UTC"


CHECKS = (check_reads, check_texts_as_written, check_whole_numbers, check_misfits, check_header_alone, check_forest_memory, check_output_kept,
          check_tables_released, check_faulty_library, check_times_as_utc)


def main() -> int:
    if len(sys.argv) not in (2, 4):
        sys.exit("usage: check_table_package.py <folder of cases> [<case> <package>]")
    name, package = (sys.argv[2], Path(sys.argv[3])) if len(sys.argv) == 4 else ("*", None)
    cases = sorted(path.parent for path in Path(sys.argv[1]).glob(f"{name}/case.json"))
    if not cases:
        sys.exit(f"{sys.argv[1]} holds no case: run test_table_package first")
    if package and not package.is_dir():
        sys.exit(f"there is no package at {package}: run the test export_package_command first")
    checks = () if package else CHECKS
    sys.stdout.reconfigure(errors="backslashreplace")  # what a program said may hold any letter
    failures = 0
    with tempfile.TemporaryDirectory(prefix="table_package_") as scratch:
        for case in cases:
            try:
                print(f"  ok   {case.name}: {check(case, Path(scratch) / case.name, package)}")
            except Failure as failure:
                failures += 1
                print(f"  FAIL {case.name}: {failure}")
        for one in checks:
            place = Path(scratch) / one.__name__
            place.mkdir()
            try:
                print(f"  ok   {one.__name__}: {one(place)}")
            except (Failure, prepare.PackageError) as failure:
                failures += 1
                print(f"  FAIL {one.__name__}: {failure}")
    print(f"table package, its own programs: {len(cases)} cases and {len(checks)} checks, {failures} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
