# SPDX-License-Identifier: Apache-2.0
"""Scores new rows with this table package.

    python predict.py --input "Rows=new_rows.csv" --output predictions.csv

README.md beside this file names the package's inputs and their columns.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

FOLDER = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, FOLDER)
sys.dont_write_bytecode = True  # the package stays as it was written

try:
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.csv as pacsv
    import pyarrow.parquet as pq

    import prepare
except ImportError as missing:
    sys.exit(f"predict.py: {missing}. Run python -m pip install -r requirements.txt in the package's folder.")


def _paths_by_name(plan: dict, given: list[str]) -> dict[str, str]:
    """The file of each input: "Name=file", or the file alone when the package has one input."""
    names = [source["name"] for source in plan["sources"]]
    paths: dict[str, str] = {}
    for text in given:
        # A name may hold "=" itself: the longest one that fits.
        name = max((name for name in names if text.startswith(name + "=")), key=len, default=None)
        if name is None and len(names) == 1:
            name, path = names[0], text
        elif name is None:
            raise prepare.PackageError(
                f"--input {text} names none of the package's inputs: {prepare.listed(names)}")
        else:
            path = text[len(name) + 1:]
        if name in paths:
            raise prepare.PackageError(f"the input '{name}' is given twice")
        paths[name] = path
    missing = [name for name in names if name not in paths]
    if missing:
        raise prepare.PackageError("the package needs " + " and ".join(f'--input "{name}=<file>"' for name in missing))
    return paths


def _columns_to_write(result: prepare.Prepared, answers: list[str], chosen: str | None) -> pa.Table:
    """`answers`: the columns of the result that are an input's answer columns still, and not made by a step."""
    table = result.table
    names = table.column_names
    kept = [i for i, name in enumerate(names) if not name.startswith(prepare.MARKS)]
    if chosen is None:
        # An answer column the new rows came without is empty: it says nothing.
        return table.select([i for i in kept if names[i] not in answers or names[i] not in result.absent])
    wanted = [name.strip() for name in next(csv.reader([chosen], skipinitialspace=True), [])]
    unknown = [name for name in wanted if name not in names]
    if unknown or not wanted:
        raise prepare.PackageError(
            f"--columns names {prepare.listed(unknown) or 'no column'}; the result has "
            f"{prepare.listed(names[i] for i in kept)}")
    return table.select([names.index(name) for name in wanted])


def _as_cells(table: pa.Table) -> pa.Table:
    """The table for a CSV file, which has one empty cell for a missing value and for no number."""
    columns = []
    for column in table.columns:
        if pa.types.is_null(column.type):
            column = column.cast(pa.string())
        elif pa.types.is_floating(column.type):
            column = pc.if_else(pc.is_nan(column), pa.scalar(None, column.type), column)
        columns.append(column)
    return pa.Table.from_arrays(columns, names=table.column_names)


def _write(table: pa.Table, path: str) -> None:
    """Writes the file beside its place and moves it there when it is whole, so a full disk leaves no cut one."""
    place = os.path.realpath(path)  # through a link, not over it
    unfinished = f"{place}.partial_{os.getpid()}"
    try:
        if path.lower().endswith((".parquet", ".pq")):
            pq.write_table(table, unfinished)
        else:
            pacsv.write_csv(_as_cells(table), unfinished)
        os.replace(unfinished, place)
    finally:
        if os.path.exists(unfinished):
            os.remove(unfinished)


def _report(result: prepare.Prepared, prediction: str) -> None:
    read = result.rows_read
    rows = (f"{next(iter(read.values()))} rows read" if len(read) == 1
            else ", ".join(f"{count} rows of '{name}'" for name, count in read.items()) + " read")
    for sentence in result.decimals + result.dropped:
        print(sentence)
    if result.dropped and result.without_answer:
        print(f"The new rows hold no {prepare.listed(result.without_answer)}: a step that keeps only the rows with an "
              "answer leaves them out.")
    for sentence in result.ranked:
        print(sentence)
    values = result.table.column(result.table.column_names.index(prediction))
    without = values.null_count
    if pa.types.is_floating(values.type):
        without += pc.sum(pc.is_nan(values)).as_py() or 0
    print(f"{rows}, {len(values) - without} scored, {without} without a prediction")


def run(arguments: argparse.Namespace) -> None:
    plan = prepare.load_plan(FOLDER)
    paths = _paths_by_name(plan, arguments.input)
    output = arguments.output
    if not output.lower().endswith((".csv", ".parquet", ".pq")):
        raise prepare.PackageError(f"--output {output} does not end in .csv or .parquet")
    if any(os.path.exists(output) and os.path.exists(path) and os.path.samefile(output, path) for path in paths.values()):
        raise prepare.PackageError(f"--output {output} is a file of new rows: name another one")
    result = prepare.run_steps(plan, FOLDER, paths)
    table = _columns_to_write(result, plan["output"]["answer"], arguments.columns)
    try:
        _write(table, output)
    except OSError as error:
        raise prepare.PackageError(f"{output} cannot be written: {error}") from None
    _report(result, plan["output"]["prediction"])


def main() -> int:
    parser = argparse.ArgumentParser(description="Scores new rows with this table package.")
    parser.add_argument("--input", action="append", required=True, metavar="NAME=FILE",
                        help="new rows for one of the package's inputs, a CSV or a Parquet file; once for each input")
    parser.add_argument("--output", required=True, metavar="FILE", help="the file to write, .csv or .parquet")
    parser.add_argument("--columns", metavar="A,B", help="the columns to write, in this order (all of them when left out)")
    for stream in (sys.stdout, sys.stderr):  # a name the console has no letters for is no failure
        stream.reconfigure(errors="backslashreplace")
    try:
        run(parser.parse_args())
    except prepare.PackageError as error:
        print(f"predict.py: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
