# SPDX-License-Identifier: Apache-2.0
"""The data half of a table package: reads new rows and runs the steps on them.

A table package is a CyxWiz graph written out as files: plan.json holds its
steps, model/ what they fitted. predict.py is the command; this module
does the work. It needs duckdb, pyarrow and numpy (requirements.txt), nothing
of the Engine, and never opens a network connection.
"""

from __future__ import annotations

import json
import os
import random
import re
from collections import Counter
from operator import itemgetter
from typing import NamedTuple

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

# The rows' Train, Validation and Test marks, as the steps know them. New rows
# are marked as test rows: no step learned from them.
MARKS = "__partition__"
NEW_ROWS = 2

# The types a plan names its columns by.
TYPES = {
    str(kind): kind
    for kind in (
        pa.null(), pa.bool_(),
        pa.int8(), pa.int16(), pa.int32(), pa.int64(),
        pa.uint8(), pa.uint16(), pa.uint32(), pa.uint64(),
        pa.float32(), pa.float64(), pa.string(), pa.large_string(), pa.date32(),
        pa.time32("s"), pa.time32("ms"), pa.time64("us"), pa.time64("ns"),
        pa.timestamp("s"), pa.timestamp("ms"), pa.timestamp("us"), pa.timestamp("ns"),
    )
}


class PackageError(Exception):
    """What is wrong, in one sentence for the person who runs the package."""


class Prepared(NamedTuple):
    table: pa.Table  # the last step's rows, marks and all
    rows_read: dict[str, int]  # by input name
    decimals: list[str]  # a sentence for each column of whole numbers that holds others in the new rows
    dropped: list[str]  # a sentence for each step that left rows out
    ranked: list[str]  # a sentence for each step whose answer for a row depends on the others
    absent: list[str]  # the answer columns no file of new rows has
    without_answer: list[str]  # those and the ones with no value in any row


class StepTable(NamedTuple):
    table: pa.Table
    query_names: list[str]  # its columns as DuckDB names them (it renames repeated ones)


def _reason(error: Exception) -> str:
    return next(iter(str(error).strip().splitlines()), type(error).__name__)


def listed(names) -> str:
    return ", ".join(f"'{name}'" for name in names)


def load_plan(folder: str) -> dict:
    """The package's plan; refused when these programs cannot carry it out."""
    path = os.path.join(folder, "plan.json")
    try:
        with open(path, encoding="utf-8") as file:
            plan = json.load(file)
    except (OSError, ValueError) as error:
        raise PackageError(f"{path} cannot be read: {_reason(error)}") from None
    if plan.get("format") != "cyxwiz_table_package" or plan.get("version") != 1:
        raise PackageError(f"{path} is not a plan of version 1, the one this package's programs read")
    if duckdb.__version__ != plan["duckdb"]:
        # Another version may order, round or name something another way.
        raise PackageError(
            f"this package needs DuckDB {plan['duckdb']}, and {duckdb.__version__} is installed: "
            "run python -m pip install -r requirements.txt")
    if not fills_the_missing_cell():
        raise PackageError(
            f"PyArrow {pa.__version__} puts a filled value into another row than the missing one on this computer, "
            "so the answers would be wrong: run python -m pip install -r requirements.txt")
    return plan


def fills_the_missing_cell() -> bool:
    """Whether the installed PyArrow fills the missing values and no others.

    21.0.0 on Windows does not: it makes [1, -1, 3, 0, 5, 6] of the whole
    numbers here. It fills some columns of decimals right, so many of those are
    tried, of several lengths and with their gaps in several places.
    """
    if pc.fill_null(pa.array([1, 2, 3, None, 5, 6]), -1).to_pylist() != [1, 2, 3, -1, 5, 6]:
        return False
    drawn = random.Random(7)  # the same columns at each start
    for _ in range(64):
        values = [None if drawn.random() < 0.3 else float(drawn.randint(1, 9)) for _ in range(drawn.randint(1, 40))]
        filled = pc.fill_null(pa.array(values, type=pa.float64()), 0.0).to_pylist()
        if filled != [0.0 if value is None else value for value in values]:
            return False
    return True


# ---- New rows ---------------------------------------------------------------------


def _is_number(kind: pa.DataType) -> bool:
    return pa.types.is_integer(kind) or pa.types.is_floating(kind)


def _kind_words(kind: pa.DataType) -> str:
    if pa.types.is_null(kind):
        return "no values"
    if pa.types.is_boolean(kind):
        return "true or false"
    if _is_number(kind):
        return "numbers"
    if pa.types.is_string(kind) or pa.types.is_large_string(kind):
        return "text"
    if pa.types.is_temporal(kind):
        return "dates or times"
    return f"{kind} values"


UNITS = {"s": "whole seconds", "ms": "milliseconds", "us": "microseconds", "ns": "nanoseconds"}


def _held(kind: pa.DataType) -> str:
    """What the training data held, told beside a value that does not fit it: a time by its unit too."""
    if pa.types.is_date(kind):
        return "dates"
    if pa.types.is_timestamp(kind):
        return f"dates and times in {UNITS[kind.unit]}"
    if pa.types.is_time(kind):
        return f"times in {UNITS[kind.unit]}"
    return _kind_words(kind)


def _whole(values: pa.ChunkedArray, recorded: pa.DataType) -> pa.ChunkedArray | None:
    """Numbers, or their text, as the training file's whole numbers, or as 64-bit ones where those are too narrow.

    None when no type of whole numbers holds them all as they are.
    """
    for kind in (recorded, pa.int64(), pa.uint64()):
        try:
            return values.cast(kind)
        except pa.ArrowInvalid:
            continue
    return None


def _whole_again(values: pa.ChunkedArray, recorded: pa.DataType) -> pa.ChunkedArray:
    """A column of whole numbers that came as doubles, whole again and with NaN as a missing value.

    It stays doubles when a number is not whole, or so large that a double may
    have changed it already.
    """
    values = pc.if_else(pc.is_nan(values), pa.scalar(None, values.type), values)
    largest = pc.max(pc.abs(values)).as_py()
    whole = _whole(values, recorded) if largest is None or largest < 2 ** 53 else None
    return values if whole is None else whole


def _with_missing_texts(table: pa.Table, settings: dict) -> pa.Table:
    """The table with the missing cells of its text columns.

    In a column whose type was chosen to read texts, "nan" is a text: only an
    empty cell is missing there, and the words the graph's Data Input names.
    """
    for place, name in enumerate(table.column_names):
        values = table.column(place)
        if pa.types.is_string(values.type):
            words = settings["missing_as_written" if name in settings["as_written"] else "missing"]
            missing = pc.is_in(values, value_set=pa.array(words, pa.string()))
            table = table.set_column(place, name, pc.if_else(missing, pa.scalar(None, values.type), values))
    return table


def _open_csv(file, settings: dict):
    """A CSV file's column names, and a function that reads columns in given types. `file`: its path or its bytes."""
    in_memory = isinstance(file, pa.Buffer)
    read_options = pacsv.ReadOptions(
        skip_rows=settings["skip_rows"],
        autogenerate_column_names=not settings["header"],
        block_size=max(1, min(file.size if in_memory else os.path.getsize(file), 64 << 20)))
    parse_options = pacsv.ParseOptions(
        delimiter=settings["delimiter"], quote_char=settings["quote"] or False, newlines_in_values=True)

    def opened():
        return pa.BufferReader(file) if in_memory else file

    as_written = settings.get("as_written", ())

    def read(columns):
        table = pacsv.read_csv(
            opened(), read_options=read_options, parse_options=parse_options,
            convert_options=pacsv.ConvertOptions(
                column_types=dict(columns), include_columns=[name for name, _ in columns],
                null_values=settings["missing"], strings_can_be_null=not as_written, decimal_point=settings["decimal"]))
        return _with_missing_texts(table, settings) if as_written else table

    with pacsv.open_csv(opened(), read_options=read_options, parse_options=parse_options) as start:
        return start.schema.names, read


def _misfit(read, columns, recorded: dict[str, pa.DataType], path: str, failed: Exception) -> PackageError:
    """What is wrong with the first of `columns` that cannot be read in its type, which is looked for by halves."""
    name = columns[0][0]
    while columns:
        half = columns[:(len(columns) + 1) // 2]
        try:
            read(half)
        except pa.ArrowInvalid as error:
            columns, name, failed = half, half[0][0], error
            if len(half) == 1:
                break
        else:
            columns = columns[len(half):]
    value = re.search(r"invalid value '(.*)'", str(failed), re.DOTALL)
    if value is None:
        return PackageError(f"{path}: column '{name}' cannot be read: {_reason(failed)}")
    return PackageError(
        f"{path}: column '{name}' holds '{value.group(1)}', and the training data held {_held(recorded[name])} there")


def _csv_columns(read, columns, path: str) -> dict[str, pa.ChunkedArray]:
    """The columns in the training file's types, a whole number that does not fit in a wider one.

    Types are never guessed from the new rows: "007" in a text column stays
    "007", and an empty column keeps its type. The file is read once when the
    types fit, and at most twice more when a whole number does not, however
    many columns there are.
    """
    recorded = dict(columns)

    def read_as(kinds: dict[str, pa.DataType]) -> dict[str, pa.ChunkedArray]:
        table = read(list(kinds.items()))
        return {name: table.column(i) for i, name in enumerate(kinds)}

    try:
        return read_as(recorded)
    except pa.ArrowInvalid as error:
        if "conversion error" not in str(error):
            raise PackageError(f"{path} cannot be read: {_reason(error)}") from None
    # The whole numbers as text, which tells for each column alone what it
    # fits in; then the ones no whole number fits as doubles.
    whole = [name for name, kind in columns if pa.types.is_integer(kind)]
    kinds = {name: pa.string() if name in whole else kind for name, kind in columns}
    try:
        values = read_as(kinds)
        for name in whole:
            values[name] = _whole(pc.ascii_trim(values[name], " \t"), recorded[name])
        kinds = {name: pa.float64() for name in whole if values[name] is None}
        if kinds:
            values.update({name: _whole_again(doubles, recorded[name]) for name, doubles in read_as(kinds).items()})
        return values
    except pa.ArrowInvalid as error:
        raise _misfit(read, list(kinds.items()), recorded, path, error) from None


def _parquet_column(values: pa.ChunkedArray, name: str, recorded: pa.DataType, path: str) -> pa.ChunkedArray:
    """A Parquet column in the training file's type, a whole number that does not fit in a wider one."""
    if values.null_count == len(values):
        return pa.chunked_array([pa.nulls(len(values), recorded)])
    if pa.types.is_dictionary(values.type):
        values = values.cast(values.type.value_type)
    if values.type == recorded:
        return values
    if _kind_words(values.type) != _kind_words(recorded):
        raise PackageError(
            f"{path}: column '{name}' holds {_kind_words(values.type)}, and the training data held "
            f"{_kind_words(recorded)} there")
    if pa.types.is_integer(recorded):
        if pa.types.is_floating(values.type):
            return _whole_again(values.cast(pa.float64()), recorded)
        return _whole(values, recorded)  # one of the 64-bit types holds every column of whole numbers
    try:
        # A whole number past 2^53 rounds as a double, as it does in a CSV file.
        return values.cast(recorded, safe=not pa.types.is_floating(recorded))
    except pa.ArrowInvalid:
        raise PackageError(
            f"{path}: column '{name}' holds {values.type} values that do not fit the training data's {recorded}") from None


def _with_marks(read: dict, values: dict[str, pa.ChunkedArray]) -> StepTable:
    """A Data Input's rows as its steps expect them: every column of the plan, one without values where there is none."""
    rows = len(next(iter(values.values()), ()))
    arrays = [values[name] if name in values else pa.nulls(rows, TYPES[kind]) for name, kind in read["columns"]]
    names = [name for name, _ in read["columns"]]
    query_names = list(read.get("read_as", names))
    if read["marks"]:
        arrays.append(pa.array(np.full(rows, NEW_ROWS, dtype=np.int8)))
        names.append(MARKS)
        query_names.append(MARKS)
    return StepTable(pa.Table.from_arrays(arrays, names=names), query_names)


def read_source(source: dict, path: str) -> tuple[StepTable, set[str], list[str]]:
    """One input's new rows as the steps expect them, the answer columns its file has, and what to say of its numbers."""
    if not os.path.isfile(path):
        raise PackageError(f"{path} is not a file")
    recorded = [(name, TYPES[kind]) for name, kind in source["columns"]]
    parquet = os.path.splitext(path)[1].lower() in (".parquet", ".pq")
    try:
        if parquet:
            file = pq.ParquetFile(path)
            found = file.schema_arrow.names
        else:
            found, read = _open_csv(path, source["csv"])
        counts = Counter(found)
        missing = [name for name, _ in recorded if not counts[name] and name not in source["answer"]]
        if missing:
            raise PackageError(f"{path} has no column {listed(missing)}, and '{source['name']}' was trained with it")
        repeated = [name for name, _ in recorded if counts[name] > 1]
        if repeated:
            raise PackageError(f"{path} has more than one column {listed(repeated)}")
        present = [(name, kind) for name, kind in recorded if counts[name]]
        if not present:
            raise PackageError(f"{path} has none of the columns of '{source['name']}'")
        if parquet:
            table = file.read(columns=[name for name, _ in present])
            values = {name: _parquet_column(table.column(table.schema.get_field_index(name)), name, kind, path)
                      for name, kind in present}
        else:
            values = _csv_columns(read, present, path)
    except (pa.ArrowException, OSError) as error:
        raise PackageError(f"{path} cannot be read: {_reason(error)}") from None

    decimals = [
        f"'{name}' of '{source['name']}' holds numbers that are not whole, or too large to keep exactly. It is read as "
        "decimals, and the training data held whole numbers there."
        for name, kind in present if pa.types.is_integer(kind) and pa.types.is_floating(values[name].type)]
    return _with_marks(source, values), {name for name in source["answer"] if name in values}, decimals


def _read_table(step: dict, table: pa.Table) -> StepTable:
    """A table the package made, as a later graph's Data Input read it from the file between the two graphs.

    Through text when that file was a CSV file: a 32-bit number comes back as
    the digits written, and a word that stands for a missing value as one.
    """
    recorded = [(name, TYPES[kind]) for name, kind in step["columns"]]
    place = f"step '{step['node']}'"
    values: dict[str, pa.ChunkedArray] = {}
    try:
        if table.num_rows and "csv" in step:
            text = pa.BufferOutputStream()
            pacsv.write_csv(table, text)
            _, read = _open_csv(text.getvalue(), step["csv"])
            values = _csv_columns(read, recorded, place)
        elif table.num_rows:
            values = {name: _parquet_column(table.column(name), name, kind, place) for name, kind in recorded}
    except pa.ArrowException as error:
        raise PackageError(f"{place} failed on the new rows: {_reason(error)}") from None
    return _with_marks(step, values)


# ---- The steps ----------------------------------------------------------------------


def _quoted(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _database() -> duckdb.DuckDBPyConnection:
    """An empty DuckDB, the only way these programs open one.

    It reads a time that has a zone (to_timestamp gives one) as UTC, as the
    Engine does, and not in the zone this computer is set to.
    """
    db = duckdb.connect(":memory:")
    db.execute("SET TimeZone='UTC'")
    return db


def _load(db: duckdb.DuckDBPyConnection, name: str, step: StepTable) -> None:
    """The rows as a DuckDB table of their own, as the Engine loads them."""
    places = [f"c{i}" for i in range(step.table.num_columns)]  # a table read by name cannot repeat one
    columns = ", ".join(f"{place} AS {_quoted(column)}" for place, column in zip(places, step.query_names))
    db.register("__new_rows__", step.table.rename_columns(places))
    db.execute(f"CREATE TABLE {_quoted(name)} AS SELECT {columns} FROM __new_rows__")
    db.unregister("__new_rows__")


def _cast_by_duckdb(values: pa.ChunkedArray, kind: str) -> pa.ChunkedArray:
    with _database() as db:
        db.register("__values__", pa.Table.from_arrays([values], names=["value"]))
        return db.execute(f"SELECT CAST(value AS {kind}) AS value FROM __values__").fetch_arrow_table().column(0)


def _result_column(values: pa.ChunkedArray, recorded: pa.DataType) -> pa.ChunkedArray:
    """A query's column in the type the Engine's step gave it."""
    if values.type == recorded:
        return values
    if _is_number(values.type) and _is_number(recorded):
        return values  # made from a column the new rows needed a wider type for
    if pa.types.is_null(recorded):
        return pa.chunked_array([pa.nulls(len(values))])
    # A type the Engine has no column of (a very large whole number, a decimal)
    # leaves its queries as text or as a double, by DuckDB's own cast.
    if pa.types.is_string(recorded) and not pa.types.is_large_string(values.type):
        return _cast_by_duckdb(values, "VARCHAR")
    if pa.types.is_floating(recorded) and pa.types.is_decimal(values.type):
        return _cast_by_duckdb(values, "DOUBLE")
    return values.cast(recorded)


def _run_query(step: dict, tables: dict[str, StepTable]) -> pa.Table:
    try:
        with _database() as db:
            for name, made_by in step["inputs"].items():
                _load(db, name, tables[made_by])
            # The query reads the tables above and nothing else: no file, no
            # address, no extension, no Python variable of that name.
            for setting in ("python_enable_replacements=false", "autoinstall_known_extensions=false",
                            "autoload_known_extensions=false", "enable_external_access=false",
                            "lock_configuration=true"):
                db.execute(f"SET {setting}")
            found = db.execute(step["sql"]).fetch_arrow_table()
        if found.num_columns != len(step["columns"]):
            raise PackageError(
                f"step '{step['node']}' gave {found.num_columns} columns, and {len(step['columns'])} in the Engine")
        return pa.Table.from_arrays(
            [_result_column(found.column(i), TYPES[kind]) for i, (_, kind) in enumerate(step["columns"])],
            names=[name for name, _ in step["columns"]])
    except (duckdb.Error, pa.ArrowException) as error:
        raise PackageError(f"step '{step['node']}' failed on the new rows: {_reason(error)}") from None


def _renamed(step: dict, table: pa.Table) -> pa.Table:
    return table.rename_columns([step["names"].get(name, name) for name in table.column_names])


# What a step fitted, applied as the Engine applies it: the same operations on
# the same types in the same order, so the last digit is the same too. A rank
# after them compares the numbers for equality.


def _feature(values: pa.ChunkedArray) -> np.ndarray:
    """A column as the Engine's scalers and models hold it: a 32-bit float, NaN for a missing value."""
    missing = pc.is_null(values)
    filled = pc.if_else(missing, pa.scalar(0, values.type), values)  # not fill_null: see fills_the_missing_cell
    numbers = filled.to_numpy().astype(np.float32).astype(np.float64)
    numbers[missing.to_numpy()] = np.nan
    return numbers


def _scaled(step: dict, fitted: dict, table: pa.Table) -> pa.Table:
    """The scaler's columns by its fitted values, as 32-bit floats; no value where there was none (or an infinity)."""
    scaler = fitted["operator_name"]
    for column in fitted["features"]:
        saved = column["numeric_values"]
        place = table.column_names.index(column["name"])
        values = _feature(table.column(place))
        held = np.isfinite(values)
        if scaler == "StandardScaler":
            values = (values - saved["mean"]) / saved["scale"]
        elif scaler == "RobustScaler":
            values = (values - saved["center"]) / saved["scale"]
        elif scaler == "MaxAbsScaler":
            values = values / saved["max_abs"]
        elif scaler == "MinMaxScaler":
            low, high = (float(fitted["configuration"][name]) for name in ("min", "max"))
            span = saved["data_max"] - saved["data_min"]
            if span < 10 * np.finfo(np.float64).eps:  # the column had one value
                span = 1.0
            values = (values - saved["data_min"]) / span * (high - low) + low
        else:
            raise PackageError(f"step '{step['node']}' holds the values of a {scaler}, which this package's programs do not know")
        table = table.set_column(
            place, pa.field(column["name"], pa.float32()), pa.array(values.astype(np.float32), mask=~held))
    return table


def _cox_risk(step: dict, fitted: dict, table: pa.Table) -> pa.Table:
    """The Cox model's risk: the sum of (value - mean) x coefficient, higher for a sooner event."""
    names, parameters = fitted["model"]["feature_names"], fitted["model"]["parameters"]
    risk = np.zeros(table.num_rows)
    for name, coefficient, mean in zip(names, parameters["coef"], parameters["mean"]):
        if coefficient == 0:  # left out of the model: a missing value there costs nothing
            continue
        risk += (_feature(table.column(name)) - mean) * coefficient
    return table.append_column(step["column"], pa.array(risk, pa.float64()))


def _at_leaves(nodes: list[dict], answer: str, features: np.ndarray, places: list[int] | None = None) -> np.ndarray:
    """What one tree says of each row: `answer` at the leaf the row comes to.

    `places`: the column of `features` each feature of the tree is, when it was
    given some of them only.
    """
    of_node = itemgetter("is_leaf", "feature_index", "threshold", "left_child", "right_child", answer)
    leaf, feature, threshold, left, right, said = map(np.array, zip(*map(of_node, nodes)))
    if places is not None:
        feature = np.array(places)[feature]  # a leaf splits by none, and its -1 is never looked at
    at = np.zeros(len(features), dtype=np.intp)
    going = np.flatnonzero(~leaf[at])  # the rows not at a leaf yet: all of them go one level down at a time
    while going.size:
        here = at[going]
        # Left up to the threshold and on it; a missing value is not, and goes right.
        at[going] = np.where(features[going, feature[here]] <= threshold[here], left[here], right[here])
        going = going[~leaf[at[going]]]
    return said[at]


def _tree_answers(step: dict, fitted: dict, table: pa.Table) -> pa.Table:
    """The number or the class a tree, a forest or boosted trees give each row."""
    kind, model = fitted["model_type"], fitted["model"]
    labels = model["class_labels"]
    features = np.column_stack([_feature(table.column(name)) for name in model["feature_names"]])
    if kind == "DecisionTreeClassifier":
        classes = _at_leaves(model["nodes"], "predicted_class", features)
    elif kind == "RandomForestClassifier":
        votes, rows = np.zeros((table.num_rows, len(labels)), dtype=np.int64), np.arange(table.num_rows)
        for tree in model["trees"]:
            # A tree of the forest numbers the features it was given.
            votes[rows, _at_leaves(tree["model"]["nodes"], "predicted_class", features, tree["feature_indices"])] += 1
        classes = votes.argmax(axis=1)  # the first class of those with the most votes
    elif kind == "GradientBoostingClassifier":
        scores = np.tile(np.array(model["initial_scores"], dtype=np.float64), (table.num_rows, 1))
        for round_ in model["trees"]:
            for place, tree in enumerate(round_):  # one for each class, or one for the number
                scores[:, place] += model["learning_rate"] * _at_leaves(tree["nodes"], "value", features)
        if model["objective"] != "classes":
            return table.append_column(step["column"], pa.array(scores[:, 0], pa.float64()))
        classes = scores.argmax(axis=1)  # the first class of those with the highest score
    else:
        raise PackageError(f"step '{step['node']}' holds a {kind}, which this package's programs do not know")
    values = (pa.array([float(label) for label in labels], pa.float64()) if model["numeric_labels"]
              else pa.array(labels, pa.string()))
    return table.append_column(step["column"], values.take(pa.array(classes, pa.int64())))


FITTED = {"scale": _scaled, "cox": _cox_risk, "trees": _tree_answers}


def _run_fitted(folder: str, step: dict, table: pa.Table) -> pa.Table:
    """A step that applies what it fitted, which model/ holds in a file as the Engine wrote it."""
    path = os.path.join(folder, *step["state" if step["kind"] == "scale" else "model"].split("/"))
    try:
        with open(path, encoding="utf-8") as file:
            fitted = json.load(file)
    except (OSError, ValueError) as error:
        raise PackageError(f"{path} cannot be read: {_reason(error)}") from None
    try:
        # A number too large for a type becomes an infinity, as in the Engine.
        with np.errstate(over="ignore", invalid="ignore"):
            return FITTED[step["kind"]](step, fitted, table)
    except KeyError as error:
        raise PackageError(f"{path} holds no {error}: it is not the file the Engine wrote") from None


def _step_table(step: dict, table: pa.Table) -> StepTable:
    return StepTable(table, list(step.get("read_as", table.column_names)))


def _made_from(folder: str, step: dict, table: pa.Table) -> StepTable:
    """What a step with one input and no query makes of its rows."""
    if step["kind"] == "read":
        return _read_table(step, table)
    if step["kind"] == "rename":
        return _step_table(step, _renamed(step, table))
    if step["kind"] in FITTED:
        return _step_table(step, _run_fitted(folder, step, table))
    raise PackageError(f"step '{step['node']}' is a '{step['kind']}' step, which this package's programs do not know")


def _ranked(step: dict, rows: int) -> str:
    """What the person must know of an answer that ranks the rows it is given."""
    among = (f"each of these {rows} rows among the rows of its '{step['group']}'" if "group" in step
             else f"each row among these {rows} rows")
    return f"'{step['column']}' ranks {among}. Score all rows you want to compare in one file."


def _read_by(step: dict) -> list[str]:
    """The tables a step reads, by the ids of what made them."""
    return list(step["inputs"].values()) if step["kind"] == "sql" else [step["input"]]


def run_steps(plan: dict, folder: str, paths: dict[str, str]) -> Prepared:
    """The package's steps on the new rows; `paths` holds a file for each input by name."""
    tables: dict[str, StepTable] = {}  # the ones a later step still reads
    rows_read: dict[str, int] = {}
    decimals: list[str] = []
    dropped: list[str] = []
    ranked: list[str] = []
    answers: dict[str, None] = {}  # in the inputs' order, each once
    held: set[str] = set()
    with_values: set[str] = set()
    for source in plan["sources"]:
        made, held_here, decimals_here = read_source(source, paths[source["name"]])
        tables[source["id"]] = made
        rows_read[source["name"]] = made.table.num_rows
        decimals += decimals_here
        answers.update(dict.fromkeys(source["answer"]))
        held |= held_here
        with_values |= {name for name in held_here if made.table.column(name).null_count < made.table.num_rows}
    last_reader = {made_by: step["id"] for step in plan["steps"] for made_by in _read_by(step)}
    for step in plan["steps"]:
        inputs = [tables[made_by] for made_by in _read_by(step)]
        made = (_step_table(step, _run_query(step, tables)) if step["kind"] == "sql"
                else _made_from(folder, step, inputs[0].table))
        tables = {made_by: read for made_by, read in tables.items() if last_reader.get(made_by) != step["id"]}
        tables[step["id"]] = made
        table = made.table
        # The rows a step hands on carry the marks; a table it only looks things
        # up in, or sums, may not.
        carrying = [read.table.num_rows for read in inputs if MARKS in read.table.column_names]
        if len(carrying) == 1 and MARKS in table.column_names and table.num_rows < carrying[0]:
            dropped.append(f"'{step['node']}' left out {carrying[0] - table.num_rows} of {carrying[0]} rows.")
        elif not carrying and not table.num_rows and all(read.table.num_rows for read in inputs):
            dropped.append(f"'{step['node']}' gave no row.")
        if step.get("whole_table"):
            ranked.append(_ranked(step, table.num_rows))
    together = [step["node"] for step in plan["steps"] if step.get("several_rows")]
    if together:
        ranked.append(f"Worked out over several rows at a time, the new rows alone: {listed(together)}. "
                      "Score all rows that belong together in one file.")
    return Prepared(tables[plan["output"]["step"]].table, rows_read, decimals, dropped, ranked,
                    [name for name in answers if name not in held],
                    [name for name in answers if name not in with_values])
