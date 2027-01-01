#!/usr/bin/env python3
"""Generate docs/internals/test-index.md, the list of every test in the repository.

For each test it gives what the test checks (the opening comment of its source,
or the first line of a Python module's docstring) and whether ctest runs it.
Whether ctest runs a test is read from the CMake files themselves, not from a
build, so the page is the same on every platform: a test counts as registered
when an add_test (or catch_discover_tests) names its executable, in any branch
of any if(), through foreach loops and functions.

    python scripts/docs/generate_test_index.py           # rewrite the page
    python scripts/docs/generate_test_index.py --check   # exit 1 if the page is out of date
    python scripts/docs/generate_test_index.py --report  # list tests ctest skips and sources no target builds

The check runs as the ctest entry test_index_docs.
"""
from __future__ import annotations

import argparse
import ast
from fnmatch import fnmatch
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "docs" / "internals" / "test-index.md"

# CMake files outside these are not read (dependencies, build trees, other repos).
SKIP_PARTS = {"vcpkg", "vcpkg_installed", "third_party", "external", "node_modules", "cyx_cloud", ".git",
              "out", "_deps"}

ENGINE_TEST_DIRS = ["cyxwiz-engine/tests"]
BACKEND_UNIT_DIR = "tests/unit"
SERVER_NODE_DIR = "cyxwiz-server-node/tests"
PYTHON_TEST_DIRS = [
    ("pycyxwiz (the Python library)", "cyxwiz-backend/python/tests",
     "python -m pytest cyxwiz-backend/python/tests"),
    ("The Engine's Python tools", "cyxwiz-engine/python_tools/tests",
     "ctest -R python_tools"),
    ("Release packaging", "redist/tests",
     "python -m unittest redist.tests.<module>"),
]

# First match wins, so the narrower areas come first.
AREAS: list[tuple[str, tuple[str, ...]]] = [
    ("Numerical truth against PyTorch and other references",
     ("computation_truth", "oracle", "parity", "pytorch", "sklearn", "scipy")),
    ("Reinforcement learning and simulation",
     ("_rl_", "test_rl", "ppo", "sac", "td3", "dqn", "mujoco", "vec_normalize", "replay", "rollout", "gym",
      "_env", "policy", "simulation")),
    ("Benchmarks and speed", ("benchmark", "frame_times")),
    ("Plots and charts", ("plot", "chart", "series_decimation", "implot", "sparse_summary", "dashboard")),
    ("Scripting, console, editor and notebooks",
     ("python", "script", "notebook", "console", "editor", "repl", "text_document", "breakpoint", "debug",
      "highlight", "variables", "language_results", "cyx_format", "text_search", "markdown", "argb")),
    ("Text, tokenizers and language models",
     ("token", "bpe", "bert", "causal_lm", "embedding", "word", "generation", "transformer", "attention",
      "vocab", "sentence", "text_", "_ner", "drawable_text", "display_text")),
    ("Plugins and extensions", ("plugin", "extension", "sdk")),
    ("Models: saving, loading and export",
     ("cyxmodel", "export", "import", "onnx", "model_", "checkpoint", "serializ", "safetensors", "table_package")),
    ("Devices and compute back ends",
     ("device", "backend", "arrayfire", "gpu", "cuda", "opencl", "oneapi", "route", "provider", "pack",
      "fused", "kernel", "memory")),
    ("Training", ("train", "optimizer", "scheduler", "loss", "batch", "lifecycle", "epoch", "metric",
                  "early_stop", "gradient", "regulari", "hyperparam", "learning_rate", "trial", "nas_",
                  "threshold", "classification", "one_vs_rest", "ml_readiness", "freeze", "kept_tests")),
    ("Data: tables, files, images and media",
     ("data", "arrow", "parquet", "csv", "table", "query", "sql", "duckdb", "profil", "cache", "hdf5",
      "convert", "image", "audio", "video", "media", "archive", "json", "html", "excel", "record", "column",
      "series", "forecast", "sample", "split", "augment", "preprocess", "feature", "explore", "filter",
      "tabular", "asset_preview", "opencv", "portfolio", "cyxql")),
    ("Graphs, nodes and pipelines",
     ("node", "graph", "compile", "pipeline", "executor", "layer", "operator", "workflow", "cyxgraph",
      "pattern", "primitive", "properties_truth", "tensor_")),
    ("Remote work, distributed training and the server node",
     ("distributed", "remote", "cloud", "p2p", "network", "job", "server", "grpc", "daemon", "sign_in",
      "secret", "security", "allocation", "rental")),
    ("Panels, screens and settings",
     ("presentation", "panel", "appearance", "theme", "dialog", "gui", "toolbar", "icon", "preferences",
      "settings", "layout", "window", "menu", "options", "shortcut", "keys")),
    ("Installer, packaging and updates", ("install", "release", "package", "update", "setup", "bootstrap")),
    ("Engine core: projects, files, tasks and errors",
     ("project", "task", "file", "path", "child_process", "log", "session", "crash", "error", "config",
      "machine", "sandbox", "http", "observab")),
]
OTHER = "Other"
NO_DESC = "*No description in the source yet.*"
# A section label, not a description ("// Test constants", "// Helper: ...").
LABEL_COMMENT = re.compile(r"\s*(Test constants|Constants|Helpers?|Includes|Test fixture|Forward decl|Globals|"
                           r"Test cases|Tests?$)", re.I)
# Shared test helpers, not what a test is about.
HELPER_HEADER = re.compile(r"(oracle_test|test_helpers?|test_support|test_util\w*|fixture\w*|catch\w*|doctest)\.h(pp)?$")

TICKET_PAREN = re.compile(r"\s*\((?=[^()]*\b(?:TOFIX|tofix|done)\d)[^()]*\)")
TICKET = re.compile(r"\b(?:TOFIX|tofix)\d+[\w.]*")
REF_PAREN = re.compile(r"\s*\((?:\s*(?:[A-Z]{1,5}-?\d+[\w.]*|[A-Z]\d+(?:\.\d+)*[a-z]?|step \d[\w.]*|"
                       r"Phase \d[\w .]*|S\d[\w.]*)\s*[,;]?)+\)")


# ---------------------------------------------------------------- CMake reading

def cmake_files() -> list[Path]:
    # Prune dependencies and build trees before descending. A developer
    # checkout can contain many more generated files than source files.
    files = []
    for root, dirs, names in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in SKIP_PARTS and not d.startswith("build")]
        for name in names:
            if fnmatch(name, "CMakeLists.txt") or fnmatch(name, "*.cmake"):
                files.append(Path(root) / name)
    return sorted(files)


def strip_comments(text: str) -> str:
    text = re.sub(r"#\[(=*)\[.*?\]\1\]", "", text, flags=re.S)
    out = []
    for line in text.splitlines():
        quoted = False
        for i, ch in enumerate(line):
            if ch == '"' and (i == 0 or line[i - 1] != "\\"):
                quoted = not quoted
            elif ch == "#" and not quoted:
                line = line[:i]
                break
        out.append(line)
    return "\n".join(out)


def commands(text: str) -> list[tuple[str, list[str]]]:
    """Split CMake source into (command, arguments) pairs."""
    result = []
    i, n = 0, len(text)
    name_re = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(")
    while i < n:
        m = name_re.search(text, i)
        if not m:
            break
        j, depth, quoted = m.end(), 1, False
        while j < n and depth:
            ch = text[j]
            if ch == '"' and text[j - 1] != "\\":
                quoted = not quoted
            elif not quoted and ch == "(":
                depth += 1
            elif not quoted and ch == ")":
                depth -= 1
            j += 1
        body = text[m.end():j - 1]
        args = re.findall(r'"(?:[^"\\]|\\.)*"|[^\s"]+', body)
        result.append((m.group(1).lower(), [a.strip('"') for a in args]))
        i = j
    return result


class CMakeScan:
    """Walks the CMake files, following set(), foreach() and function() well enough
    to know which executables add_test names. if() is ignored: every branch counts."""

    def __init__(self) -> None:
        self.executables: dict[str, list[str]] = {}  # target -> source args
        self.executable_dir: dict[str, Path] = {}
        self.registered: set[str] = set()
        self.functions: dict[str, tuple[list[str], list[tuple[str, list[str]]]]] = {}
        self.variables: dict[str, list[str]] = {}
        self.add_test_args: list[list[str]] = []
        self.extra_sources: list[str] = []  # target_sources(): more files compiled into a target

    def expand(self, arg: str, scope: dict[str, list[str]]) -> list[str]:
        def value(name: str) -> list[str]:
            if name in scope:
                return scope[name]
            return self.variables.get(name, [])

        if re.fullmatch(r"\$\{(\w+)\}", arg):
            return value(arg[2:-1])
        return [re.sub(r"\$\{(\w+)\}", lambda m: ";".join(value(m.group(1))), arg)]

    def run(self, cmds: list[tuple[str, list[str]]], scope: dict[str, list[str]], here: Path) -> None:
        i = 0
        while i < len(cmds):
            name, args = cmds[i]
            if name in ("function", "macro"):
                end = "endfunction" if name == "function" else "endmacro"
                depth, j = 1, i + 1
                while j < len(cmds) and depth:
                    if cmds[j][0] == name:
                        depth += 1
                    elif cmds[j][0] == end:
                        depth -= 1
                    j += 1
                self.functions[args[0].lower()] = (args[1:], cmds[i + 1:j - 1])
                i = j
                continue
            if name == "foreach":
                depth, j = 1, i + 1
                while j < len(cmds) and depth:
                    if cmds[j][0] == "foreach":
                        depth += 1
                    elif cmds[j][0] == "endforeach":
                        depth -= 1
                    j += 1
                body = cmds[i + 1:j - 1]
                var, rest = args[0], args[1:]
                items: list[str] = []
                if rest[:1] == ["IN"]:
                    mode = None
                    for tok in rest[1:]:
                        if tok in ("LISTS", "ITEMS", "ZIP_LISTS"):
                            mode = tok
                        elif mode == "LISTS":
                            items += self.variables.get(tok, scope.get(tok, []))
                        else:
                            items += self.expand(tok, scope)
                elif rest[:1] == ["RANGE"]:
                    items = []
                else:
                    for tok in rest:
                        items += self.expand(tok, scope)
                for item in items:
                    self.run(body, {**scope, var: [item]}, here)
                i = j
                continue
            expanded: list[str] = []
            for a in args:
                expanded += self.expand(a, scope)
            if name == "set" and expanded:
                if args[0] not in scope:
                    vals = [v for v in expanded[1:] if v not in ("CACHE", "PARENT_SCOPE", "INTERNAL", "STRING")]
                    self.variables[expanded[0]] = [x for v in vals for x in v.split(";") if x]
            elif name == "list" and len(args) >= 3 and args[0] == "APPEND":
                self.variables.setdefault(args[1], []).extend(x for a in expanded[2:] for x in a.split(";") if x)
            elif name == "add_executable" and expanded:
                self.executables.setdefault(expanded[0], []).extend(expanded[1:])
                self.executable_dir.setdefault(expanded[0], here)
            elif name == "target_sources" and expanded:
                self.extra_sources.extend(expanded[1:])
            elif name == "add_test":
                self.add_test_args.append(expanded)
            elif name in ("catch_discover_tests", "gtest_discover_tests") and expanded:
                self.registered.add(expanded[0])
            elif name in self.functions:
                params, body = self.functions[name]
                inner = dict(scope)
                for k, p in enumerate(params):
                    inner[p] = [expanded[k]] if k < len(expanded) else []
                inner["ARGN"] = expanded[len(params):]
                self.run(body, inner, here)
            i += 1

    def scan(self) -> None:
        for f in cmake_files():
            text = strip_comments(f.read_text(encoding="utf-8", errors="replace"))
            self.run(commands(text), {}, f.parent)
        for args in self.add_test_args:
            for a in args:
                for tok in re.split(r"[;\s]", a):
                    m = re.fullmatch(r"\$<TARGET_FILE:([\w.-]+)>", tok)
                    tok = m.group(1) if m else tok
                    if tok in self.executables:
                        self.registered.add(tok)


# ---------------------------------------------------------------- descriptions

def clean(text: str) -> str:
    text = re.sub(r"^\s*(?:TOFIX|tofix)\d+[^:.]{0,40}:\s*", "", text)  # "TOFIX101 package A: ..."
    text = TICKET_PAREN.sub("", text)
    # history notes name lab machines and dates: "(found on <machine>, 2026-10-21: ...)"
    text = re.sub(r"\s*\((?=[^()]*(?:found|\d{4}-\d{2}-\d{2}))[^()]*\)", "", text)
    text = re.sub(r"^[\w.-]+\.(?:cpp|h)\s+-\s+", "", text)  # "test_x.cpp - Unit tests ..."
    if TICKET.search(text):
        return ""  # a ticket number inside a sentence: removing it breaks the sentence
    text = REF_PAREN.sub("", text)
    text = TICKET.sub("", text)
    text = re.sub(r"\(\s*[,;]?\s*\)", "", text)
    text = re.sub(r"\s+([,.;:])", r"\1", text)
    text = re.sub(r"\s{2,}", " ", text).strip(" ,;:-")
    return text


def first_sentence(text: str, limit: int = 200) -> str:
    text = clean(" ".join(text.split()))
    # a numbered or dashed list after a colon: keep the lead-in
    text = re.sub(r":\s+(?:1\.|-)\s.*$", ".", text)
    m = re.search(r"(?<!\be\.g)(?<!\bi\.e)(?<!\bvs)(?<!\s\d)\.(\s|$)", text)
    if m and m.start() > 20:
        text = text[:m.start() + 1]
    if len(text) > 100:
        # the scenario a test runs on (", on the <sample> recipe ...") is detail, not what it checks
        depth = 0
        for k, ch in enumerate(text):
            depth += (ch == "(") - (ch == ")")
            if k >= 20 and depth == 0 and text.startswith(", on ", k):
                text = text[:k].rstrip() + "."
                break
    if len(text) > 150:
        # a long first sentence: keep its first clause ("X against PyTorch: the details ...")
        depth = 0
        for k, ch in enumerate(text):
            depth += (ch == "(") - (ch == ")")
            if k >= 20 and depth == 0 and ch in ":;" and (k + 1 == len(text) or text[k + 1] == " "):
                text = text[:k].rstrip() + "."
                break
    if len(text) > limit:
        cut = text.rfind(" ", 0, limit)
        text = text[:cut if cut > 0 else limit].rstrip(",;: ") + " ..."
    if text and text[0].islower() and not re.match(r"\w+(::|_|\()", text):
        text = text[0].upper() + text[1:]
    return text


def cpp_description(path: Path) -> str:
    """The first comment block before the first line of code (includes and blank lines allowed)."""
    lines = path.read_text(encoding="utf-8", errors="replace").lstrip("﻿").splitlines()
    block: list[str] = []
    in_block = False
    for raw in lines:
        line = raw.strip()
        if in_block:
            end = line.find("*/")
            part = line if end < 0 else line[:end]
            block.append(re.sub(r"^\*+\s?", "", part.strip()))
            if end >= 0:
                in_block = False
                if any(b.strip() for b in block):
                    break
            continue
        if line.startswith("//"):
            block.append(line.lstrip("/").strip())
            continue
        if block and any(b.strip() for b in block):
            break
        block = []
        if line.startswith("/*"):
            rest = line[2:].lstrip("*")
            end = rest.find("*/")
            block.append(rest if end < 0 else rest[:end])
            if end < 0:
                in_block = True
            elif rest[:end].strip():
                break
            continue
        if not line or line.startswith("#") or line.startswith("using ") or line.startswith("namespace"):
            continue
        break
    block = [b for b in block if b and not re.fullmatch(r"[-=*/ ]+", b)]
    # a short title line with no full stop ("ONNX Loader Unit Tests") before the text
    if (len(block) > 1 and len(block[0].split()) <= 8 and not re.search(r"[.:;,]$", block[0])
            and block[1][:1].isupper()):
        block = block[1:]
    text = " ".join(block)
    if LABEL_COMMENT.match(text):
        return ""
    text = re.sub(r"@(file|brief)\s+\S*\.(cpp|h)\b", "", text)
    text = re.sub(r"@\w+\s*", "", text)
    return first_sentence(text) if len(text) > 8 else ""


def tested_header(path: Path) -> str:
    """The first project header a test includes: what it most likely tests."""
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines()[:60]:
        m = re.match(r'\s*#\s*include\s+"([^"]+)"', line)
        if m and not HELPER_HEADER.search(m.group(1)):
            inc = re.sub(r"^(\.\./)+", "", m.group(1))
            return re.sub(r"^src/", "", inc)
    return ""


def describe(path: Path) -> str:
    """The opening comment; else the Catch2 case names; else the header the test includes."""
    desc = cpp_description(path)
    if desc:
        return md(desc)
    cases = catch2_cases(path)
    if cases:
        return cases
    header = tested_header(path)
    return f"Checks `{header}` *(no description in the source yet)*" if header else NO_DESC


def catch2_cases(path: Path) -> str:
    names = re.findall(r'TEST_CASE\s*\(\s*"([^"]+)"', path.read_text(encoding="utf-8", errors="replace"))
    if not names:
        return ""
    shown = ", ".join(f'"{n}"' for n in names[:3])
    more = f" and {len(names) - 3} more" if len(names) > 3 else ""
    return md(f"Cases {shown}{more}")


def python_description(path: Path) -> str:
    try:
        doc = ast.get_docstring(ast.parse(path.read_text(encoding="utf-8", errors="replace")))
    except SyntaxError:
        doc = None
    if not doc:
        return ""
    para = doc.strip().split("\n\n")[0]
    return first_sentence(para)


# ---------------------------------------------------------------- page

def area_of(name: str) -> str:
    key = name.lower()
    for title, words in AREAS:
        if any(w in key for w in words):
            return title
    return OTHER


def md(text: str) -> str:
    return text.replace("|", "\\|").replace("<", "&lt;").replace(">", "&gt;")


def source_of(target: str, scan: CMakeScan) -> Path | None:
    for d in ENGINE_TEST_DIRS + [SERVER_NODE_DIR, "tests", "tests/smoke", "tests/oracle"]:
        p = ROOT / d / f"{target}.cpp"
        if p.exists():
            return p
    for src in scan.executables.get(target, []):
        name = Path(src.replace("\\", "/")).name
        if not name.endswith(".cpp") or "test" not in name:
            continue
        cand = scan.executable_dir[target] / src
        if cand.exists():
            return cand
        for d in ENGINE_TEST_DIRS + [SERVER_NODE_DIR, "tests"]:
            hits = list((ROOT / d).rglob(name))
            if hits:
                return hits[0]
    return None


def collect():
    scan = CMakeScan()
    scan.scan()
    engine_dir = ROOT / ENGINE_TEST_DIRS[0]
    node_dir = ROOT / SERVER_NODE_DIR
    engine, node = [], []
    used_sources: set[Path] = set()
    for target in sorted(scan.executables):
        if not target.startswith("test_"):
            continue
        src = source_of(target, scan)
        if src is None:
            continue
        used_sources.add(src.resolve())
        row = (target, describe(src), target in scan.registered)
        if node_dir in src.parents:
            node.append(row)
        elif engine_dir in src.parents or (ROOT / "tests") in src.parents:
            engine.append(row)
    sources = [s for target in sorted(scan.executables) for s in scan.executables[target]]
    for s in sources + scan.extra_sources:
        name = Path(s.replace("\\", "/")).name
        for d in (engine_dir, node_dir):
            p = d / name
            if p.exists():
                used_sources.add(p.resolve())
    unbuilt = sorted(p.relative_to(ROOT).as_posix() for d in (engine_dir, node_dir)
                     for p in d.glob("test_*.cpp") if p.resolve() not in used_sources)
    unit = [(p.stem, describe(p)) for p in sorted((ROOT / BACKEND_UNIT_DIR).glob("test_*.cpp"))]
    python = [(title, d, run, [(p.stem, python_description(p)) for p in sorted((ROOT / d).glob("test_*.py"))])
              for title, d, run in PYTHON_TEST_DIRS]
    return scan, engine, node, unit, python, unbuilt


def render(engine, node, unit, python, unbuilt) -> str:
    out: list[str] = []
    w = out.append
    skipped = sum(1 for _, _, r in engine if not r)
    w("""---
title: Test index
description: Every test program in the repository, grouped by feature area, with what each one checks and whether ctest runs it.
type: reference
area: internals
audience: contributor
status: stable
since: 1.0.7
owner: internals
last_reviewed: 2026-11-27
related:
  - testing.md
  - parity-oracle.md
  - add-a-node.md
---

<!-- Generated by scripts/docs/generate_test_index.py. Do not edit by hand: change the test's
     opening comment or the script, then run the script. ctest (test_index_docs) fails when
     this page is out of date. -->

This page lists every test, so you can find the ones that cover a feature
before you change it. How to build and run them is in
[Tests and checks](testing.md).

Each line gives the test program, what it checks (from the opening comment
of its source file) and whether `ctest` runs it. A test that ctest does not
run still builds; run it directly from the build tree's `bin` folder. Some
tests are registered only when their build option is on (a GPU back end,
Python, an optional library).
""")
    w("## Summary\n")
    w("| Group | Tests | Run by ctest |")
    w("| --- | --- | --- |")
    w(f"| Engine tests | {len(engine)} | {len(engine) - skipped} |")
    w(f"| Backend unit tests (`cyxwiz-tests`) | {len(unit)} files | all, through `cyxwiz-tests` |")
    w(f"| Server node tests | {len(node)} | {sum(1 for _, _, r in node if r)} |")
    for title, d, _, rows in python:
        w(f"| Python: {title} | {len(rows)} modules | see below |")
    w("")
    w("To run every Engine test, including the ones ctest skips, use the loop in")
    w("[Tests and checks](testing.md#run-the-tests).\n")

    w("## Engine tests\n")
    w("Sources are in `cyxwiz-engine/tests/` (a few are in `tests/`). Each test is")
    w("its own program and exits with a non-zero code when a check fails.\n")
    groups: dict[str, list] = {}
    for row in engine:
        groups.setdefault(area_of(row[0]), []).append(row)
    order = [t for t, _ in AREAS] + [OTHER]
    for title in order:
        rows = groups.get(title)
        if not rows:
            continue
        w(f"### {title}\n")
        w("| Test | What it checks | ctest |")
        w("| --- | --- | --- |")
        for target, desc, reg in rows:
            w(f"| `{target}` | {desc} | {'yes' if reg else 'no'} |")
        w("")

    w("## Backend unit tests\n")
    w("These files build one Catch2 program, `cyxwiz-tests`, which ctest runs as")
    w("`CyxWizCoreTests`. Run one file's cases with a Catch2 tag or name filter, for")
    w("example `cyxwiz-tests \"[tensor]\"`.\n")
    w("| File | What it checks |")
    w("| --- | --- |")
    for stem, desc in unit:
        w(f"| `tests/unit/{stem}.cpp` | {desc} |")
    w("")

    w("## Server node tests\n")
    w("Sources are in `cyxwiz-server-node/tests/`. They build with the server node")
    w("when `CYXWIZ_BUILD_TESTS` is on; see [Tests and checks](testing.md#server-node-tests).\n")
    w("| Test | What it checks | ctest |")
    w("| --- | --- | --- |")
    for target, desc, reg in node:
        w(f"| `{target}` | {desc} | {'yes' if reg else 'no'} |")
    w("")

    w("## Python tests\n")
    for title, d, run, rows in python:
        w(f"### {title}\n")
        w(f"In `{d}/`. Run with `{run}`.\n")
        w("| Module | What it checks |")
        w("| --- | --- |")
        for stem, desc in rows:
            w(f"| `{stem}` | {md(desc) or NO_DESC} |")
        w("")

    if unbuilt:
        w("## Test sources no target builds\n")
        w("These files are in a tests folder, but no CMake target compiles them, so")
        w("they never run.\n")
        for p in unbuilt:
            w(f"- `{p}`")
        w("")

    w("## Related\n")
    w("- [Tests and checks](testing.md)")
    w("- [The parity oracle](parity-oracle.md)")
    w("- [Add a node](add-a-node.md)")
    return "\n".join(out) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="fail if the page is out of date")
    ap.add_argument("--report", action="store_true", help="list tests ctest skips and unbuilt sources")
    args = ap.parse_args()
    scan, engine, node, unit, python, unbuilt = collect()
    if args.report:
        print("Not run by ctest:")
        for target, _, reg in engine + node:
            if not reg:
                print("  ", target)
        print("No description:", sum(1 for r in engine + node + unit if "no description" in r[1]))
        print("Unbuilt sources:")
        for p in unbuilt:
            print("  ", p)
        return 0
    text = render(engine, node, unit, python, unbuilt)
    if args.check:
        current = PAGE.read_text(encoding="utf-8") if PAGE.exists() else ""
        if current != text:
            print(f"{PAGE.relative_to(ROOT).as_posix()} is out of date: run "
                  "python scripts/docs/generate_test_index.py", file=sys.stderr)
            return 1
        print("test index is current")
        return 0
    PAGE.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {PAGE.relative_to(ROOT).as_posix()}: {len(engine)} Engine tests "
          f"({sum(1 for r in engine if not r[2])} not in ctest), {len(node)} server node, {len(unit)} unit files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
