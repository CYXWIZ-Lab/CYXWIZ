#!/usr/bin/env python3
"""The oracle nightly for one lab machine (TOFIX228 1.7, owner P2: a local
scheduled script, no self-hosted runner).

In a clone of its own (never the working tree someone is using), it:
  1. fetches and checks out the branch's latest pushed commit,
  2. configures a build with this machine's devices (CYXWIZ_ORACLE_DEVICES),
  3. builds only the oracle tests (target cyxwiz-oracle-tests),
  4. runs `ctest -L oracle` (every registered device),
  5. with --live, re-runs every fixture generator with the PyTorch / sklearn /
     scipy installed here and reports which committed fixtures no longer
     reproduce, and by how much (the live half of D10),
  6. runs `ctest -L compute_path` with CYXWIZ_EXPECT_PATH=registry (when the
     build registers those tests), copies this machine's route evidence (what
     Verify found for each provider entry) and writes compute-record.json,
and writes a dated report folder: report.md, the ctest JUnit files and logs.
The exit code is 0 only when every step passed.

--merge <reports> prints, from the newest compute-record.json of each machine,
which compute paths each machine met: machines as rows, one column per
(backend, operation family). A report, not a gate: its exit code is 0.

Example (Dev PC, CUDA + OpenCL, Windows):
  py -3.12 scripts/oracle/nightly_oracle.py --clone D:/oracle-nightly/CyxWiz
      --reports D:/oracle-nightly/reports --devices "cpu;cuda;opencl" --live
      --cmake-arg=-DCMAKE_TOOLCHAIN_FILE=D:/Dev/CyxWiz_Engine/vcpkg/scripts/buildsystems/vcpkg.cmake
      --cmake-arg=-DVCPKG_INSTALLED_DIR=D:/Dev/CyxWiz_Engine/vcpkg_installed
      --cmake-arg=-DVCPKG_MANIFEST_INSTALL=OFF
Scheduling: see scripts/oracle/README.md (Task Scheduler / cron lines).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path, PurePath, PurePosixPath, PureWindowsPath
from xml.etree import ElementTree

DEFAULT_REMOTE = "https://github.com/CYXWIZ-Lab/CYXWIZ.git"
FIXTURES = "cyxwiz-engine/tests/computation_truth/fixtures"
REFERENCE = "cyxwiz-engine/tests/computation_truth/reference"


class Report:
    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.lines: list[str] = []
        self.failed = False

    def step(self, name: str, ok: bool, detail: str = "") -> None:
        self.failed |= not ok
        self.lines.append(f"- **{name}**: {'pass' if ok else 'FAIL'}{' - ' + detail if detail else ''}")
        print(f"[{'pass' if ok else 'FAIL'}] {name} {detail}", flush=True)

    def write(self, header: list[str]) -> None:
        text = "\n".join(header + [""] + self.lines) + "\n"
        (self.folder / "report.md").write_text(text, encoding="utf-8")


def run(command: list[str], cwd: Path, log: Path, env: dict | None = None, timeout: int | None = None) -> int:
    with log.open("ab") as out:
        out.write(("\n$ " + " ".join(command) + "\n").encode())
        out.flush()
        try:
            return subprocess.run(command, cwd=cwd, stdout=out, stderr=subprocess.STDOUT, env=env,
                                  timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            out.write(b"\n(timed out)\n")
            return 124


def numeric_difference(old: object, new: object) -> tuple[float, str]:
    """The largest |old - new| between two JSON values of the same shape, and
    where it is ("" when equal); inf where the structure differs."""
    worst, where = 0.0, ""
    stack = [(old, new, "")]
    while stack:
        a, b, path = stack.pop()
        if isinstance(a, dict) and isinstance(b, dict):
            if set(a) != set(b):
                return float("inf"), path or "/"
            stack.extend((a[k], b[k], f"{path}/{k}") for k in a)
        elif isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b):
                return float("inf"), path or "/"
            stack.extend((x, y, f"{path}[{i}]") for i, (x, y) in enumerate(zip(a, b)))
        elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
            diff = abs(float(a) - float(b))
            if diff > worst:
                worst, where = diff, path
        elif a != b and not path.endswith(("version", "torch_version")):
            return float("inf"), path or "/"
    return worst, where


def live_fixtures(clone: Path, python: str, report: Report, logs: Path) -> None:
    """Re-run every generator in the clone; compare each rewritten fixture with
    the committed one."""
    manifest = json.loads((clone / FIXTURES / "fixture_manifest.json").read_text(encoding="utf-8"))["fixtures"]
    # A generator whose fixture needs data that is not committed is listed, not run.
    skipped = {entry["generator"]: entry["live_skip"] for entry in manifest.values() if entry.get("live_skip")}
    runnable = {entry["generator"] for entry in manifest.values() if not entry.get("live_skip")}
    generators = sorted(runnable - set(skipped))
    for generator, why in sorted(skipped.items()):
        if generator not in runnable:
            report.lines.append(f"  - skipped {generator}: {why}")
    failed_generators = []
    for generator in generators:
        script = clone / "cyxwiz-engine/tests/computation_truth" / generator
        if run([python, script.name], script.parent, logs / "live_generators.log", timeout=3600) != 0:
            failed_generators.append(generator)
    report.step("live: every generator runs", not failed_generators,
                f"{len(generators) - len(failed_generators)} of {len(generators)}"
                + (f"; failed: {', '.join(failed_generators)}" if failed_generators else ""))
    changed = subprocess.run(["git", "diff", "--name-only", "--", FIXTURES], cwd=clone,
                             capture_output=True, text=True).stdout.split()
    rows = []
    for path in changed:
        name = Path(path).name
        if not name.endswith(".json"):
            rows.append(f"  - {name}: binary or graph file changed")
            continue
        committed = subprocess.run(["git", "show", f"HEAD:{path}"], cwd=clone, capture_output=True,
                                   text=True, encoding="utf-8").stdout
        diff, where = numeric_difference(json.loads(committed), json.loads((clone / path).read_text(encoding="utf-8")))
        rows.append(f"  - {name}: largest difference {diff:.3g} at {where}")
    report.step("live: committed fixtures reproduce", not changed,
                f"{len(changed)} fixture(s) differ" if changed else "all equal")
    report.lines.extend(rows)
    subprocess.run(["git", "checkout", "--", FIXTURES], cwd=clone)


COMPUTE_RECORD = "compute-record.json"
COMPUTE_RECORD_SCHEMA = 1
EVIDENCE_FILE = "route-qualification.json"
# ComputePathEvidenceResultName (route_qualification_snapshot.cpp), and the
# words the merge prints for each
RESULT_WORDS = {"verified": "verified", "failed": "failed", "timed_out": "timed out", "crashed": "crashed",
                "absent": "absent", "not_checked": "not checked"}


def route_evidence_path(system: str | None = None, environ: dict | None = None) -> PurePath:
    """Where Verify writes the route evidence on this machine: the Engine's
    state folder (user_folders.h) / compute / route-qualification.json. As
    there, a relative environment value counts as unset."""
    system = system or platform.system()
    environ = os.environ if environ is None else environ
    kind = PureWindowsPath if system == "Windows" else PurePosixPath

    def absolute(name: str) -> PurePath | None:
        value = environ.get(name, "")
        return kind(value) if value and kind(value).is_absolute() else None

    temp_root = kind(tempfile.gettempdir()) / "cyxwiz"
    if system == "Windows":
        profile = absolute("USERPROFILE")
        local = absolute("LOCALAPPDATA") or (profile / "AppData" / "Local" if profile else None)
        state = local / "CyxWiz" if local else temp_root
    else:
        home = absolute("HOME")
        if home is None and hasattr(os, "getuid"):
            import pwd
            home = kind(pwd.getpwuid(os.getuid()).pw_dir)
        if system == "Darwin":
            state = home / "Library" / "Application Support" / "CyxWiz" if home else temp_root
        else:
            state_home = absolute("XDG_STATE_HOME") or (home / ".local" / "state" if home else None)
            state = state_home / "cyxwiz" if state_home else temp_root
    return state / "compute" / EVIDENCE_FILE


def compute_path_ctest_outcome(returncode: int | None, junit: Path | None, reason: str = "") -> dict:
    """`ctest -L compute_path` as data: passed / failed / not run, with its
    counts from the JUnit file. A run in which no test ran is "not run", never
    a pass."""
    outcome = {"outcome": "not run", "reason": reason, "passed": 0, "failed": 0, "not_run": 0, "total": 0}
    if returncode is None:
        return outcome
    if junit is not None and junit.exists():
        try:
            for case in ElementTree.parse(junit).getroot().iter("testcase"):
                status = case.get("status", "")
                if status == "fail" or case.find("failure") is not None or case.find("error") is not None:
                    outcome["failed"] += 1
                elif status in ("disabled", "notrun") or case.find("skipped") is not None:
                    outcome["not_run"] += 1
                else:
                    outcome["passed"] += 1
        except ElementTree.ParseError as error:
            outcome["reason"] = f"JUnit file unreadable: {error}"
    outcome["total"] = outcome["passed"] + outcome["failed"] + outcome["not_run"]
    if returncode != 0:
        outcome["outcome"] = "failed"
    elif outcome["passed"] > 0:
        outcome["outcome"] = "passed"
    else:
        outcome["reason"] = outcome["reason"] or "no compute_path test ran"
    return outcome


def build_compute_record(*, machine: str, date: str, commit: str, os_name: str, evidence: Path | None,
                         ctest: dict, copied: dict | None = None) -> dict:
    """compute-record.json: per route of the route evidence, the compute path
    entries Verify recorded. A missing, unreadable or provider-less evidence
    file is said so, never left as an empty list that reads like a pass."""
    rec = {"schema": COMPUTE_RECORD_SCHEMA, "machine": machine, "date": date, "commit": commit, "os": os_name,
           "evidence": "absent", "evidence_detail": "", "matrix_id": None, "captured_at": None,
           "provider_checks": "none recorded", "routes": [], "ctest_compute_path": ctest, "copied": copied or {}}
    if evidence is None or not evidence.exists():
        rec["evidence_detail"] = "no route evidence on this machine (Verify has not saved any)"
        return rec
    try:
        document = json.loads(evidence.read_text(encoding="utf-8"))
        routes = document["routes"]
        if not isinstance(routes, list):
            raise ValueError("routes is not a list")
    except (OSError, ValueError, KeyError, TypeError) as error:
        rec["evidence"] = "unreadable"
        rec["evidence_detail"] = f"{type(error).__name__}: {error}"
        return rec
    rec.update(evidence="present", matrix_id=document.get("matrix_id"), captured_at=document.get("captured_at"))
    for route in routes:
        entries = []
        for entry in route.get("compute_paths") or []:
            result = entry.get("result")
            entries.append({
                "family": entry.get("family"), "provider_id": entry.get("provider_id"),
                "status": entry.get("status"),
                # A name this script does not know is not checked, as the Engine reads it
                "result": result if result in RESULT_WORDS else "not_checked",
                "reason": entry.get("reason"), "stage": entry.get("stage"), "detail": entry.get("detail"),
                "largest_difference": entry.get("largest_difference"), "check_ms": entry.get("check_ms"),
                "module": {"file": entry.get("module_file"), "version": entry.get("module_version"),
                           "abi": entry.get("module_abi"), "sha256": entry.get("module_sha256")}})
        rec["routes"].append({
            "backend": route.get("backend"), "device_id": route.get("device_id"),
            "device_name": route.get("display_name"), "fingerprint": route.get("physical_fingerprint"),
            "driver": route.get("driver_version"), "certified": route.get("certified"),
            "provider_checks": "recorded" if entries else "none recorded", "compute_paths": entries})
    if any(route["compute_paths"] for route in rec["routes"]):
        rec["provider_checks"] = "recorded"
    return rec


def merge_records(reports: Path) -> str:
    """The newest compute-record.json of each machine under `reports` as a
    plain-text matrix: machines as rows, one column per (backend, family)."""
    newest: dict[str, tuple[tuple[str, str], dict]] = {}
    for path in sorted(reports.glob(f"*/{COMPUTE_RECORD}")):
        try:
            rec = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        machine = str(rec.get("machine") or path.parent.name)
        key = (str(rec.get("date") or ""), path.parent.name)
        if machine not in newest or key > newest[machine][0]:
            newest[machine] = (key, rec)
    if not newest:
        return f"no {COMPUTE_RECORD} under {reports}"

    # cells[machine][(backend, family)] = [(device id, provider, result)]
    cells: dict[str, dict[tuple[str, str], list[tuple]]] = {}
    for machine, (_, rec) in newest.items():
        row = cells.setdefault(machine, {})
        for route in rec.get("routes", []):
            for entry in route.get("compute_paths", []):
                row.setdefault((str(route.get("backend")), str(entry.get("family"))), []).append(
                    (route.get("device_id"), entry.get("provider_id"), entry.get("result")))
    columns = sorted({column for row in cells.values() for column in row})

    def cell(found: list[tuple] | None) -> str:
        if not found:
            return "no record"
        words = [RESULT_WORDS.get(result, "not checked") for _, _, result in found]
        if len(set(words)) == 1:
            return words[0]
        return ", ".join(f"#{device} {word}" for (device, _, _), word in zip(found, words))

    def ctest_cell(ctest: dict) -> str:
        if ctest.get("outcome") in ("passed", "failed"):
            return f"{ctest['outcome']} {ctest.get('passed', 0)}/{ctest.get('total', 0)}"
        return "not run"

    header = ["machine", "date"] + [f"{backend} {family}" for backend, family in columns] + \
             ["evidence", "provider checks", "ctest compute_path"]
    rows = []
    for machine in sorted(newest):
        rec = newest[machine][1]
        rows.append([machine, str(rec.get("date", ""))] + [cell(cells[machine].get(c)) for c in columns] +
                    [str(rec.get("evidence", "absent")), str(rec.get("provider_checks", "none recorded")),
                     ctest_cell(rec.get("ctest_compute_path") or {})])
    widths = [max(len(line[i]) for line in [header] + rows) for i in range(len(header))]
    text = [f"Compute paths by machine: the newest {COMPUTE_RECORD} of each machine", ""]
    for line in [header, ["-" * w for w in widths]] + rows:
        text.append("  ".join(value.ljust(width) for value, width in zip(line, widths)).rstrip())
    return "\n".join(text)


def compute_path_step(args: argparse.Namespace, clone: Path, build: Path, built: bool, folder: Path, logs: Path,
                      report: Report, date: str, commit: str) -> None:
    """`ctest -L compute_path` with CYXWIZ_EXPECT_PATH=registry, the machine's
    route evidence and the reports given by option, as compute-record.json."""
    report.lines += ["", "## Compute path", ""]
    junit = folder / "compute-path-junit.xml"
    log = logs / "compute_path.log"
    if args.skip_compute_path:
        ctest = compute_path_ctest_outcome(None, None, "skipped by option")
    elif not built:
        ctest = compute_path_ctest_outcome(None, None, "the configure or the oracle build failed")
    else:
        run(["ctest", "--test-dir", str(build), "--build-config", "Release", "-N", "-L", "compute_path"],
            clone, log)
        listed = [line for line in log.read_text(encoding="utf-8", errors="replace").splitlines()
                  if line.startswith("Total Tests:")]
        if not listed or listed[-1].split(":")[1].strip() == "0":
            ctest = compute_path_ctest_outcome(None, None, "this build registers no compute_path tests")
        elif run(["cmake", "--build", str(build), "--config", "Release", "--target", args.compute_path_target,
                  "--parallel", args.parallel], clone, logs / "build.log") != 0:
            ctest = compute_path_ctest_outcome(1, None, f"building {args.compute_path_target} failed")
        else:
            env = dict(os.environ, CYXWIZ_EXPECT_PATH="registry")
            code = run(["ctest", "--test-dir", str(build), "--build-config", "Release", "-L", "compute_path",
                        "--output-on-failure", "--timeout", "1800", "--output-junit", str(junit)],
                       clone, log, env=env)
            ctest = compute_path_ctest_outcome(code, junit)
    counts = f"{ctest['passed']} of {ctest['total']} passed" + (f"; {ctest['reason']}" if ctest["reason"] else "")
    if ctest["outcome"] == "not run":
        report.lines.append(f"- **ctest -L compute_path**: not run - {ctest['reason']}")
    else:
        report.step("ctest -L compute_path", ctest["outcome"] == "passed", counts)

    copied: dict[str, list[str]] = {"training_benchmark": [], "gate_reports": [], "missing": []}
    evidence_source = Path(route_evidence_path())
    evidence = None
    if evidence_source.exists():
        evidence = folder / EVIDENCE_FILE
        shutil.copy2(evidence_source, evidence)
    if args.training_benchmark:
        if args.training_benchmark.exists():
            shutil.copy2(args.training_benchmark, folder / args.training_benchmark.name)
            copied["training_benchmark"].append(args.training_benchmark.name)
        else:
            copied["missing"].append(str(args.training_benchmark))
    for gate in args.gate_report:
        if not gate.exists():
            copied["missing"].append(str(gate))
            continue
        (folder / "gate-reports").mkdir(exist_ok=True)
        target = folder / "gate-reports" / gate.name
        if target.exists():
            target = target.with_name(f"{len(copied['gate_reports'])}_{gate.name}")
        shutil.copy2(gate, target)
        copied["gate_reports"].append(f"gate-reports/{target.name}")

    rec = build_compute_record(machine=platform.node(), date=date, commit=commit, os_name=platform.platform(),
                               evidence=evidence, ctest=ctest, copied=copied)
    (folder / COMPUTE_RECORD).write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    report.lines.append(f"- route evidence: {rec['evidence']}"
                        + (f" ({rec['evidence_detail']})" if rec["evidence_detail"] else "")
                        + f"; provider checks: {rec['provider_checks']}")
    for route in rec["routes"]:
        name = f"{route['backend']}:{route['device_id']} {route['device_name'] or ''}".rstrip()
        if not route["compute_paths"]:
            report.lines.append(f"  - {name}: no provider checks recorded")
        for entry in route["compute_paths"]:
            why = ", ".join(str(v) for v in (entry["stage"], entry["reason"]) if v)
            report.lines.append(f"  - {name} {entry['family']} ({entry['provider_id']}): "
                                f"{RESULT_WORDS[entry['result']]}" + (f" - {why}" if why else ""))
    for name in copied["training_benchmark"] + copied["gate_reports"]:
        report.lines.append(f"- copied {name}")
    for name in copied["missing"]:
        report.lines.append(f"- not found, not copied: {name}")
    report.lines.append(f"- record: {COMPUTE_RECORD}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clone", type=Path, help="a clone used only by this script")
    parser.add_argument("--reports", type=Path, help="where dated report folders go")
    parser.add_argument("--remote", default=DEFAULT_REMOTE)
    parser.add_argument("--branch", default="Nodes_Implementation")
    parser.add_argument("--devices", default="cpu", help='e.g. "cpu;cuda;opencl" (CYXWIZ_ORACLE_DEVICES)')
    parser.add_argument("--build-dir", default="build-oracle", help="relative to the clone")
    parser.add_argument("--cmake-arg", action="append", default=[], help="extra configure argument (repeat)")
    parser.add_argument("--python", default=sys.executable, help="the Python with torch for --live")
    parser.add_argument("--live", action="store_true", help="re-run the fixture generators (needs torch etc.)")
    parser.add_argument("--parallel", default="4", help="build and ctest parallelism")
    parser.add_argument("--skip-compute-path", action="store_true",
                        help="do not run ctest -L compute_path (the route evidence and the record are still written)")
    parser.add_argument("--compute-path-target", default="cyxwiz-tests",
                        help="the build target the compute_path tests run (built only when the build registers them)")
    parser.add_argument("--training-benchmark", type=Path,
                        help="a training benchmark results file to copy into the report folder")
    parser.add_argument("--gate-report", type=Path, action="append", default=[],
                        help="a gate's report file to copy into the report folder (repeat)")
    parser.add_argument("--merge", type=Path, metavar="REPORTS",
                        help="print the machine x device matrix of the newest compute record of each machine "
                             "under REPORTS, and do nothing else")
    args = parser.parse_args()

    if args.merge:
        print(merge_records(args.merge))
        return 0
    if args.clone is None or args.reports is None:
        parser.error("--clone and --reports are required (except with --merge)")

    now = dt.datetime.now()
    stamp = now.strftime("%Y-%m-%d_%H%M")
    folder = args.reports / f"{stamp}_{platform.node()}"
    logs = folder / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    report = Report(folder)
    clone = args.clone.resolve()

    if not (clone / ".git").exists():
        clone.parent.mkdir(parents=True, exist_ok=True)
        ok = run(["git", "clone", args.remote, str(clone)], clone.parent, logs / "git.log") == 0
        report.step("clone", ok)
        if not ok:
            report.write([f"# Oracle nightly {stamp} on {platform.node()}"])
            return 1
    ok = (run(["git", "fetch", "origin", args.branch], clone, logs / "git.log") == 0 and
          run(["git", "checkout", "--force", "--detach", f"origin/{args.branch}"], clone, logs / "git.log") == 0 and
          run(["git", "clean", "-fdx", "-e", args.build_dir], clone, logs / "git.log") == 0)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=clone, capture_output=True, text=True).stdout.strip()
    report.step("fetch", ok, f"origin/{args.branch} at {commit[:12]}")
    header = [f"# Oracle nightly {stamp} on {platform.node()}",
              "", f"- commit: {commit}", f"- devices: {args.devices}", f"- OS: {platform.platform()}"]

    build = clone / args.build_dir
    if ok:
        configure = ["cmake", "-S", ".", "-B", str(build), "-DCMAKE_BUILD_TYPE=Release",
                     "-DCYXWIZ_BUILD_TESTS=ON", f"-DCYXWIZ_ORACLE_DEVICES={args.devices}"] + args.cmake_arg
        ok = run(configure, clone, logs / "configure.log") == 0
        report.step("configure", ok)
    if ok:
        ok = run(["cmake", "--build", str(build), "--config", "Release", "--target", "cyxwiz-oracle-tests",
                  "--parallel", args.parallel], clone, logs / "build.log") == 0
        report.step("build the oracle tests", ok)
    if ok:
        junit = folder / "oracle-junit.xml"
        code = run(["ctest", "--test-dir", str(build), "--build-config", "Release", "-L", "oracle",
                    "--output-on-failure", "--timeout", "1800", "--parallel", args.parallel,
                    "--output-junit", str(junit)], clone, logs / "ctest.log")
        summary = ""
        for line in (logs / "ctest.log").read_text(encoding="utf-8", errors="replace").splitlines():
            if "tests passed" in line:
                summary = line.strip()
        report.step("ctest -L oracle", code == 0, summary)
        last = build / "Testing" / "Temporary" / "LastTest.log"
        if last.exists():
            shutil.copy2(last, logs / "LastTest.log")
    if args.live and (clone / FIXTURES).exists():
        live_fixtures(clone, args.python, report, logs)
    compute_path_step(args, clone, build, ok, folder, logs, report, now.isoformat(timespec="minutes"), commit)

    report.write(header)
    print(f"report: {folder / 'report.md'}")
    return 1 if report.failed else 0


if __name__ == "__main__":
    sys.exit(main())
