#!/usr/bin/env python3
"""Install and exercise a native CPU-base artifact on a fresh runner."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Callable
import zipfile

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from backend_pack_contract import (  # noqa: E402
    ContractError,
    canonical_json_bytes,
    validate_active_runtime,
    validate_pack_manifest,
)
from backend_pack_target import (  # noqa: E402
    BackendPackTargetError,
    detect_backend_pack_target,
)
from elf_runtime_closure import (  # noqa: E402
    is_elf,
    is_linux_system_library,
    parse_ldd_dependencies,
)
from macho_runtime_closure import (  # noqa: E402
    is_macho,
    is_system_dependency,
    parse_otool_dependencies,
)
from pe_runtime_closure import (  # noqa: E402
    audit_gpu_runtime_imports,
    audit_msvc_runtime_closure,
)


class CpuBaseSmokeError(RuntimeError):
    pass


OPERATIONS = (
    "constant",
    "tensor_row_major",
    "cyxwiz_bce_forward",
    "cyxwiz_bce_backward",
    "dense_compute_benchmark",
)
OVERRIDE_VARIABLES = (
    "AF_PATH",
    "AF_PLUGIN_PATH",
    "CYXWIZ_ARRAYFIRE_DIR",
    "AF_BUILD_PATH",
    "AF_BUILD_LIB_CUSTOM_PATH",
    "PYTHONHOME",
    "PYTHONPATH",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_manifest(path: Path, archive: Path) -> dict[str, Any]:
    document = json.loads(path.read_text(encoding="utf-8"))
    validation_document = document
    if not document.get("signatures"):
        validation_document = {
            **document,
            "signatures": [{
                "key_id": "ci-structural-validation",
                "algorithm": "ed25519",
                "value": "A" * 86,
            }],
        }
    validate_pack_manifest(validation_document)
    signed = document["signed"]
    signature_input = archive.with_suffix(archive.suffix + ".signed.json")
    if not signature_input.is_file():
        raise CpuBaseSmokeError("Canonical signature input is missing")
    if signature_input.read_bytes() != canonical_json_bytes(signed):
        raise CpuBaseSmokeError("Canonical signature input differs from the manifest")
    if signed["pack_kind"] != "base" or signed["backend"] != "cpu":
        raise CpuBaseSmokeError("Manifest does not describe a CPU base")
    try:
        target = detect_backend_pack_target()
    except BackendPackTargetError as error:
        raise CpuBaseSmokeError(str(error)) from error
    if (
        signed["platform"] != target.platform
        or signed["architecture"] != target.architecture
    ):
        raise CpuBaseSmokeError(
            "Manifest target differs from the clean-runner host: "
            f"{signed['platform']}-{signed['architecture']}"
        )
    archive_contract = signed["archive"]
    if archive.name != archive_contract["file_name"]:
        raise CpuBaseSmokeError("Archive name differs from its manifest")
    if archive.stat().st_size != archive_contract["size"]:
        raise CpuBaseSmokeError("Archive size differs from its manifest")
    if sha256_file(archive) != archive_contract["sha256"]:
        raise CpuBaseSmokeError("Archive digest differs from its manifest")
    return document


def safe_extract(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=False)
    root = destination.resolve()
    with zipfile.ZipFile(archive) as package:
        for member in package.infolist():
            target = (destination / member.filename).resolve()
            if target != root and root not in target.parents:
                raise CpuBaseSmokeError(
                    f"Archive member escapes the base directory: {member.filename}"
                )
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with package.open(member) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output)
            mode = (member.external_attr >> 16) & 0o777
            if mode:
                target.chmod(mode)


def install(archive: Path, manifest: dict[str, Any], install_root: Path) -> Path:
    if install_root.exists() and any(install_root.iterdir()):
        raise CpuBaseSmokeError(f"Install root is not empty: {install_root}")
    install_root.mkdir(parents=True, exist_ok=True)
    signed = manifest["signed"]
    runtime_root = install_root / "runtime"
    base = runtime_root / "base" / signed["pack_id"]
    safe_extract(archive, base)
    suffix = ".exe" if os.name == "nt" else ""
    bootstrapper = base / f"cyxwiz-runtime-bootstrapper{suffix}"
    if not bootstrapper.is_file():
        raise CpuBaseSmokeError("CPU base is missing its runtime bootstrapper")
    shutil.copy2(bootstrapper, install_root / bootstrapper.name)
    finalizer = base / f"cyxwiz-product-removal-finalizer{suffix}"
    if not finalizer.is_file():
        raise CpuBaseSmokeError("CPU base is missing its product-removal finalizer")
    shutil.copy2(finalizer, install_root / finalizer.name)
    cli = base / f"cyxwiz-cli{suffix}"
    if not cli.is_file():
        raise CpuBaseSmokeError("CPU base is missing cyxwiz-cli")
    shutil.copy2(cli, install_root / cli.name)
    state = {
        "schema_version": 1,
        "runtime_set_id": signed["runtime_set_id"],
        "generation": 1,
        "base_pack_id": signed["pack_id"],
        "packs": [],
    }
    validate_active_runtime(state)
    (runtime_root / "active-runtime.json").write_text(
        json.dumps(state, indent=2) + "\n", encoding="utf-8"
    )
    return base


def user_profile(install_root: Path) -> Path:
    """The scratch profile every check runs with: the Engine's user folders."""
    return install_root / "user-profile"


def user_folder_environment(profile: Path) -> dict[str, str]:
    """Points the user folders the Engine writes to into `profile`."""
    return {
        "APPDATA": str(profile / "AppData" / "Roaming"),
        "LOCALAPPDATA": str(profile / "AppData" / "Local"),
        "USERPROFILE": str(profile),
        "HOME": str(profile),
        "XDG_STATE_HOME": str(profile / ".local" / "state"),
        "XDG_CACHE_HOME": str(profile / ".cache"),
    }


def expected_engine_log(profile: Path, system: str | None = None) -> Path:
    """Where an installed Engine writes engine_log.txt with `profile` as its user folders."""
    system = system or platform.system()
    if system == "Windows":
        return profile / "AppData" / "Local" / "CyxWiz" / "Engine" / "logs" / "engine_log.txt"
    if system == "Darwin":
        return profile / "Library" / "Logs" / "CyxWiz" / "engine_log.txt"
    return profile / ".local" / "state" / "cyxwiz" / "engine" / "logs" / "engine_log.txt"


def contaminated_environment(install_root: Path) -> dict[str, str]:
    environment = os.environ.copy()
    environment.update(user_folder_environment(user_profile(install_root)))
    marker = install_root / "cyxwiz-untrusted-marker"
    for name in OVERRIDE_VARIABLES:
        environment[name] = str(marker)
    if os.name == "nt":
        windows = Path(environment.get("SystemRoot", r"C:\Windows"))
        environment["PATH"] = os.pathsep.join(
            (str(marker), str(windows / "System32"))
        )
    else:
        environment["PATH"] = os.pathsep.join((str(marker), "/usr/bin", "/bin"))
    return environment


def package_environment(install_root: Path, base: Path) -> dict[str, str]:
    environment = contaminated_environment(install_root)
    for name in OVERRIDE_VARIABLES:
        environment.pop(name, None)
    library_directories = (
        base,
        base / "lib",
        base / "arrayfire" / ("bin" if os.name == "nt" else "lib"),
        base / "python",
        *(() if os.name == "nt" else (base / "python" / "lib",)),
    )
    if os.name == "nt":
        windows = Path(environment.get("SystemRoot", r"C:\Windows"))
        environment["PATH"] = os.pathsep.join(
            (*map(str, library_directories), str(windows / "System32"))
        )
    else:
        environment["PATH"] = "/usr/bin:/bin:/usr/sbin:/sbin"
        loader = "DYLD_LIBRARY_PATH" if platform.system() == "Darwin" else "LD_LIBRARY_PATH"
        environment[loader] = os.pathsep.join(map(str, library_directories))
    environment["CYXWIZ_ACTIVE_RUNTIME_ROOT"] = str(install_root / "runtime")
    return environment


def run_checked(
    executable: Path,
    arguments: list[str],
    environment: dict[str, str],
    timeout: int,
) -> tuple[dict[str, Any], str]:
    started = time.perf_counter_ns()
    result = subprocess.run(
        [str(executable), *arguments],
        cwd=executable.parent,
        env=environment,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
        timeout=timeout,
    )
    duration_ms = round((time.perf_counter_ns() - started) / 1_000_000, 3)
    if result.returncode != 0:
        raise CpuBaseSmokeError(
            f"{executable.name} returned {result.returncode}: {result.stdout.strip()}"
        )
    return ({
        "name": executable.name,
        "arguments": arguments,
        "observed_exit_code": result.returncode,
        "duration_ms": duration_ms,
        "output_sha256": hashlib.sha256(result.stdout.encode("utf-8")).hexdigest(),
        "status": "passed",
    }, result.stdout)


def parse_engine_smoke(output: str, python_version: str | None = None) -> None:
    expected = (
        "package_smoke schema=1 status=pass effective_backend=cpu "
        "effective_device=0 runtime_isolation=pass checksum=70"
    )
    if expected not in output:
        raise CpuBaseSmokeError("Engine did not report a passing CPU package smoke")
    # A base that declares a bundled Python must prove embedded scripting
    # starts from it (the Engine initializes the interpreter from python/).
    if python_version is not None and f"{expected} python={python_version}" not in output:
        raise CpuBaseSmokeError(
            f"Engine did not start the bundled Python {python_version}"
        )


def declared_python_version(base: Path) -> str | None:
    path = base / "RUNTIME_VERSIONS.json"
    if not path.is_file():
        return None
    value = json.loads(path.read_text(encoding="utf-8")).get("python")
    return value if isinstance(value, str) else None


def parse_probe(output: str, operation: str) -> None:
    result = re.search(
        rf"probe_result schema=1 backend=cpu device_id=0 "
        rf"operation={re.escape(operation)} status=pass "
        rf"effective_backend=\d+ effective_device=0",
        output,
    )
    if result is None:
        raise CpuBaseSmokeError(f"CPU route probe did not pass {operation}")


def audit_runtime_modules(output: str, base: Path) -> list[str]:
    modules = re.findall(
        r"runtime_module point=\w+ name=(\S+) path='([^']+)'", output
    )
    unique: list[str] = []
    canonical_base = base.resolve()
    for reported_name, raw in modules:
        path = Path(raw).resolve()
        if canonical_base not in path.parents:
            name = reported_name.lower()
            if name.startswith("af") or name.startswith("mkl_rt"):
                raise CpuBaseSmokeError(
                    f"Runtime module loaded outside CPU base: {path.name}"
                )
            continue
        relative = path.relative_to(canonical_base).as_posix()
        if relative not in unique:
            unique.append(relative)
    lowered = [Path(item).name.lower() for item in unique]
    for required in ("af.dll", "afcpu.dll"):
        if required not in lowered:
            raise CpuBaseSmokeError(f"Package-local {required} was not observed")
    if not any(name.startswith("mkl_rt") for name in lowered):
        raise CpuBaseSmokeError("Package-local oneMKL CPU runtime was not observed")
    return unique


def audit_macos_dependencies(base: Path) -> list[str]:
    required = (
        base / "arrayfire" / "lib" / "libaf.dylib",
        base / "arrayfire" / "lib" / "libaf.3.dylib",
        base / "arrayfire" / "lib" / "libafcpu.dylib",
        base / "arrayfire" / "lib" / "libafcpu.3.dylib",
    )
    for path in required:
        if not path.is_file():
            raise CpuBaseSmokeError(f"Package-local {path.name} is missing")
    audited: list[str] = []
    candidates = [
        path for path in base.rglob("*")
        if path.is_file() and is_macho(path)
    ]
    for path in candidates:
        result = subprocess.run(
            ["otool", "-L", str(path)],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
            timeout=30,
        )
        if result.returncode != 0:
            raise CpuBaseSmokeError(
                f"Cannot inspect packaged Mach-O file {path.name}: {result.stdout.strip()}"
            )
        dependencies = parse_otool_dependencies(result.stdout)
        for dependency in dependencies:
            if (
                is_system_dependency(dependency)
                or dependency.startswith(("@loader_path/", "@rpath/"))
            ):
                continue
            raise CpuBaseSmokeError(
                f"{path.name} retains a non-system absolute dependency: "
                f"{dependency}"
            )
        audited.append(path.relative_to(base).as_posix())
    return audited


def audit_linux_dependencies(
    base: Path, environment: dict[str, str]
) -> list[str]:
    required = (
        base / "arrayfire" / "lib" / "libaf.so",
        base / "arrayfire" / "lib" / "libaf.so.3",
        base / "arrayfire" / "lib" / "libafcpu.so",
        base / "arrayfire" / "lib" / "libafcpu.so.3",
    )
    for path in required:
        if not path.is_file():
            raise CpuBaseSmokeError(f"Package-local {path.name} is missing")
    audited: list[str] = []
    canonical_base = base.resolve()
    candidates = [
        path for path in base.rglob("*")
        if path.is_file() and is_elf(path)
    ]
    for path in candidates:
        result = subprocess.run(
            ["ldd", str(path)],
            env=environment,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
            timeout=30,
        )
        if result.returncode != 0:
            raise CpuBaseSmokeError(
                f"Cannot inspect packaged ELF file {path.name}: {result.stdout.strip()}"
            )
        for dependency in parse_ldd_dependencies(result.stdout):
            if dependency.path is None:
                raise CpuBaseSmokeError(
                    f"{path.name} has unresolved dependency {dependency.name}"
                )
            if is_linux_system_library(dependency.path):
                continue
            resolved = dependency.path.resolve()
            if resolved != canonical_base and canonical_base not in resolved.parents:
                raise CpuBaseSmokeError(
                    f"{path.name} resolved outside the CPU base: {resolved}"
                )
        audited.append(path.relative_to(base).as_posix())
    return audited


def package_inventory(install_root: Path) -> tuple[list[dict[str, Any]], int]:
    files: list[dict[str, Any]] = []
    total = 0
    for path in sorted(item for item in install_root.rglob("*") if item.is_file()):
        relative = path.relative_to(install_root).as_posix()
        if relative in ("runtime/bootstrapper.log",):
            continue
        size = path.stat().st_size
        total += size
        files.append({"path": relative, "size_bytes": size, "sha256": sha256_file(path)})
    return files, total


def base_inventory(base: Path) -> dict[str, str]:
    """Every file of the installed base and its digest."""
    inventory: dict[str, str] = {}
    for path in sorted(item for item in base.rglob("*") if item.is_file()):
        relative = path.relative_to(base).as_posix()
        try:
            inventory[relative] = sha256_file(path)
        except OSError as error:
            raise CpuBaseSmokeError(f"Cannot read the installed base file {relative}: {error}") from error
    return inventory


def base_inventory_from_package(
    files: list[dict[str, Any]], install_root: Path, base: Path
) -> dict[str, str]:
    """The base's part of a package inventory, so the base is hashed once before the checks."""
    prefix = base.relative_to(install_root).as_posix() + "/"
    return {
        entry["path"][len(prefix):]: entry["sha256"]
        for entry in files
        if entry["path"].startswith(prefix)
    }


SYMBOL_PATH_VARIABLES = ("_NT_SYMBOL_PATH", "_NT_ALT_SYMBOL_PATH")
# ArrayFire, exception and stack-trace lines first, then other error lines
SYMBOL_EVIDENCE_LINES = (
    re.compile(r"arrayfire|exception|stack ?trace", re.IGNORECASE),
    re.compile(r"error", re.IGNORECASE),
)
SYMBOL_EVIDENCE_MAX_LINES = 8
SYMBOL_EVIDENCE_LINE_CHARS = 300


def symbol_store_evidence(sources: list[tuple[str, str]], environment: dict[str, str]) -> str:
    """What may have started the symbolizer: the symbol path the check saw and
    its ArrayFire, exception, stack-trace and error lines, each named by the
    text it came from (the output, the log)."""
    paths = ", ".join(
        f"{name}={environment[name]}" if environment.get(name) else f"{name} unset"
        for name in SYMBOL_PATH_VARIABLES
    )
    lines: list[str] = []
    for pattern in SYMBOL_EVIDENCE_LINES:
        for label, text in sources:
            for line in text.splitlines():
                entry = f"{label}: {line.strip()[:SYMBOL_EVIDENCE_LINE_CHARS]}"
                if pattern.search(line) and entry not in lines:
                    lines.append(entry)
    shown = lines[:SYMBOL_EVIDENCE_MAX_LINES]
    return f"{paths}; its lines: " + (" | ".join(shown) if shown else "none about errors or ArrayFire")


def note_symbol_store(
    base: Path, step: str, first_step: list[str],
    sources: Callable[[], list[tuple[str, str]]] | None = None,
    environment: dict[str, str] | None = None,
) -> None:
    """Windows symbol-server downloads land in sym/ of the working folder (the
    base): remember the first check after which it exists, with what may have
    started it, so a failure names both. The sources are read only then."""
    if not first_step and (base / "sym").exists():
        texts = sources() if sources is not None else []
        seen = dict(os.environ) if environment is None else environment
        first_step.append(f"{step} ({symbol_store_evidence(texts, seen)})")


def read_text_if_any(path: Path) -> str:
    """A file's text for evidence, or nothing when it is missing or cannot be read."""
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def require_base_unchanged(base: Path, before: dict[str, str], symbol_step: list[str]) -> None:
    """The base is a signed package: running it must add, change or remove nothing."""
    after = base_inventory(base)
    added = sorted(set(after) - set(before))
    removed = sorted(set(before) - set(after))
    changed = sorted(path for path in set(before) & set(after) if before[path] != after[path])
    problems = [
        *(f"added {path}" for path in added),
        *(f"changed {path}" for path in changed),
        *(f"removed {path}" for path in removed),
    ]
    if problems:
        raise CpuBaseSmokeError(
            "Running the installed base changed it: " + "; ".join(problems[:20])
            + (f" (and {len(problems) - 20} more)" if len(problems) > 20 else "")
            + (f"; sym/ first seen after: {symbol_step[0]}" if symbol_step else "")
        )


def require_engine_log(profile: Path) -> Path:
    """The Engine logged to the user's log folder, not into the base."""
    log = expected_engine_log(profile)
    if not log.is_file():
        raise CpuBaseSmokeError(f"The Engine wrote no log in the user's log folder: {log}")
    return log


def verify(
    archive: Path,
    manifest_path: Path,
    install_root: Path,
    artifact_id: str,
) -> dict[str, Any]:
    if platform.system() not in ("Windows", "Darwin", "Linux"):
        raise CpuBaseSmokeError(
            "CPU-base clean-machine verification requires Windows, Linux, or macOS"
        )
    archive = archive.resolve()
    manifest_path = manifest_path.resolve()
    install_root = install_root.resolve()
    manifest = load_manifest(manifest_path, archive)
    base = install(archive, manifest, install_root)
    files, installed_size = package_inventory(install_root)
    base_before = base_inventory_from_package(files, install_root, base)
    profile = user_profile(install_root)
    profile.mkdir(parents=True, exist_ok=True)
    if platform.system() == "Windows":
        # Hosted runners have the VC++ redistributable, so launching cannot
        # prove the package carries its own MSVC runtime; check the imports.
        missing_runtime = audit_msvc_runtime_closure(install_root)
        if missing_runtime:
            raise CpuBaseSmokeError(
                "MSVC runtime is not app-local: " + "; ".join(missing_runtime)
            )
        # GPU stacks come from optional packs through ArrayFire's plugin
        # loader; a direct import would stop the base loading without them.
        gpu_imports = audit_gpu_runtime_imports(install_root)
        if gpu_imports:
            raise CpuBaseSmokeError(
                "CPU base links a GPU runtime directly: " + "; ".join(gpu_imports)
            )

    suffix = ".exe" if os.name == "nt" else ""
    bootstrapper = install_root / f"cyxwiz-runtime-bootstrapper{suffix}"
    engine_check, engine_output = run_checked(
        bootstrapper,
        ["--runtime-root", str(install_root / "runtime"), "--package-smoke"],
        contaminated_environment(install_root),
        60,
    )
    parse_engine_smoke(engine_output, declared_python_version(base))
    symbol_step: list[str] = []
    note_symbol_store(
        base, "the Engine package smoke", symbol_step,
        lambda: [("output", engine_output), ("log", read_text_if_any(expected_engine_log(profile)))],
        contaminated_environment(install_root),
    )

    # cyxwiz-cli reaches the base's plugin check tool with the runtime's
    # library path: with no folder the tool starts (its libraries load) and
    # prints its usage, exit 2.
    cli_result = subprocess.run(
        [str(install_root / f"cyxwiz-cli{suffix}"), "--runtime-root", str(install_root / "runtime"),
         "plugin-check"],
        cwd=install_root,
        env=contaminated_environment(install_root),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
        timeout=60,
    )
    if cli_result.returncode != 2 or "usage: cyxwiz-plugin-check" not in cli_result.stdout:
        raise CpuBaseSmokeError(
            f"cyxwiz-cli plugin-check did not reach the plugin check tool "
            f"(exit {cli_result.returncode}): {cli_result.stdout.strip()}"
        )
    note_symbol_store(base, "cyxwiz-cli plugin-check", symbol_step,
                      lambda: [("output", cli_result.stdout)], contaminated_environment(install_root))

    probe = base / f"cyxwiz-route-probe{suffix}"
    if not probe.is_file():
        raise CpuBaseSmokeError("CPU base is missing its route probe")
    checks = [engine_check]
    module_paths: list[str] = []
    benchmark: dict[str, Any] = {}
    for operation in OPERATIONS:
        check, output = run_checked(
            probe,
            ["--backend", "cpu", "--device", "0", "--operation", operation],
            package_environment(install_root, base),
            120,
        )
        parse_probe(output, operation)
        if operation == "constant" and platform.system() == "Windows":
            module_paths = audit_runtime_modules(output, base)
        if operation == "dense_compute_benchmark":
            timing = re.search(r"median_iteration_ms=([0-9.]+)", output)
            if timing is None:
                raise CpuBaseSmokeError("Dense CPU benchmark did not report a timing")
            benchmark = {
                "benchmark_id": "dense-compute-v1",
                "median_iteration_ms": float(timing.group(1)),
            }
        checks.append(check)
        note_symbol_store(base, f"the route probe's {operation}", symbol_step,
                          lambda: [("output", output)], package_environment(install_root, base))

    if platform.system() == "Darwin":
        module_paths = audit_macos_dependencies(base)
    elif platform.system() == "Linux":
        module_paths = audit_linux_dependencies(
            base, package_environment(install_root, base)
        )
    # Nothing the checks ran wrote into the base; the Engine's log is in the
    # user's log folder.
    require_base_unchanged(base, base_before, symbol_step)
    engine_log = require_engine_log(profile)
    signed = manifest["signed"]
    return {
        "schema_version": 1,
        "artifact_id": artifact_id,
        "artifact_kind": f"{signed['platform']}_cpu_base",
        "publication_status": (
            "signed" if manifest["signatures"] else "ci_unsigned_signing_request"
        ),
        "host": {"system": platform.system(), "machine": platform.machine()},
        "pack_id": signed["pack_id"],
        "runtime_set_id": signed["runtime_set_id"],
        "arrayfire_version": signed["arrayfire"]["version"],
        "archive": signed["archive"],
        "installed_size_bytes": installed_size,
        "file_count": len(files),
        "files": files,
        "development_path_isolation": {
            "status": "passed",
            "contaminated_variables": ["PATH", *OVERRIDE_VARIABLES],
            "package_runtime_modules": module_paths,
        },
        "checks": checks,
        "base_unchanged": {
            "status": "passed",
            "file_count": len(base_before),
            "engine_log": engine_log.relative_to(install_root).as_posix(),
        },
        "cpu_benchmark": benchmark,
        "accelerator_routes": [
            {"route": route, "status": "not_run", "reason": "physical_supported_hardware_required"}
            for route in ("cuda", "opencl", "oneapi")
        ],
        "result": "passed",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--install-root", required=True, type=Path)
    parser.add_argument("--artifact-id", default="native-cpu-base")
    parser.add_argument("--evidence", type=Path)
    arguments = parser.parse_args()
    try:
        evidence = verify(
            arguments.archive,
            arguments.manifest,
            arguments.install_root,
            arguments.artifact_id,
        )
        if arguments.evidence:
            arguments.evidence.parent.mkdir(parents=True, exist_ok=True)
            arguments.evidence.write_text(
                json.dumps(evidence, indent=2) + "\n", encoding="utf-8"
            )
            print(f"CPU-base evidence written: {arguments.evidence}")
        print(f"Native CPU-base package smoke passed: {arguments.artifact_id}")
    except (
        ContractError,
        CpuBaseSmokeError,
        OSError,
        subprocess.SubprocessError,
        zipfile.BadZipFile,
    ) as error:
        print(f"CPU-base package smoke failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
