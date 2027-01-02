#!/usr/bin/env python3
"""Build truthful CyxWiz redistribution archives and backend packs."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from backend_pack_contract import (  # noqa: E402
    PLUGIN_DESCRIPTION_MAX_BYTES,
    PLUGIN_NAME_MAX_BYTES,
    ContractError,
    canonical_json_bytes,
    display_text,
    plugin_requires,
    validate_pack_manifest,
)
from backend_pack_target import (  # noqa: E402
    BackendPackTarget,
    BackendPackTargetError,
    detect_backend_pack_target,
)
from elf_runtime_closure import (  # noqa: E402
    ElfClosureError,
    close_linux_runtime,
)
from macho_runtime_closure import (  # noqa: E402
    MachOClosureError,
    close_macos_runtime,
)
from python_runtime_package import (  # noqa: E402
    copy_python_runtime,
    copy_standalone_python,
)


SUPPORTED_BACKENDS = ("cpu", "cuda", "oneapi", "opencl")


class PackageError(RuntimeError):
    pass


@dataclass(frozen=True)
class PackagePaths:
    root: Path
    redist: Path
    build: Path
    resources: Path
    templates: Path
    output_root: Path
    vcpkg_installed_dirs: tuple[Path, ...] = ()


@dataclass(frozen=True)
class Component:
    path: str
    size: int
    sha256: str
    source: str
    executable: bool = False  # declared a program; libraries and .exe files are known by suffix


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a validated CyxWiz redistribution package."
    )
    parser.add_argument("profile", choices=("minimal", "full", "base", "pack", "plugin"))
    parser.add_argument("--version", help="CyxWiz version; inferred when omitted")
    parser.add_argument("--build-dir", type=Path)
    parser.add_argument("--resources-dir", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument(
        "--vcpkg-installed-dir", type=Path, action="append", default=[],
        help="vcpkg installed root used by this build; repeat for isolated dependency overlays",
    )
    parser.add_argument("--arrayfire-dir", type=Path)
    parser.add_argument("--python-dir", type=Path)
    parser.add_argument("--python-version")
    parser.add_argument(
        "--intel-runtime-license-dir",
        type=Path,
        help="Notices for bundled Intel MKL/SYCL runtimes",
    )
    parser.add_argument(
        "--nvidia-runtime-license-dir",
        type=Path,
        help="Notices for bundled NVIDIA CUDA runtimes",
    )
    parser.add_argument(
        "--backends",
        default="cpu",
        help="Comma-separated full-package backends (cpu is always included)",
    )
    parser.add_argument(
        "--backend",
        choices=("cuda", "opencl", "oneapi"),
        help="Single optional backend emitted by the pack profile",
    )
    parser.add_argument(
        "--pack-version",
        default="1",
        help="Backend/base pack revision used in artifact identity",
    )
    parser.add_argument(
        "--runtime-set-id",
        help="Compatible runtime-set identity; inferred from ArrayFire when omitted",
    )
    parser.add_argument(
        "--base-pack-id",
        help="Companion base identity required by the pack profile",
    )
    parser.add_argument(
        "--plugin-dir",
        type=Path,
        help="Built plugin folder (plugin.json, its library folder, assets/) for the plugin profile",
    )
    parser.add_argument(
        "--third-party-license",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="Plugin profile: a third-party notice packaged as THIRD_PARTY_LICENSES/NAME/; "
        "PATH is relative to --plugin-dir; repeat for each notice",
    )
    parser.add_argument(
        "--signing-key-id",
        default="release-signing-required",
        help="Public signing-key identity used for a supplied detached signature",
    )
    parser.add_argument(
        "--signature",
        help="Unpadded base64url Ed25519 signature over the emitted .signed.json",
    )
    parser.add_argument(
        "--generated-utc",
        help="Reproducible UTC timestamp; otherwise SOURCE_DATE_EPOCH/current UTC",
    )
    parser.add_argument(
        "--stage-only", action="store_true", help="Validate and stage without archiving"
    )
    return parser.parse_args(argv)


def host_target() -> BackendPackTarget:
    try:
        return detect_backend_pack_target()
    except BackendPackTargetError as error:
        raise PackageError(str(error)) from error


def default_paths(script: Path, args: argparse.Namespace) -> PackagePaths:
    redist = script.resolve().parent.parent
    root = redist.parent
    return PackagePaths(
        root=root,
        redist=redist,
        build=(args.build_dir or root / "build" / "bin" / "Release").resolve(),
        resources=(args.resources_dir or root / "cyxwiz-engine" / "resources").resolve(),
        templates=(redist / "templates").resolve(),
        output_root=(args.output_root or redist / "output").resolve(),
        vcpkg_installed_dirs=tuple(path.resolve() for path in args.vcpkg_installed_dir),
    )


def parse_backends(value: str) -> tuple[str, ...]:
    requested = {item.strip().lower() for item in value.split(",") if item.strip()}
    unknown = requested.difference(SUPPORTED_BACKENDS)
    if unknown:
        raise PackageError(f"Unsupported backend(s): {', '.join(sorted(unknown))}")
    requested.add("cpu")
    return tuple(name for name in SUPPORTED_BACKENDS if name in requested)


def infer_cyxwiz_version(root: Path) -> str:
    header = root / "cyxwiz-backend" / "include" / "cyxwiz" / "version.h"
    text = header.read_text(encoding="utf-8")
    values = {}
    for part in ("MAJOR", "MINOR", "PATCH"):
        match = re.search(rf"#define\s+CYXWIZ_VERSION_{part}\s+(\d+)", text)
        if not match:
            raise PackageError("Pass --version; CyxWiz version could not be inferred")
        values[part] = match.group(1)
    return f"{values['MAJOR']}.{values['MINOR']}.{values['PATCH']}"


def arrayfire_version(arrayfire_root: Path) -> str:
    header = arrayfire_root / "include" / "af" / "version.h"
    if not header.is_file():
        return "unknown"
    match = re.search(r'#define\s+AF_VERSION\s+"([^"]+)"', header.read_text(encoding="utf-8"))
    return match.group(1) if match else "unknown"


def python_version(python_root: Path, explicit: str | None) -> str:
    candidates = [python_root / "python.exe"]
    candidates.extend((python_root / "bin").glob("python3*"))
    detected = None
    for executable in candidates:
        if not executable.is_file():
            continue
        try:
            output = subprocess.check_output(
                [str(executable), "--version"], text=True, stderr=subprocess.STDOUT
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            continue
        match = re.search(r"Python\s+([0-9.]+)", output)
        if match:
            detected = match.group(1)
            break
    if explicit:
        if detected and detected != explicit:
            raise PackageError(
                f"Declared Python version {explicit} does not match runtime {detected}"
            )
        return explicit
    if detected:
        return detected
    raise PackageError("Pass --python-version; bundled Python version could not be detected")


def validate_release_version(version: str, label: str) -> str:
    if not re.fullmatch(r"[0-9A-Za-z][0-9A-Za-z._-]*", version):
        raise PackageError(f"Invalid {label} version: {version!r}")
    return version


def generated_utc(explicit: str | None) -> str:
    if explicit:
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", explicit):
            raise PackageError("--generated-utc must use UTC YYYY-MM-DDTHH:MM:SSZ")
        return explicit
    epoch = os.environ.get("SOURCE_DATE_EPOCH")
    if epoch is not None:
        try:
            value = dt.datetime.fromtimestamp(int(epoch), tz=dt.timezone.utc)
        except (ValueError, OSError) as error:
            raise PackageError("SOURCE_DATE_EPOCH must be an integer Unix timestamp") from error
    else:
        value = dt.datetime.now(dt.timezone.utc)
    return value.replace(microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")


def validate_python_version(version: str) -> str:
    validate_release_version(version, "Python")
    if not re.fullmatch(r"3\.12(?:\.\d+)?", version):
        raise PackageError(f"Full packages require Python 3.12.x, found {version}")
    return version


def validate_windows_embedded_python(python_root: Path) -> None:
    for name, description in (
        ("python.exe", "bundled Python executable"),
        ("python312.dll", "Python 3.12 runtime DLL"),
        ("python312.zip", "Python 3.12 standard-library archive"),
        ("python312._pth", "Python embedded path configuration"),
    ):
        require_file(python_root / name, description)


def validate_standalone_python(python_root: Path, system: str) -> Path:
    """Check a python-build-standalone 3.12 tree; return its license file."""
    if system == "windows":
        required = (
            ("python.exe", "bundled Python executable"),
            ("python312.dll", "Python 3.12 runtime DLL"),
            ("Lib/threading.py", "Python standard library"),
            ("Lib/venv/__init__.py", "Python venv module"),
            ("Lib/ensurepip/__init__.py", "Python ensurepip module"),
            ("LICENSE.txt", "Python license"),
        )
        license_name = "LICENSE.txt"
    else:
        library = "libpython3.12.dylib" if system == "darwin" else "libpython3.12.so.1.0"
        required = (
            ("bin/python3.12", "bundled Python executable"),
            (f"lib/{library}", "Python 3.12 shared runtime"),
            ("lib/python3.12/threading.py", "Python standard library"),
            ("lib/python3.12/venv/__init__.py", "Python venv module"),
            ("lib/python3.12/ensurepip/__init__.py", "Python ensurepip module"),
            ("lib/python3.12/LICENSE.txt", "Python license"),
        )
        license_name = "lib/python3.12/LICENSE.txt"
    for relative, description in required:
        require_file(python_root / relative, description)
    return python_root / license_name


def require_file(path: Path, description: str) -> Path:
    if not path.is_file():
        raise PackageError(f"Missing {description}: {path}")
    return path


def require_directory(path: Path, description: str) -> Path:
    if not path.is_dir():
        raise PackageError(f"Missing {description}: {path}")
    return path


def require_notice_directory(path: Path, description: str) -> Path:
    require_directory(path, description)
    if not any(item.is_file() for item in path.rglob("*")):
        raise PackageError(f"{description} contains no notice files: {path}")
    return path


def validate_intel_runtime_notices(path: Path, backends: Sequence[str]) -> Path:
    require_notice_directory(path, "Intel runtime license directory")
    files = [item for item in path.rglob("*") if item.is_file()]

    def relative_text(item: Path) -> str:
        return item.relative_to(path).as_posix().lower()

    def has_notice(component: str, names: Sequence[str]) -> bool:
        return any(component in relative_text(item) and any(name in item.name.lower() for name in names) for item in files)

    missing = []
    if not has_notice("mkl", ("license", "eula")):
        missing.append("oneMKL license")
    if not has_notice("mkl", ("third-party", "third_party")):
        missing.append("oneMKL third-party programs")

    if "oneapi" in backends:
        compiler_files = [
            item
            for item in files
            if any(token in relative_text(item) for token in ("dpcpp", "compiler", "sycl"))
        ]
        if not any(item.name.lower() == "credist.txt" for item in compiler_files):
            missing.append("DPC++ redistributable list (credist.txt)")
        if not any(
            "third-party" in item.name.lower() or "third_party" in item.name.lower()
            for item in compiler_files
        ):
            missing.append("DPC++ third-party programs")
        if not any(
            "license" in item.name.lower() or "eula" in item.name.lower()
            for item in compiler_files
        ):
            missing.append("DPC++ license/EULA")

    if missing:
        raise PackageError(
            f"Incomplete Intel runtime notices in {path}; missing: {', '.join(missing)}"
        )
    return path


def safe_clean(stage: Path, output_root: Path) -> None:
    resolved_stage = stage.resolve()
    resolved_root = output_root.resolve()
    if resolved_stage == resolved_root or resolved_root not in resolved_stage.parents:
        raise PackageError(f"Refusing to clean unsafe staging path: {resolved_stage}")
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)


def copy_file(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def copy_tree(source: Path, destination: Path) -> None:
    if destination.exists():
        shutil.rmtree(destination)
    shutil.copytree(source, destination)


def dynamic_library_matches(build: Path, suffix: str) -> list[Path]:
    if suffix == ".dll":
        return sorted(build.glob("*.dll"))
    return sorted(path for path in build.glob(f"*{suffix}*") if path.is_file())


def build_library_directories(paths: PackagePaths) -> tuple[Path, ...]:
    candidates = (paths.build, paths.build.parent / "lib")
    return tuple(dict.fromkeys(path.resolve() for path in candidates if path.is_dir()))


def backend_runtime(paths: PackagePaths, lib_suffix: str) -> Path:
    names = [f"cyxwiz-backend{lib_suffix}", f"libcyxwiz-backend{lib_suffix}"]
    for directory in build_library_directories(paths):
        for name in names:
            candidate = directory / name
            if candidate.is_file():
                return candidate
    raise PackageError(f"Missing CyxWiz backend runtime in {paths.build}")


# The neural provider modules (the compute path standard, TOFIX116 S3; the
# NVIDIA one since TOFIX178 1.0(c)). Each is a library of its own that the
# backend loads when it is installed; it needs its device family's runtime,
# so it ships in that family's GPU pack (runtime/, on the Engine's library
# path), never in the base. Which providers a pack carries, and whether it
# must, is read from the registry of record
# (cyxwiz-backend/include/cyxwiz/gpu_execution_modes.h, kDeclaredComputePaths,
# through scripts/docs/generate_compute_paths.py): a provider of a shipped row
# of the pack's device family is required; one of an experimental row goes in
# when the build made it, and the pack summary says when it did not. This map
# only says which file holds each provider; a provider the registry names that
# is missing here fails packaging.
@dataclass(frozen=True)
class ProviderModule:
    names: tuple[str, ...]  # the file on Windows, then elsewhere
    build_hint: str  # how a build makes it


PROVIDER_MODULES = {
    "cyxwiz.nvidia-cublas-cell": ProviderModule(
        ("cyxwiz-nvidia-provider.dll", "libcyxwiz-nvidia-provider.so"),
        "configure the build with -DCYXWIZ_ENABLE_NVIDIA_DNN_PROVIDER=ON and the CUDA Toolkit",
    ),
    "cyxwiz.opencl-cell": ProviderModule(
        ("cyxwiz-opencl-provider.dll", "libcyxwiz-opencl-provider.so"),
        "configure the build with -DCYXWIZ_ENABLE_OPENCL_DNN_PROVIDER=ON and an OpenCL SDK",
    ),
    "cyxwiz.oneapi-sycl-attention": ProviderModule(
        ("cyxwiz-oneapi-kernels.dll", "libcyxwiz-oneapi-kernels.so"),
        "configure the build with -DCYXWIZ_ENABLE_ONEAPI_DNN_PROVIDER=ON and the Intel DPC++ compiler",
    ),
}
PROVIDER_MODULE_NAMES = frozenset(name for module in PROVIDER_MODULES.values() for name in module.names)
# The registry's device family of each GPU pack.
PACK_DEVICE_FAMILY = {"cuda": "CUDA", "opencl": "OPENCL", "oneapi": "ONEAPI"}
REGISTRY_OF_RECORD = Path("cyxwiz-backend") / "include" / "cyxwiz" / "gpu_execution_modes.h"
COMPUTE_PATHS_READER = Path(__file__).resolve().parents[2] / "scripts" / "docs" / "generate_compute_paths.py"


@dataclass(frozen=True)
class PackProvider:
    provider: str
    status: str  # the registry's: "Shipped" or "Experimental"
    module: ProviderModule


def compute_paths_reader():
    """scripts/docs/generate_compute_paths.py, the registry of record's reader."""
    spec = importlib.util.spec_from_file_location("generate_compute_paths", COMPUTE_PATHS_READER)
    if spec is None or spec.loader is None:
        raise PackageError(f"Cannot load the registry of record's reader {COMPUTE_PATHS_READER}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pack_providers(root: Path, backend: str) -> list[PackProvider]:
    """The providers the registry of record runs on the pack's device family."""
    family = PACK_DEVICE_FAMILY.get(backend)
    if family is None:
        return []
    reader = compute_paths_reader()
    header = root / REGISTRY_OF_RECORD
    try:
        rows = reader.read_table(header)
    except (reader.TableError, OSError) as error:
        raise PackageError(f"Cannot read the registry of record {header}: {error}") from error
    status: dict[str, str] = {}
    for row in rows:
        if row["device"] != family or not reader.runs_on_provider(row):
            continue
        provider = row["provider"]
        if provider not in PROVIDER_MODULES:
            raise PackageError(
                f"The registry of record runs {provider} on {family}, and package_release.py does not know "
                "its module: add it to PROVIDER_MODULES"
            )
        if status.get(provider) != "Shipped":
            status[provider] = row["status"]
    return [PackProvider(provider, status[provider], PROVIDER_MODULES[provider]) for provider in sorted(status)]


def built_provider_module(paths: PackagePaths, module: ProviderModule) -> Path | None:
    for directory in build_library_directories(paths):
        for name in module.names:
            candidate = directory / name
            if candidate.is_file():
                return candidate
    return None


def stage_provider_modules(paths: PackagePaths, backend: str, destination: Path) -> list[str]:
    """Copies the pack's provider modules; the pack summary's lines.

    Fails when a provider of a shipped registry row is not built."""
    lines = []
    for entry in pack_providers(paths.root, backend):
        stem = Path(entry.module.names[0]).stem
        module = built_provider_module(paths, entry.module)
        if module is not None:
            destination.mkdir(parents=True, exist_ok=True)
            copy_file(module, destination / module.name)
            lines.append(f"{backend} pack: {entry.provider} ({entry.status.lower()}) from {module.name}")
        elif entry.status == "Shipped":
            raise PackageError(
                f"Missing the {entry.provider} provider module ({stem}) in {paths.build}: the registry of record "
                f"ships it on {PACK_DEVICE_FAMILY[backend]}, so the {backend} pack must carry it; "
                f"{entry.module.build_hint}"
            )
        else:
            lines.append(
                f"{backend} pack: {entry.provider} (experimental) not carried: this build did not make {stem} "
                f"({entry.module.build_hint})"
            )
    for line in lines:
        print(f"[PROVIDER] {line}")
    return lines


def vcpkg_installed_roots(paths: PackagePaths) -> tuple[Path, ...]:
    """The vcpkg installed roots of this build: --vcpkg-installed-dir, else the defaults."""
    return paths.vcpkg_installed_dirs or (
        paths.root / "build" / "vcpkg_installed",
        paths.root / "vcpkg_installed",
    )


def copy_vcpkg_notices(paths: PackagePaths, stage: Path, system: str) -> None:
    roots = []
    for installed in vcpkg_installed_roots(paths):
        if paths.vcpkg_installed_dirs:
            require_directory(installed, "explicit vcpkg installed root")
        roots.extend(sorted(installed.glob("*/share")))
    notices = []
    for root in roots:
        notices.extend(sorted(root.glob("*/copyright")))
    if not notices:
        if system == "windows":
            raise PackageError("Missing vcpkg copyright notices in selected installed roots")
        return
    destination = stage / "THIRD_PARTY_LICENSES" / "vcpkg"
    destination.mkdir(parents=True, exist_ok=True)
    copied: dict[str, Path] = {}
    for notice in notices:
        triplet = notice.parents[1].parent.name
        package = notice.parent.name
        name = f"{triplet}-{package}.txt"
        previous = copied.get(name)
        if previous is not None and previous.read_bytes() != notice.read_bytes():
            raise PackageError(f"Conflicting vcpkg notices for {name}: {previous} and {notice}")
        if previous is None:
            copy_file(notice, destination / name)
            copied[name] = notice
    if system == "windows" and (stage / "OpenXLSX.dll").is_file():
        required = {"openxlsx", "nowide", "pugixml", "libarchive", "zlib"}
        available = {notice.parent.name for notice in notices if notice.stat().st_size > 0}
        missing = required - available
        if missing:
            raise PackageError("Missing XLSX dependency notices: " + ", ".join(sorted(missing)))


def copy_runtime_notices(
    stage: Path,
    intel_notices: Path,
    nvidia_notices: Path | None,
) -> None:
    copy_tree(intel_notices, stage / "THIRD_PARTY_LICENSES" / "Intel")
    if nvidia_notices is not None:
        copy_tree(nvidia_notices, stage / "THIRD_PARTY_LICENSES" / "NVIDIA")


def copy_build_payload(
    paths: PackagePaths,
    stage: Path,
    profile: str,
    system: str,
    exe_suffix: str,
    lib_suffix: str,
) -> None:
    engine = require_file(paths.build / f"cyxwiz-engine{exe_suffix}", "Release Engine executable")
    route_probe = require_file(
        paths.build / f"cyxwiz-route-probe{exe_suffix}",
        "isolated compute-route qualification probe",
    )
    installer = require_file(
        paths.build / f"cyxwiz-installer{exe_suffix}",
        "standalone CyxWiz component manager",
    )
    # Loads a C++ plugin folder the way the Engine does and gradient-checks
    # its nodes (TOFIX125 P5); the plugin SDK's docs point at it.
    plugin_check = require_file(
        paths.build / f"cyxwiz-plugin-check{exe_suffix}",
        "C++ plugin check tool",
    )
    helpers = [
        require_file(
            paths.build / f"cyxwiz-backend-pack-installer{exe_suffix}",
            "signed backend-pack installer",
        ),
        require_file(
            paths.build / f"cyxwiz-runtime-bootstrapper{exe_suffix}",
            "package-local runtime bootstrapper",
        ),
        require_file(
            paths.build / f"cyxwiz-cli{exe_suffix}",
            "command-line launcher (cyxwiz-cli plugin-check)",
        ),
        require_file(
            paths.build / f"cyxwiz-product-removal-finalizer{exe_suffix}",
            "detached product-removal finalizer",
        ),
    ]
    backend = backend_runtime(paths, lib_suffix)
    require_directory(paths.resources, "Engine resources")
    # The Script Editor's language tools (jedi, parso, pyflakes; TOFIX133 P3),
    # unpacked by the Engine build. Required: without them completion would
    # quietly fall back to keywords.
    python_tools = require_directory(paths.build / "python_tools", "Script Editor language tools")

    copy_file(engine, stage / engine.name)
    copy_file(route_probe, stage / route_probe.name)
    copy_file(installer, stage / installer.name)
    copy_file(plugin_check, stage / plugin_check.name)
    for helper in helpers:
        copy_file(helper, stage / helper.name)
    if backend.parent.resolve() != paths.build.resolve():
        copy_file(backend, stage / backend.name)
    for library in dynamic_library_matches(paths.build, lib_suffix):
        if re.fullmatch(r"python\d+\.dll", library.name, re.IGNORECASE):
            continue
        if library.name in PROVIDER_MODULE_NAMES:
            continue  # its GPU pack carries it (stage_provider_modules)
        copy_file(library, stage / library.name)

    # Required: pycyxwiz.rl cannot run without it, and a build that left it out would ship that way
    if not any(path.suffix in (".pyd", ".so") for path in paths.build.glob("_cyxwiz_envs*")):
        raise PackageError(f"plugin environments for Python (_cyxwiz_envs) not found in {paths.build}")
    for pattern in ("*.pyd", "pycyxwiz*.so", "_cyxwiz_envs*.so", "*.dylib"):
        for binding in sorted(paths.build.glob(pattern)):
            if binding.is_file():
                copy_file(binding, stage / binding.name)

    plugins = paths.build / "plugins"
    if plugins.is_dir():
        copy_tree(plugins, stage / "plugins")
    copy_tree(paths.resources, stage / "resources")
    if (stage / "python_tools").exists():
        shutil.rmtree(stage / "python_tools")
    shutil.copytree(
        python_tools,
        stage / "python_tools",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".unpacked"),
    )
    copy_file(require_file(paths.root / "LICENSE", "CyxWiz LICENSE"), stage / "LICENSE")
    copy_file(require_file(paths.root / "KNOWN_ISSUES.md", "CyxWiz KNOWN_ISSUES.md"), stage / "KNOWN_ISSUES.md")
    copy_vcpkg_notices(paths, stage, system)
    install_plugin_sdk(paths, stage / "sdk")
    copy_examples(paths.root, stage)


# What users get under examples/: the starter graphs and their data, the
# scripts and guides. The repository's test folders stay out.
SHIPPED_EXAMPLES = ("README.md", "c_api", "cyx", "cyxgraph", "data", "datasets", "guides", "python",
                    "python_nodes", "training", "utilities")


def example_files(root: Path) -> list[Path]:
    """The files under examples/ to ship, relative to the source root.

    In a git checkout only the tracked files ship, so a model, a run's output
    or anything else saved into the examples on the packaging machine stays
    out; a checkout git cannot read fails rather than shipping them. Without
    git (a source archive) every file ships, except caches.
    """
    examples = require_directory(root / "examples", "examples (starter graphs and their sample data)")
    require_directory(examples / "cyxgraph", "examples/cyxgraph (the start page's starter graphs)")
    wanted = [Path("examples") / name for name in SHIPPED_EXAMPLES]

    def shipped(relative: Path) -> bool:
        return (any(relative == w or w in relative.parents for w in wanted) and relative.name != ".gitignore"
                and "__pycache__" not in relative.parts and relative.suffix != ".pyc")

    if (root / ".git").exists():
        try:
            listed = subprocess.run(
                ["git", "-C", str(root), "ls-files", "-z", "--", "examples"],
                check=True, capture_output=True,
            ).stdout.decode("utf-8")
        except (OSError, subprocess.CalledProcessError) as error:
            raise PackageError(f"git could not list the tracked examples in {root}: {error}") from error
        tracked = [Path(item) for item in listed.split("\0") if item]
        return [item for item in tracked if shipped(item) and (root / item).is_file()]
    found = []
    for path in sorted(examples.rglob("*")):
        relative = path.relative_to(root)
        if path.is_file() and shipped(relative):
            found.append(relative)
    return found


def copy_examples(root: Path, stage: Path) -> None:
    """examples/ beside the Engine: the start page finds its starter graphs there."""
    for relative in example_files(root):
        copy_file(root / relative, stage / relative)


def cmake_build_root(build: Path) -> Path:
    """The CMake build folder above --build-dir (which is <build>/bin/Release)."""
    for candidate in (build, *build.parents):
        if (candidate / "CMakeCache.txt").is_file():
            return candidate
    raise PackageError(f"No CMakeCache.txt above {build}: cannot install the plugin SDK")


def install_plugin_sdk(paths: PackagePaths, destination: Path) -> None:
    """The C++ plugin SDK (TOFIX125 P5, Apache-2.0) under sdk/ of the base."""
    if destination.exists():
        shutil.rmtree(destination)
    command = [
        "cmake", "--install", str(cmake_build_root(paths.build)), "--config", "Release",
        "--component", "plugin_sdk", "--prefix", str(destination),
    ]
    result = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    if result.returncode != 0:
        raise PackageError(f"Installing the plugin SDK failed:\n{result.stdout}")
    for required in ("LICENSE", "NOTICE", "lib/cmake/CyxWizSDK/CyxWizSDKConfig.cmake",
                     "include/plugin/plugin_types.h", "include/plugin/environment_api.h", "template/plugin.json",
                     "examples/plugins/data-formats/data_formats_plugin.cpp",
                     "examples/plugins/data-formats/built/plugin.json",
                     "examples/plugins/motor-environment/motor_environment.cpp",
                     "examples/plugins/motor-environment/built/plugin.json"):
        require_file(destination / required, f"plugin SDK {required}")
    # The library plugins link (CyxWizSDKConfig finds it by this name); a
    # symlink would have been dropped from the package (1.0.7 Linux/macOS).
    linker_library = {"win32": "cyxwiz-backend.lib", "darwin": "libcyxwiz-backend.dylib"}.get(
        sys.platform, "libcyxwiz-backend.so")
    library = require_file(destination / "lib" / linker_library, "plugin SDK backend library")
    if library.is_symlink():
        raise PackageError(f"plugin SDK {linker_library} is a symlink; the SDK needs the real library")
    # Two examples ship built, ready to Install (TOFIX181, TOFIX262).
    for folder, name in (("data-formats", "data_formats"), ("motor-environment", "motor_environment")):
        example_library = {"win32": f"{name}.dll", "darwin": f"lib{name}.dylib"}.get(sys.platform, f"lib{name}.so")
        require_file(destination / "examples/plugins" / folder / "built/bin" / example_library,
                     f"plugin SDK built example {folder}")


def arrayfire_library_dir(root: Path) -> Path:
    for candidate in (root / "lib", root / "lib64", root / "bin", root):
        if candidate.is_dir():
            return candidate
    raise PackageError(f"ArrayFire library directory not found below {root}")


def first_matches(roots: Iterable[Path], pattern: str) -> list[Path]:
    matches: dict[str, Path] = {}
    for root in roots:
        if root.is_dir():
            for path in sorted(root.glob(pattern)):
                if path.is_file():
                    matches.setdefault(path.name.lower(), path)
    return list(matches.values())


def copy_required_group(roots: Sequence[Path], pattern: str, destination: Path, label: str) -> None:
    matches = first_matches(roots, pattern)
    if not matches:
        raise PackageError(f"Missing {label}; expected pattern {pattern} in {', '.join(map(str, roots))}")
    for source in matches:
        target = destination / source.name
        if not target.exists():
            copy_file(source, target)


def copy_optional_groups(roots: Sequence[Path], patterns: Sequence[str], destination: Path) -> None:
    copied: set[str] = set()
    for pattern in patterns:
        for source in first_matches(roots, pattern):
            key = source.name.lower()
            target = destination / source.name
            if key not in copied and not target.exists():
                copy_file(source, target)
                copied.add(key)


def copy_arrayfire_library(
    roots: Sequence[Path],
    component: str,
    lib_suffix: str,
    destination: Path,
    label: str,
) -> None:
    prefix = "" if lib_suffix == ".dll" else "lib"
    if lib_suffix == ".dylib":
        copy_required_group(
            roots,
            f"{prefix}{component}{lib_suffix}",
            destination,
            label,
        )
        copy_required_group(
            roots,
            f"{prefix}{component}.[0-9]*{lib_suffix}",
            destination,
            f"versioned {label}",
        )
        return
    suffix_pattern = f"{lib_suffix}*" if lib_suffix != ".dll" else lib_suffix
    copy_required_group(
        roots,
        f"{prefix}{component}{suffix_pattern}",
        destination,
        label,
    )


def package_arrayfire(
    arrayfire_root: Path,
    stage: Path,
    backends: Sequence[str],
    lib_suffix: str,
) -> str:
    """Compose the legacy full payload from the base and optional-pack inputs."""
    version = package_arrayfire_base(arrayfire_root, stage, lib_suffix)
    destination = stage / "arrayfire" / ("bin" if lib_suffix == ".dll" else "lib")
    for backend in backends:
        if backend != "cpu":
            package_arrayfire_backend(
                arrayfire_root,
                stage,
                backend,
                lib_suffix,
                destination=destination,
                include_licenses=False,
            )
    return version


# ArrayFire's unified loader (src/api/unified/symbol_manager.cpp) falls back to
# these absolute directories on Linux/macOS when a backend is not found in the
# runtime's own paths. With no GPU pack installed, a developer ArrayFire there
# (Homebrew /usr/local/lib, /opt/arrayfire) is loaded into the packaged Engine
# and aborts it (duplicate spdlog logger "platform"). Packaged copies point
# the fallbacks at a path that can never resolve.
ARRAYFIRE_SYSTEM_SEARCH_PATHS = (
    b"/opt/arrayfire-3/lib/",
    b"/opt/arrayfire/lib/",
    b"/usr/local/lib/",
    b"/usr/local/arrayfire/lib/",
)
ARRAYFIRE_UNIFIED_LIBRARY = re.compile(r"libaf\.(?:\d+\.)*(?:dylib|so)(?:\.\d+)*")


def isolate_arrayfire_unified_loader(library: Path) -> int:
    """Disable the unified loader's system fallbacks in one packaged library."""
    data = library.read_bytes()
    replaced = 0
    for value in ARRAYFIRE_SYSTEM_SEARCH_PATHS:
        needle = value + b"\0"
        occurrences = data.count(needle)
        if occurrences:
            data = data.replace(needle, b"/dev/null/".ljust(len(value), b"\0") + b"\0")
            replaced += occurrences
    if replaced == 0:
        raise PackageError(
            f"{library.name} has none of ArrayFire's known system search paths; "
            "review the unified loader before packaging this ArrayFire version"
        )
    # Homebrew installs its libraries read-only and staging keeps the mode.
    mode = library.stat().st_mode
    library.chmod(mode | stat.S_IWUSR)
    try:
        library.write_bytes(data)
    finally:
        library.chmod(mode)
    return replaced


def isolate_packaged_arrayfire(library_dir: Path) -> list[Path]:
    """Patch every unified-loader copy (version aliases are real files)."""
    patched = []
    for path in sorted(library_dir.iterdir()):
        if path.is_file() and not path.is_symlink() and \
                ARRAYFIRE_UNIFIED_LIBRARY.fullmatch(path.name):
            isolate_arrayfire_unified_loader(path)
            patched.append(path)
    if not patched:
        raise PackageError(f"No ArrayFire unified runtime found in {library_dir}")
    return patched


def adhoc_codesign(paths: Sequence[Path]) -> None:
    """Re-sign patched Mach-O files; arm64 refuses to load invalid signatures."""
    for path in paths:
        mode = path.stat().st_mode
        path.chmod(mode | stat.S_IWUSR)
        try:
            result = subprocess.run(
                ["codesign", "--force", "--sign", "-", str(path)],
                capture_output=True, text=True,
            )
        finally:
            path.chmod(mode)
        if result.returncode != 0:
            raise PackageError(
                f"Cannot re-sign {path.name}: {(result.stderr or result.stdout).strip()}"
            )


def package_arrayfire_base(
    arrayfire_root: Path,
    stage: Path,
    lib_suffix: str,
) -> str:
    """Stage only the unified and required CPU runtime closure."""
    require_directory(arrayfire_root, "ArrayFire root")
    library_dir = arrayfire_library_dir(arrayfire_root)
    destination = stage / "arrayfire" / ("bin" if lib_suffix == ".dll" else "lib")
    destination.mkdir(parents=True, exist_ok=True)
    roots = [library_dir]

    copy_arrayfire_library(
        roots, "af", lib_suffix, destination, "ArrayFire unified runtime"
    )
    copy_arrayfire_library(
        roots, "afcpu", lib_suffix, destination, "ArrayFire CPU backend"
    )

    if lib_suffix == ".dll":
        copy_required_group(roots, "mkl_rt*.dll", destination, "ArrayFire CPU MKL runtime")
        copy_optional_groups(
            roots,
            ("mkl_core*.dll", "mkl_def*.dll", "mkl_avx*.dll", "mkl_mc*.dll", "mkl_tbb_thread*.dll", "tbb*.dll", "libmmd.dll"),
            destination,
        )

    if lib_suffix == ".so":
        # MKL's dispatcher loads kernels/threading libraries with dlopen; ldd
        # alone cannot discover that runtime family. Preserve bundled providers.
        copy_optional_groups(
            roots,
            ("libmkl_rt.so*", "libmkl_core.so*", "libmkl_def.so*",
             "libmkl_mc*.so*", "libmkl_avx*.so*", "libmkl_vml*.so*",
             "libmkl_intel_lp64.so*", "libmkl_intel_ilp64.so*",
             "libmkl_intel_thread.so*", "libmkl_gnu_thread.so*",
             "libmkl_tbb_thread.so*", "libmkl_sequential.so*",
             "libiomp5.so*", "libtbb*.so*"),
            destination,
        )

    licenses = arrayfire_root / "LICENSES"
    license_destination = stage / "THIRD_PARTY_LICENSES" / "ArrayFire"
    if licenses.is_dir():
        copy_tree(licenses, license_destination)
    else:
        license_file = next(
            (
                candidate
                for candidate in (arrayfire_root / "LICENSE", arrayfire_root / "LICENSE.txt")
                if candidate.is_file()
            ),
            None,
        )
        if license_file is None:
            raise PackageError(f"Missing ArrayFire licenses below {arrayfire_root}")
        copy_file(license_file, license_destination / license_file.name)
    return arrayfire_version(arrayfire_root)


def package_arrayfire_backend(
    arrayfire_root: Path,
    stage: Path,
    backend: str,
    lib_suffix: str,
    *,
    destination: Path | None = None,
    include_licenses: bool = True,
) -> str:
    """Stage one optional plugin and its user-mode closure, never the CPU base."""
    require_directory(arrayfire_root, "ArrayFire root")
    library_dir = arrayfire_library_dir(arrayfire_root)
    destination = destination or stage / "runtime"
    destination.mkdir(parents=True, exist_ok=True)
    roots = [library_dir]

    copy_arrayfire_library(
        roots,
        f"af{backend}",
        lib_suffix,
        destination,
        f"ArrayFire {backend} backend",
    )
    if backend == "cuda" and lib_suffix == ".dll":
        for pattern, label in (
            ("cublas64_*.dll", "CUDA cuBLAS runtime"),
            ("cufft64_*.dll", "CUDA cuFFT runtime"),
            ("cusolver64_*.dll", "CUDA cuSOLVER runtime"),
            ("nvrtc64_*.dll", "CUDA NVRTC runtime"),
        ):
            copy_required_group(roots, pattern, destination, label)
        # cuDNN is deliberately excluded: afcuda does not import it and the
        # CyxWiz neural providers use cuBLAS + fused cells (tofix68).
        copy_optional_groups(
            roots,
            ("cublasLt64_*.dll", "cusparse64_*.dll", "nvrtc-builtins*.dll", "nvJitLink*.dll"),
            destination,
        )
    if backend == "oneapi" and lib_suffix == ".dll":
        for pattern, label in (
            ("sycl*.dll", "oneAPI SYCL runtime"),
            ("mkl_sycl_blas*.dll", "oneMKL SYCL BLAS runtime"),
            ("mkl_sycl_lapack*.dll", "oneMKL SYCL LAPACK runtime"),
            ("mkl_sycl_dft*.dll", "oneMKL SYCL DFT runtime"),
            ("mkl_sycl_sparse*.dll", "oneMKL SYCL sparse runtime"),
            ("ur_loader*.dll", "oneAPI Unified Runtime loader"),
            ("ur_adapter_*.dll", "oneAPI Unified Runtime adapter"),
            ("libmmd.dll", "Intel math runtime"),
        ):
            copy_required_group(roots, pattern, destination, label)
        copy_optional_groups(
            roots,
            ("mkl_sycl_*.dll", "mkl_*.dll", "ur_*.dll", "umf*.dll", "tbb*.dll", "libhwloc*.dll"),
            destination,
        )

    if include_licenses:
        copy_tree(
            require_directory(arrayfire_root / "LICENSES", "ArrayFire licenses"),
            stage / "THIRD_PARTY_LICENSES" / "ArrayFire",
        )
    return arrayfire_version(arrayfire_root)


def create_launcher(stage: Path, profile: str, system: str) -> None:
    if system == "windows":
        arrayfire_path = (
            r'%CYXWIZ_HOME%arrayfire\bin'
            if profile == "full"
            else r'%CYXWIZ_ARRAYFIRE_DIR%'
        )
        lines = [
            "@echo off",
            "setlocal",
            'set "CYXWIZ_HOME=%~dp0"',
        ]
        if profile == "minimal":
            lines.extend(
                [
                    "if not defined CYXWIZ_ARRAYFIRE_DIR goto launch",
                    f'set "PATH={arrayfire_path};%PATH%"',
                    ":launch",
                ]
            )
        else:
            lines.extend(
                [
                    f'set "PATH=%CYXWIZ_HOME%;{arrayfire_path};%CYXWIZ_HOME%python;%PATH%"',
                ]
            )
        lines.extend(['"%CYXWIZ_HOME%cyxwiz-engine.exe" %*', "exit /b %errorlevel%", ""])
        (stage / "start_cyxwiz.bat").write_text("\r\n".join(lines), encoding="ascii")
        return

    loader = "DYLD_LIBRARY_PATH" if system == "darwin" else "LD_LIBRARY_PATH"
    extra = ':$SCRIPT_DIR/arrayfire/lib:$SCRIPT_DIR/python/lib' if profile == "full" else ""
    launcher = f'''#!/bin/sh
set -eu
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
export {loader}="$SCRIPT_DIR{extra}:${{{loader}:-}}"
exec "$SCRIPT_DIR/cyxwiz-engine" "$@"
'''
    path = stage / "cyxwiz"
    path.write_text(launcher, encoding="ascii")
    path.chmod(0o755)


def render_readme(template: Path, destination: Path, values: dict[str, str]) -> None:
    text = require_file(template, "README template").read_text(encoding="utf-8")
    for key, value in values.items():
        text = text.replace("{{" + key + "}}", value)
    unresolved = sorted(set(re.findall(r"{{[A-Z0-9_]+}}", text)))
    if unresolved:
        raise PackageError(f"Unresolved README template values: {', '.join(unresolved)}")
    destination.write_text(text, encoding="utf-8", newline="\n")


def classify_source(relative_path: Path) -> str:
    value = relative_path.as_posix()
    if (
        value.startswith("arrayfire/")
        or value.startswith("runtime/")
        or value.startswith("THIRD_PARTY_LICENSES/ArrayFire/")
    ):
        return "arrayfire"
    if value.startswith("THIRD_PARTY_LICENSES/Intel/"):
        return "intel-runtime-license"
    if value.startswith("THIRD_PARTY_LICENSES/NVIDIA/"):
        return "nvidia-runtime-license"
    if value.startswith("THIRD_PARTY_LICENSES/vcpkg/"):
        return "vcpkg-license"
    if value.startswith("python/"):
        return "python"
    if value.startswith("resources/"):
        return "cyxwiz-resources"
    if value.startswith("python_tools/"):
        return "python-tools"
    if value.startswith("sdk/"):
        return "cyxwiz-plugin-sdk"
    if value.startswith("examples/"):
        return "cyxwiz-examples"
    if value in ("README.md", "LICENSE", "KNOWN_ISSUES.md", "start_cyxwiz.bat", "cyxwiz"):
        return "cyxwiz-package"
    return "cyxwiz-build"


def inventory(stage: Path) -> list[Component]:
    components = []
    for path in sorted(item for item in stage.rglob("*") if item.is_file()):
        relative = path.relative_to(stage)
        digest_builder = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest_builder.update(chunk)
        digest = digest_builder.hexdigest()
        components.append(
            Component(relative.as_posix(), path.stat().st_size, digest, classify_source(relative))
        )
    return components


def write_manifest(
    stage: Path,
    profile: str,
    version: str,
    platform_name: str,
    backends: Sequence[str],
    versions: dict[str, str],
) -> Path:
    components = inventory(stage)
    prerequisites = [
        "64-bit supported operating system",
        "compatible hardware drivers/providers",
    ]
    if profile == "minimal":
        prerequisites.extend(["Python 3.12", "matching ArrayFire unified runtime and selected backend"])
    document = {
        "schema_version": 1,
        "package": {
            "product": "CyxWiz Engine",
            "version": version,
            "profile": profile,
            "platform": platform_name,
            "arrayfire_backends": list(backends),
            "generated_utc": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
        },
        "dependency_versions": versions,
        "external_prerequisites": prerequisites,
        "components": [component.__dict__ for component in components],
        "component_count": len(components),
        "payload_bytes": sum(component.size for component in components),
    }
    path = stage / "PACKAGE_MANIFEST.json"
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    return path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def create_deterministic_zip(stage: Path, destination: Path) -> Path:
    """Create stable pack bytes from sorted content and fixed metadata."""
    # Level 6 is zlib's balanced default. Level 9 made the 1 GiB production
    # base take tens of minutes to publish without a material distribution-size
    # benefit; determinism comes from fixed ordering/metadata, not level 9.
    compression_level = 6
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(
        destination,
        "w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=compression_level,
    ) as archive:
        for path in sorted(item for item in stage.rglob("*") if item.is_file()):
            relative = path.relative_to(stage).as_posix()
            info = zipfile.ZipInfo(relative, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3
            executable = (
                bool(path.stat().st_mode & stat.S_IXUSR)
                or path.suffix.lower() in (".exe", ".dll", ".pyd", ".so", ".dylib")
                or path.name in {
                    "cyxwiz-engine",
                    "cyxwiz-installer",
                    "cyxwiz-backend-pack-installer",
                    "cyxwiz-runtime-bootstrapper",
                    "cyxwiz-cli",
                    "cyxwiz-product-removal-finalizer",
                    "cyxwiz-route-probe",
                    "cyxwiz-plugin-check",
                }
            )
            info.external_attr = ((0o755 if executable else 0o644) & 0xFFFF) << 16
            archive.writestr(
                info,
                path.read_bytes(),
                compress_type=zipfile.ZIP_DEFLATED,
                compresslevel=compression_level,
            )
    return destination


def arrayfire_abi(version: str) -> str:
    match = re.fullmatch(r"(\d+)\.(\d+)(?:\..*)?", version)
    if not match:
        raise PackageError(f"Cannot derive ArrayFire ABI from version {version!r}")
    return f"arrayfire-{match.group(1)}.{match.group(2)}"


def compatibility_contract(backend: str) -> dict[str, object]:
    if backend == "cpu":
        kinds = ["cpu"]
        providers = ["arrayfire-cpu"]
        recommendations: list[str] = []
        confidence = "backend_local"
    elif backend == "cuda":
        kinds = ["gpu"]
        providers = ["nvidia-driver"]
        # recommendation_targets = backends this pack may be recommended for
        # once its route verifies (backend_pack_compatibility.cpp).
        recommendations = ["cuda"]
        confidence = "stable_hardware"
    elif backend == "opencl":
        kinds = ["cpu", "gpu", "accelerator"]
        providers = ["opencl-icd"]
        recommendations = ["opencl"]
        confidence = "stable_hardware"
    else:
        # No CPU: the SYCL CPU device recompiles kernels per process (sum took
        # 65-93 s on the dev box) while the native CPU route runs the whole
        # benchmark in milliseconds (tofix119 D).
        kinds = ["gpu", "accelerator"]
        providers = ["sycl-unified-runtime"]
        # oneAPI is available but never auto-preferred (route policy).
        recommendations = []
        confidence = "stable_hardware"
    return {
        "device_kinds": kinds,
        "cpu_features": [],
        "provider_types": providers,
        "minimum_driver_versions": {},
        "tested_driver_ranges": {},
        "minimum_identity_confidence": confidence,
        "recommendation_targets": recommendations,
        "operation_matrix_id": "cyxwiz-route-qualification-v1",
        "training_scope": ["released-operation-matrix", "strict-training-micrograph"],
        "support_status": "diagnostic",
    }


def payload_documents(
    stage: Path, archive: Path, components: Sequence[Component] | None = None
) -> tuple[list[dict[str, object]], list[dict[str, str]], dict[str, object]]:
    components = list(components) if components is not None else inventory(stage)
    component_documents = [
        {
            "path": component.path,
            "size": component.size,
            "sha256": component.sha256,
            "source": component.source,
            "executable": component.executable
            or Path(component.path).suffix.lower() in (".exe", ".dll", ".pyd", ".so", ".dylib"),
        }
        for component in components
    ]
    licenses = [
        {"component": component.source, "path": component.path}
        for component in components
        if component.path.startswith("THIRD_PARTY_LICENSES/")
        or component.path in ("LICENSE", "sdk/LICENSE", "sdk/NOTICE")
    ]
    archive_document = {
        "file_name": archive.name,
        "size": archive.stat().st_size,
        "sha256": sha256_file(archive),
    }
    return component_documents, licenses, archive_document


def write_manifest_documents(
    archive: Path,
    signed: dict[str, object],
    schema_version: int,
    signing_key_id: str,
    signature: str | None,
) -> tuple[Path, Path]:
    signed_path = archive.with_suffix(archive.suffix + ".signed.json")
    signed_path.write_bytes(canonical_json_bytes(signed))
    manifest = {
        "schema_version": schema_version,
        "kind": "cyxwiz-backend-pack-manifest",
        "signed": signed,
        "signatures": [],
    }
    if signature is not None:
        manifest["signatures"] = [
            {
                "key_id": signing_key_id,
                "algorithm": "ed25519",
                "value": signature,
            }
        ]
        validate_pack_manifest(manifest)
    manifest_path = archive.with_suffix(archive.suffix + ".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path, signed_path


def write_pack_contract(
    stage: Path,
    archive: Path,
    *,
    pack_id: str,
    pack_kind: str,
    backend: str,
    pack_version: str,
    platform_name: str,
    architecture: str,
    runtime_set_id: str,
    cyxwiz_version: str,
    af_version: str,
    companion_base_id: str | None,
    signing_key_id: str,
    signature: str | None,
    timestamp: str,
) -> tuple[Path, Path]:
    component_documents, licenses, archive_document = payload_documents(stage, archive)
    signed = {
        "pack_id": pack_id,
        "pack_kind": pack_kind,
        "backend": backend,
        "package_version": pack_version,
        "platform": platform_name,
        "architecture": architecture,
        "runtime_set_id": runtime_set_id,
        "cyxwiz_release": {"minimum": cyxwiz_version, "maximum": cyxwiz_version},
        "arrayfire": {"version": af_version, "abi": arrayfire_abi(af_version)},
        "companion_base_id": companion_base_id,
        "conflicts": [],
        "compatibility": compatibility_contract(backend),
        "components": component_documents,
        "licenses": licenses,
        "archive": archive_document,
        "generated_utc": timestamp,
    }
    return write_manifest_documents(archive, signed, 1, signing_key_id, signature)


def create_archive(stage: Path, output_root: Path, package_name: str, system: str) -> Path:
    base = output_root / package_name
    if system == "windows":
        archive = Path(shutil.make_archive(str(base), "zip", root_dir=stage))
    else:
        archive = Path(shutil.make_archive(str(base), "gztar", root_dir=stage))
    return archive


def macos_runtime_search_roots(
    paths: PackagePaths, arrayfire_root: Path
) -> tuple[Path, ...]:
    roots = [*build_library_directories(paths), arrayfire_library_dir(arrayfire_root)]
    roots.extend(
        sorted((paths.root / "build" / "vcpkg_installed").glob("*-osx/lib"))
    )
    return tuple(dict.fromkeys(path.resolve() for path in roots if path.is_dir()))


def build_split_artifact(
    args: argparse.Namespace,
    paths: PackagePaths,
    platform_name: str,
    architecture: str,
    artifact_suffix: str,
    exe_suffix: str,
    lib_suffix: str,
    system: str,
    version: str,
) -> tuple[Path, Path | None]:
    if system not in ("windows", "darwin", "linux"):
        raise PackageError("Base/backend-pack artifacts are not yet validated on this platform")
    if system in ("darwin", "linux") and args.profile != "base":
        raise PackageError(f"Optional backend packs are not yet qualified on {system}")
    pack_version = validate_release_version(args.pack_version, "pack")
    arrayfire_root = (args.arrayfire_dir or Path(os.environ.get("ARRAYFIRE_DIR", r"C:\Program Files\ArrayFire\v3"))).resolve()
    require_directory(arrayfire_root, "ArrayFire root")
    af_version = arrayfire_version(arrayfire_root)
    if af_version == "unknown":
        raise PackageError("Split artifacts require an exact ArrayFire version")
    runtime_set_id = args.runtime_set_id or (
        f"arrayfire-{af_version}-{artifact_suffix}-v{pack_version}"
    )
    validate_release_version(runtime_set_id, "runtime set")
    timestamp = generated_utc(args.generated_utc)

    if args.profile == "base":
        if args.backend:
            raise PackageError("The base profile does not accept --backend")
        pack_id = f"cyxwiz-base-{version}-{pack_version}-{artifact_suffix}"
        stage = paths.output_root / "staging" / pack_id
        safe_clean(stage, paths.output_root)
        copy_build_payload(paths, stage, "full", system, exe_suffix, lib_suffix)

        package_arrayfire_base(arrayfire_root, stage, lib_suffix)
        # Embedded scripting ships on every platform: the base carries a
        # relocatable python-build-standalone 3.12 tree under python/ and the
        # Engine uses it unless another interpreter is configured. The legacy
        # {"python": version} form is what every installed bootstrapper reads.
        python_dir = args.python_dir or os.environ.get("PYTHON_RUNTIME_DIR")
        if python_dir is None:
            raise PackageError(
                "Pass --python-dir with a python-build-standalone 3.12 tree for the base"
            )
        python_root = Path(python_dir).resolve()
        require_directory(python_root, "bundled Python runtime")
        validate_standalone_python(python_root, system)
        full_python_version = validate_python_version(
            python_version(python_root, args.python_version)
        )
        copy_standalone_python(python_root, stage / "python", system)
        runtime_versions: dict[str, str] = {
            "arrayfire": af_version,
            "cyxwiz": version,
            "python": full_python_version,
        }
        python_description = (
            f"Bundled Python {full_python_version} runtime for embedded scripting."
        )
        if system == "windows":
            intel_notices = (
                args.intel_runtime_license_dir
                or os.environ.get("INTEL_RUNTIME_LICENSE_DIR")
            )
            if intel_notices is None:
                raise PackageError(
                    "Pass --intel-runtime-license-dir for the CPU base MKL notices"
                )
            intel_notices_path = validate_intel_runtime_notices(
                Path(intel_notices).resolve(), ()
            )
            copy_runtime_notices(stage, intel_notices_path, None)
        elif system == "darwin":
            patched_arrayfire = isolate_packaged_arrayfire(stage / "arrayfire" / "lib")
            try:
                close_macos_runtime(
                    stage, macos_runtime_search_roots(paths, arrayfire_root)
                )
            except MachOClosureError as error:
                raise PackageError(str(error)) from error
            adhoc_codesign(patched_arrayfire)
        else:
            isolate_packaged_arrayfire(stage / "arrayfire" / "lib")
            try:
                close_linux_runtime(stage, search_roots=[arrayfire_library_dir(arrayfire_root)])
            except ElfClosureError as error:
                raise PackageError(str(error)) from error
        render_readme(
            paths.templates / "README_BASE.md",
            stage / "README.md",
            {
                "VERSION": version,
                "PLATFORM": platform_name,
                "BACKENDS": "cpu base",
                "ARRAYFIRE_VERSION": af_version,
                "PYTHON_RUNTIME": python_description,
                "BOOTSTRAPPER": f"cyxwiz-runtime-bootstrapper{exe_suffix}",
            },
        )
        (stage / "RUNTIME_VERSIONS.json").write_text(
            json.dumps(runtime_versions, indent=2) + "\n",
            encoding="utf-8",
        )
        backend = "cpu"
        pack_kind = "base"
        companion_base_id = None
    else:
        if not args.backend:
            raise PackageError("The pack profile requires exactly one --backend")
        backend = args.backend
        pack_id = (
            f"cyxwiz-af-{backend}-{af_version}-{pack_version}-{artifact_suffix}"
        )
        companion_base_id = args.base_pack_id or (
            f"cyxwiz-base-{version}-{pack_version}-{artifact_suffix}"
        )
        validate_release_version(companion_base_id, "base pack")
        stage = paths.output_root / "staging" / pack_id
        safe_clean(stage, paths.output_root)
        package_arrayfire_backend(arrayfire_root, stage, backend, lib_suffix)
        stage_provider_modules(paths, backend, stage / "runtime")
        if backend == "oneapi":
            intel_notices = args.intel_runtime_license_dir or os.environ.get("INTEL_RUNTIME_LICENSE_DIR")
            if intel_notices is None:
                raise PackageError("Pass --intel-runtime-license-dir for the oneAPI pack")
            copy_tree(
                validate_intel_runtime_notices(Path(intel_notices).resolve(), ("oneapi",)),
                stage / "THIRD_PARTY_LICENSES" / "Intel",
            )
        if backend == "cuda":
            nvidia_notices = args.nvidia_runtime_license_dir or os.environ.get("NVIDIA_RUNTIME_LICENSE_DIR")
            if nvidia_notices is None:
                raise PackageError("Pass --nvidia-runtime-license-dir for the CUDA pack")
            copy_tree(
                require_notice_directory(Path(nvidia_notices).resolve(), "NVIDIA runtime license directory"),
                stage / "THIRD_PARTY_LICENSES" / "NVIDIA",
            )
        pack_kind = "backend_pack"

    if args.stage_only:
        return stage, None

    archive = create_deterministic_zip(stage, paths.output_root / f"{pack_id}.zip")
    write_pack_contract(
        stage,
        archive,
        pack_id=pack_id,
        pack_kind=pack_kind,
        backend=backend,
        pack_version=pack_version,
        platform_name=platform_name,
        architecture=architecture,
        runtime_set_id=runtime_set_id,
        cyxwiz_version=version,
        af_version=af_version,
        companion_base_id=companion_base_id,
        signing_key_id=args.signing_key_id,
        signature=args.signature,
        timestamp=timestamp,
    )
    return stage, archive


def base_shared_libraries(paths: PackagePaths, lib_suffix: str, names: Sequence[str]) -> set[str]:
    """The plugin libraries (lower-cased names) the companion CPU base ships too.

    The base packs every library of the build output (copy_build_payload), and
    vcpkg copies its runtime libraries there. A plugin library is left to the
    base only when both hold: the build output has it, and it is a vcpkg
    runtime library of this build (an installed root's <triplet>/bin, the roots
    the base's vcpkg notices come from). The build output alone is not enough:
    plugin test targets copy the plugin's own libraries (mujoco.dll) there too,
    and those never come from vcpkg.
    """
    in_build = {item.name.lower() for item in paths.build.glob(f"*{lib_suffix}") if item.is_file()}
    candidates = sorted({name.lower() for name in names if name.lower() in in_build})
    if not candidates:
        return set()
    vcpkg_libraries: set[str] = set()
    for installed in vcpkg_installed_roots(paths):
        if paths.vcpkg_installed_dirs:
            require_directory(installed, "explicit vcpkg installed root")
        vcpkg_libraries.update(
            library.name.lower() for library in installed.glob(f"*/bin/*{lib_suffix}") if library.is_file()
        )
    if not vcpkg_libraries:
        raise PackageError(
            "Cannot tell which plugin libraries the CPU base shares (" + ", ".join(candidates) + "): "
            "no vcpkg runtime libraries found; pass --vcpkg-installed-dir with this build's vcpkg installed root"
        )
    return {name for name in candidates if name in vcpkg_libraries}


def _license_source(name: str) -> str:
    source = re.sub(r"[^a-z0-9._-]+", "-", name.lower()).strip("-")
    if not source:
        raise PackageError(f"Third-party license name {name!r} is not usable")
    return source


def plugin_license_file(plugin_dir: Path) -> Path:
    """The plugin's own licence text: LICENSE or LICENSE.txt of its folder.

    A plugin pack ships the licence of the plugin, the one its plugin.json
    declares. A plugin without one is refused: the Engine's licence is never
    put in its place.
    """
    for name in ("LICENSE", "LICENSE.txt"):
        candidate = plugin_dir / name
        if candidate.is_symlink():
            raise PackageError(f"The plugin's {name} must be a file of the plugin folder, not a link: {candidate}")
        if candidate.is_file():
            if candidate.stat().st_size == 0:
                raise PackageError(f"The plugin's {name} is empty: {candidate}")
            return candidate
    raise PackageError(
        f"The plugin folder has no LICENSE (or LICENSE.txt): {plugin_dir}. A plugin pack ships the "
        "plugin's own licence, the one its plugin.json declares; add the licence text to the plugin folder "
        "(see BACKEND_PACK_CONTRACT.md, Plugin Packs)"
    )


def plugin_program_entries(plugin_dir: Path, plugin_manifest: dict, system: str) -> dict[str, str]:
    """The programs plugin.json lists for this system: id -> entry file.

    The Engine reads the same list (ReadPluginPrograms in plugin_programs.cpp)
    and refuses a plugin whose list is wrong: packaging refuses it first.
    """
    programs = plugin_manifest.get("programs", [])
    if not isinstance(programs, list):
        raise PackageError('plugin.json "programs" is not a list')
    entries: dict[str, str] = {}
    seen: set[str] = set()
    for program in programs:
        program_id = program.get("id") if isinstance(program, dict) else None
        if not isinstance(program_id, str) or not re.fullmatch(
            r"[a-z0-9]([a-z0-9._-]{0,62}[a-z0-9])?", program_id
        ):
            raise PackageError(f"plugin.json program id {program_id!r} is not a plain name")
        if program_id in seen:
            raise PackageError(f"plugin.json lists the program {program_id} twice")
        seen.add(program_id)
        name = program.get("name")
        if not isinstance(name, str) or not name:
            raise PackageError(f"plugin.json program {program_id} has no name")
        listed = program.get("entry")
        if not isinstance(listed, dict) or not listed:
            raise PackageError(f"plugin.json program {program_id} has no entry")
        used_by = program.get("used_by", [])
        if not isinstance(used_by, list) or not all(isinstance(plugin, str) for plugin in used_by):
            raise PackageError(f'plugin.json program {program_id}: "used_by" is not a list of plugin ids')
        if not isinstance(program.get("stays_open", False), bool):
            raise PackageError(f'plugin.json program {program_id}: "stays_open" is not true or false')
        for where, entry in listed.items():
            parts = entry.split("/") if isinstance(entry, str) else []
            if (
                len(parts) < 3 or parts[:2] != ["programs", program_id]
                or any(not part or part.endswith((".", " ")) for part in parts) or re.search(r"[\\:]", entry)
            ):
                raise PackageError(
                    f"plugin.json program {program_id}: {entry!r} is not a file under programs/{program_id}/"
                )
            if entry.lower().endswith((".bat", ".cmd")):  # Windows runs it through its shell
                raise PackageError(f"plugin.json program {program_id}: {entry!r} is a batch file")
            if where == system:
                file = require_file(plugin_dir / entry, f"program {program_id}").resolve()
                if not file.is_relative_to(plugin_dir / "programs" / program_id):
                    raise PackageError(f"plugin.json program {program_id}: {entry} is a link to elsewhere")
                entries[program_id] = entry
    return entries


def plugin_required_ids(plugin_manifest: dict, plugin_id: str) -> list[str]:
    """The plugins plugin.json lists in "dependencies", as the pack signs them.

    The ids alone, sorted and each once (one plugin may be listed twice, with
    two version limits): the versions stay with the Engine, which checks them
    when the plugin starts.
    """
    dependencies = plugin_manifest.get("dependencies")
    if dependencies is None or dependencies == []:
        return []
    if not isinstance(dependencies, list):
        raise PackageError('plugin.json "dependencies" is not a list')
    ids: set[str] = set()
    for dependency in dependencies:
        required = dependency.get("id") if isinstance(dependency, dict) else None
        if not isinstance(required, str) or not required:
            raise PackageError(f'plugin.json "dependencies": {dependency!r} has no plugin id')
        ids.add(required)
    try:
        return plugin_requires(sorted(ids), 'plugin.json "dependencies"', plugin_id)
    except ContractError as error:
        raise PackageError(str(error)) from error


def build_plugin_pack(
    args: argparse.Namespace,
    paths: PackagePaths,
    platform_name: str,
    architecture: str,
    artifact_suffix: str,
    lib_suffix: str,
    system: str,
    version: str,
) -> tuple[Path, Path | None]:
    """Package one built Engine plugin as a schema-2 plugin pack.

    The pack folder is the plugin folder the Engine loads: plugin.json, the
    plugin library and the shared libraries beside it, assets/, the programs
    plugin.json lists for this system (programs/<id>/, whole), the plugin's
    own LICENSE (plugin_license_file) and the named third-party notices. The
    vcpkg runtime libraries the CPU base ships are left out
    (base_shared_libraries): the plugin uses the base's copies.
    """
    if system != "windows":
        raise PackageError(f"Plugin packs are not yet qualified on {system}")
    if args.backend:
        raise PackageError("The plugin profile does not accept --backend")
    if args.plugin_dir is None:
        raise PackageError("The plugin profile requires --plugin-dir")
    plugin_dir = args.plugin_dir.resolve()
    require_directory(plugin_dir, "plugin folder")
    manifest_path = require_file(plugin_dir / "plugin.json", "plugin.json")
    try:
        plugin_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        plugin_id = plugin_manifest["id"]
        plugin_version = plugin_manifest["version"]
        library_relative = plugin_manifest["platforms"]["windows"]["library"]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise PackageError(f"plugin.json lacks id, version or the Windows library: {error}") from error
    if not isinstance(plugin_id, str) or not re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,127}", plugin_id):
        raise PackageError(f"plugin id {plugin_id!r} is not a canonical identifier")
    validate_release_version(str(plugin_version), "plugin")
    # The add-on is shown under the plugin's own words: they are signed with
    # the pack. A plugin.json without one leaves that field out.
    plugin_words: dict[str, str] = {}
    for field, source, maximum in (
        ("plugin_name", "name", PLUGIN_NAME_MAX_BYTES),
        ("plugin_description", "description", PLUGIN_DESCRIPTION_MAX_BYTES),
    ):
        value = plugin_manifest.get(source) if isinstance(plugin_manifest, dict) else None
        if value is None or value == "":
            continue
        try:
            plugin_words[field] = display_text(value, f"plugin.json {source}", maximum)
        except ContractError as error:
            raise PackageError(str(error)) from error
    required_ids = plugin_required_ids(plugin_manifest, plugin_id)
    library = plugin_dir / library_relative
    require_file(library, "plugin library")
    plugin_license = plugin_license_file(plugin_dir)
    program_entries = plugin_program_entries(plugin_dir, plugin_manifest, system)
    pack_version = validate_release_version(args.pack_version, "pack")
    companion_base_id = args.base_pack_id or (
        f"cyxwiz-base-{version}-{pack_version}-{artifact_suffix}"
    )
    validate_release_version(companion_base_id, "base pack")
    short_name = plugin_id.rsplit(".", 1)[-1]
    pack_id = f"cyxwiz-plugin-{short_name}-{plugin_version}-{pack_version}-{artifact_suffix}"
    timestamp = generated_utc(args.generated_utc)

    stage = paths.output_root / "staging" / pack_id
    safe_clean(stage, paths.output_root)
    copy_file(manifest_path, stage / "plugin.json")
    library_folder = library.parent
    beside = [
        item.name for item in library_folder.iterdir()
        if item.is_file() and item.suffix.lower() == lib_suffix and item != library
    ]
    shared_with_base = base_shared_libraries(paths, lib_suffix, beside)
    dropped: list[str] = []
    for item in sorted(library_folder.iterdir()):
        if not item.is_file() or item.suffix.lower() != lib_suffix:
            continue
        if item.name.lower() in shared_with_base and item != library:
            dropped.append(item.name)
            continue
        copy_file(item, stage / library_folder.relative_to(plugin_dir) / item.name)
    if (plugin_dir / "assets").is_dir():
        copy_tree(plugin_dir / "assets", stage / "assets")
    # A program runs on its own: it keeps every library beside it, also one the base has.
    for program_id in program_entries:
        program_dir = plugin_dir / "programs" / program_id
        for item in program_dir.rglob("*"):
            if item.is_symlink():
                raise PackageError(f"The program {program_id} holds a link, which a pack cannot carry: {item}")
        copy_tree(program_dir, stage / "programs" / program_id)
    copy_file(plugin_license, stage / "LICENSE")
    license_sources: dict[str, str] = {}
    for entry in args.third_party_license:
        name, separator, relative = entry.partition("=")
        if not separator or not name or not relative:
            raise PackageError(f"--third-party-license must be NAME=PATH, got {entry!r}")
        # NAME is a folder of the pack and PATH a file of the plugin: neither leaves its place
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):
            raise PackageError(f"--third-party-license NAME must be letters, digits, '.', '_' or '-': {name!r}")
        notice = require_file(plugin_dir / relative, f"{name} notice").resolve()
        if not notice.is_relative_to(plugin_dir):
            raise PackageError(f"--third-party-license {name}: {relative} is outside --plugin-dir")
        destination = Path("THIRD_PARTY_LICENSES") / name / notice.name
        copy_file(notice, stage / destination)
        license_sources[destination.as_posix()] = _license_source(name)

    library_stage_relative = (library_folder.relative_to(plugin_dir)).as_posix()
    components = []
    for component in inventory(stage):
        if component.path in license_sources:
            source = license_sources[component.path]
        elif component.path == "LICENSE":
            source = "plugin-license"
        elif component.path.startswith("programs/"):
            source = "plugin-program"
        elif (
            component.path.startswith(library_stage_relative + "/")
            and component.path != Path(library_relative).as_posix()
        ):
            source = "plugin-runtime"
        else:
            source = "cyxwiz-plugin"
        components.append(Component(
            component.path, component.size, component.sha256, source,
            executable=component.path in program_entries.values(),
        ))
    if dropped:
        print(f"[OK] Left to the CPU base: {', '.join(dropped)}")
    # Missing notices fail packaging (BACKEND_PACK_CONTRACT.md): a pack with a
    # third-party runtime, or third-party assets, names their notices
    has_runtime = any(component.source == "plugin-runtime" for component in components)
    if has_runtime and not license_sources:
        raise PackageError(
            "The plugin ships third-party runtime libraries but no notice: pass "
            "--third-party-license NAME=PATH for each (see BACKEND_PACK_CONTRACT.md, Plugin Packs)"
        )
    extra = [
        component.path for component in components
        if component.source == "plugin-program" and not component.executable
    ]
    if extra and not license_sources:
        raise PackageError(
            f"The plugin's programs bring files of their own ({extra[0]}) but no notice: pass "
            "--third-party-license NAME=PATH for each (see BACKEND_PACK_CONTRACT.md, Plugin Packs)"
        )

    if args.stage_only:
        return stage, None
    archive = create_deterministic_zip(stage, paths.output_root / f"{pack_id}.zip")
    component_documents, licenses, archive_document = payload_documents(stage, archive, components)
    signed = {
        "pack_id": pack_id,
        "pack_kind": "plugin_pack",
        "plugin_id": plugin_id,
        **plugin_words,
        # Left out when the plugin needs none, as its words are
        **({"plugin_requires": required_ids} if required_ids else {}),
        "package_version": pack_version,
        "platform": platform_name,
        "architecture": architecture,
        "cyxwiz_release": {"minimum": version, "maximum": version},
        "companion_base_id": companion_base_id,
        "conflicts": [],
        # Promoted to supported by the signed release workflow, like backend packs.
        "support_status": "diagnostic",
        "components": component_documents,
        "licenses": licenses,
        "archive": archive_document,
        "generated_utc": timestamp,
    }
    write_manifest_documents(archive, signed, 2, args.signing_key_id, args.signature)
    return stage, archive


def build_package(args: argparse.Namespace, script: Path | None = None) -> tuple[Path, Path | None]:
    script = script or Path(__file__)
    paths = default_paths(script, args)
    target = host_target()
    platform_name = target.platform
    exe_suffix = target.executable_suffix
    lib_suffix = target.library_suffix
    system = target.system
    version = validate_release_version(args.version or infer_cyxwiz_version(paths.root), "CyxWiz")
    if args.profile == "plugin":
        return build_plugin_pack(
            args, paths, platform_name, target.architecture, target.artifact_suffix,
            lib_suffix, system, version,
        )
    if args.profile in ("base", "pack"):
        return build_split_artifact(
            args,
            paths,
            platform_name,
            target.architecture,
            target.artifact_suffix,
            exe_suffix,
            lib_suffix,
            system,
            version,
        )
    backends = parse_backends(args.backends) if args.profile == "full" else ()
    if args.profile == "full" and system != "windows":
        raise PackageError(
            "Self-contained full packaging is currently validated only on Windows; "
            "use the minimal profile until the platform runtime closure is defined"
        )
    arrayfire_root = None
    python_root = None
    full_python_version = None
    intel_notices = None
    nvidia_notices = None
    if args.profile == "full":
        arrayfire_root = args.arrayfire_dir or Path(
            os.environ.get(
                "ARRAYFIRE_DIR",
                r"C:\Program Files\ArrayFire\v3" if system == "windows" else "/usr/local",
            )
        )
        arrayfire_root = arrayfire_root.resolve()
        require_directory(arrayfire_root, "ArrayFire root")

        default_python = Path(r"C:\Python312-embed" if system == "windows" else "/opt/python3.12")
        python_root = (args.python_dir or Path(os.environ.get("PYTHON_EMBED", default_python))).resolve()
        require_directory(python_root, "bundled Python runtime")
        validate_windows_embedded_python(python_root)
        python_license = next(
            (path for path in (python_root / "LICENSE.txt", python_root / "LICENSE") if path.is_file()),
            None,
        )
        if python_license is None:
            raise PackageError(f"Missing bundled Python license in {python_root}")
        full_python_version = validate_python_version(
            python_version(python_root, args.python_version)
        )
        intel_notices = args.intel_runtime_license_dir or os.environ.get(
            "INTEL_RUNTIME_LICENSE_DIR"
        )
        if intel_notices is None:
            raise PackageError(
                "Pass --intel-runtime-license-dir for bundled MKL/SYCL redistribution notices"
            )
        intel_notices = validate_intel_runtime_notices(
            Path(intel_notices).resolve(), backends
        )
        if "cuda" in backends:
            nvidia_notices = args.nvidia_runtime_license_dir or os.environ.get(
                "NVIDIA_RUNTIME_LICENSE_DIR"
            )
            if nvidia_notices is None:
                raise PackageError(
                    "Pass --nvidia-runtime-license-dir for bundled CUDA redistribution notices"
                )
            nvidia_notices = require_notice_directory(
                Path(nvidia_notices).resolve(), "NVIDIA runtime license directory"
            )
    stage_name = "minimal" if args.profile == "minimal" else "full"
    stage = paths.output_root / stage_name
    safe_clean(stage, paths.output_root)

    copy_build_payload(paths, stage, args.profile, system, exe_suffix, lib_suffix)
    versions = {"cyxwiz": version}

    if args.profile == "full":
        assert arrayfire_root is not None
        assert python_root is not None
        assert full_python_version is not None
        assert intel_notices is not None
        versions["arrayfire"] = package_arrayfire(arrayfire_root, stage, backends, lib_suffix)
        for backend in backends:
            # Beside ArrayFire's backend libraries, as in the GPU packs.
            stage_provider_modules(paths, backend, stage / "arrayfire" / ("bin" if lib_suffix == ".dll" else "lib"))
        versions["python"] = full_python_version
        copy_python_runtime(python_root, stage / "python")
        copy_runtime_notices(stage, intel_notices, nvidia_notices)

    create_launcher(stage, args.profile, system)
    backend_text = ", ".join(backends) if backends else "externally installed selection"
    render_readme(
        paths.templates / ("README_FULL.md" if args.profile == "full" else "README_MINIMAL.md"),
        stage / "README.md",
        {
            "VERSION": version,
            "PLATFORM": platform_name,
            "BACKENDS": backend_text,
            "ARRAYFIRE_VERSION": versions.get("arrayfire", "external; see compatibility requirements"),
        },
    )
    write_manifest(stage, args.profile, version, platform_name, backends, versions)

    if args.stage_only:
        return stage, None
    backend_suffix = "" if args.profile == "minimal" else "-" + "-".join(backends)
    name = f"cyxwiz-engine-{version}-{args.profile}{backend_suffix}-{platform_name}"
    archive = create_archive(stage, paths.output_root, name, system)
    return stage, archive


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = parse_args(argv)
        stage, archive = build_package(args)
    except PackageError as error:
        print(f"[ERROR] {error}", file=sys.stderr)
        return 1
    print(f"[OK] Staged package: {stage}")
    if archive:
        print(f"[OK] Archive: {archive} ({archive.stat().st_size} bytes)")
        if args.profile in ("base", "pack", "plugin"):
            print(f"[OK] Signature input: {archive.with_suffix(archive.suffix + '.signed.json')}")
            print(f"[OK] Manifest: {archive.with_suffix(archive.suffix + '.manifest.json')}")
            if not args.signature:
                print("[SIGNING REQUIRED] The manifest is not publishable until an Ed25519 signature is supplied")
    else:
        print("[OK] Archive creation skipped (--stage-only)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
