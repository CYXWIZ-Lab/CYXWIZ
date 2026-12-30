"""Exercise the Windows ArrayFire kernel directory across isolated oracle processes.

Use a trusted Release build of test_oracle_train. Keep the same user profile
while changing TEMP between launches. No wall-time threshold is required.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


def launch(args, profile, label, override=None, *, sdk=False):
    temp = profile / label
    temp.mkdir()
    env = os.environ.copy()
    env.update(TEMP=str(temp), TMP=str(temp), APPDATA=str(profile), LOCALAPPDATA=str(profile),
               CYXWIZ_TEST_ARRAYFIRE_BACKEND=args.backend, AF_BACKEND=args.backend,
               AF_TRACE="jit", CYXWIZ_PROFILE_STAGE_SYNC="1")
    env[f"CYXWIZ_{args.backend.upper()}_TEST_DEVICE"] = str(args.device)
    env["PATH"] = os.pathsep.join([str(args.runtime), *(str(p.resolve()) for p in args.dll_dir), env["PATH"]])
    if override is None:
        env.pop("AF_JIT_KERNEL_CACHE_DIRECTORY", None)
    else:
        env["AF_JIT_KERNEL_CACHE_DIRECTORY"] = str(override)
    command = [str(args.runtime / "test_oracle_train.exe"), "--profile-first-batch"]
    if sdk:
        tests = Path(__file__).resolve().parents[4] / "cyxwiz-backend" / "python" / "tests"
        command = [sys.executable, "-u", str(tests / "test_python_losses.py"),
                   str(args.python_dir or args.runtime), str(args.runtime)]
    start = time.perf_counter()
    run = subprocess.run(command,
                         cwd=args.runtime, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, errors="replace", creationflags=subprocess.CREATE_NO_WINDOW)
    if run.returncode:
        print(run.stdout)
        raise SystemExit(run.returncode)
    print(f"{label} process {time.perf_counter() - start:.3f} s")
    if sdk:
        active = next((s for s in run.stdout.splitlines() if s.startswith(f"test device: {args.backend} ")), "")
        if not active.endswith(f"(index {args.device})") or "test_python_losses: all checks passed" not in run.stdout:
            raise AssertionError(f"{label}: missing exact SDK device or Python loss result")
        print(label, active)
        return run.stdout
    bound = f"every run (2) on arrayfire_{args.backend} {args.device}, strict"
    if bound not in run.stdout or "First batch reference ms " not in run.stdout:
        raise AssertionError(f"{label}: missing strict oracle results")
    for line in run.stdout.splitlines():
        if line.startswith("First batch reference ms ") or bound in line:
            print(label, line)
    return run.stdout


def entries(directory):
    return {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in directory.glob("*.bin")}


def check_shared_cache(args, root):
    """Share only compiled kernels, even when TEMP and LOCALAPPDATA both change."""
    cache = args.shared_cache.resolve()
    configured = os.environ.get("AF_JIT_KERNEL_CACHE_DIRECTORY")
    if configured is not None and (not configured or Path(configured).resolve() != cache):
        raise ValueError("The explicit ArrayFire directory differs from --shared-cache")
    cache.mkdir(parents=True, exist_ok=True)
    initial = entries(cache)
    for phase in ("first", "repeat"):
        for workload in ("losses", "training"):
            label = f"{phase}-{workload}"
            profile = root / label
            profile.mkdir()
            trace = launch(args, profile, label, cache, sdk=workload == "losses")
            if any(profile.rglob("KER*.bin")):
                raise AssertionError(f"{label}: kernels leaked into the temporary profile")
            if phase == "repeat" and ("compile:" in trace or "loaded from " not in trace):
                raise AssertionError(f"{label}: expected ArrayFire disk hits without fresh compilation")
        if phase == "first":
            primed = entries(cache)
            if not primed:
                raise AssertionError("neither process populated the shared cache")
        elif entries(cache) != primed:
            raise AssertionError("repeat launches rewrote cached kernels")
    print(f"PASS {args.backend} {args.device}: {len(initial)} initial binaries, "
          f"{len(primed)} after priming, repeated SDK and training launches reused them")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--dll-dir", type=Path, action="append", default=[])
    parser.add_argument("--backend", choices=("opencl", "cuda"), required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--shared-cache", type=Path,
                        help="use a persistent trusted directory for SDK and training across fresh profiles")
    parser.add_argument("--python-dir", type=Path, help="directory containing pycyxwiz if separate from --runtime")
    args = parser.parse_args()
    if args.python_dir:
        if not args.shared_cache:
            parser.error("--python-dir requires --shared-cache")
        args.python_dir = args.python_dir.resolve()
    if os.name != "nt":
        raise SystemExit("This cache policy is Windows-specific")
    if not 0 <= args.device <= 2147483647:
        parser.error("invalid ArrayFire device index")
    args.runtime = args.runtime.resolve()
    with tempfile.TemporaryDirectory(prefix="cw-kernels-") as folder:
        root = Path(folder)
        if args.shared_cache:
            check_shared_cache(args, root)
            return
        cache = root / "CyxWiz" / "Cache" / "ArrayFire"
        if args.backend == "opencl":
            cache /= "OpenCL"
        launch(args, root, "cold")
        before = entries(cache)
        if not before:
            raise AssertionError("no binaries in the per-user cache")
        launch(args, root, "warm")
        if entries(cache) != before or entries(root / "warm" / "ArrayFire"):
            raise AssertionError("the second launch rewrote kernels or cached them under TEMP")
        override = root / "explicit"
        override.mkdir()
        launch(args, root, "override", override)
        if not entries(override) or entries(cache) != before:
            raise AssertionError("the explicit ArrayFire directory did not take precedence")
        # A non-directory in the path must never prevent device verification.
        blocked = root / "blocked"
        blocked.mkdir()
        (blocked / "CyxWiz").write_text("test file", encoding="utf-8")
        launch(args, blocked, "fallback")
        if not entries(blocked / "fallback" / "ArrayFire"):
            raise AssertionError("an unavailable cache should leave ArrayFire's default intact")
        print(f"PASS {args.backend} {args.device}: {len(before)} kernels, reuse, override and fallback")


if __name__ == "__main__":
    main()
