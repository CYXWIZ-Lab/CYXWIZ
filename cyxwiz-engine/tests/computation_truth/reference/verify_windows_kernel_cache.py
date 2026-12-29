"""Exercise the Windows ArrayFire kernel directory across isolated oracle processes.

Use a trusted Release build of test_oracle_train. Keep the same user profile
while changing TEMP between launches. No wall-time threshold is required.
"""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile


def launch(args, profile, label, override=None):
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
    run = subprocess.run([str(args.runtime / "test_oracle_train.exe"), "--profile-first-batch"],
                         cwd=args.runtime, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, errors="replace", creationflags=subprocess.CREATE_NO_WINDOW)
    if run.returncode:
        print(run.stdout)
        raise SystemExit(run.returncode)
    bound = f"every run (2) on arrayfire_{args.backend} {args.device}, strict"
    if bound not in run.stdout or "First batch reference ms " not in run.stdout:
        raise AssertionError(f"{label}: missing strict oracle results")
    for line in run.stdout.splitlines():
        if line.startswith("First batch reference ms ") or bound in line:
            print(label, line)
    return run.stdout


def entries(directory):
    return {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in directory.glob("*.bin")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--dll-dir", type=Path, action="append", default=[])
    parser.add_argument("--backend", choices=("opencl", "cuda"), required=True)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    if os.name != "nt":
        raise SystemExit("This cache policy is Windows-specific")
    if not 0 <= args.device <= 2147483647:
        parser.error("invalid ArrayFire device index")
    args.runtime = args.runtime.resolve()
    with tempfile.TemporaryDirectory(prefix="cw-kernels-") as folder:
        root = Path(folder)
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
