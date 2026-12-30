# SPDX-License-Identifier: Apache-2.0
# Part of the CyxWiz plugin SDK examples (see cmake/sdk/NOTICE).
"""Imports the pycyxwiz under test for the scripts in this folder.

    python <test>.py <folder holding pycyxwiz> [<folder of its DLLs>]

The scripts follow the test device switch the C++ tests follow
(cyxwiz-engine/tests/support/test_device_switch.h in the CyxWiz source):

    CYXWIZ_TEST_ARRAYFIRE_BACKEND = cpu | cuda | opencl | oneapi | default

For a GPU backend, CYXWIZ_CUDA_TEST_DEVICE, CYXWIZ_OPENCL_TEST_DEVICE or
CYXWIZ_ONEAPI_TEST_DEVICE selects an index within that backend (default 0).
Unset or empty backend means cpu. Before pycyxwiz loads ArrayFire, the GPU stacks the
switch does not name are hidden from this process and its children (cpu hides
them all); a switch that names a GPU, or `default`, waits for the
machine-wide GPU lock, so two GPU tests never run at once. Then the device is
activated and named on stderr ("test device: cpu <name>"). A switch
device that is not here ends the script as skipped (exit code 77).
"""
import os
import sys

# How a GPU stack is hidden before ArrayFire loads; the C++ switch hides them
# the same way (scripts/checks/check_test_device_switch.py keeps the two equal).
HIDE_CUDA = ("CUDA_VISIBLE_DEVICES", "-1")
HIDE_OPENCL = ("AF_OPENCL_DEVICE_TYPE", "ACC")
HIDE_ONEAPI = ("ONEAPI_DEVICE_SELECTOR", "!*:*")
HIDDEN_STACKS = {
    "cpu": (HIDE_CUDA, HIDE_OPENCL, HIDE_ONEAPI),
    "cuda": (HIDE_OPENCL, HIDE_ONEAPI),
    # NVIDIA's OpenCL lists the CUDA driver's devices: CUDA stays visible.
    "opencl": (HIDE_ONEAPI,),
    "oneapi": (HIDE_CUDA, HIDE_OPENCL),
    "default": (),
}
SKIP_RETURN_CODE = 77
GPU_LOCK_HELD = "CYXWIZ_TEST_GPU_LOCK_HELD"
_gpu_lock = None  # held until the process exits


def test_device_switch():
    """The switch's value: cpu (also when unset), cuda, opencl, oneapi or default."""
    name = os.environ.get("CYXWIZ_TEST_ARRAYFIRE_BACKEND", "") or "cpu"
    if name not in HIDDEN_STACKS:
        sys.exit("unknown CYXWIZ_TEST_ARRAYFIRE_BACKEND '%s' (cpu, cuda, opencl, oneapi or default)" % name)
    return name


def _acquire_gpu_lock():
    """One GPU test at a time on this computer; the C++ tests take the same lock."""
    global _gpu_lock
    if os.environ.get(GPU_LOCK_HELD):
        return
    waiting = "test device: waiting for the GPU test that runs now to finish"
    if sys.platform == "win32":
        import ctypes
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_wchar_p]
        kernel32.CreateMutexW.restype = ctypes.c_void_p
        kernel32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        kernel32.WaitForSingleObject.restype = ctypes.c_uint32
        # Every session of the computer where the system allows it, else this one
        handle = (kernel32.CreateMutexW(None, False, "Global\\CyxWiz.TestGpu")
                  or kernel32.CreateMutexW(None, False, "Local\\CyxWiz.TestGpu"))
        if not handle:
            sys.exit("test device: the GPU lock could not be created")
        wait_object_0, wait_abandoned, wait_timeout, infinite = 0, 0x80, 0x102, 0xFFFFFFFF
        waited = kernel32.WaitForSingleObject(handle, 0)
        if waited == wait_timeout:
            print(waiting, file=sys.stderr, flush=True)
            waited = kernel32.WaitForSingleObject(handle, infinite)
        if waited not in (wait_object_0, wait_abandoned):
            sys.exit("test device: the GPU lock could not be taken")
        _gpu_lock = handle
    else:
        import fcntl
        path = "/tmp/CyxWiz.TestGpu.lock"
        try:
            lock = open(path, "a+")
        except OSError:
            lock = open(path, "r")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(waiting, file=sys.stderr, flush=True)
            fcntl.flock(lock, fcntl.LOCK_EX)
        _gpu_lock = lock
    os.environ[GPU_LOCK_HELD] = "1"


def apply_test_device_switch():
    """Hides the stacks the switch does not name and takes the GPU lock; call
    before pycyxwiz (ArrayFire) is imported. Returns the switch's value."""
    name = test_device_switch()
    for variable, value in HIDDEN_STACKS[name]:
        os.environ[variable] = value
    if name != "cpu":
        _acquire_gpu_lock()
    return name


def _device_index(name):
    """Match the C++ switch's nonnegative int range and ASCII decimal syntax."""
    if name in ("cpu", "default"):
        return 0
    key = "CYXWIZ_%s_TEST_DEVICE" % name.upper()
    value = os.environ.get(key, "") or "0"
    digits = value.lstrip("0") or "0"
    if not value.isascii() or not value.isdecimal() or len(digits) > 10 or int(digits) > 2147483647:
        sys.exit("invalid %s (expected a decimal device index from 0 to 2147483647)" % key)
    return int(digits)


def activate_test_device(pc, name):
    """Activates the switch's device in the imported pycyxwiz and names it."""
    if name == "default":
        print("test device: default (ArrayFire's own choice)", file=sys.stderr, flush=True)
        return
    types = {"cpu": pc.DeviceType.CPU, "cuda": pc.DeviceType.CUDA,
             "opencl": pc.DeviceType.OPENCL, "oneapi": pc.DeviceType.ONEAPI}
    device_id = _device_index(name)
    device = pc.Device(types[name], device_id)
    result = device.activate_exact(True)
    if not result.success:
        if name == "cpu":
            sys.exit("test device: cpu could not be activated: " + result.message)
        print("skipped: test device %s %d is not available here (%s)" % (name, device_id, result.message),
              file=sys.stderr, flush=True)
        sys.exit(SKIP_RETURN_CODE)
    if not result.execution_validated or (result.effective_type, result.effective_device_id) != (types[name], device_id):
        sys.exit(f"test device: expected execution on {name} {device_id}, got "
                 f"{result.effective_type} {result.effective_device_id}, validated={result.execution_validated}")
    device.set_active()  # also the process device: worker threads follow it
    # set_active() can fall back to CPU and change the Device itself. Compare
    # the live backend and index with the original request after it returns.
    active = pc.Device.get_current_device()
    if active is None or (active.get_type(), active.get_device_id()) != (types[name], device_id):
        actual = "unknown" if active is None else f"{active.get_type()} {active.get_device_id()}"
        sys.exit(f"test device: expected {name} {device_id} after set_active(), got {actual}")
    info = device.get_info()
    # DeviceInfo carries float64 support only when the backend knows it.
    precision = ""
    if info.supports_fp64_known:
        precision = " (float64)" if info.supports_fp64 else " (float32)"
    print(f"test device: {name} {info.name}{precision} (index {device_id})", file=sys.stderr, flush=True)


def import_pycyxwiz(folder=None, dll_folder=None, *, initialize=False):
    """pycyxwiz from `folder` (default: the first argument, else the current
    folder), its DLLs from `dll_folder` (default: the second argument, else
    `folder`), on the test device switch's device. Tests requiring the full
    backend lifecycle pass initialize=True here before device selection."""
    if folder is None:
        folder = sys.argv[1] if len(sys.argv) > 1 else os.getcwd()
    if dll_folder is None:
        dll_folder = sys.argv[2] if len(sys.argv) > 2 else folder
    name = apply_test_device_switch()
    dirs = [folder, dll_folder]
    if os.environ.get("CUDA_PATH"):
        dirs.append(os.path.join(os.environ["CUDA_PATH"], "bin"))
    dirs.append(r"C:\Program Files\ArrayFire\v3\lib")
    for d in dirs:
        if os.path.isdir(d) and hasattr(os, "add_dll_directory"):
            os.add_dll_directory(d)
    # ArrayFire loads its backend libraries through PATH: the build's own
    # folders first, the ArrayFire install after them. The switch has hidden
    # the stacks it does not name, so the install's other backends stay unused.
    os.environ["PATH"] = os.pathsep.join(dirs) + os.pathsep + os.environ.get("PATH", "")
    sys.path.insert(0, folder)
    import pycyxwiz
    # initialize() chooses a process device automatically, often CUDA 0
    # even when the requested OpenCL device is on a different GPU.
    if initialize and not pycyxwiz.initialize():
        sys.exit("test device: backend initialization failed")
    activate_test_device(pycyxwiz, name)
    return pycyxwiz


class Checks:
    def __init__(self):
        self.failures = []

    def __call__(self, condition, message):
        print(("ok   " if condition else "FAIL ") + message)
        if not condition:
            self.failures.append(message)

    def finish(self, name):
        if self.failures:
            print("%d check(s) failed" % len(self.failures))
            sys.exit(1)
        print(name + ": all checks passed")
