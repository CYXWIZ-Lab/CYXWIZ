#pragma once

namespace cyxwiz::code_export {

inline constexpr char kPrepareDevice[] = R"PY(

def _prepare_device():
    # A fresh interpreter has no Studio device. ArrayFire allocates weights
    # during add_linear, before the first forward or training step.
    import os
    import sys
    # Studio binds the execution thread to the device from Preferences.
    # An inherited environment variable may predate the latest selection.
    embedded = getattr(sys, "cyxwiz_engine", False)
    backend = "" if embedded else os.environ.get("AF_BACKEND", "").strip().upper()
    if backend and backend not in ("CPU", "CUDA", "OPENCL", "ONEAPI"):
        raise ValueError(f"Unsupported AF_BACKEND {backend!r}")
    # A fresh standalone process can select an exact backend-local index.
    requested = "" if embedded else os.environ.get("CYXWIZ_DEVICE_INDEX", "")
    if requested:
        if not backend:
            raise ValueError("CYXWIZ_DEVICE_INDEX requires AF_BACKEND")
        digits = requested.lstrip("0") or "0"
        if not requested.isascii() or not requested.isdecimal() or len(digits) > 10 or int(digits) > 2147483647:
            raise ValueError("CYXWIZ_DEVICE_INDEX must be a decimal index from 0 to 2147483647")
    # Otherwise preserve the active device within a backend, including a nonzero GPU.
    active = cx.Device.get_current_device()
    if not backend and active is None:
        if not cx.initialize():
            raise RuntimeError("PyCyxWiz could not initialize a compute device")
        active = cx.Device.get_current_device()
        if active is None:
            raise RuntimeError("PyCyxWiz has no active device")
    kind = getattr(cx.DeviceType, backend) if backend else active.get_type()
    if requested:
        device = cx.Device(kind, int(digits))
    elif active is not None and active.get_type() == kind:
        device = cx.Device(kind, active.get_device_id())
    else:
        device = cx.Device(kind)
    index = device.get_device_id()
    result = device.activate_exact(True)
    if not (result.success and result.execution_validated and device.is_active() and
            result.effective_type == kind and result.effective_device_id == index):
        raise RuntimeError(f"Could not activate {kind} device {index} for PyCyxWiz: {result.message}")

)PY";

}  // namespace cyxwiz::code_export
