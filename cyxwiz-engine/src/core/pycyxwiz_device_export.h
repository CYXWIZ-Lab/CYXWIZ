#pragma once

namespace cyxwiz::code_export {

inline constexpr char kPrepareDevice[] = R"PY(

def _prepare_device():
    # A fresh interpreter has no Studio device. ArrayFire allocates weights
    # during add_linear, before the first forward or training step.
    import os
    backend = os.environ.get("AF_BACKEND", "").strip().upper()
    if not backend:
        if not cx.initialize():
            raise RuntimeError("PyCyxWiz could not initialize a compute device")
        return
    if backend not in ("CPU", "CUDA", "OPENCL", "ONEAPI"):
        raise ValueError(f"Unsupported AF_BACKEND {backend!r}")
    device = cx.Device(getattr(cx.DeviceType, backend), 0)
    result = device.activate_exact(True)
    if not (result.success and result.execution_validated and device.is_active()):
        raise RuntimeError(f"Could not activate {backend} for PyCyxWiz: {result.message}")

)PY";

}  // namespace cyxwiz::code_export
