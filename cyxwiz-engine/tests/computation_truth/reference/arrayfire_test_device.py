"""Select and validate an exact ArrayFire runtime and device for SDK comparisons."""


def add_device_arguments(parser):
    parser.add_argument("--backend", choices=("cpu", "cuda", "opencl", "oneapi"), default="cpu")
    parser.add_argument("--device", type=int, default=0, help="ArrayFire device index within the chosen backend")


def activate_device(cx, args, *, verbose=True):
    if args.device < 0:
        raise ValueError("--device must be nonnegative")
    backend = getattr(cx.DeviceType, args.backend.upper())
    device = cx.Device(backend, args.device)
    result = device.activate_exact(True)
    if not (result.success and result.execution_validated and device.is_active() and
            result.effective_type == backend and result.effective_device_id == args.device):
        raise RuntimeError(result.message or f"Could not activate {backend} device {args.device}")
    if verbose:
        print("Validated device", device.get_type(), device.get_device_id(), device.get_info().name, cx.__file__)
    return device
