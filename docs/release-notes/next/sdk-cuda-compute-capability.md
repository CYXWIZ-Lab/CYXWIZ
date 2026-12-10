kind: added
area: extending
page: sdk/sdk-contents.md

`cyxwiz/device.h` in the plugin SDK has a new free function, `CudaComputeCapability(int device_id)`: the CUDA compute capability of a CUDA device as major * 10 + minor (61 = 6.1), the way ArrayFire reported it when the process last listed or queried that device (`Device::GetAvailableDevices`, `Device::GetInfo`), and 0 when it is not known. It reads that record and never activates CUDA. `DeviceInfo` is unchanged, so plugins built before keep working; the plugin API version stays 1.5: it numbers the plugin interface (`plugin/plugin_types.h`), which is unchanged. A plugin that calls `CudaComputeCapability` needs an Engine from this release on: an older Engine does not have the function, and Windows refuses to load the plugin ("The specified procedure could not be found").
