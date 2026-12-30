#pragma once

// cyxwiz-server-daemon --verify-devices: proves which of this machine's devices
// train correctly, without the Engine or installer window. The same checks and
// the same saved evidence as Preferences > Devices > Verify all.

#include <cyxwiz/device_type.h>

#include <filesystem>
#include <functional>
#include <iosfwd>
#include <string>

namespace cyxwiz::servernode {

// "Intel(R) Iris(R) Xe Graphics (OpenCL)" of a device as the compute libraries name it
std::string DeviceTitle(cyxwiz::DeviceType type, const std::string& name);

// program_dir: the folder with the probe (cyxwiz-route-probe). Replaces the
// saved evidence. 0: at least one device passed. 1: none did. 2: the devices
// could not be checked, and the saved evidence is unchanged.
int VerifyDevices(const std::filesystem::path& program_dir, std::ostream& out,
                  const std::function<bool()>& should_stop);

}  // namespace cyxwiz::servernode
