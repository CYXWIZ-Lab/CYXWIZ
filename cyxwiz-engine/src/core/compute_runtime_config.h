#pragma once

#include "execution_policy.h"

#include <cyxwiz/device.h>

#include <filesystem>
#include <optional>
#include <string>

namespace cyxwiz {

struct PreferredComputeRoute {
    DeviceType type = DeviceType::CPU;
    int last_device_id = 0;
    std::string physical_fingerprint;
};

struct ComputeRuntimeConfig {
    // 2: default_execution_policy (compatibility / strict), TOFIX140 F9.
    // Still 2 with the third level, Strict + path: the file says
    // "default_execution_policy": "strict" (the nearest level an older Engine
    // knows) and "execution_policy_level": "strict_path" (the exact one). An
    // older Engine reads Strict and ignores the key it does not know; had the
    // new name been written into default_execution_policy, it would have
    // refused the whole file (its saved device too) and every later save.
    // When an older Engine saves a choice it writes the file without the key,
    // and the level is Strict from then on.
    int schema = 2;
    std::optional<PreferredComputeRoute> preferred_route;
    ExecutionPolicy default_execution_policy =
        ExecutionPolicy::Compatibility;
};

struct ComputeRuntimeConfigLoadResult {
    bool loaded = false;
    bool file_exists = false;
    // The file is valid JSON written by an older Engine (a lower schema). Its
    // content is not read; the next saved choice replaces the file.
    bool older_schema = false;
    ComputeRuntimeConfig config;
    std::string message;
};

ComputeRuntimeConfigLoadResult LoadComputeRuntimeConfig(
    const std::filesystem::path& path);
bool SaveComputeRuntimeConfigAtomic(
    const std::filesystem::path& path,
    const ComputeRuntimeConfig& config,
    std::string& error);
bool UpdatePreferredComputeRouteAtomic(
    const std::filesystem::path& path,
    const PreferredComputeRoute& route,
    std::string& error);
bool UpdateDefaultExecutionPolicyAtomic(
    const std::filesystem::path& path,
    ExecutionPolicy policy,
    std::string& error);

} // namespace cyxwiz
