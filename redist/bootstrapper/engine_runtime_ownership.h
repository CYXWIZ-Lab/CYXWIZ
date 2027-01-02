#pragma once
#include "runtime_operation_lock.h"

namespace cyxwiz::runtime {
struct ActiveRuntime;
// On success, resolved receives the same runtime checked under the ownership
// lock, or an empty value for a development build.
// Developer builds without installed layout/environment need no product lock.
bool AcquirePackagedEngineOwnership(
    const std::filesystem::path &executable,
    const std::filesystem::path &environment_runtime,
    RuntimeOperationLock &ownership, std::string &error, ActiveRuntime *resolved = nullptr);
} // namespace cyxwiz::runtime
