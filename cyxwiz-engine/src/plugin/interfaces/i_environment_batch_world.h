// SPDX-License-Identifier: Apache-2.0
// Part of the CyxWiz plugin SDK (see cmake/sdk/NOTICE).
#pragma once

#include <string_view>

namespace cyxwiz::plugin {
// Optional companion to IEnvironmentBatch. The bytes are immutable for the
// batch lifetime. See environment_world_api.h for the wire contract.
struct IEnvironmentBatchWorld {
    virtual std::string_view TrainingWorld() const noexcept = 0;
protected:
    ~IEnvironmentBatchWorld() = default;
};
}  // namespace cyxwiz::plugin
