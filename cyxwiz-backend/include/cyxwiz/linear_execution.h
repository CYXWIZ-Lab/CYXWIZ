#pragma once

#include "api_export.h"

#include <cstddef>

namespace cyxwiz {

// A short OpenCL run can spend more time initializing BLAS than training.
// Permit bounded ArrayFire reductions for tiny Linear layers on this thread.
// Keep the usual products outside this scope, including nested longer runs.
class CYXWIZ_API ScopedLinearExecution {
public:
    explicit ScopedLinearExecution(bool prefer_low_latency) noexcept;
    ~ScopedLinearExecution();
    ScopedLinearExecution(const ScopedLinearExecution&) = delete;
    ScopedLinearExecution& operator=(const ScopedLinearExecution&) = delete;

    // Conservative budget from the first-use and steady-state measurements.
    // Count actual batches, including microbatches under gradient accumulation.
    static constexpr bool ShortRun(size_t batches_per_epoch, int epochs) noexcept {
        return epochs > 0 && batches_per_epoch > 0 && batches_per_epoch <= 64 / static_cast<size_t>(epochs);
    }

private:
    bool previous_;
};

}  // namespace cyxwiz
