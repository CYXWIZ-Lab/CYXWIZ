#pragma once

#include "optimizer_step.h"
#include "update_history.h"
#include <memory>

namespace cyxwiz {
struct BuiltModuleProvenance;

namespace update_history {
// Only the training worker calls these, on an opted-in first window. Capture
// failure detaches the diagnostic without retrying or changing the update.
using Pending = std::shared_ptr<Step>;
void ObserveBatch(Pending& pending, int batch, bool mean, float weight, const Tensor* device_weight,
                  const std::map<std::string, Tensor>& gradients) noexcept;
void Before(Pending& pending, IExecutableModel& model, const std::vector<BuiltModuleProvenance>& modules,
            const Optimizer& optimizer, const std::map<std::string, Tensor>& gradients,
            const OptimizerStepSettings& settings, int batch, int accumulated) noexcept;
void After(Pending pending, IExecutableModel& model, const Optimizer& optimizer,
           const std::map<std::string, Tensor>& gradients, const GradientNorm& norm, bool joint) noexcept;
}  // namespace update_history
}  // namespace cyxwiz
