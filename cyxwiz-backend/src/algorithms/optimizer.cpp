#include "cyxwiz/optimizer.h"
#include "cyxwiz/tensor.h"
#include "optimizers/optimizer_utils.h"
#define _USE_MATH_DEFINES
#include <cmath>
#include <cstring>
#include <algorithm>
#include <spdlog/spdlog.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#include <arrayfire.h>

namespace cyxwiz {

void Optimizer::StepEach(std::map<std::string, Tensor>& parameters, const std::map<std::string, Tensor>& gradients,
                         const ParameterObserver& on_stepped) {
    struct Reset {
        const ParameterObserver*& observer;
        ~Reset() { observer = nullptr; }
    } reset{on_stepped_};
    on_stepped_ = &on_stepped;
    unwaited_bytes_ = 0;
    Step(parameters, gradients);
}

void Optimizer::ParameterStepped(const std::string& name, Tensor& parameter) {
    if (!on_stepped_) return;
    unwaited_bytes_ += parameter.NumBytes();
    (*on_stepped_)(name, parameter);
    // Work that has not run yet keeps the old values it reads
    if (unwaited_bytes_ >= kStepInTurnBytes) {
        af::sync();
        unwaited_bytes_ = 0;
    }
}

// ============================================================================
// Factory
// ============================================================================

std::unique_ptr<Optimizer> CreateOptimizer(OptimizerType type, double learning_rate) {
    switch (type) {
        case OptimizerType::SGD:
            return std::make_unique<SGDOptimizer>(learning_rate);
        case OptimizerType::Adam:
            return std::make_unique<AdamOptimizer>(learning_rate);
        case OptimizerType::AdamW:
            return std::make_unique<AdamWOptimizer>(learning_rate);
        case OptimizerType::RMSprop:
            return std::make_unique<RMSpropOptimizer>(learning_rate);
        case OptimizerType::AdaGrad:
            return std::make_unique<AdaGradOptimizer>(learning_rate);
        case OptimizerType::NAdam:
            return std::make_unique<NAdamOptimizer>(learning_rate);
        case OptimizerType::Adadelta: {
            optimizer_detail::ValidateNonNegative(learning_rate, "Adadelta", "learning rate");
            auto optimizer = std::make_unique<AdadeltaOptimizer>();
            optimizer->SetLearningRate(learning_rate);
            return optimizer;
        }
        case OptimizerType::LAMB:
            return std::make_unique<LAMBOptimizer>(learning_rate);
        case OptimizerType::Lion:
        case OptimizerType::Adamax:
        case OptimizerType::RAdam:
        case OptimizerType::Adafactor:
        case OptimizerType::Muon:
        case OptimizerType::ASGD:
        case OptimizerType::Rprop:
        case OptimizerType::LARS:
            return std::make_unique<DenseOptimizer>(type, learning_rate);
        default:
            return nullptr;
    }
}

} // namespace cyxwiz
