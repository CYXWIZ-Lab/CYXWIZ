// SPDX-License-Identifier: Apache-2.0
// Part of the CyxWiz plugin SDK (see cmake/sdk/NOTICE).
#pragma once

#include "cyxwiz/api_export.h"
#include "cyxwiz/tensor.h"

#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>

namespace cyxwiz {

enum class OptimizerType {
    SGD = 0,
    Adam = 1,
    AdamW = 2,
    RMSprop = 3,
    AdaGrad = 4,
    NAdam = 5,
    Adadelta = 6,
    LAMB = 7,
    Lion = 8,
    Adamax = 9,
    RAdam = 10,
    Adafactor = 11,
    Muon = 12,
    ASGD = 13,
    Rprop = 14,
    LARS = 15
};

/**
 * Typed, backend-owned optimizer state envelope.
 *
 * Checkpoint code serializes this envelope without reaching into concrete
 * optimizer internals. Concrete optimizers remain responsible for validating
 * their identity, hyperparameters, and tensor invariants transactionally.
 */
struct OptimizerState {
    int schema_version = 1;
    std::string optimizer_type;
    double learning_rate = 0.0;
    int step_count = 0;
    std::map<std::string, double> hyperparameters;
    std::map<std::string, Tensor> tensors;
};

class CYXWIZ_API Optimizer {
public:
    virtual ~Optimizer() = default;

    virtual void Step(std::map<std::string, Tensor>& parameters,
                      const std::map<std::string, Tensor>& gradients) = 0;

    /**
     * Receives each parameter as soon as it has its new value, before the
     * next one is stepped.
     */
    using ParameterObserver = std::function<void(const std::string& name, Tensor& parameter)>;

    /**
     * Step, giving each stepped parameter to on_stepped. A caller that stores
     * the new value there and lets go of the old one never holds two copies
     * of every parameter: the device is waited for, so that old values are
     * freed, after every kStepInTurnBytes of them. The values are Step's. An
     * optimizer that does not report its parameters calls on_stepped for none.
     */
    void StepEach(std::map<std::string, Tensor>& parameters,
                  const std::map<std::string, Tensor>& gradients,
                  const ParameterObserver& on_stepped);

    /**
     * A parameter of this many bytes or more is stepped one tensor at a time where
     * an optimizer can (Adam, AdamW). If the device fails during such a step, that
     * parameter's moments may be ahead of its value: start again from a checkpoint.
     */
    static constexpr size_t kStepInTurnBytes = size_t{64} << 20;

    virtual void ZeroGrad() = 0;

    /** Export complete state required for the next optimizer step. */
    virtual bool ExportState(OptimizerState& state, std::string& error) const {
        state = OptimizerState{};
        error = "This optimizer does not implement exact state export.";
        return false;
    }

    /** Import state transactionally; failure must not mutate the optimizer. */
    virtual bool ImportState(const OptimizerState& state, std::string& error) {
        (void)state;
        error = "This optimizer does not implement exact state import.";
        return false;
    }

    /** Tensors of a parameter's shape kept per parameter (Adam: m and v), for memory estimates. */
    virtual size_t StateTensorsPerParameter() const { return 0; }

    /**
     * The parameters that take no weight decay, by name: typically biases,
     * normalization scales and embedding tables. An optimizer without weight
     * decay ignores them.
     */
    void SetNoDecayParameters(std::set<std::string> names) { no_decay_parameters_ = std::move(names); }
    /** These too, beside the ones already set (a model's own: SequentialModel::GetNoDecayParameterNames). */
    void AddNoDecayParameters(const std::set<std::string>& names) {
        no_decay_parameters_.insert(names.begin(), names.end());
    }
    const std::set<std::string>& GetNoDecayParameters() const { return no_decay_parameters_; }

    void SetLearningRate(double lr) { learning_rate_ = lr; }
    double GetLearningRate() const { return learning_rate_; }
    int GetStepCount() const { return step_count_; }

protected:
    /** Step calls this for each parameter once it has its new value. */
    void ParameterStepped(const std::string& name, Tensor& parameter);

    double learning_rate_;
    int step_count_;
    std::set<std::string> no_decay_parameters_;

private:
    const ParameterObserver* on_stepped_ = nullptr;  // during StepEach
    size_t unwaited_bytes_ = 0;
};

CYXWIZ_API std::unique_ptr<Optimizer> CreateOptimizer(
    OptimizerType type,
    double learning_rate = 0.001
);

} // namespace cyxwiz
