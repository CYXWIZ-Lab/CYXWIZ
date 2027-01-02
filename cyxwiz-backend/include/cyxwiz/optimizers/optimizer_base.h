// SPDX-License-Identifier: Apache-2.0
// Part of the CyxWiz plugin SDK (see cmake/sdk/NOTICE).
#pragma once

#include "cyxwiz/api_export.h"
#include "cyxwiz/tensor.h"

#include <functional>
#include <map>
#include <memory>
#include <string>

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

    /**
     * A parameter of this many bytes or more has its state in the host's memory
     * after SetStateInHostMemory(true); what the smaller ones have adds up to
     * little and stays on the device.
     */
    static constexpr size_t kHostStateBytes = size_t{1} << 20;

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

    /** Receives one tensor of the state and its name in ExportState. False stops. */
    using StateTensorVisitor = std::function<bool(const std::string& name, const Tensor& tensor)>;

    /**
     * ExportState for a caller that takes one tensor at a time: `state` gets
     * everything but the tensors, and `visit` sees each of them, in the order
     * of their names, where the optimizer holds it. One kept in the host's memory
     * has another order there, so `visit` gets a copy of it, or without with_values
     * its type and shape alone (the values are null). False with an empty error
     * when `visit` stopped it.
     */
    virtual bool VisitState(OptimizerState& state, const StateTensorVisitor& visit, std::string& error,
                            bool with_values = true) const;

    /**
     * ImportState that takes the tensors out of `state` where the optimizer
     * can, so that state in the host's memory is not there twice.
     */
    virtual bool TakeState(OptimizerState&& state, std::string& error) { return ImportState(state, error); }

    /**
     * Keeps the state of every parameter of kHostStateBytes or more in the
     * host's memory between steps (true), or on the compute device again
     * (false); the state there is moves at once, and an imported one goes where
     * it belongs. Such a parameter's state comes to the device for its own
     * update and goes back before the next parameter is stepped: the same
     * values, for the time of moving it there and back. Beside the gradients
     * and the old and new weights a step then holds four tensors of its
     * parameter's size on the device, or three where it steps one tensor at a
     * time (kStepInTurnBytes). If the device fails on the state's way back, start
     * again from a checkpoint. False, with the reason in `why`, when this
     * optimizer cannot (Adam, AdamW and NAdam can) or the device fails.
     */
    virtual bool SetStateInHostMemory(bool in_host, std::string& why);
    bool StateInHostMemory() const { return state_in_host_; }

    void SetLearningRate(double lr) { learning_rate_ = lr; }
    double GetLearningRate() const { return learning_rate_; }
    int GetStepCount() const { return step_count_; }

protected:
    /** Step calls this for each parameter once it has its new value. */
    void ParameterStepped(const std::string& name, Tensor& parameter);

    double learning_rate_;
    int step_count_;
    bool state_in_host_ = false;

private:
    const ParameterObserver* on_stepped_ = nullptr;  // during StepEach
    size_t unwaited_bytes_ = 0;
};

CYXWIZ_API std::unique_ptr<Optimizer> CreateOptimizer(
    OptimizerType type,
    double learning_rate = 0.001
);

} // namespace cyxwiz
