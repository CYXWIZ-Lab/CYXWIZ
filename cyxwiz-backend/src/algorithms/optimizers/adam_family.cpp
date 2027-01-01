#include "cyxwiz/optimizers/adam.h"
#include "cyxwiz/neural_provider.h"
#include "cyxwiz/neural_provider_dispatch.h"
#include "cyxwiz/tensor.h"
#include "../../core/tensor_math_utils.h"
#include "../arrayfire_backend_utils.h"
#include "../arrayfire_eval.h"
#include "../arrayfire_host_materialization.h"
#include "../arrayfire_host_values.h"
#include "optimizer_utils.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <typeinfo>
#include <utility>
#include <vector>

#include <arrayfire.h>

namespace cyxwiz {

namespace {

using detail::AdamMoment;
using Moments = std::map<std::string, AdamMoment>;

constexpr float kNAdamMomentumDecay = 0.004f;
constexpr const char* kDecayOverflow = "AdamW learning rate times weight decay exceeds Float32 range";

// Both inputs have already passed individual Float32 validation. Multiply
// the rounded operands in double so the check itself cannot overflow.
bool DecayOverflows(double rate, double decay) {
    return static_cast<double>(static_cast<float>(rate)) * static_cast<float>(decay) >
           (std::numeric_limits<float>::max)();
}

void ValidateAdamFamilyHyperparameters(
    double learning_rate,
    double beta1,
    double beta2,
    double epsilon,
    const char* optimizer_name) {
    optimizer_detail::ValidateNonNegative(
        learning_rate, optimizer_name, "learning rate");
    optimizer_detail::ValidateBeta(beta1, optimizer_name, "beta1");
    optimizer_detail::ValidateBeta(beta2, optimizer_name, "beta2");
    if (!optimizer_detail::ValidNonNegative(epsilon) || epsilon == 0.0) {
        throw std::invalid_argument(
            std::string(optimizer_name) + " requires finite positive epsilon");
    }
}

std::vector<size_t> Reversed(const std::vector<size_t>& shape) { return {shape.rbegin(), shape.rend()}; }

void ValidateRuntimeMoment(
    const AdamMoment& moment,
    const Tensor& parameter,
    const char* optimizer_name,
    const std::string& parameter_name) {
    if (moment.values.GetDataType() != DataType::Float32 ||
        moment.values.Shape() != (moment.in_host ? Reversed(parameter.Shape()) : parameter.Shape())) {
        throw std::invalid_argument(
            std::string(optimizer_name) + " state does not match parameter '" +
            parameter_name + "'.");
    }
}

// Tensor::Zeros validates the shape and materializes a flat device array.
// Zero is invariant under every layout permutation. Give the flat storage
// its semantic dimensions directly (moddims reshapes it without copying),
// avoiding a first-step transpose or reorder for each new moment. Never
// reinterpret nonzero state, including moments restored from a checkpoint.
Tensor ZeroMoment(const std::vector<size_t>& shape) {
    Tensor zero = Tensor::Zeros(shape, DataType::Float32);
    if (shape.size() < 2 || shape.size() > 4 || zero.NumElements() == 0) return zero;
    try {
        const auto dimensions = tensor_math_utils::ArrayFireDims(shape);
        return Tensor::FromSemanticArray(af::moddims(zero.GetRowMajorFlatArray(), dimensions), shape);
    } catch (const af::exception& e) {
        optimizer_detail::ThrowOptimizerDeviceError("Adam moment initialization", e);
    }
}

// Moments kept in the host's memory (Optimizer::SetStateInHostMemory) are on
// the device for their own parameter's update only.

// ArrayFire keeps freed memory for the next array of the same size. Parameters
// of many sizes would leave on the device what their state was taken off it
// for, so it goes back to the driver before each of another size than the last
// (same_size: what is kept serves this one) and after all of them. Waits for the
// queue, which holds the arrays that work not run yet reads.
void FreeKeptDeviceMemory(const char* operation_name, bool same_size = false) {
    try {
        af::sync();
        if (same_size) return;
        size_t allocated = 0, buffers = 0, in_use = 0, buffers_in_use = 0;
        af::deviceMemInfo(&allocated, &buffers, &in_use, &buffers_in_use);
        if (allocated - in_use >= Optimizer::kStepInTurnBytes) af::deviceGC();
    } catch (const af::exception& e) {
        optimizer_detail::ThrowOptimizerDeviceError(operation_name, e);
    }
}

// The zeros a parameter's moments start from, where they will be kept.
AdamMoment NewMoment(const std::vector<size_t>& shape, bool in_host) {
    if (in_host) return {Tensor(Reversed(shape), DataType::Float32), true};
    return {ZeroMoment(shape), false};
}

// A moment's values as an update takes them.
af::array OnDevice(const AdamMoment& moment, const std::vector<size_t>& shape) {
    if (!moment.in_host) return moment.values.GetSemanticArray();
    return af::array(tensor_math_utils::ArrayFireDims(shape), moment.values.ReadData<float>());
}

// Its new values in the old ones' place. The host's memory is written again:
// new memory would cost the system more time than the values take to arrive.
void StoreMoment(AdamMoment& moment, const af::array& value, const std::vector<size_t>& shape, const char* operation_name) {
    if (!moment.in_host) {
        moment.values.SetFromSemanticArray(value, shape);
        return;
    }
    MaterializeArrayFireToHost(value, moment.values.MutableData<float>(), ArrayFireHostSyncCategory::OptimizerStateInHostMemory,
                               operation_name, "arrayfire_column_major");
}

// A tensor of up to four axes with the axes in reverse order, made in the
// host's memory: from a parameter's order to the one the device holds it in,
// and back.
Tensor WithAxesReversed(const Tensor& tensor) {
    const std::vector<size_t>& shape = tensor.Shape();
    Tensor reversed(Reversed(shape), DataType::Float32);
    const size_t rank = shape.size(), last = shape.back();
    const size_t first = rank > 1 ? shape[0] : 1, second = rank > 2 ? shape[1] : 1, third = rank > 3 ? shape[2] : 1;
    // From one value of the first axis, and of the last, to its next
    const size_t step_from = second * third * last, step_to = third * second * first;
    // In tiles: a whole row at a time would miss the processor's cache at every
    // value it reads
    constexpr size_t kTile = 32;
    for (size_t j = 0; j < second; ++j) {
        for (size_t k = 0; k < third; ++k) {
            const float* const from = tensor.ReadData<float>() + (j * third + k) * last;
            float* const to = reversed.MutableData<float>() + (k * second + j) * first;
            for (size_t column = 0; column < last; column += kTile)
                for (size_t row = 0; row < first; row += kTile)
                    for (size_t l = column; l < (std::min)(column + kTile, last); ++l)
                        for (size_t i = row; i < (std::min)(row + kTile, first); ++i)
                            to[l * step_to + i] = from[i * step_from + l];
        }
    }
    return reversed;
}

void MoveToHost(AdamMoment& moment) {
    if (moment.in_host) return;
    if (moment.values.HasCurrentHostData()) {
        moment = {WithAxesReversed(moment.values), true};
        return;
    }
    const std::vector<size_t> shape = moment.values.Shape();
    AdamMoment kept{Tensor(Reversed(shape), DataType::Float32), true};
    StoreMoment(kept, moment.values.GetSemanticArray(), shape, "PlaceMoments");
    moment = std::move(kept);
}

void MoveToDevice(AdamMoment& moment) {
    if (!moment.in_host) {
        moment.values.MoveToDevice();
        return;
    }
    const std::vector<size_t> shape = Reversed(moment.values.Shape());
    moment = {Tensor::FromSemanticArray(OnDevice(moment, shape), shape), false};
}

// The moments that are large enough (kHostStateBytes) to the host's memory or
// to the device. False with the reason when the device fails; each moment is
// then whole on one side or the other, and says which.
bool PlaceMoments(Moments& first, Moments& second, bool in_host, std::string& error) {
    try {
        for (auto* moments : {&first, &second}) {
            for (auto& [name, moment] : *moments) {
                // One of more than four axes stays: no step takes it
                if (moment.values.NumBytes() < Optimizer::kHostStateBytes || moment.values.NumDimensions() > 4) continue;
                if (in_host) MoveToHost(moment);
                else MoveToDevice(moment);
            }
        }
        return true;
    } catch (const af::exception& e) {
        error = DeviceError("Moving the optimizer's state", e);
        return false;
    }
}

bool VisitMoments(
    const char* prefix,
    const Moments& moments,
    const Optimizer::StateTensorVisitor& visit,
    bool with_values) {
    for (const auto& [name, moment] : moments) {
        bool goes_on = false;
        if (!moment.in_host) goes_on = visit(prefix + name, moment.values);
        else if (with_values) goes_on = visit(prefix + name, WithAxesReversed(moment.values));
        else goes_on = visit(prefix + name, Tensor(Reversed(moment.values.Shape()), nullptr, DataType::Float32));
        if (!goes_on) return false;
    }
    return true;
}

// ExportState of an optimizer that visits its state: a copy of each tensor.
bool ExportVisited(const Optimizer& optimizer, OptimizerState& state, std::string& error) {
    OptimizerState exported;
    std::map<std::string, Tensor> tensors;
    const auto copy = [&tensors](const std::string& name, const Tensor& tensor) {
        tensors.emplace(name, tensor);
        return true;
    };
    if (!optimizer.VisitState(exported, copy, error)) return false;
    exported.tensors = std::move(tensors);
    state = std::move(exported);
    return true;
}

Tensor MakeStepTensor(int step) {
    const int32_t value = static_cast<int32_t>(step);
    return Tensor({1}, &value, DataType::Int32);
}

Tensor MakeScalarTensor(float value) {
    return Tensor({1}, &value, DataType::Float32);
}

bool ReadStepTensor(
    const Tensor& tensor,
    const std::string& key,
    int global_step,
    int& step,
    std::string& error) {
    if (tensor.GetDataType() != DataType::Int32 ||
        tensor.NumElements() != 1) {
        error = "Optimizer state tensor '" + key +
                "' must be one Int32 scalar.";
        return false;
    }
    const int32_t value = tensor.ReadData<int32_t>()[0];
    if (value < 0 || value > global_step) {
        error = "Optimizer state tensor '" + key +
                "' contains an invalid parameter step.";
        return false;
    }
    step = static_cast<int>(value);
    return true;
}

bool ReadMuProductTensor(
    const Tensor& tensor,
    const std::string& key,
    float& mu_product,
    std::string& error) {
    if (tensor.GetDataType() != DataType::Float32 ||
        tensor.NumElements() != 1) {
        error = "Optimizer state tensor '" + key +
                "' must be one Float32 scalar.";
        return false;
    }
    const float value = tensor.ReadData<float>()[0];
    if (!std::isfinite(value) || value < 0.0f || value > 1.0f) {
        error = "Optimizer state tensor '" + key +
                "' contains an invalid momentum product.";
        return false;
    }
    mu_product = value;
    return true;
}

bool ValidateStateHeader(
    const OptimizerState& state,
    const char* optimizer_type,
    const std::map<std::string, double>& expected_hyperparameters,
    std::string& error) {
    if (state.schema_version != 1) {
        error = std::string(optimizer_type) +
                " optimizer state schema version is unsupported.";
        return false;
    }
    if (state.optimizer_type != optimizer_type) {
        error = "Optimizer state type '" + state.optimizer_type +
                "' is incompatible with " + optimizer_type + ".";
        return false;
    }
    if (!optimizer_detail::ValidateStateRate(state.learning_rate, optimizer_type, error)) return false;
    if (state.step_count < 0) {
        error = std::string(optimizer_type) +
                " optimizer state has a negative step count.";
        return false;
    }
    if (state.hyperparameters != expected_hyperparameters) {
        error = std::string(optimizer_type) +
                " optimizer state configuration does not match the active optimizer.";
        return false;
    }
    return true;
}

} // namespace

// ============================================================================
// Adam Optimizer
// ============================================================================

AdamOptimizer::AdamOptimizer(double learning_rate, double beta1, double beta2, double epsilon)
    : beta1_(beta1), beta2_(beta2), epsilon_(epsilon) {
    ValidateAdamFamilyHyperparameters(
        learning_rate, beta1_, beta2_, epsilon_, "Adam");
    learning_rate_ = learning_rate;
    step_count_ = 0;
}

void AdamOptimizer::Step(std::map<std::string, Tensor>& parameters,
                         const std::map<std::string, Tensor>& gradients) {
    StepImpl(parameters, gradients, "AdamOptimizer::Step", 0.0);
}

void AdamOptimizer::StepImpl(
    std::map<std::string, Tensor>& parameters,
    const std::map<std::string, Tensor>& gradients,
    const char* operation_name,
    double weight_decay) {
    optimizer_detail::ValidateStep(step_count_, learning_rate_, operation_name);
    if (weight_decay > 0.0 && DecayOverflows(learning_rate_, weight_decay)) {
        throw std::invalid_argument(kDecayOverflow);
    }
    for (const auto& [name, parameter] : parameters) {
        const auto gradient = gradients.find(name);
        if (gradient == gradients.end()) {
            continue;
        }
        optimizer_detail::ValidateOptimizerStepTensors(
            operation_name, name, parameter, gradient->second);
        const auto first = m_.find(name);
        const auto second = v_.find(name);
        const auto parameter_step = parameter_steps_.find(name);
        const bool has_first = first != m_.end();
        if (has_first != (second != v_.end()) ||
            has_first != (parameter_step != parameter_steps_.end())) {
            throw std::invalid_argument(
                std::string(operation_name) +
                " has incomplete state for parameter '" + name + "'.");
        }
        if (has_first) {
            ValidateRuntimeMoment(first->second, parameter, "Adam", name);
            ValidateRuntimeMoment(second->second, parameter, "Adam", name);
            if (parameter_step->second < 0 ||
                parameter_step->second == (std::numeric_limits<int>::max)()) {
                throw std::invalid_argument(
                    std::string(operation_name) +
                    " has an invalid parameter step for '" + name + "'.");
            }
        }
    }

    const float b1 = static_cast<float>(beta1_);
    const float b2 = static_cast<float>(beta2_);
    const float lr = static_cast<float>(learning_rate_);
    const float eps = static_cast<float>(epsilon_);
    const float decay_factor = 1.0f - lr * static_cast<float>(weight_decay);
    // Most parameters share a step. Missing gradients can put a parameter
    // behind its neighbours, so reuse only the matching correction.
    int corrected_step = 0;
    float bias_correction1 = 0, bias_correction2 = 0;
    size_t last_from_host = 0;  // bytes of the last parameter whose state came from the host's memory

    for (auto& param_pair : parameters) {
        const std::string& name = param_pair.first;
        Tensor& param = param_pair.second;

        auto grad_it = gradients.find(name);
        if (grad_it == gradients.end()) continue;

        const Tensor& grad = grad_it->second;

        // A large parameter one tensor at a time: each new moment replaces the
        // old one, whose memory is free before the next is worked out.
        const bool in_turn = param.NumBytes() >= kStepInTurnBytes;

        // Initialize state only after fallback policy authorizes work.
        if (m_.find(name) == m_.end()) {
            const bool in_host = state_in_host_ && param.NumBytes() >= kHostStateBytes;
            m_[name] = NewMoment(param.Shape(), in_host);
            v_[name] = NewMoment(param.Shape(), in_host);
            parameter_steps_[name] = 0;
        }

        auto& previous_step = parameter_steps_.at(name);
        const int parameter_step = previous_step + 1;
        if (parameter_step != corrected_step) {
            bias_correction1 = 1.0f - static_cast<float>(std::pow(b1, parameter_step));
            bias_correction2 = 1.0f - static_cast<float>(std::pow(b2, parameter_step));
            corrected_step = parameter_step;
        }
        AdamMoment& first = m_.at(name);
        AdamMoment& second = v_.at(name);
        const bool from_host = first.in_host || second.in_host;
        if (from_host) FreeKeptDeviceMemory(operation_name, param.NumBytes() == last_from_host);

        try {
            const std::vector<size_t> shape = param.Shape();
            af::array param_gpu = param.GetSemanticArray();
            af::array grad_gpu = grad.GetSemanticArray();

            if (decay_factor != 1.0f && !no_decay_parameters_.count(name)) {
                param_gpu = param_gpu * decay_factor;
            }

            // Update biased first moment estimate: m = b1 * m + (1 - b1) * grad
            af::array m_gpu = b1 * OnDevice(first, shape) + (1.0f - b1) * grad_gpu;
            if (in_turn) {
                m_gpu.eval();
                af::sync();  // as below: queued work holds the tensors it reads
                StoreMoment(first, m_gpu, shape, operation_name);
            }

            // Update biased second moment estimate: v = b2 * v + (1 - b2) * grad^2
            af::array v_gpu = b2 * OnDevice(second, shape) + (1.0f - b2) * grad_gpu * grad_gpu;
            if (in_turn) {
                v_gpu.eval();
                af::sync();
                StoreMoment(second, v_gpu, shape, operation_name);
            }

            // Compute bias-corrected estimates
            const af::array m_hat = m_gpu / bias_correction1;
            const af::array v_hat = v_gpu / bias_correction2;

            // Update parameters: param = param - lr * m_hat / (sqrt(v_hat) + eps)
            param_gpu = param_gpu - lr * m_hat / (af::sqrt(v_hat) + eps);
            if (in_turn) {
                param_gpu.eval();
                af::sync();
            } else {
                // One kernel writes all three: a small network's step is bound by
                // launches, not arithmetic
                EvalArrays(m_gpu, v_gpu, param_gpu);
                StoreMoment(first, m_gpu, shape, operation_name);
                StoreMoment(second, v_gpu, shape, operation_name);
            }
            param.SetFromSemanticArray(param_gpu, shape);
            previous_step = parameter_step;
        } catch (const af::exception& e) {
            optimizer_detail::ThrowOptimizerDeviceError(operation_name, e);
        }
        ParameterStepped(name, param);
        if (from_host) last_from_host = param.NumBytes();
    }
    if (last_from_host > 0) FreeKeptDeviceMemory(operation_name);
    ++step_count_;
}

bool AdamOptimizer::StepTogether(const std::vector<Group>& groups, float max_grad_norm, std::string& why,
                                 Tensor* global_norm) {
    why.clear();
    if (!std::isfinite(max_grad_norm)) {
        why = "Adam gradient clip limit must be finite";
        return false;
    }
    if (groups.empty() || !groups.front().optimizer) {
        why = groups.empty() ? "no optimizers" : "an empty group";
        return false;
    }
    const AdamOptimizer& first = *groups.front().optimizer;
    struct Item {
        AdamOptimizer* optimizer;
        std::string name;
        Tensor* parameter;
        const Tensor* gradient;
    };
    std::vector<Item> items;
    int step = -1;
    for (const auto& group : groups) {
        AdamOptimizer* o = group.optimizer;
        if (!o || !group.parameters || !group.gradients) {
            why = "an empty group";
            return false;
        }
        if (typeid(*o) != typeid(AdamOptimizer)) {
            why = "only plain Adam steps together";
            return false;
        }
        if (o->state_in_host_) {
            why = "the optimizer's state is kept in the host's memory";
            return false;
        }
        if (o->learning_rate_ != first.learning_rate_ || o->beta1_ != first.beta1_ || o->beta2_ != first.beta2_ ||
            o->epsilon_ != first.epsilon_) {
            why = "the optimizers' hyperparameters differ";
            return false;
        }
        if (!optimizer_detail::ValidNonNegative(o->learning_rate_)) {
            why = "invalid Float32 learning rate";
            return false;
        }
        if (o->step_count_ == (std::numeric_limits<int>::max)()) {
            why = "update count overflow";
            return false;
        }
        size_t matched = 0;
        for (auto& [name, parameter] : *group.parameters) {
            const auto g = group.gradients->find(name);
            if (max_grad_norm > 0.f && global_norm &&
                (global_norm == &parameter || (g != group.gradients->end() && global_norm == &g->second))) {
                why = "Adam global norm output cannot alias a parameter or gradient";
                return false;
            }
            if (g == group.gradients->end()) continue;
            ++matched;
            // Multiple groups may share an optimizer only for disjoint keys.
            // Otherwise a second update overwrites the first one's moments.
            if (groups.size() > 1 && std::any_of(items.begin(), items.end(), [&](const Item& item) {
                    return item.parameter == &parameter || (item.optimizer == o && item.name == name);
                })) {
                why = "duplicate Adam parameter or optimizer state for '" + name + "'";
                return false;
            }
            if (items.size() == NeuralOpRequest::kMaxAdamTensors) {
                why = "more than " + std::to_string(NeuralOpRequest::kMaxAdamTensors) + " tensors";
                return false;
            }
            if (parameter.GetDataType() != DataType::Float32 || g->second.GetDataType() != DataType::Float32 ||
                parameter.NumElements() == 0) {
                why = "parameter '" + name + "' and its gradient do not match as Float32 tensors";
                return false;
            }
            // The shapes, not only the counts: the kernel pairs elements by
            // position, so a gradient of the same count in another layout
            // ([in, out] against [out, in]) would step every weight with
            // another weight's gradient. Step refuses it; so does this.
            if (parameter.Shape() != g->second.Shape()) {
                why = "parameter '" + name + "' and its gradient differ in shape";
                return false;
            }
            const auto s = o->parameter_steps_.find(name);
            const bool has_m = o->m_.count(name) > 0;
            if (has_m != (o->v_.count(name) > 0) || has_m != (s != o->parameter_steps_.end())) {
                why = "parameter '" + name + "' has incomplete Adam state";
                return false;
            }
            // A move to the host's memory that failed midway leaves some there
            if (has_m && (o->m_.at(name).in_host || o->v_.at(name).in_host)) {
                why = "a part of the optimizer's state is in the host's memory";
                return false;
            }
            if (has_m && (o->m_.at(name).values.Shape() != parameter.Shape() || o->v_.at(name).values.Shape() != parameter.Shape() ||
                          o->m_.at(name).values.GetDataType() != DataType::Float32 ||
                          o->v_.at(name).values.GetDataType() != DataType::Float32)) {
                why = "parameter '" + name + "' and its Adam moments differ in shape";
                return false;
            }
            const int at = s == o->parameter_steps_.end() ? 0 : s->second;
            if (at < 0 || at == (std::numeric_limits<int>::max)()) {
                why = "invalid parameter step";
                return false;
            }
            if (step >= 0 && at != step) {
                why = "parameters at different steps";
                return false;
            }
            step = at;
            items.push_back({o, name, &parameter, &g->second});
        }
        // A provider only sees paired gradients. Dropping an unpaired one
        // would change the global norm and therefore every update.
        if (max_grad_norm > 0.f && matched != group.gradients->size()) {
            why = "gradient without a matching Adam parameter";
            return false;
        }
    }
    if (items.empty()) {
        why = "no gradients";
        return false;
    }
    NeuralOpRequest r;
    r.op = NeuralOp::AdamStep;
    r.target = CaptureCurrentNeuralDeviceTarget();
    r.device_resident = true;
    r.dtype = DataType::Float32;
    r.adam_tensors = items.size();
    r.adam_learning_rate = static_cast<float>(first.learning_rate_);
    r.adam_beta1 = static_cast<float>(first.beta1_);
    r.adam_beta2 = static_cast<float>(first.beta2_);
    r.adam_epsilon = static_cast<float>(first.epsilon_);
    // As Step computes them: the float betas to the step's power
    r.adam_bias_correction1 = 1.0f - static_cast<float>(std::pow(r.adam_beta1, step + 1));
    r.adam_bias_correction2 = 1.0f - static_cast<float>(std::pow(r.adam_beta2, step + 1));
    r.adam_max_norm = max_grad_norm > 0.0f ? max_grad_norm : 0.0f;
    // Moments start at zero, as Step starts them
    std::vector<Tensor> zeros;
    std::vector<const Tensor*> inputs;
    std::vector<std::vector<size_t>> shapes;
    inputs.reserve(items.size() * 4);
    shapes.reserve(items.size() * 3 + 1);
    for (size_t i = 0; i < items.size(); ++i) {
        const Item& it = items[i];
        const auto m = it.optimizer->m_.find(it.name);
        const Tensor* mt = nullptr;
        const Tensor* vt = nullptr;
        if (m != it.optimizer->m_.end()) {
            mt = &m->second.values;
            vt = &it.optimizer->v_.at(it.name).values;
        } else {
            // Allocate only for new parameters. Keep all input pointers
            // stable until dispatch, including when only some states are new.
            if (zeros.empty()) zeros.reserve(items.size() * 2);
            zeros.push_back(ZeroMoment(it.parameter->Shape()));
            mt = &zeros.back();
            zeros.push_back(ZeroMoment(it.parameter->Shape()));
            vt = &zeros.back();
        }
        inputs.insert(inputs.end(), {it.parameter, it.gradient, mt, vt});
        for (int k = 0; k < 3; ++k) shapes.push_back(it.parameter->Shape());
    }
    // The norm the clip took, as one more output (the provider contract's last)
    const bool norm_wanted = global_norm != nullptr && r.adam_max_norm > 0.0f;
    if (norm_wanted) shapes.push_back({1});
    // Through the provider dispatch (TOFIX233 B): the run's observer sees the
    // step, and under the Fail policy (a Strict run) a failure throws
    // NeuralProviderRouteError instead of stepping each optimizer
    std::vector<Tensor> outputs;
    NeuralOpStatus status;
    std::string provider_id;
    if (!DispatchNeuralProviderOp(r, "Adam", [&](INeuralNetworkProvider& provider) {
            provider_id = provider.ProviderId();
            status = ExecuteNeuralOpOnDevice(provider, r, inputs, shapes, outputs);
            return status;
        })) {
        if (!provider_id.empty()) {
            why = provider_id + " adam_step failed: " + status.detail;
        } else {
            // An absent provider and one that declines the step are told apart
            const auto serving = NeuralProviderRegistry::Instance().ListServing(r.target);
            if (serving.empty()) {
                const NeuralProviderAbsence absence = WhyNoNeuralProviderServes(r.target, r.op);
                why = absence.fixable ? absence.Sentence() : absence.name;
            } else {
                why = std::string(serving.front()->ProviderId()) + " declined the step: " +
                      serving.front()->QueryCapability(r).detail;
            }
        }
        return false;
    }
    for (size_t i = 0; i < items.size(); ++i) {
        const Item& it = items[i];
        *it.parameter = std::move(outputs[3 * i]);
        it.optimizer->m_[it.name].values = std::move(outputs[3 * i + 1]);
        it.optimizer->v_[it.name].values = std::move(outputs[3 * i + 2]);
        it.optimizer->parameter_steps_[it.name] = step + 1;
    }
    if (norm_wanted) *global_norm = std::move(outputs[3 * items.size()]);
    // Once per optimizer, as one Step each would count it
    std::vector<AdamOptimizer*> counted;
    for (const auto& group : groups)
        if (std::find(counted.begin(), counted.end(), group.optimizer) == counted.end()) {
            counted.push_back(group.optimizer);
            ++group.optimizer->step_count_;
        }
    return true;
}

void AdamOptimizer::ZeroGrad() {
    // Gradients are caller-owned; moment and parameter-step state persists.
}

std::map<std::string, double> AdamOptimizer::AdamHyperparameters() const {
    return {
        {"beta1", beta1_},
        {"beta2", beta2_},
        {"epsilon", epsilon_},
    };
}

bool AdamOptimizer::SetStateInHostMemory(bool in_host, std::string& why) {
    if (!PlaceMoments(m_, v_, in_host, why)) return false;
    state_in_host_ = in_host;
    return true;
}

bool AdamOptimizer::ExportState(OptimizerState& state, std::string& error) const {
    return ExportVisited(*this, state, error);
}

bool AdamOptimizer::VisitState(OptimizerState& state, const StateTensorVisitor& visit, std::string& error,
                               bool with_values) const {
    if (!optimizer_detail::ValidateStateRate(learning_rate_, "Adam", error)) return false;
    error.clear();
    state = OptimizerState{};
    state.optimizer_type = "Adam";
    state.learning_rate = learning_rate_;
    state.step_count = step_count_;
    state.hyperparameters = AdamHyperparameters();

    if (!VisitMoments("first_moment/", m_, visit, with_values)) return false;
    for (const auto& [name, step] : parameter_steps_) {
        if (!visit("parameter_step/" + name, MakeStepTensor(step))) return false;
    }
    return VisitMoments("second_moment/", v_, visit, with_values);
}

bool AdamOptimizer::ImportState(const OptimizerState& state, std::string& error) {
    return TakeState(OptimizerState(state), error);
}

bool AdamOptimizer::TakeState(OptimizerState&& state, std::string& error) {
    constexpr const char* kFirstPrefix = "first_moment/";
    constexpr const char* kSecondPrefix = "second_moment/";
    constexpr const char* kStepPrefix = "parameter_step/";

    if (!ValidateStateHeader(
            state,
            "Adam",
            AdamHyperparameters(),
            error)) {
        return false;
    }

    Moments imported_m;
    Moments imported_v;
    std::map<std::string, int> imported_steps;
    const ScopedArrayFireHostSyncAttribution checkpoint_attribution(
        ArrayFireHostSyncCategory::CheckpointOutput,
        "AdamOptimizer::ImportState");
    for (auto& [key, tensor] : state.tensors) {
        std::string parameter_name;
        Moments* destination = nullptr;
        if (key.rfind(kFirstPrefix, 0) == 0) {
            parameter_name = key.substr(std::char_traits<char>::length(kFirstPrefix));
            destination = &imported_m;
        } else if (key.rfind(kSecondPrefix, 0) == 0) {
            parameter_name = key.substr(std::char_traits<char>::length(kSecondPrefix));
            destination = &imported_v;
        } else if (key.rfind(kStepPrefix, 0) == 0) {
            parameter_name = key.substr(std::char_traits<char>::length(kStepPrefix));
            if (parameter_name.empty()) {
                error = "Adam optimizer state contains an empty parameter name.";
                return false;
            }
            int parameter_step = 0;
            if (!ReadStepTensor(
                    tensor, key, state.step_count, parameter_step, error)) {
                return false;
            }
            if (!imported_steps.emplace(parameter_name, parameter_step).second) {
                error = "Adam optimizer state contains duplicate parameter step '" +
                        parameter_name + "'.";
                return false;
            }
            continue;
        } else {
            error = "Adam optimizer state contains unknown tensor '" + key + "'.";
            return false;
        }
        if (parameter_name.empty()) {
            error = "Adam optimizer state contains an empty parameter name.";
            return false;
        }
        if (tensor.GetDataType() != DataType::Float32) {
            error = "Adam optimizer state tensor '" + key +
                    "' must use Float32.";
            return false;
        }
        if (!destination->emplace(parameter_name, AdamMoment{std::move(tensor)}).second) {
            error = "Adam optimizer state contains duplicate parameter '" +
                    parameter_name + "'.";
            return false;
        }
    }

    if (imported_m.size() != imported_v.size()) {
        error = "Adam optimizer state has incomplete moment tensor pairs.";
        return false;
    }
    for (const auto& [name, first_moment] : imported_m) {
        const auto second = imported_v.find(name);
        if (second == imported_v.end()) {
            error = "Adam optimizer state is missing the second moment for '" +
                    name + "'.";
            return false;
        }
        if (first_moment.values.Shape() != second->second.values.Shape()) {
            error = "Adam optimizer moment shape mismatch for '" + name + "'.";
            return false;
        }
    }
    if (imported_steps.empty()) {
        // Schema-v1 checkpoints written before per-parameter counters used the
        // global update count for every moment pair.
        for (const auto& [name, moment] : imported_m) {
            (void)moment;
            imported_steps.emplace(name, state.step_count);
        }
    } else if (imported_steps.size() != imported_m.size()) {
        error = "Adam optimizer state has incomplete parameter-step state.";
        return false;
    }
    for (const auto& [name, step] : imported_steps) {
        (void)step;
        if (imported_m.find(name) == imported_m.end()) {
            error = "Adam optimizer state has a parameter step without moments for '" +
                    name + "'.";
            return false;
        }
    }

    if (state_in_host_ && !PlaceMoments(imported_m, imported_v, true, error)) return false;

    // Commit only after every field and tensor pair has been validated.
    learning_rate_ = state.learning_rate;
    step_count_ = state.step_count;
    m_ = std::move(imported_m);
    v_ = std::move(imported_v);
    parameter_steps_ = std::move(imported_steps);
    error.clear();
    return true;
}

// ============================================================================
// AdamW Optimizer
// ============================================================================

AdamWOptimizer::AdamWOptimizer(double learning_rate, double beta1, double beta2,
                               double epsilon, double weight_decay)
    : AdamOptimizer(learning_rate, beta1, beta2, epsilon), weight_decay_(weight_decay) {
    optimizer_detail::ValidateNonNegative(weight_decay_, "AdamW", "weight decay");
    if (DecayOverflows(learning_rate_, weight_decay_)) throw std::invalid_argument(kDecayOverflow);
}

void AdamWOptimizer::Step(std::map<std::string, Tensor>& parameters,
                          const std::map<std::string, Tensor>& gradients) {
    StepImpl(parameters, gradients, "AdamWOptimizer::Step", weight_decay_);
}

bool AdamWOptimizer::VisitState(OptimizerState& state, const StateTensorVisitor& visit, std::string& error,
                                bool with_values) const {
    if (!optimizer_detail::ValidateStateRate(learning_rate_, "AdamW", error)) return false;
    if (DecayOverflows(learning_rate_, weight_decay_)) {
        error = kDecayOverflow;
        return false;
    }
    if (!AdamOptimizer::VisitState(state, visit, error, with_values)) {
        return false;
    }
    state.optimizer_type = "AdamW";
    state.hyperparameters.emplace("weight_decay", weight_decay_);
    return true;
}

bool AdamWOptimizer::TakeState(OptimizerState&& state, std::string& error) {
    auto expected_hyperparameters = AdamHyperparameters();
    expected_hyperparameters.emplace("weight_decay", weight_decay_);
    if (!ValidateStateHeader(
            state, "AdamW", expected_hyperparameters, error)) {
        return false;
    }

    if (DecayOverflows(state.learning_rate, weight_decay_)) {
        error = kDecayOverflow;
        return false;
    }
    state.optimizer_type = "Adam";
    state.hyperparameters.erase("weight_decay");
    return AdamOptimizer::TakeState(std::move(state), error);
}

// ============================================================================
// NAdam Optimizer (Nesterov-accelerated Adam)
// ============================================================================

NAdamOptimizer::NAdamOptimizer(double learning_rate, double beta1, double beta2, double epsilon)
    : beta1_(beta1), beta2_(beta2), epsilon_(epsilon) {
    ValidateAdamFamilyHyperparameters(
        learning_rate, beta1_, beta2_, epsilon_, "NAdam");
    learning_rate_ = learning_rate;
    step_count_ = 0;
}

void NAdamOptimizer::Step(std::map<std::string, Tensor>& parameters,
                          const std::map<std::string, Tensor>& gradients) {
    constexpr const char* kOperation = "NAdamOptimizer::Step";
    optimizer_detail::ValidateStep(step_count_, learning_rate_, kOperation);
    for (const auto& [name, parameter] : parameters) {
        const auto gradient = gradients.find(name);
        if (gradient == gradients.end()) {
            continue;
        }
        optimizer_detail::ValidateOptimizerStepTensors(
            kOperation, name, parameter, gradient->second);
        const auto first = m_.find(name);
        const auto second = v_.find(name);
        const auto parameter_step = parameter_steps_.find(name);
        const auto mu_product = mu_products_.find(name);
        const bool has_first = first != m_.end();
        if (has_first != (second != v_.end()) ||
            has_first != (parameter_step != parameter_steps_.end()) ||
            has_first != (mu_product != mu_products_.end())) {
            throw std::invalid_argument(
                "NAdam has incomplete state for parameter '" + name + "'.");
        }
        if (has_first) {
            ValidateRuntimeMoment(first->second, parameter, "NAdam", name);
            ValidateRuntimeMoment(second->second, parameter, "NAdam", name);
            if (parameter_step->second < 0 ||
                parameter_step->second == (std::numeric_limits<int>::max)() ||
                !std::isfinite(mu_product->second) ||
                mu_product->second < 0.0f || mu_product->second > 1.0f) {
                throw std::invalid_argument(
                    "NAdam has invalid continuation state for parameter '" +
                    name + "'.");
            }
        }
    }

    const float b1 = static_cast<float>(beta1_);
    const float b2 = static_cast<float>(beta2_);
    const float lr = static_cast<float>(learning_rate_);
    const float eps = static_cast<float>(epsilon_);
    size_t last_from_host = 0;  // bytes of the last parameter whose state came from the host's memory

    for (auto& param_pair : parameters) {
        const std::string& name = param_pair.first;
        Tensor& param = param_pair.second;

        auto grad_it = gradients.find(name);
        if (grad_it == gradients.end()) continue;

        const Tensor& grad = grad_it->second;

        // Initialize state only after fallback policy authorizes work.
        if (m_.find(name) == m_.end()) {
            const bool in_host = state_in_host_ && param.NumBytes() >= kHostStateBytes;
            m_[name] = NewMoment(param.Shape(), in_host);
            v_[name] = NewMoment(param.Shape(), in_host);
            parameter_steps_[name] = 0;
            mu_products_[name] = 1.0f;
        }

        const int parameter_step = parameter_steps_.at(name) + 1;
        const float bias_correction2 =
            1.0f - static_cast<float>(std::pow(b2, parameter_step));
        const float mu = b1 *
            (1.0f - 0.5f * static_cast<float>(std::pow(
                0.96f, parameter_step * kNAdamMomentumDecay)));
        const float mu_next = b1 *
            (1.0f - 0.5f * static_cast<float>(std::pow(
                0.96f, static_cast<float>(static_cast<unsigned>(parameter_step) + 1U) * kNAdamMomentumDecay)));
        const float mu_product = mu_products_.at(name) * mu;
        const float mu_product_next = mu_product * mu_next;
        AdamMoment& first = m_.at(name);
        AdamMoment& second = v_.at(name);
        const bool from_host = first.in_host || second.in_host;
        if (from_host) FreeKeptDeviceMemory(kOperation, param.NumBytes() == last_from_host);

        try {
            const std::vector<size_t> shape = param.Shape();
            af::array param_gpu = param.GetSemanticArray();
            af::array grad_gpu = grad.GetSemanticArray();
            af::array m_gpu = OnDevice(first, shape);
            af::array v_gpu = OnDevice(second, shape);

            // Update moments
            m_gpu = b1 * m_gpu + (1.0f - b1) * grad_gpu;
            v_gpu = b2 * v_gpu + (1.0f - b2) * grad_gpu * grad_gpu;

            af::array denominator =
                af::sqrt(v_gpu / bias_correction2) + eps;
            af::array m_nesterov =
                ((1.0f - mu) / (1.0f - mu_product)) * grad_gpu +
                (mu_next / (1.0f - mu_product_next)) * m_gpu;

            // Update parameters
            param_gpu = param_gpu - lr * m_nesterov / denominator;
            EvalArrays(m_gpu, v_gpu, param_gpu);

            StoreMoment(first, m_gpu, shape, kOperation);
            StoreMoment(second, v_gpu, shape, kOperation);
            param.SetFromSemanticArray(param_gpu, shape);
            parameter_steps_[name] = parameter_step;
            mu_products_[name] = mu_product;
        } catch (const af::exception& e) {
            optimizer_detail::ThrowOptimizerDeviceError(kOperation, e);
        }
        ParameterStepped(name, param);
        if (from_host) last_from_host = param.NumBytes();
    }
    if (last_from_host > 0) FreeKeptDeviceMemory(kOperation);
    ++step_count_;
}

void NAdamOptimizer::ZeroGrad() {
    // Gradients are caller-owned; moments and scheduled-momentum state persist.
}

bool NAdamOptimizer::SetStateInHostMemory(bool in_host, std::string& why) {
    if (!PlaceMoments(m_, v_, in_host, why)) return false;
    state_in_host_ = in_host;
    return true;
}

bool NAdamOptimizer::ExportState(OptimizerState& state, std::string& error) const {
    return ExportVisited(*this, state, error);
}

bool NAdamOptimizer::VisitState(OptimizerState& state, const StateTensorVisitor& visit, std::string& error,
                                bool with_values) const {
    if (!optimizer_detail::ValidateStateRate(learning_rate_, "NAdam", error)) return false;
    error.clear();
    state = OptimizerState{};
    state.optimizer_type = "NAdam";
    state.learning_rate = learning_rate_;
    state.step_count = step_count_;
    state.hyperparameters = {
        {"beta1", beta1_},
        {"beta2", beta2_},
        {"epsilon", epsilon_},
        {"momentum_decay", kNAdamMomentumDecay},
    };
    if (!VisitMoments("first_moment/", m_, visit, with_values)) return false;
    for (const auto& [name, mu_product] : mu_products_) {
        if (!visit("mu_product/" + name, MakeScalarTensor(mu_product))) return false;
    }
    for (const auto& [name, step] : parameter_steps_) {
        if (!visit("parameter_step/" + name, MakeStepTensor(step))) return false;
    }
    return VisitMoments("second_moment/", v_, visit, with_values);
}

bool NAdamOptimizer::ImportState(const OptimizerState& state, std::string& error) {
    return TakeState(OptimizerState(state), error);
}

bool NAdamOptimizer::TakeState(OptimizerState&& state, std::string& error) {
    if (!ValidateStateHeader(
            state,
            "NAdam",
            {{"beta1", beta1_},
             {"beta2", beta2_},
             {"epsilon", epsilon_},
             {"momentum_decay", kNAdamMomentumDecay}},
            error)) {
        return false;
    }

    constexpr const char* kFirstPrefix = "first_moment/";
    constexpr const char* kSecondPrefix = "second_moment/";
    constexpr const char* kStepPrefix = "parameter_step/";
    constexpr const char* kMuPrefix = "mu_product/";
    Moments imported_m;
    Moments imported_v;
    std::map<std::string, int> imported_steps;
    std::map<std::string, float> imported_mu_products;
    const ScopedArrayFireHostSyncAttribution checkpoint_attribution(
        ArrayFireHostSyncCategory::CheckpointOutput,
        "NAdamOptimizer::ImportState");

    for (auto& [key, tensor] : state.tensors) {
        std::string name;
        Moments* destination = nullptr;
        if (key.rfind(kFirstPrefix, 0) == 0) {
            name = key.substr(std::char_traits<char>::length(kFirstPrefix));
            destination = &imported_m;
        } else if (key.rfind(kSecondPrefix, 0) == 0) {
            name = key.substr(std::char_traits<char>::length(kSecondPrefix));
            destination = &imported_v;
        } else if (key.rfind(kStepPrefix, 0) == 0) {
            name = key.substr(std::char_traits<char>::length(kStepPrefix));
            if (name.empty()) {
                error = "NAdam optimizer state contains an empty parameter name.";
                return false;
            }
            int parameter_step = 0;
            if (!ReadStepTensor(
                    tensor, key, state.step_count, parameter_step, error)) {
                return false;
            }
            if (!imported_steps.emplace(name, parameter_step).second) {
                error = "NAdam optimizer state contains duplicate parameter step '" +
                        name + "'.";
                return false;
            }
            continue;
        } else if (key.rfind(kMuPrefix, 0) == 0) {
            name = key.substr(std::char_traits<char>::length(kMuPrefix));
            if (name.empty()) {
                error = "NAdam optimizer state contains an empty parameter name.";
                return false;
            }
            float mu_product = 0.0f;
            if (!ReadMuProductTensor(tensor, key, mu_product, error)) {
                return false;
            }
            if (!imported_mu_products.emplace(name, mu_product).second) {
                error = "NAdam optimizer state contains duplicate momentum product '" +
                        name + "'.";
                return false;
            }
            continue;
        } else {
            error = "NAdam optimizer state contains unknown tensor '" + key + "'.";
            return false;
        }

        if (name.empty()) {
            error = "NAdam optimizer state contains an empty parameter name.";
            return false;
        }
        if (tensor.GetDataType() != DataType::Float32) {
            error = "NAdam optimizer state tensor '" + key +
                    "' must use Float32.";
            return false;
        }
        if (!destination->emplace(name, AdamMoment{std::move(tensor)}).second) {
            error = "NAdam optimizer state contains duplicate parameter '" +
                    name + "'.";
            return false;
        }
    }

    const size_t state_size = imported_m.size();
    if (imported_v.size() != state_size ||
        imported_steps.size() != state_size ||
        imported_mu_products.size() != state_size) {
        error = "NAdam optimizer state has incomplete continuation state.";
        return false;
    }
    for (const auto& [name, first_moment] : imported_m) {
        const auto second = imported_v.find(name);
        if (second == imported_v.end() ||
            imported_steps.find(name) == imported_steps.end() ||
            imported_mu_products.find(name) == imported_mu_products.end()) {
            error = "NAdam optimizer state is incomplete for '" + name + "'.";
            return false;
        }
        if (first_moment.values.Shape() != second->second.values.Shape()) {
            error = "NAdam optimizer moment shape mismatch for '" + name + "'.";
            return false;
        }
    }
    if (state_in_host_ && !PlaceMoments(imported_m, imported_v, true, error)) return false;

    learning_rate_ = state.learning_rate;
    step_count_ = state.step_count;
    m_ = std::move(imported_m);
    v_ = std::move(imported_v);
    parameter_steps_ = std::move(imported_steps);
    mu_products_ = std::move(imported_mu_products);
    error.clear();
    return true;
}

} // namespace cyxwiz



