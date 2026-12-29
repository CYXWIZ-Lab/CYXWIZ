#include "cyxwiz/losses/regression.h"
#include "../arrayfire_backend_utils.h"
#include "loss_utils.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <arrayfire.h>

namespace cyxwiz {

namespace {


void ValidateSmoothL1Delta(float delta) {
    if (!std::isfinite(delta) || delta < 0.0f) {
        throw std::invalid_argument(
            "SmoothL1Loss beta must be finite and non-negative");
    }
}

void ValidateHuberDelta(float delta) {
    if (!std::isfinite(delta) || delta <= 0.0f) {
        throw std::invalid_argument(
            "HuberLoss delta must be finite and positive");
    }
}

std::string ShapeText(const std::vector<size_t>& shape) {
    std::string text = "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i) text += ", ";
        text += std::to_string(shape[i]);
    }
    return text + "]";
}

// The refusals of a masked loss (TOFIX251 251.14), each naming the loss and
// the shapes. Read from the shapes only: nothing comes back from the device.
void ValidateMaskedPair(const Tensor& predictions, const Tensor& targets, const SequenceLengths& lengths,
                        const std::string& name, const char* operation) {
    if (predictions.GetDataType() != DataType::Float32 || targets.GetDataType() != DataType::Float32) {
        throw std::runtime_error(std::string(operation) + " only supports Float32 tensors");
    }
    const auto& target_shape = targets.Shape();
    const auto& prediction_shape = predictions.Shape();
    if (target_shape.size() < 2) {
        throw std::invalid_argument(name + ": the targets " + ShapeText(target_shape) +
                                    " have no step axis, and lengths were given (a masked loss reads "
                                    "[batch, steps, ...])");
    }
    if (target_shape.size() > 4) {
        throw std::invalid_argument(name + ": the targets " + ShapeText(target_shape) +
                                    " have more than 4 axes (a masked loss reads [batch, steps] and at most "
                                    "2 axes after them)");
    }
    if (prediction_shape != target_shape) {
        const bool steps_only = prediction_shape.size() == target_shape.size() &&
                                prediction_shape[0] == target_shape[0] &&
                                std::equal(prediction_shape.begin() + 2, prediction_shape.end(),
                                           target_shape.begin() + 2);
        if (steps_only) {
            throw std::invalid_argument(name + ": the predictions have " + std::to_string(prediction_shape[1]) +
                                        " steps and the targets " + std::to_string(target_shape[1]) +
                                        ". A masked loss compares step by step: the model's output must have "
                                        "the targets' steps");
        }
        throw std::invalid_argument(name + " requires matching prediction and target shapes: the predictions are " +
                                    ShapeText(prediction_shape) + " and the targets " + ShapeText(target_shape));
    }
    if (lengths.Batch() != target_shape[0] || lengths.MaxLength() != target_shape[1]) {
        throw std::invalid_argument(name + ": the lengths are for " + std::to_string(lengths.Batch()) +
                                    " rows of " + std::to_string(lengths.MaxLength()) +
                                    " steps, and the targets are " + ShapeText(target_shape));
    }
}

// The lengths' mask in the per-element layout of `like` (the semantic array
// of [batch, steps, ...]: ArrayFire dims batch, steps, then the rest), and
// the count of real elements, sum(m) * F, F the product of the axes after the
// steps. All on the device: SequenceLengths::Valid() is made once per batch.
struct StepMask {
    af::array mask;     // f32, 1 on a real element, 0 on a pad
    af::array count;    // f32 [1]: the real elements
    af::array divisor;  // the count, 1 where it is 0 (a batch with no real element gives 0, not NaN)
};

StepMask MakeStepMask(const SequenceLengths& lengths, const af::array& like) {
    if (like.dims(2) > (std::numeric_limits<unsigned>::max)() ||
        like.dims(3) > (std::numeric_limits<unsigned>::max)()) {
        throw std::overflow_error("Masked regression feature dimension exceeds the ArrayFire tile limit");
    }
    const af::array valid = lengths.Valid().GetSemanticArray();
    StepMask out;
    out.mask = af::tile(valid, 1, 1, static_cast<unsigned>(like.dims(2)), static_cast<unsigned>(like.dims(3)));
    out.mask.eval();
    const float features = static_cast<float>(like.dims(2) * like.dims(3));
    out.count = af::sum(af::flat(valid)) * features;
    out.count.eval();
    out.divisor = out.count + (out.count == 0.0f).as(f32);
    out.divisor.eval();
    return out;
}

// The masked reduction of each element's loss: Mean over the real elements
// (their count kept as the loss's device denominator), Sum, or None (0 on a
// pad).
Tensor MaskedForward(const Loss* owner, const char* kind, const af::array& per_element,
                     const std::vector<size_t>& shape, const SequenceLengths& lengths,
                     Reduction reduction, Tensor& denominator, bool& has_denominator) {
    const StepMask step = MakeStepMask(lengths, per_element);
    // A padded loss may have overflowed even for finite inputs. Multiplying
    // it by zero would turn an ignored element into a NaN in the reduction.
    af::array masked = af::select(step.mask > 0.5f, per_element, 0.0);
    masked.eval();
    if (reduction == Reduction::None) {
        return loss_detail::AfToTensor(masked, shape);
    }
    af::array total = af::sum(af::flat(masked));
    total.eval();
    if (reduction != Reduction::Mean) {
        loss_detail::TraceRows(owner, kind, masked, &step.mask, total, reduction);
        return Tensor::FromSemanticArray(total, {1});
    }
    af::array mean = total / step.divisor;
    mean.eval();
    denominator = Tensor::FromSemanticArray(step.count, {1});
    loss_detail::TraceRows(owner, kind, masked, &step.mask, mean, reduction);
    has_denominator = true;
    return Tensor::FromSemanticArray(mean, {1});
}

// The masked gradient from each element's derivative: 0 on a pad, divided
// by the real elements' count for Mean.
Tensor MaskedBackward(const af::array& per_element_gradient, const std::vector<size_t>& shape,
                      const SequenceLengths& lengths, Reduction reduction) {
    const StepMask step = MakeStepMask(lengths, per_element_gradient);
    af::array gradient = af::select(step.mask > 0.5f, per_element_gradient, 0.0);
    if (reduction == Reduction::Mean) {
        gradient = gradient / af::tile(step.divisor, per_element_gradient.dims());
    }
    gradient.eval();
    return loss_detail::AfToTensor(gradient, shape);
}

// The names the refusals give (the loss nodes' names).
constexpr const char* kMSEName = "MSE Loss";
constexpr const char* kL1Name = "L1 Loss";
constexpr const char* kSmoothL1Name = "Smooth L1 Loss";
constexpr const char* kHuberName = "Huber Loss";

} // namespace

SmoothL1Loss::SmoothL1Loss(float delta, Reduction reduction)
    : RegressionLoss(reduction), delta_(delta) {
    ValidateSmoothL1Delta(delta_);
}

HuberLoss::HuberLoss(float delta, Reduction reduction)
    : RegressionLoss(reduction), delta_(delta) {
    ValidateHuberDelta(delta_);
}

Tensor MSELoss::Forward(const Tensor& predictions, const Tensor& targets) {
    constexpr const char* kOperation = "MSELoss::Forward";
    has_last_denominator_ = false;
    if (lengths_) ValidateMaskedPair(predictions, targets, *lengths_, kMSEName, kOperation);
    else loss_detail::ValidateFloat32Pair(predictions, targets, kOperation);
    try {
        af::array pred = loss_detail::TensorToAf(predictions);
        af::array target = loss_detail::TensorToAf(targets);

        af::array diff = pred - target;
        diff.eval();
        af::array squared = diff * diff;
        squared.eval();
        if (lengths_) {
            return MaskedForward(this, "MSE", squared, predictions.Shape(), *lengths_, reduction_, last_denominator_,
                                 has_last_denominator_);
        }
        af::array loss = loss_detail::ReduceAndTrace(this, "MSE", squared, reduction_);

        return reduction_ == Reduction::None
                   ? loss_detail::AfToTensor(loss, predictions.Shape())
                   : loss_detail::AfToTensor(loss);
    } catch (const af::exception& e) {
        loss_detail::ThrowLossDeviceError(kOperation, e);
    }
}

Tensor MSELoss::Backward(const Tensor& predictions, const Tensor& targets) {
    constexpr const char* kOperation = "MSELoss::Backward";
    if (lengths_) ValidateMaskedPair(predictions, targets, *lengths_, kMSEName, kOperation);
    else loss_detail::ValidateFloat32Pair(predictions, targets, kOperation);
    try {
        af::array pred = loss_detail::TensorToAf(predictions);
        af::array target = loss_detail::TensorToAf(targets);

        af::array diff = pred - target;
        if (lengths_) {
            return MaskedBackward(diff * 2.0f, predictions.Shape(), *lengths_, reduction_);
        }
        float scale = 2.0f;

        if (reduction_ == Reduction::Mean) {
            scale /= static_cast<float>(pred.elements());
        }

        af::array grad = diff * scale;
        grad.eval();

        return loss_detail::AfToTensor(grad, predictions.Shape());
    } catch (const af::exception& e) {
        loss_detail::ThrowLossDeviceError(kOperation, e);
    }
}

Tensor L1Loss::Forward(const Tensor& predictions, const Tensor& targets) {
    constexpr const char* kOperation = "L1Loss::Forward";
    has_last_denominator_ = false;
    if (lengths_) ValidateMaskedPair(predictions, targets, *lengths_, kL1Name, kOperation);
    else loss_detail::ValidateFloat32Pair(predictions, targets, kOperation);
    try {
        af::array pred = loss_detail::TensorToAf(predictions);
        af::array target = loss_detail::TensorToAf(targets);

        af::array diff = af::abs(pred - target);
        diff.eval();
        if (lengths_) {
            return MaskedForward(this, "L1", diff, predictions.Shape(), *lengths_, reduction_, last_denominator_,
                                 has_last_denominator_);
        }
        af::array loss = loss_detail::ReduceAndTrace(this, "L1", diff, reduction_);

        return reduction_ == Reduction::None
                   ? loss_detail::AfToTensor(loss, predictions.Shape())
                   : loss_detail::AfToTensor(loss);
    } catch (const af::exception& e) {
        loss_detail::ThrowLossDeviceError(kOperation, e);
    }
}

Tensor L1Loss::Backward(const Tensor& predictions, const Tensor& targets) {
    constexpr const char* kOperation = "L1Loss::Backward";
    if (lengths_) ValidateMaskedPair(predictions, targets, *lengths_, kL1Name, kOperation);
    else loss_detail::ValidateFloat32Pair(predictions, targets, kOperation);
    try {
        af::array pred = loss_detail::TensorToAf(predictions);
        af::array target = loss_detail::TensorToAf(targets);

        af::array diff = pred - target;
        diff.eval();
        af::array grad = loss_detail::SignLike(diff);
        grad.eval();
        if (lengths_) {
            return MaskedBackward(grad, predictions.Shape(), *lengths_, reduction_);
        }

        if (reduction_ == Reduction::Mean) {
            grad = grad / static_cast<float>(pred.elements());
            grad.eval();
        }

        return loss_detail::AfToTensor(grad, predictions.Shape());
    } catch (const af::exception& e) {
        loss_detail::ThrowLossDeviceError(kOperation, e);
    }
}

Tensor SmoothL1Loss::Forward(const Tensor& predictions, const Tensor& targets) {
    constexpr const char* kOperation = "SmoothL1Loss::Forward";
    has_last_denominator_ = false;
    if (lengths_) ValidateMaskedPair(predictions, targets, *lengths_, kSmoothL1Name, kOperation);
    else loss_detail::ValidateFloat32Pair(predictions, targets, kOperation);
    try {
        af::array pred = loss_detail::TensorToAf(predictions);
        af::array target = loss_detail::TensorToAf(targets);

        af::array diff = pred - target;
        diff.eval();
        af::array abs_diff = af::abs(diff);
        abs_diff.eval();

        af::array loss;
        if (delta_ == 0.0f) {
            loss = abs_diff;
        } else {
            af::array quadratic = 0.5f * diff * diff / delta_;
            quadratic.eval();
            af::array linear = abs_diff - 0.5f * delta_;
            linear.eval();
            loss = af::select(abs_diff < delta_, quadratic, linear);
        }
        loss.eval();
        if (lengths_) {
            return MaskedForward(this, "Smooth L1", loss, predictions.Shape(), *lengths_, reduction_, last_denominator_,
                                 has_last_denominator_);
        }
        loss = loss_detail::ReduceAndTrace(this, "Smooth L1", loss, reduction_);

        return reduction_ == Reduction::None
                   ? loss_detail::AfToTensor(loss, predictions.Shape())
                   : loss_detail::AfToTensor(loss);
    } catch (const af::exception& e) {
        loss_detail::ThrowLossDeviceError(kOperation, e);
    }
}

Tensor SmoothL1Loss::Backward(const Tensor& predictions, const Tensor& targets) {
    constexpr const char* kOperation = "SmoothL1Loss::Backward";
    if (lengths_) ValidateMaskedPair(predictions, targets, *lengths_, kSmoothL1Name, kOperation);
    else loss_detail::ValidateFloat32Pair(predictions, targets, kOperation);
    try {
        af::array pred = loss_detail::TensorToAf(predictions);
        af::array target = loss_detail::TensorToAf(targets);

        af::array diff = pred - target;
        diff.eval();
        af::array abs_diff = af::abs(diff);
        abs_diff.eval();

        af::array grad;
        if (delta_ == 0.0f) {
            grad = loss_detail::SignLike(diff);
        } else {
            af::array grad_quadratic = diff / delta_;
            grad_quadratic.eval();
            af::array grad_linear = loss_detail::SignLike(diff);
            grad_linear.eval();
            grad = af::select(
                abs_diff < delta_, grad_quadratic, grad_linear);
        }
        grad.eval();
        if (lengths_) {
            return MaskedBackward(grad, predictions.Shape(), *lengths_, reduction_);
        }

        if (reduction_ == Reduction::Mean) {
            grad = grad / static_cast<float>(pred.elements());
            grad.eval();
        }

        return loss_detail::AfToTensor(grad, predictions.Shape());
    } catch (const af::exception& e) {
        loss_detail::ThrowLossDeviceError(kOperation, e);
    }
}

Tensor HuberLoss::Forward(const Tensor& predictions, const Tensor& targets) {
    constexpr const char* kOperation = "HuberLoss::Forward";
    has_last_denominator_ = false;
    if (lengths_) ValidateMaskedPair(predictions, targets, *lengths_, kHuberName, kOperation);
    else loss_detail::ValidateFloat32Pair(predictions, targets, kOperation);
    try {
        af::array pred = loss_detail::TensorToAf(predictions);
        af::array target = loss_detail::TensorToAf(targets);
        af::array diff = pred - target;
        diff.eval();
        af::array abs_diff = af::abs(diff);
        abs_diff.eval();
        af::array quadratic = 0.5f * diff * diff;
        quadratic.eval();
        af::array linear = delta_ * (abs_diff - 0.5f * delta_);
        linear.eval();
        af::array loss = af::select(abs_diff < delta_, quadratic, linear);
        loss.eval();
        if (lengths_) {
            return MaskedForward(this, "Huber", loss, predictions.Shape(), *lengths_, reduction_, last_denominator_,
                                 has_last_denominator_);
        }
        loss = loss_detail::ReduceAndTrace(this, "Huber", loss, reduction_);
        return reduction_ == Reduction::None
                   ? loss_detail::AfToTensor(loss, predictions.Shape())
                   : loss_detail::AfToTensor(loss);
    } catch (const af::exception& e) {
        loss_detail::ThrowLossDeviceError(kOperation, e);
    }
}

Tensor HuberLoss::Backward(const Tensor& predictions, const Tensor& targets) {
    constexpr const char* kOperation = "HuberLoss::Backward";
    if (lengths_) ValidateMaskedPair(predictions, targets, *lengths_, kHuberName, kOperation);
    else loss_detail::ValidateFloat32Pair(predictions, targets, kOperation);
    try {
        af::array pred = loss_detail::TensorToAf(predictions);
        af::array target = loss_detail::TensorToAf(targets);
        af::array diff = pred - target;
        diff.eval();
        af::array abs_diff = af::abs(diff);
        abs_diff.eval();
        af::array clipped = af::select(
            diff > delta_, delta_, af::select(diff < -delta_, -delta_, diff));
        clipped.eval();
        af::array grad = af::select(abs_diff < delta_, diff, clipped);
        grad.eval();
        if (lengths_) {
            return MaskedBackward(grad, predictions.Shape(), *lengths_, reduction_);
        }
        if (reduction_ == Reduction::Mean) {
            grad = grad / static_cast<float>(pred.elements());
            grad.eval();
        }
        return loss_detail::AfToTensor(grad, predictions.Shape());
    } catch (const af::exception& e) {
        loss_detail::ThrowLossDeviceError(kOperation, e);
    }
}

} // namespace cyxwiz
