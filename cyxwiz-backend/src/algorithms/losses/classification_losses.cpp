#include "cyxwiz/losses/classification.h"
#include "cyxwiz/training_trace.h"
#include "../arrayfire_backend_utils.h"
#include "../arrayfire_host_materialization.h"
#include "loss_utils.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <arrayfire.h>
#include <af/internal.h>

// Undefine Windows macros that conflict with std::max/min and ArrayFire helpers.
// Must be AFTER all includes (Windows headers define these).
#ifdef max
#undef max
#endif
#ifdef min
#undef min
#endif

namespace cyxwiz {

using namespace loss_detail;

static thread_local LossTrace* loss_trace = nullptr;

LossTrace* ExchangeLossTrace(LossTrace* next) noexcept {
    auto* prior = loss_trace;
    loss_trace = next;
    return prior;
}

void loss_detail::TraceRows(const Loss* owner, const char* kind, const af::array& terms,
                            const af::array* mask, const af::array& reduced, Reduction reduction) noexcept try {
    if (!loss_trace || reduction == Reduction::None || terms.dims(0) > 4096 || !terms.elements()) return;
    // Semantic dimension 0 is the batch. Reduce features on the producing device.
    const auto n = terms.dims(0), width = terms.elements() / n;
    const auto sumRows = [=](const af::array& a) -> af::array {
        return af::sum(af::moddims(a, n, width), 1);
    };
    const auto mass = mask ? sumRows(*mask) : af::constant(static_cast<float>(width), n, f32);
    const auto valid = (mass > 0).as(f32);
    af::array divisor;
    if (reduction == Reduction::Mean)
        divisor = mask ? af::sum(af::flat(mass)) : af::constant(static_cast<float>(terms.elements()), 1, f32);
    loss_trace->OnRowReduction(owner, kind, sumRows(terms), mass, valid,
                               reduction == Reduction::Mean ? &divisor : nullptr, reduced);
} catch (...) {
    // No observer failure can replace a loss or select another backend.
}

af::array loss_detail::ReduceAndTrace(const Loss* owner, const char* kind, const af::array& terms,
                                     Reduction reduction) {
    auto reduced = ApplyReduction(terms, reduction);
    if (loss_trace) TraceRows(owner, kind, terms, nullptr, reduced, reduction);
    return reduced;
}

CrossEntropyLoss::CrossEntropyLoss(Reduction reduction, int ignore_index)
    : CrossEntropyLoss(reduction, ignore_index, {}) {}

CrossEntropyLoss::CrossEntropyLoss(Reduction reduction,
                                   int ignore_index,
                                   std::vector<float> class_weights)
    : CrossEntropyLoss(reduction, ignore_index, std::move(class_weights), 0.0f) {}

CrossEntropyLoss::CrossEntropyLoss(Reduction reduction,
                                   int ignore_index,
                                   std::vector<float> class_weights,
                                   float label_smoothing)
    : Loss(reduction),
      ignore_index_(ignore_index),
      class_weights_(std::move(class_weights)),
      label_smoothing_(label_smoothing) {
    if (!std::isfinite(label_smoothing_) ||
        label_smoothing_ < 0.0f || label_smoothing_ >= 1.0f) {
        throw std::runtime_error(
            "CrossEntropy label_smoothing must be finite and in [0, 1)");
    }
}

NLLLoss::NLLLoss(Reduction reduction, int ignore_index)
    : Loss(reduction), ignore_index_(ignore_index) {}

FocalLoss::FocalLoss(float alpha, float gamma, Reduction reduction)
    : Loss(reduction), alpha_(alpha), gamma_(gamma) {
    SetAlpha(alpha);
    SetGamma(gamma);
}

void FocalLoss::SetAlpha(float alpha) {
    if (!std::isfinite(alpha) || alpha < 0.0f) {
        throw std::invalid_argument("FocalLoss alpha must be finite and >= 0");
    }
    alpha_ = alpha;
}

void FocalLoss::SetGamma(float gamma) {
    if (!std::isfinite(gamma) || gamma < 0.0f) {
        throw std::invalid_argument("FocalLoss gamma must be finite and >= 0");
    }
    gamma_ = gamma;
}

AngularMarginLoss::AngularMarginLoss(float scale, float margin, Reduction reduction, int ignore_index)
    : Loss(reduction), scale_(scale), ignore_index_(ignore_index) {
    if (!std::isfinite(scale) || !(scale > 0.0f)) {
        throw std::invalid_argument("AngularMargin scale must be a finite value above 0");
    }
    SetMargin(margin);
}

void AngularMarginLoss::SetMargin(float margin) {
    if (!(margin >= 0.0f) || !(static_cast<double>(margin) < std::numbers::pi / 2.0)) {
        throw std::invalid_argument("AngularMargin margin must be at least 0 and below pi/2 (radians)");
    }
    margin_ = margin;
}

namespace {

struct ClassAxisShape {
    size_t batch = 1;
    size_t classes = 0;
    bool batched = false;
    std::vector<size_t> class_index_target_shape;
    std::vector<size_t> unreduced_shape;
};

ClassAxisShape ValidateClassAxisPredictions(const Tensor& predictions, const char* name) {
    if (predictions.GetDataType() != DataType::Float32) {
        throw std::runtime_error(std::string(name) + " only supports Float32 predictions");
    }
    const std::vector<size_t>& shape = predictions.Shape();
    if (!shape.empty() && (shape.back() == 0 || shape.back() > static_cast<size_t>(std::numeric_limits<int32_t>::max())))
        throw std::invalid_argument(std::string(name) + " requires a positive Int32 class count");
    if (shape.size() == 3 && shape[1] && shape[0] > std::numeric_limits<size_t>::max() / shape[1])
        throw std::overflow_error(std::string(name) + " batch x sequence length overflows");
    if (shape.size() == 1) {
        return {1, shape[0], false, {}, {1}};
    }
    if (shape.size() == 2) {
        return {shape[0], shape[1], true, {shape[0]}, {shape[0]}};
    }
    if (shape.size() == 3) {
        return {
            shape[0] * shape[1],
            shape[2],
            true,
            {shape[0], shape[1]},
            {shape[0], shape[1]},
        };
    }
    throw std::runtime_error(
        std::string(name) +
        " supports 1D, 2D, or [batch, seq, classes] predictions");
}

bool TargetsAreClassIndices(const Tensor& predictions, const Tensor& targets) {
    return targets.Shape() != predictions.Shape();
}

void ValidateClassIndexTargets(const Tensor& targets, const ClassAxisShape& shape, const char* name) {
    if (targets.GetDataType() != DataType::Int32 && targets.GetDataType() != DataType::Int64) {
        throw std::runtime_error(std::string(name) + " class-index targets must be Int32 or Int64");
    }
    const std::vector<size_t>& target_shape = targets.Shape();
    const bool valid = shape.batched
                           ? target_shape == shape.class_index_target_shape
                           : targets.NumElements() == 1;
    if (!valid) {
        throw std::runtime_error(std::string(name) + " class-index target shape is invalid");
    }
}

// Every class-index target that is not ignored names one of the `classes`
// classes, as PyTorch raises (TOFIX223 0.19, audit TXT-02 / BE-03: a target
// outside 0..classes-1 read a logit outside the row, so the loss was wrong
// while the run went on). Checked on the device: one scalar (any target
// outside?) comes back per step, attributed as loss input validation; the
// first bad value is read only when there is one.
// Small OpenCL heads can collect the valid count in that same read.
// Each invalid ID contributes -N, which cannot be cancelled by the other
// N-1 positions. All sums are exact in Float32 for N <= 4096.
std::optional<dim_t> ValidateClassIndexRange(const Tensor& targets, size_t classes, const char* name,
                                             const int* ignore_index, bool count_valid = false) {
    const af::array ids = af::flat(TensorToAf(targets)).as(s64);
    af::array outside = ids < 0 || ids >= static_cast<long long>(classes);
    if (ignore_index) outside = outside && ids != static_cast<long long>(*ignore_index);
    {
        const ScopedArrayFireHostSyncAttribution validation(ArrayFireHostSyncCategory::LossInputValidation, name);
        if (count_valid && ignore_index && ids.elements() > 0 && ids.elements() <= 4096 &&
            af::getActiveBackend() == AF_BACKEND_OPENCL) {
            const af::array valid = (ids != static_cast<long long>(*ignore_index)).as(f32);
            const af::array scores = af::select(outside, -static_cast<double>(ids.elements()), valid);
            float count = 0.0f;
            MaterializeArrayFireToHost(af::sum(scores, 0), &count, ArrayFireHostSyncCategory::LossInputValidation,
                                       name, "scalar", "class_index_validation");
            if (count >= 0) return static_cast<dim_t>(count);
        } else if (!af::anyTrue<bool>(outside)) {
            return std::nullopt;
        }
    }
    const af::array bad = af::where(outside);
    const af::array first_index = bad(0);
    const Tensor first = Tensor::FromSemanticArray(af::lookup(ids, first_index), {1});
    const int64_t value = first.ReadData<int64_t>()[0];
    throw std::runtime_error(std::string(name) + ": target class " + std::to_string(value) + " is outside the " +
                             std::to_string(classes) + " classes 0.." + std::to_string(classes - 1) +
                             (ignore_index ? " (ignore_index " + std::to_string(*ignore_index) + ")" : std::string()));
}



void ValidateClassWeights(const std::vector<float>& class_weights,
                          size_t classes,
                          const char* name) {
    if (!class_weights.empty() && class_weights.size() != classes) {
        throw std::runtime_error(
            std::string(name) + " class_weights size must match class count");
    }
}









af::array ToCrossEntropyRows(const af::array& values,
                             const std::vector<size_t>& semantic_shape) {
    if (semantic_shape.size() == 1) {
        return af::moddims(
            values,
            1,
            static_cast<dim_t>(semantic_shape[0]));
    }
    if (semantic_shape.size() == 2) {
        return values;
    }

    const dim_t batch = static_cast<dim_t>(semantic_shape[0]);
    const dim_t sequence = static_cast<dim_t>(semantic_shape[1]);
    const dim_t classes = static_cast<dim_t>(semantic_shape[2]);
    af::array class_first = af::reorder(values, 2, 1, 0);
    return af::transpose(af::moddims(
        class_first, classes, batch * sequence));
}

af::array ToCrossEntropyIndexRows(
    const af::array& targets,
    const std::vector<size_t>& prediction_shape) {
    if (prediction_shape.size() < 3) {
        return af::flat(targets);
    }
    return af::flat(af::transpose(targets));
}

af::array RestoreCrossEntropyClassLast(
    const af::array& rows,
    const std::vector<size_t>& semantic_shape) {
    if (semantic_shape.size() == 1) {
        return af::flat(rows);
    }
    if (semantic_shape.size() == 2) {
        return rows;
    }

    const dim_t batch = static_cast<dim_t>(semantic_shape[0]);
    const dim_t sequence = static_cast<dim_t>(semantic_shape[1]);
    const dim_t classes = static_cast<dim_t>(semantic_shape[2]);
    af::array class_first = af::moddims(
        af::transpose(rows), classes, sequence, batch);
    return af::reorder(class_first, 2, 1, 0);
}

af::array RestoreCrossEntropyUnreduced(
    const af::array& rows,
    const std::vector<size_t>& prediction_shape) {
    if (prediction_shape.size() < 3) {
        return af::flat(rows);
    }
    const dim_t batch = static_cast<dim_t>(prediction_shape[0]);
    const dim_t sequence = static_cast<dim_t>(prediction_shape[1]);
    return af::transpose(
        af::moddims(af::flat(rows), sequence, batch));
}

struct ArrayFireLogSoftmax {
    af::array log_probabilities;
    af::array probabilities;
};

ArrayFireLogSoftmax StableLogSoftmaxRows(const af::array& predictions) {
    const unsigned classes =
        static_cast<unsigned>(predictions.dims(1));
    const af::array row_max = af::max(predictions, 1);
    const af::array shifted =
        predictions - af::tile(row_max, 1, classes);
    const af::array log_denominator = af::log(af::sum(af::exp(shifted), 1));
    af::array log_probabilities =
        shifted - af::tile(log_denominator, 1, classes);
    af::array probabilities = af::exp(log_probabilities);
    log_probabilities.eval();
    probabilities.eval();
    return {log_probabilities, probabilities};
}

struct ArrayFireCrossEntropyTargets {
    af::array weighted_targets;
    af::array mean_denominator_rows;
    af::array valid;
};

ArrayFireCrossEntropyTargets BuildArrayFireCrossEntropyTargets(
    const af::array& predictions,
    const af::array& targets,
    bool targets_are_class_indices,
    const std::vector<float>& class_weights,
    float label_smoothing,
    int ignore_index,
    Tensor& cached_class_weights) {
    const dim_t batch_size = predictions.dims(0);
    const dim_t classes = predictions.dims(1);

    af::array target_distribution;
    af::array valid_rows = af::constant(1.0f, batch_size, 1, f32);
    if (targets_are_class_indices) {
        const af::array target_indices = af::flat(targets.as(s32));
        valid_rows = (target_indices != ignore_index).as(f32);
        // Build only the batch x classes mask. An identity matrix would
        // require classes squared elements even for a single target.
        const af::array columns = af::range(predictions.dims(), 1, s32);
        target_distribution = (columns == af::tile(target_indices, 1, static_cast<unsigned>(classes))).as(f32);
    } else {
        target_distribution = targets.as(f32);
    }

    af::array mean_denominator_rows;
    af::array tiled_weights;
    if (!class_weights.empty()) {
        const std::vector<size_t> expected_shape = {
            1, static_cast<size_t>(classes)};
        if (cached_class_weights.Shape() != expected_shape) {
            cached_class_weights = Tensor(
                expected_shape,
                class_weights.data(),
                DataType::Float32);
        }
        const af::array weights = cached_class_weights.GetSemanticArray();
        tiled_weights =
            af::tile(weights, static_cast<unsigned>(batch_size), 1);
    }
    if (targets_are_class_indices) {
        mean_denominator_rows = class_weights.empty()
            ? valid_rows
            : af::sum(target_distribution * tiled_weights, 1) * valid_rows;
    } else {
        mean_denominator_rows = valid_rows;
    }

    if (label_smoothing > 0.0f) {
        target_distribution =
            target_distribution * (1.0f - label_smoothing) +
            label_smoothing / static_cast<float>(classes);
    }
    if (targets_are_class_indices) {
        target_distribution =
            target_distribution *
            af::tile(valid_rows, 1, static_cast<unsigned>(classes));
    }

    if (!class_weights.empty()) {
        target_distribution = target_distribution * tiled_weights;
    }

    target_distribution.eval();
    mean_denominator_rows.eval();
    return {target_distribution, mean_denominator_rows, valid_rows};
}

// Class-index cross entropy along the class axis, in the tensor's own
// layout (TOFIX118 P8). Avoid reordering sequence logits into rows and
// materializing dense class targets. The sparse path reads the logits twice.
// Used when targets are class ids, no class weights,
// no label smoothing, reduction Mean or Sum.
struct ClassIndexCrossEntropy {
    // Keep the maximum separate. Adding a small log denominator to a large
    // offset would erase it in Float32 before subtracting the target logit.
    af::array row_max;
    af::array log_sum_exp;   // log sum of the exponentials after centering
    af::array linear_target; // flat index of each position's target logit
    af::array valid;         // f32 1/0 per position (ignore_index -> 0)
    af::array denominator;   // valid position count (Mean)
    bool all_valid = false;
    int class_axis = 0;
    dim_t classes = 0;
};

ClassIndexCrossEntropy PrepareClassIndexCrossEntropy(const af::array& logits, const af::array& targets,
                                                     size_t rank, int ignore_index,
                                                     std::optional<dim_t> valid_count = std::nullopt) {
    ClassIndexCrossEntropy prepared;
    prepared.class_axis = static_cast<int>(rank) - 1;
    prepared.classes = logits.dims(prepared.class_axis);
    if (prepared.classes <= 0 || logits.elements() > std::numeric_limits<int32_t>::max())
        throw std::runtime_error("CrossEntropy: class-index lookup requires a positive class count and Int32 offsets");
    const dim_t positions = logits.elements() / prepared.classes;
    af::dim4 tile_dims(1, 1, 1, 1);
    tile_dims[prepared.class_axis] = static_cast<dim_t>(prepared.classes);

    prepared.row_max = af::max(logits, prepared.class_axis);
    const af::array shifted = logits - af::tile(prepared.row_max, tile_dims);
    prepared.log_sum_exp = af::log(af::sum(af::exp(shifted), prepared.class_axis));

    const af::array ids = af::flat(targets).as(s32);
    prepared.all_valid = valid_count && *valid_count == positions;
    af::array safe_ids = ids;
    if (prepared.all_valid) {
        prepared.valid = af::constant(1.f, positions, f32);
    } else {
        const af::array valid_mask = ids != ignore_index;
        prepared.valid = valid_mask.as(f32);
        safe_ids = af::select(valid_mask, ids, 0.0).as(s32);
    }
    // Column-major: position p's class c sits at p + c * positions.
    prepared.linear_target = af::range(af::dim4(positions), 0, s32) + safe_ids * static_cast<int>(positions);
    prepared.denominator = valid_count ? af::constant(static_cast<float>(*valid_count), 1, f32)
                                       : af::sum(prepared.valid);
    return prepared;
}

// The same device buffer (not just equal values): Backward reuses Forward's
// log-sum-exp only for the logits and targets it was computed from. The
// cache holds both arrays, so their buffers cannot be recycled meanwhile.
bool SameDeviceBuffer(const af::array& a, const af::array& b) {
    // Views can have the same backing allocation and shape while addressing
    // different rows. Include the view's starting element and layout.
    return a.dims() == b.dims() && a.type() == b.type() && af::getRawPtr(a) == af::getRawPtr(b) &&
           af::getOffset(a) == af::getOffset(b) && af::getStrides(a) == af::getStrides(b);
}

// Each position's loss, 0 where it is ignored: a column, in the targets' order.
af::array ClassIndexCrossEntropyPerPosition(const af::array& logits, const ClassIndexCrossEntropy& prepared) {
    const af::array target_logit = af::lookup(af::flat(logits), prepared.linear_target);
    const af::array loss = af::flat(prepared.log_sum_exp) - (target_logit - af::flat(prepared.row_max));
    return prepared.all_valid ? loss : af::select(prepared.valid > 0.f, loss, 0.0);
}

af::array ClassIndexCrossEntropyLoss(const af::array& logits, const ClassIndexCrossEntropy& prepared,
                                     bool mean, const Loss* traced = nullptr) {
    const af::array per_position = ClassIndexCrossEntropyPerPosition(logits, prepared);
    const af::array total = af::sum(per_position);
    af::array result = mean ? total / prepared.denominator : total;
    if (traced) loss_trace->OnCrossEntropy(traced, per_position, prepared.valid, prepared.valid,
                                           mean ? &prepared.denominator : nullptr, result, 0.f);
    return result;
}

af::array ClassIndexCrossEntropyGradient(const af::array& logits, const ClassIndexCrossEntropy& prepared,
                                         bool mean) {
    af::dim4 tile_dims(1, 1, 1, 1);
    tile_dims[prepared.class_axis] = static_cast<dim_t>(prepared.classes);
    af::dim4 position_dims = logits.dims();
    position_dims[prepared.class_axis] = 1;
    // Same guard as the general path: an all-ignored batch divides by 1.
    const af::array scale = mean
        ? 1.0f / (prepared.denominator + (prepared.denominator == 0.0f).as(f32))
        : af::constant(1.0f, 1, f32);
    const af::array position_scale = af::moddims(prepared.valid, position_dims) *
                                     af::tile(scale, position_dims);
    const af::array shifted = logits - af::tile(prepared.row_max, tile_dims);
    af::array probability = af::exp(shifted - af::tile(prepared.log_sum_exp, tile_dims));
    if (!prepared.all_valid) {
        const af::array valid = af::moddims(prepared.valid, position_dims) > 0.f;
        probability = af::select(af::tile(valid, tile_dims), probability, 0.0);
    }
    // A bounded mask lets ArrayFire fuse the target subtraction into the
    // gradient. Avoid compiling a gather and an indexed write on first use.
    // Keep sparse indexing for token batches and large classification heads.
    if (prepared.class_axis == 1 && logits.elements() <= 4096 &&
        af::getActiveBackend() == AF_BACKEND_OPENCL) {
        const af::array offsets = af::moddims(af::range(af::dim4(logits.elements()), 0, s32), logits.dims());
        const af::array target = offsets == af::tile(prepared.linear_target, tile_dims);
        return (probability - target.as(f32)) * af::tile(position_scale, tile_dims);
    }
    af::array gradient = probability * af::tile(position_scale, tile_dims);
    af::array flat_gradient = af::flat(gradient);
    flat_gradient(prepared.linear_target) =
        flat_gradient(prepared.linear_target) - af::flat(position_scale);
    return af::moddims(flat_gradient, logits.dims());
}

af::array ApplyWeightedCrossEntropyReduction(
    const af::array& per_sample_loss,
    const af::array& mean_denominator_rows,
    Reduction reduction,
    af::array* mean_denominator) {
    if (reduction == Reduction::None) {
        return per_sample_loss;
    }

    af::array total = af::sum(af::flat(per_sample_loss));
    total.eval();
    if (reduction != Reduction::Mean) {
        return total;
    }

    af::array denominator = af::sum(af::flat(mean_denominator_rows));
    denominator.eval();
    if (mean_denominator != nullptr) {
        *mean_denominator = denominator;
    }
    return total / denominator;
}

} // namespace

// ============================================================================
// Cross Entropy Loss Implementation
// ============================================================================

struct CrossEntropyLoss::ClassIndexForwardCache {
    af::array logits;
    af::array target_ids;
    // Only the sparse path needs the prepared statistics. The general
    // path uses the same input identity checks for cached probabilities.
    std::optional<ClassIndexCrossEntropy> prepared;
};

Tensor CrossEntropyLoss::Forward(const Tensor& predictions, const Tensor& targets) {
    has_cached_mean_denominator_ = false;
    class_index_cache_.reset();
    cached_softmax_ = Tensor();
    const ClassAxisShape shape =
        ValidateClassAxisPredictions(predictions, "CrossEntropy");
    ValidateClassWeights(class_weights_, shape.classes, "CrossEntropy");
    const bool class_indices = TargetsAreClassIndices(predictions, targets);
    if (class_indices) {
        ValidateClassIndexTargets(targets, shape, "CrossEntropy");
    } else {
        ValidateFloat32Pair(predictions, targets, "CrossEntropy");
    }
    try {
        if (class_indices && class_weights_.empty() && label_smoothing_ == 0.0f &&
            (reduction_ == Reduction::Mean || reduction_ == Reduction::Sum)) {
            const af::array logits = TensorToAf(predictions);
            const af::array target_ids = TensorToAf(targets);
            const auto count = ValidateClassIndexRange(targets, shape.classes, "CrossEntropy", &ignore_index_,
                                                       predictions.Shape().size() == 2 && logits.elements() <= 4096);
            auto prepared = PrepareClassIndexCrossEntropy(
                logits, target_ids, predictions.Shape().size(), ignore_index_, count);
            af::array loss = ClassIndexCrossEntropyLoss(logits, prepared, reduction_ == Reduction::Mean,
                loss_trace && predictions.Shape().size()==2 ? this : nullptr);
            // One eval per array: af::eval of several arrays requires equal
            // shapes ("Invalid input size" on every backend).
            loss.eval();
            prepared.log_sum_exp.eval();
            prepared.linear_target.eval();
            if (!prepared.all_valid) prepared.valid.eval();
            class_index_cache_ = std::make_shared<ClassIndexForwardCache>(
                ClassIndexForwardCache{logits, target_ids, prepared});
            if (reduction_ == Reduction::Mean) {
                af::array denominator = prepared.denominator;
                denominator.eval();
                cached_mean_denominator_ = Tensor::FromSemanticArray(denominator, {1});
                has_cached_mean_denominator_ = true;
            }
            return Tensor::FromSemanticArray(loss, {1});
        }
        if (class_indices) ValidateClassIndexRange(targets, shape.classes, "CrossEntropy", &ignore_index_);
        const af::array logits = TensorToAf(predictions);
        const af::array target_values = TensorToAf(targets);
        const af::array prediction_rows = ToCrossEntropyRows(logits, predictions.Shape());
        const af::array target_rows = class_indices
            ? ToCrossEntropyIndexRows(target_values, predictions.Shape())
            : ToCrossEntropyRows(target_values, targets.Shape());
        const auto normalized = StableLogSoftmaxRows(prediction_rows);
        const af::array semantic_softmax = RestoreCrossEntropyClassLast(
            normalized.probabilities, predictions.Shape());
        cached_softmax_ = Tensor::FromSemanticArray(
            semantic_softmax, predictions.Shape());

        const auto weighted = BuildArrayFireCrossEntropyTargets(
            prediction_rows,
            target_rows,
            class_indices,
            class_weights_,
            label_smoothing_,
            ignore_index_,
            cached_class_weights_);
        // Centering opposite finite Float32 extremes can yield -infinity.
        // A zero target mass contributes exactly zero in that column.
        const af::array terms = weighted.weighted_targets * normalized.log_probabilities;
        af::array per_sample_loss = -af::sum(af::select(weighted.weighted_targets != 0.f, terms, 0.0), 1);
        if (class_indices) per_sample_loss = af::select(weighted.valid > 0.f, per_sample_loss, 0.0);
        per_sample_loss.eval();
        af::array mean_denominator;
        af::array loss = ApplyWeightedCrossEntropyReduction(
            per_sample_loss,
            weighted.mean_denominator_rows,
            reduction_,
            reduction_ == Reduction::Mean ? &mean_denominator : nullptr);
        loss.eval();
        if (loss_trace && predictions.Shape().size()==2 && reduction_!=Reduction::None)
            loss_trace->OnCrossEntropy(this, per_sample_loss, weighted.mean_denominator_rows,
                weighted.valid, reduction_==Reduction::Mean ? &mean_denominator : nullptr, loss, label_smoothing_);
        if (reduction_ == Reduction::Mean) {
            cached_mean_denominator_ = Tensor::FromSemanticArray(
                mean_denominator, {1});
            has_cached_mean_denominator_ = true;
        }
        class_index_cache_ = std::make_shared<ClassIndexForwardCache>(
            ClassIndexForwardCache{logits, class_indices ? target_values : af::array(), std::nullopt});
        if (reduction_ == Reduction::None) {
            const af::array semantic_loss = RestoreCrossEntropyUnreduced(
                loss, predictions.Shape());
            return Tensor::FromSemanticArray(
                semantic_loss, shape.unreduced_shape);
        }
        return Tensor::FromSemanticArray(loss, {1});
    } catch (const af::exception& e) {
        loss_detail::ThrowLossDeviceError("CrossEntropyLoss::Forward", e);
    }
}

Tensor CrossEntropyLoss::Backward(const Tensor& predictions, const Tensor& targets) {
    const ClassAxisShape shape =
        ValidateClassAxisPredictions(predictions, "CrossEntropy");
    ValidateClassWeights(class_weights_, shape.classes, "CrossEntropy");
    const bool class_indices = TargetsAreClassIndices(predictions, targets);
    if (class_indices) {
        ValidateClassIndexTargets(targets, shape, "CrossEntropy");
    } else {
        ValidateFloat32Pair(predictions, targets, "CrossEntropy");
    }

    try {
        if (class_indices && class_weights_.empty() && label_smoothing_ == 0.0f &&
            (reduction_ == Reduction::Mean || reduction_ == Reduction::Sum)) {
            ScopedProfileSpan span("CrossEntropy.gradient");
            const af::array logits = TensorToAf(predictions);
            const af::array target_ids = TensorToAf(targets);
            const auto cache = std::move(class_index_cache_);
            const bool reuse = cache && cache->prepared && SameDeviceBuffer(cache->logits, logits) &&
                               SameDeviceBuffer(cache->target_ids, target_ids);
            if (!reuse) ValidateClassIndexRange(targets, shape.classes, "CrossEntropy", &ignore_index_);
            const auto prepared = reuse ? *cache->prepared
                                        : PrepareClassIndexCrossEntropy(logits, target_ids,
                                                                        predictions.Shape().size(), ignore_index_);
            af::array gradient = ClassIndexCrossEntropyGradient(logits, prepared, reduction_ == Reduction::Mean);
            gradient.eval();
            return Tensor::FromSemanticArray(gradient, predictions.Shape());
        }
        const auto cache = std::move(class_index_cache_);
        const af::array logits = TensorToAf(predictions);
        const af::array target_values = TensorToAf(targets);
        const bool general = cache && !cache->prepared && cached_softmax_.Shape() == predictions.Shape();
        if (class_indices && !(general && SameDeviceBuffer(cache->target_ids, target_values)))
            ValidateClassIndexRange(targets, shape.classes, "CrossEntropy", &ignore_index_);
        const af::array prediction_rows = ToCrossEntropyRows(logits, predictions.Shape());
        const bool reuse = general && SameDeviceBuffer(cache->logits, logits);
        const af::array softmax_rows = reuse
            ? ToCrossEntropyRows(TensorToAf(cached_softmax_), predictions.Shape())
            : StableLogSoftmaxRows(prediction_rows).probabilities;
        cached_softmax_ = Tensor();
        const af::array target_rows = class_indices
            ? ToCrossEntropyIndexRows(target_values, predictions.Shape())
            : ToCrossEntropyRows(target_values, targets.Shape());
        const auto weighted = BuildArrayFireCrossEntropyTargets(
            prediction_rows,
            target_rows,
            class_indices,
            class_weights_,
            label_smoothing_,
            ignore_index_,
            cached_class_weights_);
        af::array grad_rows =
            softmax_rows *
                af::tile(
                    af::sum(weighted.weighted_targets, 1),
                    1,
                    static_cast<unsigned>(prediction_rows.dims(1))) -
            weighted.weighted_targets;
        if (reduction_ == Reduction::Mean) {
            af::array denominator = af::sum(
                af::flat(weighted.mean_denominator_rows));
            denominator = denominator + (denominator == 0.0f).as(f32);
            denominator.eval();
            grad_rows = grad_rows / denominator;
        }
        if (class_indices) {
            const af::array valid = af::tile(weighted.valid > 0.f, 1, static_cast<unsigned>(prediction_rows.dims(1)));
            grad_rows = af::select(valid, grad_rows, 0.0);
        }
        grad_rows.eval();
        const af::array semantic_gradient = RestoreCrossEntropyClassLast(
            grad_rows, predictions.Shape());
        return Tensor::FromSemanticArray(
            semantic_gradient, predictions.Shape());
    } catch (const af::exception& e) {
        loss_detail::ThrowLossDeviceError("CrossEntropyLoss::Backward", e);
    }
}

// ============================================================================
// NLL Loss Implementation
// ============================================================================

Tensor NLLLoss::Forward(const Tensor& predictions, const Tensor& targets) {
    const ClassAxisShape shape =
        ValidateClassAxisPredictions(predictions, "NLL");
    ValidateClassIndexTargets(targets, shape, "NLL");

    try {
        ValidateClassIndexRange(targets, shape.classes, "NLL", &ignore_index_);
        const af::array log_probability_rows = ToCrossEntropyRows(
            TensorToAf(predictions), predictions.Shape());
        const af::array target_indices = ToCrossEntropyIndexRows(
            TensorToAf(targets), predictions.Shape()).as(s32);
        const af::array valid_rows =
            (target_indices != ignore_index_).as(f32);
        const af::array safe_target_indices =
            target_indices * valid_rows.as(s32);
        const af::array identity = af::identity(
            static_cast<dim_t>(shape.classes),
            static_cast<dim_t>(shape.classes), f32);
        af::array target_rows =
            af::transpose(identity(af::span, safe_target_indices));
        target_rows = target_rows * af::tile(
            valid_rows, 1, static_cast<unsigned>(shape.classes));
        af::array per_sample_loss =
            -af::sum(log_probability_rows * target_rows, 1);
        per_sample_loss.eval();

        if (reduction_ == Reduction::None) {
            const af::array semantic_loss = RestoreCrossEntropyUnreduced(
                per_sample_loss, predictions.Shape());
            return Tensor::FromSemanticArray(
                semantic_loss, shape.unreduced_shape);
        }
        af::array loss = af::sum(af::flat(per_sample_loss));
        if (reduction_ == Reduction::Mean) {
            loss = loss / af::sum(af::flat(valid_rows));
        }
        loss.eval();
        if (loss_trace && predictions.Shape().size()==2)
            TraceRows(this, "NLL", per_sample_loss, &valid_rows, loss, reduction_);
        return Tensor::FromSemanticArray(loss, {1});
    } catch (const af::exception& e) {
        loss_detail::ThrowLossDeviceError("NLLLoss::Forward", e);
    }
}

Tensor NLLLoss::Backward(const Tensor& predictions, const Tensor& targets) {
    const ClassAxisShape shape =
        ValidateClassAxisPredictions(predictions, "NLL");
    ValidateClassIndexTargets(targets, shape, "NLL");

    try {
        const af::array target_indices = ToCrossEntropyIndexRows(
            TensorToAf(targets), predictions.Shape()).as(s32);
        const af::array valid_rows =
            (target_indices != ignore_index_).as(f32);
        const af::array safe_target_indices =
            target_indices * valid_rows.as(s32);
        const af::array identity = af::identity(
            static_cast<dim_t>(shape.classes),
            static_cast<dim_t>(shape.classes), f32);
        af::array grad_rows = -af::transpose(
            identity(af::span, safe_target_indices));
        grad_rows = grad_rows * af::tile(
            valid_rows, 1, static_cast<unsigned>(shape.classes));
        if (reduction_ == Reduction::Mean) {
            af::array denominator = af::sum(af::flat(valid_rows));
            denominator = denominator + (denominator == 0.0f).as(f32);
            grad_rows = grad_rows / denominator;
        }
        grad_rows.eval();
        return Tensor::FromSemanticArray(
            RestoreCrossEntropyClassLast(grad_rows, predictions.Shape()),
            predictions.Shape());
    } catch (const af::exception& e) {
        loss_detail::ThrowLossDeviceError("NLLLoss::Backward", e);
    }
}

// ============================================================================
// Focal Loss Implementation
// ============================================================================

Tensor FocalLoss::Forward(const Tensor& predictions, const Tensor& targets) {
    const ClassAxisShape shape =
        ValidateClassAxisPredictions(predictions, "Focal");
    ValidateClassIndexTargets(targets, shape, "Focal");
    try {
        ValidateClassIndexRange(targets, shape.classes, "Focal", nullptr);
        const af::array prediction_rows = ToCrossEntropyRows(
            TensorToAf(predictions), predictions.Shape());
        const ArrayFireLogSoftmax normalized =
            StableLogSoftmaxRows(prediction_rows);
        const af::array target_indices = ToCrossEntropyIndexRows(
            TensorToAf(targets), predictions.Shape()).as(s32);
        const af::array identity = af::identity(
            static_cast<dim_t>(shape.classes),
            static_cast<dim_t>(shape.classes), f32);
        const af::array target_rows =
            af::transpose(identity(af::span, target_indices));
        const af::array pt = af::sum(
            normalized.probabilities * target_rows, 1);
        const af::array log_pt = af::sum(
            normalized.log_probabilities * target_rows, 1);

        // Focal loss: -alpha * (1 - pt)^gamma * log(pt)
        af::array focal_weight = af::pow(1.0f - pt, gamma_);
        af::array per_sample_loss = -alpha_ * focal_weight * log_pt;
        per_sample_loss.eval();
        if (reduction_ == Reduction::None) {
            return Tensor::FromSemanticArray(
                RestoreCrossEntropyUnreduced(
                    per_sample_loss, predictions.Shape()),
                shape.unreduced_shape);
        }
        const af::array loss = ApplyReduction(per_sample_loss, reduction_);
        return Tensor::FromSemanticArray(loss, {1});
    } catch (const af::exception& e) {
        loss_detail::ThrowLossDeviceError("FocalLoss::Forward", e);
    }
}

Tensor FocalLoss::Backward(const Tensor& predictions, const Tensor& targets) {
    const ClassAxisShape shape =
        ValidateClassAxisPredictions(predictions, "Focal");
    ValidateClassIndexTargets(targets, shape, "Focal");
    try {
        const af::array prediction_rows = ToCrossEntropyRows(
            TensorToAf(predictions), predictions.Shape());
        const ArrayFireLogSoftmax normalized =
            StableLogSoftmaxRows(prediction_rows);
        const af::array target_indices = ToCrossEntropyIndexRows(
            TensorToAf(targets), predictions.Shape()).as(s32);
        const af::array identity = af::identity(
            static_cast<dim_t>(shape.classes),
            static_cast<dim_t>(shape.classes), f32);
        const af::array target_rows =
            af::transpose(identity(af::span, target_indices));
        const af::array pt = af::sum(
            normalized.probabilities * target_rows, 1);
        af::array log_pt = af::sum(
            normalized.log_probabilities * target_rows, 1);

        // d_loss/d_pred = alpha * [(1-pt)^gamma - gamma*pt*(1-pt)^(gamma-1)*log(pt)] * (p - y)
        log_pt.eval();
        af::array one_minus_pt = 1.0f - pt;
        one_minus_pt.eval();
        af::array scale = gamma_ == 0.0f
            ? af::constant(alpha_, pt.dims(), f32)
            : alpha_ * (af::pow(one_minus_pt, gamma_) -
                        gamma_ * pt *
                            af::pow(one_minus_pt, gamma_ - 1.0f) * log_pt);
        scale.eval();

        af::array grad_rows = af::tile(
            scale, 1, static_cast<unsigned>(shape.classes)) *
            (normalized.probabilities - target_rows);
        grad_rows.eval();

        if (reduction_ == Reduction::Mean) {
            grad_rows = grad_rows / static_cast<float>(shape.batch);
            grad_rows.eval();
        }

        return Tensor::FromSemanticArray(
            RestoreCrossEntropyClassLast(
                grad_rows, predictions.Shape()),
            predictions.Shape());
    } catch (const af::exception& e) {
        loss_detail::ThrowLossDeviceError("FocalLoss::Backward", e);
    }
}

// ============================================================================
// Angular Margin Loss Implementation
// ============================================================================

namespace {

// Scores with the margin on each row's true class, and how fast each of them
// moves with the score it was made from (1 for the other classes).
struct AngularMarginScores {
    af::array scores;
    af::array slope;
};

// `scores` are scale * cos, in the predictions' own layout. An ignored row has
// no true class unless the ignored id is a class; its loss and gradient are 0
// either way.
AngularMarginScores WithAngularMargin(const af::array& scores, const af::array& targets, size_t rank, float scale,
                                      float margin) {
    const int class_axis = static_cast<int>(rank) - 1;
    af::dim4 tile_dims(1, 1, 1, 1);
    tile_dims[class_axis] = scores.dims(class_axis);
    af::dim4 position_dims = scores.dims();
    position_dims[class_axis] = 1;
    const af::array ids = af::moddims(af::flat(targets).as(s32), position_dims);
    const af::array true_class = af::range(scores.dims(), class_axis, s32) == af::tile(ids, tile_dims);

    const double cos_m = std::cos(static_cast<double>(margin));
    const double sin_m = std::sin(static_cast<double>(margin));
    // The square of scale * sin(theta), as a product: scale^2 - score^2 would
    // lose its digits near |cos| = 1, where the slope needs them.
    const af::array sine_squared = (scale - scores) * (scale + scores);
    const double floor = 1e-7 * static_cast<double>(scale) * static_cast<double>(scale);
    const af::array sine = af::sqrt(af::max(sine_squared, floor));
    const af::array on_curve = scores > static_cast<float>(-static_cast<double>(scale) * cos_m);
    const af::array moved =
        af::select(on_curve, scores * static_cast<float>(cos_m) - sine * static_cast<float>(sin_m),
                   scores - static_cast<float>(static_cast<double>(scale) * static_cast<double>(margin) * sin_m));
    const af::array curve_slope = af::select(
        sine_squared > floor, static_cast<float>(cos_m) + static_cast<float>(sin_m) * scores / sine, cos_m);
    AngularMarginScores result;
    result.scores = af::select(true_class, moved, scores);
    result.slope = af::select(true_class && on_curve, curve_slope, 1.0);
    result.scores.eval();
    return result;
}

// A cosine is at most 1: a score beyond the scale means the layer before the
// loss has another scale (or is not a cosine layer), and every sine above
// would be wrong. One scalar comes back per step, as for the class ids.
void ValidateScoresWithinScale(const af::array& scores, float scale) {
    const ScopedArrayFireHostSyncAttribution validation(ArrayFireHostSyncCategory::LossInputValidation, "AngularMargin");
    if (!af::anyTrue<bool>(af::abs(scores) > 1.01f * scale)) return;
    throw std::runtime_error("AngularMargin: a prediction is beyond the scale " + std::to_string(scale) +
                             ". The predictions are scale * cos from a Cosine Dense layer with the same scale");
}

}  // namespace

Tensor AngularMarginLoss::Forward(const Tensor& predictions, const Tensor& targets) {
    has_mean_denominator_ = false;
    const ClassAxisShape shape = ValidateClassAxisPredictions(predictions, "AngularMargin");
    ValidateClassIndexTargets(targets, shape, "AngularMargin");
    try {
        ValidateClassIndexRange(targets, shape.classes, "AngularMargin", &ignore_index_);
        const size_t rank = predictions.Shape().size();
        af::array scores = TensorToAf(predictions);
        const af::array target_ids = TensorToAf(targets);
        ValidateScoresWithinScale(scores, scale_);
        if (margin_ > 0.0f) scores = WithAngularMargin(scores, target_ids, rank, scale_, margin_).scores;
        const auto prepared = PrepareClassIndexCrossEntropy(scores, target_ids, rank, ignore_index_);
        if (reduction_ == Reduction::None) {
            af::array each = ClassIndexCrossEntropyPerPosition(scores, prepared);
            if (rank == 3) each = af::moddims(each, scores.dims(0), scores.dims(1));
            each.eval();
            return Tensor::FromSemanticArray(each, shape.unreduced_shape);
        }
        const bool mean = reduction_ == Reduction::Mean;
        af::array loss = ClassIndexCrossEntropyLoss(scores, prepared, mean);
        loss.eval();
        if (mean) {
            af::array denominator = prepared.denominator;
            denominator.eval();
            mean_denominator_ = Tensor::FromSemanticArray(denominator, {1});
            has_mean_denominator_ = true;
        }
        return Tensor::FromSemanticArray(loss, {1});
    } catch (const af::exception& e) {
        loss_detail::ThrowLossDeviceError("AngularMarginLoss::Forward", e);
    }
}

// Made from its arguments alone: the margin may have changed since Forward.
Tensor AngularMarginLoss::Backward(const Tensor& predictions, const Tensor& targets) {
    const ClassAxisShape shape = ValidateClassAxisPredictions(predictions, "AngularMargin");
    ValidateClassIndexTargets(targets, shape, "AngularMargin");
    try {
        const size_t rank = predictions.Shape().size();
        const bool mean = reduction_ == Reduction::Mean;
        const af::array scores = TensorToAf(predictions);
        const af::array target_ids = TensorToAf(targets);
        af::array gradient;
        if (margin_ > 0.0f) {
            const auto moved = WithAngularMargin(scores, target_ids, rank, scale_, margin_);
            const auto prepared = PrepareClassIndexCrossEntropy(moved.scores, target_ids, rank, ignore_index_);
            gradient = ClassIndexCrossEntropyGradient(moved.scores, prepared, mean) * moved.slope;
        } else {
            auto prepared = PrepareClassIndexCrossEntropy(scores, target_ids, rank, ignore_index_);
            prepared.log_sum_exp.eval();  // as CrossEntropyLoss's Backward finds it: the same kernels, the same bits
            gradient = ClassIndexCrossEntropyGradient(scores, prepared, mean);
        }
        gradient.eval();
        return Tensor::FromSemanticArray(gradient, predictions.Shape());
    } catch (const af::exception& e) {
        loss_detail::ThrowLossDeviceError("AngularMarginLoss::Backward", e);
    }
}


// ---- Per-sequence log-probabilities (the preference step) ----

namespace {

void ValidateSequenceLogProbInputs(const Tensor& logits, const Tensor& targets, const char* name) {
    if (logits.GetDataType() != DataType::Float32) {
        throw std::runtime_error(std::string(name) + ": logits must be Float32");
    }
    if (logits.Shape().size() != 3) {
        throw std::runtime_error(std::string(name) + ": logits must be [batch, seq, classes]");
    }
    if (targets.Shape().size() != 2 || targets.Shape()[0] != logits.Shape()[0] ||
        targets.Shape()[1] != logits.Shape()[1]) {
        throw std::runtime_error(std::string(name) + ": targets must be [batch, seq] matching the logits");
    }
}

}  // namespace

SequenceTargetLogProb SequenceTargetLogProbSums(const Tensor& logits, const Tensor& targets,
                                                int ignore_index) {
    ValidateSequenceLogProbInputs(logits, targets, "SequenceTargetLogProbSums");
    const dim_t batch = static_cast<dim_t>(logits.Shape()[0]);
    const dim_t sequence = static_cast<dim_t>(logits.Shape()[1]);
    const af::array logit_array = TensorToAf(logits);
    const af::array target_ids = TensorToAf(targets);
    const ClassIndexCrossEntropy prepared =
        PrepareClassIndexCrossEntropy(logit_array, target_ids, 3, ignore_index);
    // Flat position p is b + batch * t (column-major over [batch, seq]).
    const af::array per_position = -ClassIndexCrossEntropyPerPosition(logit_array, prepared);
    af::array sums = af::sum(af::moddims(per_position, batch, sequence), 1);
    af::array counts = af::sum(af::moddims(prepared.valid, batch, sequence), 1);
    sums.eval();
    counts.eval();
    SequenceTargetLogProb out;
    out.sums = Tensor::FromSemanticArray(sums, {static_cast<size_t>(batch)});
    out.counts = Tensor::FromSemanticArray(counts, {static_cast<size_t>(batch)});
    return out;
}

Tensor ScaledTokenLogProbGradient(const Tensor& logits, const Tensor& targets,
                                  const Tensor& sequence_scale, int ignore_index) {
    ValidateSequenceLogProbInputs(logits, targets, "ScaledTokenLogProbGradient");
    const dim_t batch = static_cast<dim_t>(logits.Shape()[0]);
    const dim_t sequence = static_cast<dim_t>(logits.Shape()[1]);
    if (sequence_scale.GetDataType() != DataType::Float32 || sequence_scale.NumElements() != static_cast<size_t>(batch)) {
        throw std::runtime_error("ScaledTokenLogProbGradient: sequence_scale must be [batch] Float32");
    }
    const af::array logit_array = TensorToAf(logits);
    const af::array target_ids = TensorToAf(targets);
    const ClassIndexCrossEntropy prepared =
        PrepareClassIndexCrossEntropy(logit_array, target_ids, 3, ignore_index);
    af::dim4 tile_dims(1, 1, 1, 1);
    tile_dims[prepared.class_axis] = static_cast<dim_t>(prepared.classes);
    af::dim4 position_dims = logit_array.dims();
    position_dims[prepared.class_axis] = 1;
    // scale[b] on every counted position of sequence b, in the flat order b + batch * t.
    const af::array scale = af::flat(TensorToAf(sequence_scale)).as(f32);
    const af::array position_scale =
        af::moddims(prepared.valid * af::flat(af::tile(scale, 1, static_cast<unsigned>(sequence))), position_dims);
    const af::array shifted = logit_array - af::tile(prepared.row_max, tile_dims);
    af::array gradient = -af::exp(shifted - af::tile(prepared.log_sum_exp, tile_dims)) *
                         af::tile(position_scale, tile_dims);
    af::array flat_gradient = af::flat(gradient);
    flat_gradient(prepared.linear_target) = flat_gradient(prepared.linear_target) + af::flat(position_scale);
    af::array result = af::moddims(flat_gradient, logit_array.dims());
    result.eval();
    return Tensor::FromSemanticArray(result, logits.Shape());
}

} // namespace cyxwiz
