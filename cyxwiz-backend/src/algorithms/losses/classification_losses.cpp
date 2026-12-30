#include "cyxwiz/losses/classification.h"
#include "cyxwiz/training_trace.h"
#include "../arrayfire_backend_utils.h"
#include "../arrayfire_eval.h"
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
    // Reject unaddressable score tensors before transferring either input.
    if (!shape.batch || !shape.classes ||
        shape.batch > static_cast<size_t>(std::numeric_limits<int32_t>::max()) / shape.classes) {
        throw std::invalid_argument(std::string(name) + " requires a positive Int32 score count");
    }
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
// while the run went on).
std::optional<dim_t> ValidateClassIndexRange(const Tensor& targets, size_t classes, const char* name,
                                             const int* ignore_index, bool count_valid = false) {
    const auto invalid_class = [&](int64_t value) {
        return std::runtime_error(std::string(name) + ": target class " + std::to_string(value) + " is outside the " +
                                  std::to_string(classes) + " classes 0.." + std::to_string(classes - 1) +
                                  (ignore_index ? " (ignore_index " + std::to_string(*ignore_index) + ")" : std::string()));
    };
    // Small sparse CE heads often receive a batcher's original host IDs.
    // Their upload preserves this copy, so validating and counting it once
    // avoids a device fence. Never materialize a device-only target here.
    if (count_valid && ignore_index && targets.NumDimensions() == 1 && targets.HasCurrentHostData()) {
        const size_t positions = targets.Shape()[0];
        if (positions > 0 && positions <= 4096) {
            const auto count = [&](const auto* ids) {
                dim_t valid = 0;
                for (size_t i = 0; i < positions; ++i) {
                    const int64_t id = ids[i];
                    if (id == *ignore_index) continue;
                    if (id < 0 || static_cast<uint64_t>(id) >= classes) throw invalid_class(id);
                    ++valid;
                }
                return valid;
            };
            return targets.GetDataType() == DataType::Int32 ? count(targets.ReadData<int32_t>())
                                                            : count(targets.ReadData<int64_t>());
        }
    }
    // Device validation reads a scalar, then the first bad value only on
    // error. Small OpenCL heads collect the valid count in that same read.
    // Each invalid ID contributes -N, which cannot be cancelled by the other
    // N-1 positions. All sums are exact in Float32 for N <= 4096.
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
    throw invalid_class(first.ReadData<int64_t>()[0]);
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

// Class-last semantic storage is column-major. The largest possible
// linear offset is positions * classes - 1, even for a single target.
dim_t CheckedClassPositions(const af::array& scores, int class_axis, const char* name) {
    if (class_axis < 0 || class_axis > 2 || scores.isempty() || scores.dims(class_axis) <= 0 ||
        scores.elements() > std::numeric_limits<int32_t>::max()) {
        throw std::runtime_error(std::string(name) +
                                 ": class-index lookup requires nonempty scores and Int32 offsets");
    }
    return scores.elements() / scores.dims(class_axis);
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

ClassIndexCrossEntropy PrepareClassIndexTargets(const af::array& logits, const af::array& targets,
                                                     size_t rank, int ignore_index,
                                                     std::optional<dim_t> valid_count = std::nullopt) {
    ClassIndexCrossEntropy prepared;
    prepared.class_axis = static_cast<int>(rank) - 1;
    const dim_t positions = CheckedClassPositions(logits, prepared.class_axis, "CrossEntropy");
    prepared.classes = logits.dims(prepared.class_axis);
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

// ArrayFire CPU adds class values in sequence. Long, nearly uniform
// tails drift in Float32. Sum short blocks and widen only their partial
// totals, keeping the class-sized array and the result in Float32.
af::array SumClassMass(const af::array& terms, int axis) {
    const dim_t classes = terms.dims(axis);
    if (classes < 1024 || af::getActiveBackend() != AF_BACKEND_CPU)
        return af::sum(terms, axis);

    constexpr dim_t block = 128;
    const dim_t positions = terms.elements() / classes;
    const dim_t blocks = classes / block;
    const dim_t end = blocks * block * positions;
    const af::array flat = af::flat(terms);
    // af::seq takes double. All offsets fit Int32 by CheckedClassPositions.
    const af::array body = end == terms.elements() ? flat : flat(af::seq(0, static_cast<double>(end - 1)));
    const af::array partials = af::sum(af::moddims(body, positions, block, blocks), 1);
    af::array total = af::sum(partials.as(f64), 2).as(f32);
    if (end < terms.elements()) {
        const af::array tail = flat(af::seq(static_cast<double>(end), af::end));
        total = total + af::sum(af::moddims(tail, positions, classes % block), 1);
    }
    af::dim4 shape = terms.dims();
    shape[axis] = 1;
    return af::moddims(total, shape);
}

void PrepareClassIndexScores(ClassIndexCrossEntropy& prepared, const af::array& logits) {
    af::dim4 tile_dims(1, 1, 1, 1);
    tile_dims[prepared.class_axis] = static_cast<dim_t>(prepared.classes);

    prepared.row_max = af::max(logits, prepared.class_axis);
    const af::array shifted = logits - af::tile(prepared.row_max, tile_dims);
    prepared.log_sum_exp = af::log(SumClassMass(af::exp(shifted), prepared.class_axis));
}

ClassIndexCrossEntropy PrepareClassIndexCrossEntropy(const af::array& logits, const af::array& targets,
                                                     size_t rank, int ignore_index,
                                                     std::optional<dim_t> valid_count = std::nullopt) {
    auto prepared = PrepareClassIndexTargets(logits, targets, rank, ignore_index, valid_count);
    PrepareClassIndexScores(prepared, logits);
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
                                     bool mean, const CrossEntropyLoss* owner = nullptr) {
    const af::array per_position = ClassIndexCrossEntropyPerPosition(logits, prepared);
    // Rank-two CE keeps the log denominator for backward. Both it and the
    // row loss are Float32 [batch] columns. Evaluate their shared logarithm
    // once, before the sum consumes the row loss. Angular margin has no
    // cached CE state, and a trace owns its existing row evaluation order.
    const bool cache_rows = owner && prepared.class_axis == 1;
    if (cache_rows && !loss_trace) EvalArrays(per_position, prepared.log_sum_exp);
    const af::array total = af::sum(per_position);
    af::array result = mean ? total / prepared.denominator : total;
    if (cache_rows && loss_trace)
        loss_trace->OnCrossEntropy(owner, per_position, prepared.valid, prepared.valid,
                                   mean ? &prepared.denominator : nullptr, result, 0.f);
    return result;
}

af::array ClassIndexCrossEntropyGradient(const af::array& logits, const ClassIndexCrossEntropy& prepared,
                                         bool mean, const af::array* target_slope = nullptr) {
    af::dim4 tile_dims(1, 1, 1, 1);
    tile_dims[prepared.class_axis] = static_cast<dim_t>(prepared.classes);
    af::dim4 position_dims = logits.dims();
    position_dims[prepared.class_axis] = 1;
    const auto make_position_scale = [&]() -> af::array {
        // Same guard as the general path: an all-ignored batch divides by 1.
        const af::array scale = mean
            ? 1.0f / (prepared.denominator + (prepared.denominator == 0.0f).as(f32))
            : af::constant(1.0f, 1, f32);
        return af::moddims(prepared.valid, position_dims) * af::tile(scale, position_dims);
    };
    const af::array shifted = logits - af::tile(prepared.row_max, tile_dims);
    af::array probability = af::exp(shifted - af::tile(prepared.log_sum_exp, tile_dims));
    if (!prepared.all_valid) {
        const af::array valid = af::moddims(prepared.valid, position_dims) > 0.f;
        probability = af::select(af::tile(valid, tile_dims), probability, 0.0);
    }
    // A bounded mask lets ArrayFire fuse the target subtraction into the
    // gradient. Avoid compiling a gather and an indexed write on first use.
    // Keep sparse indexing for token batches and large classification heads.
    if (!target_slope && prepared.class_axis == 1 && logits.elements() <= 4096 &&
        af::getActiveBackend() == AF_BACKEND_OPENCL) {
        const af::array offsets = af::moddims(af::range(af::dim4(logits.elements()), 0, s32), logits.dims());
        const af::array target = offsets == af::tile(prepared.linear_target, tile_dims);
        const af::array delta = probability - target.as(f32);
        if (prepared.all_valid) {
            // Validation proved that every row contributes. The positive
            // batch size is exact in Float32 here, and needs no device read.
            return mean ? delta * (1.0f / static_cast<float>(logits.dims(0))) : delta;
        }
        return delta * af::tile(make_position_scale(), tile_dims);
    }
    const af::array position_scale = make_position_scale();
    af::array gradient = probability * af::tile(position_scale, tile_dims);
    af::array flat_gradient = af::flat(gradient);
    af::array selected = flat_gradient(prepared.linear_target) - af::flat(position_scale);
    if (target_slope) selected = selected * *target_slope;
    flat_gradient(prepared.linear_target) = selected;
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
            af::array loss = ClassIndexCrossEntropyLoss(logits, prepared, reduction_ == Reduction::Mean, this);
            // Other ranks and tracing still need their cached logarithm
            // materialized. The scalar loss and target IDs differ in shape/type.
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
            std::optional<dim_t> count;
            if (!reuse) {
                count = ValidateClassIndexRange(targets, shape.classes, "CrossEntropy", &ignore_index_,
                                                predictions.Shape().size() == 2 && logits.elements() <= 4096 &&
                                                    targets.HasCurrentHostData());
            }
            const auto prepared = reuse ? *cache->prepared
                                        : PrepareClassIndexCrossEntropy(logits, target_ids,
                                                                        predictions.Shape().size(), ignore_index_, count);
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

namespace {

struct NLLSelection {
    af::array offsets;
    af::array valid;
};

NLLSelection PrepareNLLSelection(const af::array& scores, int class_axis, const Tensor& targets, int ignore_index) {
    const dim_t positions = CheckedClassPositions(scores, class_axis, "NLL");
    // Backward can be called independently. Validate Int64 before narrowing,
    // even when the same shape was valid on a previous call.
    ValidateClassIndexRange(targets, static_cast<size_t>(scores.dims(class_axis)), "NLL", &ignore_index);
    const af::array ids = af::flat(TensorToAf(targets)).as(s32);
    const af::array valid = ids != ignore_index;
    const af::array safe_ids = ids * valid.as(s32);
    // Class-last semantic arrays have one contiguous plane per class.
    // Keeping the position in each offset makes even ignored writes unique.
    const af::array offsets = af::range(af::dim4(positions), 0, s32) + safe_ids * static_cast<int>(positions);
    return {offsets, valid.as(f32)};
}

}  // namespace

Tensor NLLLoss::Forward(const Tensor& predictions, const Tensor& targets) {
    cached_loss_ = Tensor();
    const ClassAxisShape shape =
        ValidateClassAxisPredictions(predictions, "NLL");
    ValidateClassIndexTargets(targets, shape, "NLL");

    try {
        const af::array scores = TensorToAf(predictions);
        const int axis = static_cast<int>(predictions.Shape().size()) - 1;
        const auto selection = PrepareNLLSelection(scores, axis, targets, ignore_index_);
        const af::array selected = af::lookup(af::flat(scores), selection.offsets);
        // Multiplication by zero would retain NaN or infinity on an ignored row.
        af::array per_sample_loss = af::select(selection.valid > 0.f, -selected, 0.0);
        per_sample_loss.eval();

        if (reduction_ == Reduction::None) {
            af::dim4 dims = scores.dims();
            dims[axis] = 1;
            return Tensor::FromSemanticArray(af::moddims(per_sample_loss, dims), shape.unreduced_shape);
        }
        af::array loss = af::sum(per_sample_loss, 0);
        af::array count;
        if (reduction_ == Reduction::Mean) {
            count = af::sum(selection.valid, 0);
            loss = loss / count;
        }
        loss.eval();
        if (loss_trace && predictions.Shape().size() == 2)
            TraceRows(this, "NLL", per_sample_loss, &selection.valid, loss, reduction_);
        Tensor result = Tensor::FromSemanticArray(loss, {1});
        if (reduction_ == Reduction::Mean) cached_loss_ = Tensor::FromSemanticArray(count, {1});
        return result;
    } catch (const af::exception& e) {
        loss_detail::ThrowLossDeviceError("NLLLoss::Forward", e);
    }
}

Tensor NLLLoss::Backward(const Tensor& predictions, const Tensor& targets) {
    const ClassAxisShape shape =
        ValidateClassAxisPredictions(predictions, "NLL");
    ValidateClassIndexTargets(targets, shape, "NLL");

    try {
        const af::array scores = TensorToAf(predictions);
        const int axis = static_cast<int>(predictions.Shape().size()) - 1;
        const auto selection = PrepareNLLSelection(scores, axis, targets, ignore_index_);
        af::array values = -selection.valid;
        if (reduction_ == Reduction::Mean) {
            // An all-ignored mean is NaN, with an exactly zero gradient.
            const af::array count = af::sum(selection.valid, 0);
            values = values / af::tile(af::max(count, 1.0f), values.dims());
        }
        af::array gradient = af::constant(0.0f, scores.elements(), f32);
        gradient(selection.offsets) = values;
        gradient.eval();
        return Tensor::FromSemanticArray(af::moddims(gradient, scores.dims()), predictions.Shape());
    } catch (const af::exception& e) {
        loss_detail::ThrowLossDeviceError("NLLLoss::Backward", e);
    }
}

// ============================================================================
// Focal Loss Implementation
// ============================================================================

namespace {

struct FocalRows {
    af::array offsets;
    af::array other_exp;
    af::array denominator;
    af::array p;  // target probability
    af::array q;  // probability of all other classes
    af::array half_nll;
    af::array power;
};

FocalRows PrepareFocalRows(const af::array& scores, int axis, const Tensor& targets, float gamma) {
    const dim_t positions = CheckedClassPositions(scores, axis, "Focal");
    const dim_t classes = scores.dims(axis);
    // Backward also accepts a fresh batch. Check the original Int64 labels
    // before building Int32 offsets into the class-last semantic array.
    ValidateClassIndexRange(targets, static_cast<size_t>(classes), "Focal", nullptr);
    const af::array ids = af::flat(TensorToAf(targets)).as(s32);
    const af::array offsets = af::range(af::dim4(positions), 0, s32) + ids * static_cast<int>(positions);
    const af::array rows = af::moddims(scores, positions, classes);
    const af::array target = af::lookup(af::flat(rows), offsets);
    const af::array peak = af::max(rows, 1);

    // Sum the other classes directly. Subtracting p from 1 loses the
    // entire tail once the largest probability rounds to 1 in Float32.
    af::array shifted_exp = af::flat(af::exp(rows - af::tile(peak, 1, static_cast<unsigned>(classes))));
    shifted_exp(offsets) = 0.0f;
    const af::array other_exp = af::moddims(shifted_exp, positions, classes);
    const af::array other_mass = SumClassMass(other_exp, 1);
    const af::array target_mass = af::exp(target - peak);
    const af::array denominator = target_mass + other_mass;
    const af::array p = target_mass / denominator;
    const af::array q = other_mass / denominator;
    const af::array power = gamma == 0.0f ? af::constant(1.0f, positions, f32) : af::pow(q, gamma);

    // log1p preserves the same small tail for a winning target. Halve
    // before subtracting opposite extreme logits so a finite weighted
    // result survives even when the unweighted distance exceeds FLT_MAX.
    const af::array log_sum = af::log1p(af::select(target == peak, other_mass, denominator - 1.0f));
    const af::array half_nll = (0.5f * peak - 0.5f * target) + 0.5f * log_sum;
    return {offsets, other_exp, denominator, p, q, half_nll, power};
}

}  // namespace

Tensor FocalLoss::Forward(const Tensor& predictions, const Tensor& targets) {
    const ClassAxisShape shape =
        ValidateClassAxisPredictions(predictions, "Focal");
    ValidateClassIndexTargets(targets, shape, "Focal");
    try {
        const af::array scores = TensorToAf(predictions);
        const int axis = static_cast<int>(predictions.Shape().size()) - 1;
        const auto rows = PrepareFocalRows(scores, axis, targets, gamma_);
        af::array per_sample_loss = (alpha_ * rows.power * rows.half_nll) * 2.0f;
        per_sample_loss.eval();
        if (reduction_ == Reduction::None) {
            af::dim4 dims = scores.dims();
            dims[axis] = 1;
            return Tensor::FromSemanticArray(af::moddims(per_sample_loss, dims), shape.unreduced_shape);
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
        const af::array scores = TensorToAf(predictions);
        const int axis = static_cast<int>(predictions.Shape().size()) - 1;
        const auto rows = PrepareFocalRows(scores, axis, targets, gamma_);
        // Factor q^gamma out of the derivative. For 0 < gamma < 1 this
        // avoids pow(0, gamma - 1) at a perfect prediction, whose gradient
        // is zero. The target component is -q even when p rounds to one.
        af::array scale = rows.power;
        if (gamma_ > 0.0f) {
            const af::array divisor = af::select(rows.q > 0.0f, rows.q, 1.0);
            const af::array ratio = (rows.p * rows.half_nll / divisor) * 2.0f;
            scale = rows.power + (gamma_ * rows.power) * ratio;
        }
        const float factor = reduction_ == Reduction::Mean ? alpha_ / static_cast<float>(shape.batch) : alpha_;
        scale = scale * factor;
        scale.eval();
        af::array gradient = af::flat(rows.other_exp *
            af::tile(scale / rows.denominator, 1, static_cast<unsigned>(shape.classes)));
        gradient(rows.offsets) = -(scale * rows.q);
        gradient.eval();
        return Tensor::FromSemanticArray(af::moddims(gradient, scores.dims()), predictions.Shape());
    } catch (const af::exception& e) {
        loss_detail::ThrowLossDeviceError("FocalLoss::Backward", e);
    }
}

// ============================================================================
// Angular Margin Loss Implementation
// ============================================================================

namespace {

struct AngularMarginScores {
    af::array scores;
    af::array slope;
    bool target_only = false;
};

// The margin changes one score per position. Large heads can use the
// cross-entropy offsets for the adjustment and again for its derivative.
// Keep small heads in the fused array expression to avoid extra launches.
AngularMarginScores WithAngularMargin(const af::array& scores, const af::array& targets,
                                      const ClassIndexCrossEntropy& prepared, float scale, float margin) {
    const int class_axis = prepared.class_axis;
    const bool center = scale > (std::numeric_limits<float>::max)() / 3.f;
    // A gather and scatter cost more than the fused expression on smaller
    // GPU heads. Use one GPU threshold across vendors and device indices.
    const dim_t elements = scores.elements();
    const bool sparse = !center && prepared.classes >= 128 && elements >= 65536 &&
                        (elements >= 1048576 || af::getActiveBackend() == AF_BACKEND_CPU);
    const af::array input = sparse ? af::lookup(af::flat(scores), prepared.linear_target) : scores;

    const double cos_m = std::cos(static_cast<double>(margin));
    const double sin_m = std::sin(static_cast<double>(margin));
    // Keep the usual score-space arithmetic near cosine endpoints, but
    // work on the unit circle if a squared scale or its floor cannot fit.
    constexpr double sine_floor = 1e-7;
    const double squared_scale = static_cast<double>(scale) * scale;
    const bool normalize = squared_scale * sine_floor < (std::numeric_limits<float>::min)() ||
                           squared_scale > (std::numeric_limits<float>::max)();
    const float radius = normalize ? 1.f : scale;
    const af::array x = normalize ? input / scale : input;
    // The square of scale * sin(theta), as a product: scale^2 - score^2 would
    // lose its digits near |cos| = 1, where the slope needs them.
    const af::array sine_squared = (radius - x) * (radius + x);
    const double floor = sine_floor * static_cast<double>(radius) * radius;
    const af::array sine = af::sqrt(af::max(sine_squared, floor));
    const af::array on_curve = x > static_cast<float>(-radius * cos_m);
    const af::array moved =
        af::select(on_curve, x * static_cast<float>(cos_m) - sine * static_cast<float>(sin_m),
                   x - static_cast<float>(static_cast<double>(radius) * margin * sin_m));
    const af::array curve_slope = af::select(
        sine_squared > floor, static_cast<float>(cos_m) + static_cast<float>(sin_m) * x / sine, cos_m);
    AngularMarginScores result;
    if (sparse) {
        // A separate output protects the caller's logits. The offset for
        // ignored positions is safe and unique, and its gradient stays zero.
        af::array flat = af::flat(scores);
        flat(prepared.linear_target) = normalize ? moved * scale : moved;
        result.scores = af::moddims(flat, scores.dims());
        result.slope = af::select(on_curve && (prepared.valid > 0.f), curve_slope, 1.0);
        result.target_only = true;
        return result;
    }
    af::dim4 tile_dims(1, 1, 1, 1);
    tile_dims[class_axis] = prepared.classes;
    af::dim4 position_dims = scores.dims();
    position_dims[class_axis] = 1;
    const af::array ids = af::moddims(af::flat(targets).as(s32), position_dims);
    const af::array true_class = af::range(scores.dims(), class_axis, s32) == af::tile(ids, tile_dims);
    if (center) {
        // On the straight segment a moved score may exceed Float32 even
        // if the difference between classes is representable. Cross entropy
        // is shift invariant, so center first and restore the scale last.
        const af::array adjusted = af::select(true_class, moved, x);
        result.scores = (adjusted - af::tile(af::max(adjusted, class_axis), tile_dims)) * scale;
    } else {
        result.scores = af::select(true_class, normalize ? moved * scale : moved, scores);
    }
    result.slope = af::select(true_class && on_curve, curve_slope, 1.0);
    result.scores.eval();
    return result;
}

// A cosine is at most 1: a score beyond the scale means the layer before the
// loss has another scale (or is not a cosine layer), and every sine above
// would be wrong. Check only active rows, just like the loss and gradient.
void ValidateScoresWithinScale(const af::array& scores, const af::array& targets, size_t rank,
                               int ignore_index, float scale) {
    const int axis = static_cast<int>(rank) - 1;
    CheckedClassPositions(scores, axis, "AngularMargin");
    const float limit = static_cast<float>(std::min(1.01 * scale, static_cast<double>((std::numeric_limits<float>::max)())));
    const af::array invalid = af::isNaN(scores) || af::abs(scores) > limit;
    af::dim4 positions = scores.dims();
    positions[axis] = 1;
    af::dim4 repeats(1, 1, 1, 1);
    repeats[axis] = scores.dims(axis);
    const af::array active = af::moddims(af::flat(targets).as(s32) != ignore_index, positions);
    const ScopedArrayFireHostSyncAttribution validation(ArrayFireHostSyncCategory::LossInputValidation, "AngularMargin");
    if (!af::anyTrue<bool>(invalid && af::tile(active, repeats))) return;
    throw std::runtime_error("AngularMargin: a prediction is beyond the scale " + std::to_string(scale) +
                             " or nonfinite. Expected scale * cos from a Cosine Dense layer with the same scale");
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
        ValidateScoresWithinScale(scores, target_ids, rank, ignore_index_, scale_);
        auto prepared = PrepareClassIndexTargets(scores, target_ids, rank, ignore_index_);
        if (margin_ > 0.0f) scores = WithAngularMargin(scores, target_ids, prepared, scale_, margin_).scores;
        PrepareClassIndexScores(prepared, scores);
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
        ValidateClassIndexRange(targets, shape.classes, "AngularMargin", &ignore_index_);
        const size_t rank = predictions.Shape().size();
        const bool mean = reduction_ == Reduction::Mean;
        const af::array scores = TensorToAf(predictions);
        const af::array target_ids = TensorToAf(targets);
        ValidateScoresWithinScale(scores, target_ids, rank, ignore_index_, scale_);
        af::array gradient;
        if (margin_ > 0.0f) {
            auto prepared = PrepareClassIndexTargets(scores, target_ids, rank, ignore_index_);
            const auto moved = WithAngularMargin(scores, target_ids, prepared, scale_, margin_);
            PrepareClassIndexScores(prepared, moved.scores);
            gradient = ClassIndexCrossEntropyGradient(moved.scores, prepared, mean,
                                                      moved.target_only ? &moved.slope : nullptr);
            if (!moved.target_only) gradient = gradient * moved.slope;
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
