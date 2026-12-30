#include "training_health.h"

#include "algorithms/arrayfire_backend_utils.h"
#include "algorithms/optimizers/optimizer_norm.h"

#include <cyxwiz/sequential.h>

#include <arrayfire.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace cyxwiz {

namespace {

// Norms and histograms are independent of element order. Flatten the
// semantic device view instead of transposing every weight to row-major.
af::array UnorderedValues(const Tensor& tensor) {
    return tensor.Shape().size() <= 4 ? af::flat(tensor.GetSemanticArray()) : tensor.GetRowMajorFlatArray();
}

af::array HealthNorm(const af::array& values, bool wide) {
    // A finite Float32 norm can have a squared value outside Float32.
    // Without doubles, carry an RMS until the host read. Even the norm
    // itself may exceed Float32 while every input is finite.
    if (!wide) return optimizer_detail::DeviceL2(values, true);
    const af::array x = values.as(f64);
    return af::sqrt(af::sum(x * x));
}

// Per-unit maximum over everything but the unit axis: channels of an
// [H, W, C, N] output, the last axis of [N, F] or [N, L, F].
af::array UnitMax(const Tensor& output) {
    const auto& shape = output.Shape();
    if (shape.size() == 4) {
        const af::array a = output.GetArrayRowMajor4D();  // (h, w, c, n)
        return af::flat(af::max(af::max(af::max(a, 0), 1), 3));
    }
    const size_t units = shape.empty() ? 0 : shape.back();
    if (units == 0) return af::array();
    if (shape.size() == 2 || shape.size() == 3) {
        const af::array a = output.GetSemanticArray();
        const auto width = static_cast<dim_t>(units);
        return af::flat(af::max(af::moddims(a, a.elements() / width, width), 0));
    }
    const af::array flat = output.GetRowMajorFlatArray();
    // Row-major [..., F]: column-major (F, rest).
    return af::flat(af::max(af::moddims(flat, static_cast<dim_t>(units), flat.elements() / static_cast<dim_t>(units)), 1));
}

}  // namespace

struct TrainingHealthRecorder::DeviceState {
    struct GradientStats {
        af::array value;  // Float64 sum of norms or Float32 running mean of RMS
        size_t samples = 0;
        size_t elements = 0;
    };
    std::map<std::string, GradientStats> gradients;
    std::map<size_t, af::array> relu_max;                  // per-unit maximum over validation
};

TrainingHealthRecorder::TrainingHealthRecorder() : state_(std::make_unique<DeviceState>()) {}
TrainingHealthRecorder::~TrainingHealthRecorder() = default;

void PutOnCompiledLayers(EpochHealth& health, const std::map<size_t, size_t>& layer_of_module) {
    const auto put = [&](size_t& layer) {
        const auto found = layer_of_module.find(layer);
        if (found != layer_of_module.end()) layer = found->second;
    };
    for (auto& weight : health.weights) put(weight.layer);
    for (auto& relu : health.relus) put(relu.layer);
}

size_t HealthLayerIndex(const std::string& parameter) {
    if (parameter.rfind("layer", 0) != 0) return std::string::npos;
    size_t layer = 0;
    const auto parsed = std::from_chars(parameter.data() + 5, parameter.data() + parameter.size(), layer);
    return parsed.ec == std::errc{} ? layer : std::string::npos;
}

void TrainingHealthRecorder::OnStep(const std::map<std::string, Tensor>& gradients) {
    // Conditional layers can skip a step. Count only observed gradients,
    // including explicit zero gradients, separately for each weight.
    const bool wide = af::isDoubleAvailable(af::getDevice());
    for (const auto& [name, gradient] : gradients) {
        if (gradient.Shape().size() < 2) continue;  // weights only, not biases or norms' scales
        const af::array norm = HealthNorm(UnorderedValues(gradient), wide);
        auto& stats = state_->gradients[name];
        af::array value = norm;
        if (stats.samples == 0) {
            stats.elements = gradient.NumElements();
        } else if (stats.elements != gradient.NumElements()) {
            throw std::invalid_argument("TrainingHealth: gradient size changed within epoch for " + name);
        } else if (wide) {
            value = stats.value + norm;
        } else {
            // A sum of two finite Float32 norms can already overflow.
            value = stats.value + (norm - stats.value) / static_cast<float>(stats.samples + 1);
        }
        ++stats.samples;
        // Evaluate each step to bound the size of the lazy expressions, and
        // each weight by itself. A kernel's inputs are its parameters: from
        // the second sample on, sixteen running means and their norms in one
        // launch pass the 1024 bytes an integrated GPU takes (Intel's under
        // macOS: CL_INVALID_KERNEL, and the run failed at its second report).
        stats.value = value;
        stats.value.eval();
    }
}

void TrainingHealthRecorder::OnValidationOutput(size_t module_index, const Module& module, const Tensor& output) {
    if (module.GetName() != "ReLU") return;
    const af::array unit_max = UnitMax(output);
    if (unit_max.isempty()) return;
    af::array& kept = state_->relu_max[module_index];
    kept = kept.isempty() || kept.elements() != unit_max.elements() ? unit_max : af::max(kept, unit_max);
    kept.eval();  // as the gradient sums: not one expression over the whole pass
}

// One device read per weight tensor (its norm, range, histogram and mean
// gradient norm together) and one for every ReLU's dead units, each named in
// the run's trace: the epoch report's reads (ORA-30 was these histograms,
// read without a name, and the scalars beside them, not counted at all).
EpochHealth TrainingHealthRecorder::EndEpoch(int epoch, const std::map<std::string, Tensor>& parameters) {
    EpochHealth health;
    health.epoch = epoch;
    const bool wide = af::isDoubleAvailable(af::getDevice());
    const auto precision = wide ? f64 : f32;
    for (const auto& [name, tensor] : parameters) {
        if (tensor.Shape().size() < 2) continue;
        WeightHealth w;
        w.parameter = name;
        w.layer = HealthLayerIndex(name);
        const af::array values = UnorderedValues(tensor).as(f32);
        const dim_t count = values.elements();
        if (count <= 0 || static_cast<uint64_t>(count) > (std::numeric_limits<unsigned>::max)())
            throw std::overflow_error("TrainingHealth: weight count outside ArrayFire histogram range");
        w.count = static_cast<size_t>(count);
        const af::array low = af::min(values).as(precision);
        const af::array high = af::max(values).as(precision);
        // Halve both endpoints if the device cannot widen the difference.
        const af::array left = wide ? low : low * 0.5f;
        const af::array span = (wide ? high : high * 0.5f) - left;
        const unsigned n = static_cast<unsigned>(count);
        const af::array x = wide ? values.as(f64) : values * 0.5f;
        const af::array unit = af::select(af::tile(span, n) > 0.0f,
                                          (x - af::tile(left, n)) / af::tile(span, n), 0.0f);
        const af::array bins = af::histogram(unit.as(f32), kHealthHistogramBins, 0.0, 1.0).as(precision);
        const auto found = state_->gradients.find(name);
        const size_t samples = found == state_->gradients.end() ? 0 : found->second.samples;
        const af::array gradient = samples ? af::flat(found->second.value) : af::constant(0.0, 1, precision);
        const Tensor stats = Tensor::FromRowMajorFlatArray(
            af::join(0, af::join(0, HealthNorm(values, wide), low, high), af::flat(bins), gradient),
            {static_cast<size_t>(3 + kHealthHistogramBins + 1)});
        const ScopedArrayFireHostSyncAttribution attribution(ArrayFireHostSyncCategory::MetricScalarReadback,
                                                             "TrainingHealth::EpochWeights");
        const auto unpack = [&](const auto* read) {
            w.norm = wide ? read[0] : read[0] * std::sqrt(static_cast<double>(w.count));
            w.low = read[1];
            w.high = read[2];
            w.histogram.resize(kHealthHistogramBins);
            for (int b = 0; b < kHealthHistogramBins; ++b) w.histogram[b] = std::llround(read[3 + b]);
            if (samples > 0) {
                w.mean_gradient_norm = read[3 + kHealthHistogramBins];
                if (wide) w.mean_gradient_norm /= static_cast<double>(samples);
                else w.mean_gradient_norm *= std::sqrt(static_cast<double>(found->second.elements));
            }
        };
        if (wide) unpack(stats.ReadData<double>());
        else unpack(stats.ReadData<float>());
        health.weights.push_back(std::move(w));
    }
    if (!state_->relu_max.empty()) {
        std::vector<af::array> dead;
        for (const auto& [index, unit_max] : state_->relu_max)
            dead.push_back(af::flat(af::count(unit_max <= 0.0f)).as(f32));
        af::array joined = dead.front();
        for (size_t i = 1; i < dead.size(); ++i) joined = af::join(0, joined, dead[i]);
        const Tensor counts = Tensor::FromRowMajorFlatArray(joined, {dead.size()});
        const ScopedArrayFireHostSyncAttribution attribution(ArrayFireHostSyncCategory::MetricScalarReadback,
                                                             "TrainingHealth::DeadUnits");
        const float* read = counts.ReadData<float>();
        size_t k = 0;
        for (const auto& [index, unit_max] : state_->relu_max) {
            ReluHealth relu;
            relu.layer = index;
            relu.units = static_cast<long long>(unit_max.elements());
            relu.dead = static_cast<long long>(std::llround(read[k++]));
            health.relus.push_back(relu);
        }
    }
    std::sort(health.weights.begin(), health.weights.end(),
              [](const WeightHealth& a, const WeightHealth& b) { return a.layer < b.layer; });
    state_->gradients.clear();
    state_->relu_max.clear();
    return health;
}

}  // namespace cyxwiz
