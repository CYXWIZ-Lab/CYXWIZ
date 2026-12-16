#include "training_health.h"

#include "algorithms/arrayfire_backend_utils.h"
#include "algorithms/arrayfire_eval.h"

#include <cyxwiz/sequential.h>

#include <arrayfire.h>

#include <algorithm>
#include <cmath>
#include <string>
#include <utility>
#include <vector>

namespace cyxwiz {

namespace {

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
    const af::array flat = output.GetRowMajorFlatArray();
    // Row-major [..., F]: column-major (F, rest).
    return af::flat(af::max(af::moddims(flat, static_cast<dim_t>(units), flat.elements() / static_cast<dim_t>(units)), 1));
}

}  // namespace

struct TrainingHealthRecorder::DeviceState {
    std::map<std::string, af::array> gradient_norm_sums;  // device scalars
    long long steps = 0;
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
    size_t end = 5;
    while (end < parameter.size() && parameter[end] >= '0' && parameter[end] <= '9') ++end;
    if (end == 5) return std::string::npos;
    return static_cast<size_t>(std::stoull(parameter.substr(5, end - 5)));
}

void TrainingHealthRecorder::OnStep(const std::map<std::string, Tensor>& gradients) {
    // Each weight's norm is a reduction of its own; the running sums (one
    // value each) are then evaluated together, one launch for all the
    // weights instead of one per weight.
    std::vector<std::pair<af::array*, af::array>> norms;
    for (const auto& [name, gradient] : gradients) {
        if (gradient.Shape().size() < 2) continue;  // weights only, not biases or norms' scales
        const af::array g = gradient.GetRowMajorFlatArray();
        norms.emplace_back(&state_->gradient_norm_sums[name], af::sqrt(af::sum(g * g)));
    }
    std::vector<af::array*> sums;
    sums.reserve(norms.size());
    for (auto& [sum, norm] : norms) sums.push_back(sum);
    // Evaluated each step: a lazy sum is one expression over every step of
    // the epoch, a kernel that grows until a device refuses it.
    for (auto& [sum, norm] : norms) *sum = sum->isempty() ? norm : *sum + norm;
    EvalArrayList(sums);
    ++state_->steps;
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
    for (const auto& [name, tensor] : parameters) {
        if (tensor.Shape().size() < 2) continue;
        WeightHealth w;
        w.parameter = name;
        w.layer = HealthLayerIndex(name);
        const af::array values = tensor.GetRowMajorFlatArray().as(f32);
        const dim_t count = values.elements();
        w.count = static_cast<size_t>(count);
        const af::array low = af::min(values);
        const af::array high = af::max(values);
        const af::array span = high - low;
        // The bins over [low, high], as af::histogram with that range; one
        // value (span 0) puts every weight in the first bin.
        const unsigned n = static_cast<unsigned>(count);
        const af::array unit = af::select(af::tile(span, n) > 0.0f,
                                          (values - af::tile(low, n)) / af::tile(span, n), 0.0f);
        const af::array bins = af::histogram(unit, kHealthHistogramBins, 0.0, 1.0).as(f32);
        const auto sum = state_->gradient_norm_sums.find(name);
        const bool has_gradient = sum != state_->gradient_norm_sums.end() && state_->steps > 0;
        const af::array gradient = has_gradient ? af::flat(sum->second).as(f32) : af::constant(0.0f, 1);
        const Tensor stats = Tensor::FromRowMajorFlatArray(
            af::join(0, af::join(0, af::flat(af::sum(values * values)), low, high), af::flat(bins), gradient),
            {static_cast<size_t>(3 + kHealthHistogramBins + 1)});
        const ScopedArrayFireHostSyncAttribution attribution(ArrayFireHostSyncCategory::MetricScalarReadback,
                                                             "TrainingHealth::EpochWeights");
        const float* read = stats.ReadData<float>();
        w.norm = std::sqrt(static_cast<double>(read[0]));
        w.low = read[1];
        w.high = read[2];
        w.histogram.assign(kHealthHistogramBins, 0);
        for (int b = 0; b < kHealthHistogramBins; ++b) w.histogram[b] = static_cast<long long>(std::llround(read[3 + b]));
        if (has_gradient) w.mean_gradient_norm = read[3 + kHealthHistogramBins] / static_cast<double>(state_->steps);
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
    state_->gradient_norm_sums.clear();
    state_->relu_max.clear();
    state_->steps = 0;
    return health;
}

}  // namespace cyxwiz
