#include "training_health.h"

#include "algorithms/arrayfire_host_materialization.h"
#include "algorithms/optimizers/optimizer_norm.h"

#include <cyxwiz/sequential.h>

#include <arrayfire.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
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

// Merge only finished records. ArrayFire can join up to four at once.
// A balanced merge avoids copying every prefix of a large model's report.
template <typename T>
std::vector<T> ReadRecords(std::vector<af::array>& rows, size_t width, af::dtype type,
                           const char* operation, const char* layout) {
    if (rows.empty()) return {};
    if (rows.size() > std::vector<T>().max_size() / width)
        throw std::overflow_error("TrainingHealth: report exceeds host capacity");
    const size_t count = rows.size() * width;
    while (rows.size() > 1) {
        size_t out = 0;
        for (size_t i = 0; i < rows.size(); i += 4) {
            const auto* r = rows.data() + i;
            switch (rows.size() - i) {
                case 1: rows[out++] = r[0]; break;
                case 2: rows[out++] = af::join(0, r[0], r[1]); break;
                case 3: rows[out++] = af::join(0, r[0], r[1], r[2]); break;
                default: rows[out++] = af::join(0, r[0], r[1], r[2], r[3]); break;
            }
        }
        rows.resize(out);
    }
    const auto& packed = rows.front();
    if (packed.type() != type || static_cast<size_t>(packed.elements()) != count ||
        packed.bytes() != count * sizeof(T))
        throw std::logic_error("TrainingHealth: inconsistent report shape or type");
    std::vector<T> result(count);
    MaterializeArrayFireToHost(packed, result.data(), ArrayFireHostSyncCategory::MetricScalarReadback,
                               operation, layout);
    rows.clear();
    return result;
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

// Read weight statistics, histograms and dead-unit counts once per type.
// Counts stay unsigned throughout, including on devices without Float64.
EpochHealth TrainingHealthRecorder::EndEpoch(int epoch, const std::map<std::string, Tensor>& parameters) {
    EpochHealth health;
    health.epoch = epoch;
    const bool wide = af::isDoubleAvailable(af::getDevice());
    const auto precision = wide ? f64 : f32;
    std::vector<af::array> summaries, histograms;
    std::vector<const DeviceState::GradientStats*> gradients;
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
        histograms.push_back(af::flat(af::histogram(unit.as(f32), kHealthHistogramBins, 0.0, 1.0)));
        const auto found = state_->gradients.find(name);
        const auto* stats = found == state_->gradients.end() ? nullptr : &found->second;
        const af::array gradient = stats ? af::flat(stats->value) : af::constant(0.0, 1, precision);
        summaries.push_back(af::join(0, HealthNorm(values, wide), low, high, gradient));
        // Keep the kernel parameter limit independent of the layer count.
        summaries.back().eval();
        histograms.back().eval();
        gradients.push_back(stats);
        health.weights.push_back(std::move(w));
    }
    const auto bins = ReadRecords<uint32_t>(histograms, kHealthHistogramBins, u32,
                                            "TrainingHealth::EpochWeights", "histogram_counts");
    const auto unpack = [&](const auto& values) {
        for (size_t i = 0; i < health.weights.size(); ++i) {
            auto& w = health.weights[i];
            const auto* read = values.data() + 4 * i;
            w.norm = wide ? read[0] : read[0] * std::sqrt(static_cast<double>(w.count));
            w.low = read[1];
            w.high = read[2];
            const auto first = bins.begin() + i * kHealthHistogramBins;
            w.histogram.assign(first, first + kHealthHistogramBins);
            if (const auto* stats = gradients[i]; stats && stats->samples) {
                w.mean_gradient_norm = read[3];
                if (wide) w.mean_gradient_norm /= static_cast<double>(stats->samples);
                else w.mean_gradient_norm *= std::sqrt(static_cast<double>(stats->elements));
            }
        }
    };
    if (wide) unpack(ReadRecords<double>(summaries, 4, f64, "TrainingHealth::EpochWeights", "weight_stats"));
    else unpack(ReadRecords<float>(summaries, 4, f32, "TrainingHealth::EpochWeights", "weight_stats"));

    if (!state_->relu_max.empty()) {
        std::vector<af::array> dead;
        dead.reserve(state_->relu_max.size());
        for (const auto& [index, unit_max] : state_->relu_max) {
            if (static_cast<uint64_t>(unit_max.elements()) > (std::numeric_limits<uint32_t>::max)())
                throw std::overflow_error("TrainingHealth: unit count outside ArrayFire count range");
            dead.push_back(af::flat(af::count(unit_max <= 0.0f)).as(u32));
            dead.back().eval();
        }
        const auto counts = ReadRecords<uint32_t>(dead, 1, u32, "TrainingHealth::DeadUnits", "dead_unit_counts");
        size_t k = 0;
        for (const auto& [index, unit_max] : state_->relu_max) {
            ReluHealth relu;
            relu.layer = index;
            relu.units = static_cast<long long>(unit_max.elements());
            relu.dead = counts[k++];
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
