#include <cyxwiz/gradient_check.h>
#include "../core/tensor_utils.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <map>
#include <random>
#include <stdexcept>
#include "cyxwiz/portable_random.h"

namespace cyxwiz {

namespace {

// Both the plugin factory and the checker allocate from these shapes.
// Reject the entire request before either can consume a malformed shape.
std::vector<size_t> CheckedCounts(const GradientCheckOptions& options) {
    if (options.input_shapes.empty() || options.max_elements == 0)
        throw std::invalid_argument("gradient check requires input shapes and at least one probe");
    if (!std::isfinite(options.step) || options.step <= 0.0 ||
        options.step > (std::numeric_limits<float>::max)() || static_cast<float>(options.step) == 0.f)
        throw std::invalid_argument("gradient check step must be finite and positive in Float32");
    if (!std::isfinite(options.input_range) || options.input_range < 0.f)
        throw std::invalid_argument("gradient check input_range must be finite and nonnegative");
    if (!std::isfinite(options.tolerance) || options.tolerance < 0.0)
        throw std::invalid_argument("gradient check tolerance must be finite and nonnegative");
    if (!std::isfinite(options.absolute_floor) || options.absolute_floor <= 0.0)
        throw std::invalid_argument("gradient check absolute_floor must be finite and positive");
    std::vector<size_t> counts;
    counts.reserve(options.input_shapes.size());
    for (const auto& shape : options.input_shapes) {
        if (shape.empty() || std::find(shape.begin(), shape.end(), 0) != shape.end())
            throw std::invalid_argument("gradient check requires nonempty shapes with positive dimensions");
        const auto count = tensor_utils::CheckedProduct(shape, 0, shape.size(), "gradient check shape overflow");
        if (count > std::vector<float>().max_size())
            throw std::overflow_error("gradient check shape exceeds the Float32 buffer size");
        counts.push_back(count);
    }
    return counts;
}

const float* CheckedData(const Tensor& tensor) {
    const float* data = tensor.ReadData<float>();
    if (!data) throw std::runtime_error("gradient check received a tensor without data");
    return data;
}

std::vector<float> Host(const Tensor& tensor) {
    if (tensor.NumElements() == 0) return {};
    const float* data = CheckedData(tensor);
    return std::vector<float>(data, data + tensor.NumElements());
}

Tensor FromHost(const std::vector<size_t>& shape, const std::vector<float>& values) {
    return Tensor(shape, values.data());
}

std::vector<float> Random(size_t count, float range, std::mt19937& rng) {
    const auto dist = [low = -range, high = range](auto& r) { return cyxwiz::portable::UniformFloat(r, low, high); };
    std::vector<float> values(count);
    for (auto& v : values) {
        v = dist(rng);
        // Keep clear of exactly zero, where |x|-style functions have a kink.
        if (std::fabs(v) < 0.05f) v = v < 0.0f ? -0.05f : 0.05f;
    }
    return values;
}

double Dot(const Tensor& output, const std::vector<float>& upstream) {
    if (output.NumElements() != upstream.size())
        throw std::runtime_error("gradient check forward output size changed during probing");
    const float* data = CheckedData(output);
    double sum = 0.0;
    for (size_t i = 0; i < upstream.size(); ++i) sum += static_cast<double>(data[i]) * upstream[i];
    return sum;
}

double RelativeError(double analytic, double numeric, double floor) {
    return std::fabs(analytic - numeric) / std::max(floor, std::fabs(analytic) + std::fabs(numeric));
}

// Elements probed: all when few, otherwise evenly spread.
std::vector<size_t> Probe(size_t count, size_t max_elements) {
    std::vector<size_t> indices;
    if (count <= max_elements) {
        for (size_t i = 0; i < count; ++i) indices.push_back(i);
        return indices;
    }
    // floor(k * count / max_elements), without the overflowing product.
    const size_t stride = count / max_elements, remainder = count % max_elements;
    size_t position = 0, carry = 0;
    for (size_t k = 0; k < max_elements; ++k) {
        indices.push_back(position);
        position += stride;
        carry += remainder;
        if (carry >= max_elements) {
            ++position;
            carry -= max_elements;
        }
    }
    return indices;
}

// FromHost copies its input. Reuse one vector instead of copying it twice
// per probe, and use the perturbation that survived Float32 rounding.
template <typename Evaluate>
double CentralDifference(std::vector<float>& values, size_t i, float step, const Evaluate& evaluate) {
    const float center = values[i], high = center + step, low = center - step;
    if (!std::isfinite(high) || !std::isfinite(low) || high == center || low == center)
        throw std::invalid_argument("gradient check step must produce distinct finite Float32 values");
    values[i] = high;
    const double upper = evaluate(values);
    values[i] = low;
    const double lower = evaluate(values);
    values[i] = center;
    return (upper - lower) / (static_cast<double>(high) - low);
}

void Record(GradientCheckResult& result, double error, const std::string& where) {
    // A NaN or infinite gradient fails the check (TOFIX223 0.21, audit BE-26:
    // NaN compares false, so it was never recorded and the check passed).
    if (!std::isfinite(error)) {
        if (std::isfinite(result.max_relative_error)) result.worst = where;
        result.max_relative_error = std::numeric_limits<double>::infinity();
        return;
    }
    if (error > result.max_relative_error) {
        result.max_relative_error = error;
        result.worst = where;
    }
}

}  // namespace

GradientCheckResult CheckModuleGradients(
    const std::function<std::unique_ptr<Module>(const std::vector<size_t>& input_shape)>& make,
    const GradientCheckOptions& options) {
    GradientCheckResult result;
    result.tolerance = options.tolerance;
    std::mt19937 rng(options.seed);

    try {
        const auto counts = CheckedCounts(options);
        for (size_t batch = 0; batch < counts.size(); ++batch) {
            const auto& shape = options.input_shapes[batch];
            auto module = make(shape);
            if (!module) {
                result.error = "the module could not be created for input " + std::to_string(shape.size()) + "-d";
                return result;
            }
            module->SetTraining(false);

            const size_t count = counts[batch];
            auto x = Random(count, options.input_range, rng);
            const Tensor input = FromHost(shape, x);

            // L = sum(Forward(x) * r); dL/dout = r.
            const Tensor out = module->Forward(input);
            const auto r = Random(out.NumElements(), 1.0f, rng);
            const Tensor upstream = FromHost(out.Shape(), r);
            const auto analytic_input = Host(module->Backward(upstream));
            const auto parameters = module->GetParameters();
            std::map<std::string, std::vector<float>> analytic_params;
            for (const auto& [key, gradient] : module->GetGradients()) analytic_params[key] = Host(gradient);

            const auto loss_at = [&](const Tensor& at) { return Dot(module->Forward(at), r); };

            // Input gradient.
            for (size_t i : Probe(count, options.max_elements)) {
                const double numeric = CentralDifference(x, i, static_cast<float>(options.step),
                    [&](const auto& at) { return loss_at(FromHost(shape, at)); });
                Record(result, RelativeError(analytic_input.at(i), numeric, options.absolute_floor), "input");
            }

            // Parameter gradients; state the module keeps (GetStateNames) is
            // not trained and has none.
            const auto state = module->GetStateNames();
            for (const auto& [key, value] : parameters) {
                if (std::find(state.begin(), state.end(), key) != state.end()) continue;
                auto base = Host(value);
                const auto gradient = analytic_params.find(key);
                if (gradient == analytic_params.end()) {
                    result.error = "no gradient for parameter '" + key + "'";
                    return result;
                }
                for (size_t i : Probe(base.size(), options.max_elements)) {
                    const double numeric = CentralDifference(base, i, static_cast<float>(options.step),
                        [&](const auto& at) {
                            module->SetParameters({{key, FromHost(value.Shape(), at)}});
                            return loss_at(input);
                        });
                    module->SetParameters({{key, FromHost(value.Shape(), base)}});
                    Record(result, RelativeError(gradient->second.at(i), numeric, options.absolute_floor),
                           "parameter " + key);
                }
            }
        }
    } catch (const std::exception& e) {
        result.error = e.what();
        return result;
    }
    result.passed = result.max_relative_error <= options.tolerance;
    return result;
}

GradientCheckResult CheckLossGradients(
    const std::function<std::unique_ptr<Loss>()>& make,
    LossCheckTargets targets,
    const GradientCheckOptions& options) {
    GradientCheckResult result;
    result.tolerance = options.tolerance;
    std::mt19937 rng(options.seed);

    try {
        const auto counts = CheckedCounts(options);
        for (size_t batch = 0; batch < counts.size(); ++batch) {
            const auto& shape = options.input_shapes[batch];
            auto loss = make();
            if (!loss) {
                result.error = "the loss could not be created";
                return result;
            }
            const size_t count = counts[batch];
            auto p = Random(count, options.input_range, rng);
            std::vector<float> t;
            if (targets == LossCheckTargets::OneHot) {
                const size_t width = shape.back();
                t.assign(count, 0.0f);
                const auto pick = [low = 0, high = width - 1](auto& r) { return cyxwiz::portable::UniformInt<size_t>(r, low, high); };
                for (size_t row = 0; row < count / width; ++row) t[row * width + pick(rng)] = 1.0f;
            } else {
                t = Random(count, 1.0f, rng);
            }
            const Tensor target = FromHost(shape, t);

            const auto loss_at = [&](const std::vector<float>& at) {
                const Tensor value = loss->Forward(FromHost(shape, at), target);
                if (value.NumElements() != 1) {
                    throw std::runtime_error("forward must return one value, got " +
                                             std::to_string(value.NumElements()));
                }
                return static_cast<double>(CheckedData(value)[0]);
            };
            loss_at(p);
            const Tensor analytic_tensor = loss->Backward(FromHost(shape, p), target);
            if (analytic_tensor.Shape() != shape) {
                throw std::runtime_error("backward must return the predictions' shape");
            }
            const auto analytic = Host(analytic_tensor);
            for (size_t i : Probe(count, options.max_elements)) {
                const double numeric = CentralDifference(p, i, static_cast<float>(options.step), loss_at);
                Record(result, RelativeError(analytic.at(i), numeric, options.absolute_floor), "predictions");
            }
        }
    } catch (const std::exception& e) {
        result.error = e.what();
        return result;
    }
    result.passed = result.max_relative_error <= options.tolerance;
    return result;
}

std::string DescribeGradientCheck(const GradientCheckResult& result) {
    if (!result.error.empty()) return "Could not check: " + result.error;
    char text[160];
    std::snprintf(text, sizeof(text), "%s: largest relative error %.1e%s%s (tolerance %.1e)",
                  result.passed ? "Passed" : "Failed", result.max_relative_error,
                  result.worst.empty() ? "" : " in ", result.worst.c_str(), result.tolerance);
    return text;
}

}  // namespace cyxwiz
